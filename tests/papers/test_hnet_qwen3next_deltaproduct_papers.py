"""Reference-PyTorch paper parity tests for Track 2F frontier chunking & recurrence architectures:

1. H-Net: Dynamic Chunking for End-to-End Hierarchical Sequence Modeling
   (Hwang, Wang, Gu — CMU / Cartesia AI, arXiv:2507.07955, Jul 2025):
   Byte-level Mamba-2 encoder -> cosine-similarity boundary router ->
   boundary_pack -> 2-layer causal masked Transformer main backbone ->
   ema_scan smoother -> gather_axis causal dechunking + STE confidence residual ->
   Mamba-2 decoder.
2. Qwen3-Next / Qwen3.5 Hybrid Sparse-MoE Decoder
   (Alibaba Qwen, Qwen/Qwen3-Next-80B-A3B, Sep 2025 / Feb 2026):
   3:1 interleaved asymmetric-head Gated DeltaNet (v_heads = 2 * heads,
   SiLU output gating, learnable dt_bias) + Gated GQA Attention (25% partial RoPE
   via split+rope+concat, shared zero-centered QK-RMSNorm, sigmoid output gate)
   + top-2/4 SwiGLU MoE + sigmoid-gated shared expert + exact InferenceCache streaming.
3. DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products
   (Siems, Carstensen, Zela, Hutter, Pontil, Grazzi — NeurIPS 2025, arXiv:2502.10297):
   n_h = 2 multi-step Householder transitions per token composed cleanly via
   interleaved virtual tokens + delta_scan (beta in (0, 2)), verified directly
   against the explicit d x d Householder matrix-product transition
   A_t = prod_{j=1}^{n_h} (I - beta_{t,j} k_{t,j} k_{t,j}^T) and exact SO(d)
   orthogonality at beta = 2.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hndl import resolve
from hndl.testing import available_devices
from hndl.torch import InferenceCache, build

DEVICES = available_devices()
NETWORKS_DIR = Path(__file__).resolve().parents[2] / "examples" / "networks"


# ---------------------------------------------------------------------------
# Shared Textbook Helpers
# ---------------------------------------------------------------------------


class _RefRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, zero_centered: bool = False):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.zero_centered = zero_centered
        self.weight = nn.Parameter(torch.zeros(dim) if zero_centered else torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stat = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        normed = (stat * torch.rsqrt(stat.square().mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype)
        gain = (1.0 + self.weight) if self.zero_centered else self.weight
        return normed * gain


class _RefSwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


def _rotate_half(t: torch.Tensor) -> torch.Tensor:
    half = t.shape[-1] // 2
    return torch.cat((-t[..., half:], t[..., :half]), dim=-1)


def _apply_1d_rope(t: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    """Apply standard 1D axial RoPE to t[B, H, T, d_rot]."""
    _, _, seq_len, d_rot = t.shape
    calc_dtype = torch.float64 if t.dtype == torch.float64 else torch.float32
    exp = torch.arange(0, d_rot, 2, device=t.device, dtype=calc_dtype) / d_rot
    freqs = float(theta) ** (-exp)
    angles = torch.arange(seq_len, device=t.device, dtype=calc_dtype)[:, None] * freqs[None, :]
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(t.dtype)[None, None, :, :]
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(t.dtype)[None, None, :, :]
    return t * cos + _rotate_half(t) * sin


# ---------------------------------------------------------------------------
# 1. H-Net (arXiv:2507.07955) Standalone PyTorch Reference
# ---------------------------------------------------------------------------


class _RefMamba2Layer(nn.Module):
    """Textbook sequential Mamba-2 SSD reference matching hndl.operators.mamba2."""

    def __init__(self, d_model: int = 32, d_state: int = 8, d_conv: int = 4, expand: int = 2, heads: int = 4, head_dim: int = 16):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.heads = heads
        self.head_dim = head_dim
        self.inner_dim = heads * head_dim
        bc_dim = heads * d_state
        in_proj_dim = 2 * self.inner_dim + 2 * bc_dim + heads
        conv_dim = self.inner_dim + 2 * bc_dim

        self.in_proj = nn.Linear(d_model, in_proj_dim, bias=False)
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, kernel_size=d_conv, groups=conv_dim, bias=True)
        self.A_log = nn.Parameter(torch.zeros(heads))
        self.dt_bias = nn.Parameter(torch.zeros(heads))
        self.D = nn.Parameter(torch.ones(heads))
        self.norm = nn.RMSNorm(self.inner_dim, eps=1e-5)
        self.out_proj = nn.Linear(self.inner_dim, d_model, bias=False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        b, t, _ = u.shape
        bc_dim = self.heads * self.d_state
        proj = self.in_proj(u)
        z = proj[..., : self.inner_dim]
        xbc = proj[..., self.inner_dim : 2 * self.inner_dim + 2 * bc_dim]
        dt = proj[..., -self.heads :]

        xbc_conv = F.silu(
            F.conv1d(
                F.pad(xbc.transpose(1, 2), (self.d_conv - 1, 0)),
                self.conv1d.weight,
                self.conv1d.bias,
                groups=xbc.shape[-1],
            )[..., :t].transpose(1, 2)
        )
        x_in = xbc_conv[..., : self.inner_dim].view(b, t, self.heads, self.head_dim)
        b_in = xbc_conv[..., self.inner_dim : self.inner_dim + bc_dim].view(b, t, self.heads, self.d_state)
        c_in = xbc_conv[..., self.inner_dim + bc_dim :].view(b, t, self.heads, self.d_state)

        calc_dtype = torch.float64 if u.dtype == torch.float64 else torch.float32
        dt_val = F.softplus(dt.to(calc_dtype) + self.dt_bias.to(calc_dtype))
        a_val = -torch.exp(self.A_log.to(calc_dtype))
        a_bar = torch.exp(dt_val * a_val)

        x_c = x_in.to(calc_dtype)
        b_c = b_in.to(calc_dtype)
        c_c = c_in.to(calc_dtype)
        d_c = self.D.to(calc_dtype)

        state = torch.zeros(b, self.heads, self.head_dim, self.d_state, device=u.device, dtype=calc_dtype)
        ys = []
        for step in range(t):
            decay = a_bar[:, step, :, None, None]
            state = state * decay + x_c[:, step, ..., None] * b_c[:, step, :, None, :]
            yt = (state * c_c[:, step, :, None, :]).sum(dim=-1) + x_c[:, step] * d_c[None, :, None]
            ys.append(yt.to(u.dtype))

        y = torch.stack(ys, dim=1).view(b, t, self.inner_dim)
        return self.out_proj(self.norm(y) * F.silu(z))


class _RefMaskedAttention(nn.Module):
    def __init__(self, dim: int = 32, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        b, k, d = x.shape
        q = self.q_proj(x).view(b, k, self.heads, self.head_dim).transpose(1, 2)
        kv_k = self.k_proj(x).view(b, k, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, k, self.heads, self.head_dim).transpose(1, 2)

        causal = torch.tril(torch.ones((k, k), device=x.device, dtype=torch.bool))
        attn_mask = valid_mask[:, None, None, :] & causal
        has_valid = attn_mask.any(dim=-1, keepdim=True)
        safe_mask = attn_mask | ~has_valid

        scores = (q @ kv_k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~safe_mask, float("-inf"))
        weights = scores.softmax(dim=-1) * has_valid.to(scores.dtype)
        out = (weights @ v).transpose(1, 2).reshape(b, k, d)
        return self.o_proj(out)


class _RefHNetLM(nn.Module):
    """Textbook PyTorch reference for H-Net (arXiv:2507.07955) matching hnet_tiny.hndl."""

    def __init__(self, vocab: int = 256, dim: int = 32, max_chunks: int = 8):
        super().__init__()
        self.max_chunks = max_chunks
        self.byte_emb = nn.Embedding(vocab, dim)
        self.enc_norm = _RefRMSNorm(dim)
        self.enc_mamba = _RefMamba2Layer(dim, d_state=8, d_conv=4, expand=2, heads=4, head_dim=16)

        self.router_q = nn.Linear(dim, dim, bias=False)
        self.router_k = nn.Linear(dim, dim, bias=False)

        self.main_attn_norms = nn.ModuleList([_RefRMSNorm(dim) for _ in range(2)])
        self.main_attns = nn.ModuleList([_RefMaskedAttention(dim, heads=4) for _ in range(2)])
        self.main_ffn_norms = nn.ModuleList([_RefRMSNorm(dim) for _ in range(2)])
        self.main_ffns = nn.ModuleList([_RefSwiGLU(dim, 64) for _ in range(2)])
        self.main_out_norm = _RefRMSNorm(dim)

        self.res_proj = nn.Linear(dim, dim, bias=False)
        self.dec_norm = _RefRMSNorm(dim)
        self.dec_mamba = _RefMamba2Layer(dim, d_state=8, d_conv=4, expand=2, heads=4, head_dim=16)
        self.final_norm = _RefRMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        b, t = ids.shape
        h = self.byte_emb(ids)
        h_enc = h + self.enc_mamba(self.enc_norm(h))

        # 1. Cosine-similarity boundary router (Eq. in H-Net Section 2.1):
        #    p_0 = 1.0, p_t = 0.5 * (1 - cos(q_t, k_{t-1}))
        q_r = F.normalize(self.router_q(h_enc), p=2.0, dim=-1, eps=1e-6)
        k_r = F.normalize(self.router_k(h_enc), p=2.0, dim=-1, eps=1e-6)
        k_prev = torch.cat((torch.zeros_like(k_r[:, :1]), k_r[:, :-1]), dim=1)
        cos_sim = (q_r * k_prev).sum(dim=-1, keepdim=True)
        p_raw = 0.5 * (1.0 - cos_sim)
        probs = torch.cat((torch.ones_like(p_raw[:, :1]), p_raw[:, 1:]), dim=1)

        # 2. Dynamic boundary chunking under static capacity K = max_chunks
        k_cap = self.max_chunks
        is_b = probs.detach().squeeze(-1) >= 0.5
        is_b = torch.cat((torch.ones((b, 1), device=ids.device, dtype=torch.bool), is_b[:, 1:]), dim=1)

        packed_rows, p_rows, seg_rows, mask_rows = [], [], [], []
        zero_vec = h_enc.new_zeros((h_enc.shape[-1],))
        zero_p = probs.new_zeros((1,))
        for bi in range(b):
            chosen = [ti for ti in range(t) if bool(is_b[bi, ti].item())][:k_cap]
            rx, rp, rm = [], [], []
            for slot in range(k_cap):
                if slot < len(chosen):
                    pos = chosen[slot]
                    rx.append(h_enc[bi, pos])
                    rp.append(probs[bi, pos])
                    rm.append(True)
                else:
                    rx.append(zero_vec)
                    rp.append(zero_p)
                    rm.append(False)
            packed_rows.append(torch.stack(rx, dim=0))
            p_rows.append(torch.stack(rp, dim=0))
            mask_rows.append(torch.tensor(rm, device=ids.device, dtype=torch.bool))
            cnt = 0
            seg = []
            for ti in range(t):
                if bool(is_b[bi, ti].item()):
                    cnt += 1
                seg.append(max(0, min(k_cap - 1, cnt - 1)))
            seg_rows.append(torch.tensor(seg, device=ids.device, dtype=torch.int64))

        packed = torch.stack(packed_rows, dim=0)
        packed_probs = torch.stack(p_rows, dim=0)
        seg_ids = torch.stack(seg_rows, dim=0)
        valid_mask = torch.stack(mask_rows, dim=0)

        # 3. Masked causal Transformer main backbone over compressed chunks
        z = packed
        for an, attn, fn, ffn in zip(self.main_attn_norms, self.main_attns, self.main_ffn_norms, self.main_ffns):
            z = z + attn(an(z), valid_mask)
            z = z + ffn(fn(z))
        z = self.main_out_norm(z)

        # 4. Sequential EMA smoothing: z_bar_0 = z_0, z_bar_j = P_j * z_j + (1 - P_j) * z_bar_{j-1}
        z_f = z.float()
        pp_f = packed_probs.float()
        h_ema = z_f[:, 0, :]
        ema_outs = [h_ema]
        for j in range(1, k_cap):
            h_ema = (1.0 - pp_f[:, j, :]) * h_ema + pp_f[:, j, :] * z_f[:, j, :]
            ema_outs.append(h_ema)
        z_smooth = torch.stack(ema_outs, dim=1).to(z.dtype)

        # 5. Causal dechunking + STE confidence residual:
        #    c_t = p_t^{b_t} (1 - p_t)^{1 - b_t} = max(p_t, 1 - p_t), STE(c_t) = c_t + sg(1 - c_t)
        rows = torch.arange(b, device=ids.device).unsqueeze(1)
        z_up = z_smooth[rows, seg_ids]
        conf = torch.where(is_b.unsqueeze(-1), probs, 1.0 - probs)
        ste_c = conf + (1.0 - conf).detach()
        h_merged = z_up * ste_c + self.res_proj(h_enc)

        # 6. Byte-level Mamba-2 decoder + LM head
        h_dec = h_merged + self.dec_mamba(self.dec_norm(h_merged))
        return self.lm_head(self.final_norm(h_dec))


def _copy_mamba2(ref: _RefMamba2Layer, hndl_mod: nn.Module, prefix: str) -> list[tuple[nn.Parameter, nn.Parameter, str]]:
    pairs = []
    for name in ("in_proj.weight", "conv1d.weight", "conv1d.bias", "A_log", "dt_bias", "D", "norm.weight", "out_proj.weight"):
        rp = ref.get_parameter(name)
        hp = hndl_mod.get_parameter(name)
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, f"{prefix}.{name}"))
    return pairs


@pytest.mark.parametrize("device", DEVICES)
def test_hnet_paper_forward_backward_router_ema_and_export_parity(device):
    """Exact H-Net (arXiv:2507.07955) forward, backward (router + EMA + backbone), prepare & export parity."""
    source = (NETWORKS_DIR / "hnet_tiny.hndl").read_text(encoding="utf-8")
    plan = resolve(source, input_shape=("B", 16), output_shape=("B", 16, 256), input_dtype="int64")
    hndl_model = build(plan, device=device, initialization_seed=101)

    ref = _RefHNetLM(vocab=256, dim=32, max_chunks=8).to(device)
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]] = []

    def bind(rp: nn.Parameter, hp: nn.Parameter, label: str) -> None:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, label))

    bind(ref.byte_emb.weight, hndl_model["byte_emb"].weight, "byte_emb")
    bind(ref.enc_norm.weight, hndl_model["enc_norm"].weight, "enc_norm")
    pairs.extend(_copy_mamba2(ref.enc_mamba, hndl_model["enc_mamba"], "enc_mamba"))
    bind(ref.router_q.weight, hndl_model["router_q"].weight, "router_q")
    bind(ref.router_k.weight, hndl_model["router_k"].weight, "router_k")
    for idx in range(2):
        bind(ref.main_attn_norms[idx].weight, hndl_model[f"main_attn_norm{idx}"].weight, f"main_attn_norm{idx}")
        for pn in ("q_proj", "k_proj", "v_proj", "o_proj"):
            bind(
                getattr(ref.main_attns[idx], pn).weight,
                getattr(hndl_model[f"main_attn{idx}"], pn).weight,
                f"main_attn{idx}.{pn}",
            )
        bind(ref.main_ffn_norms[idx].weight, hndl_model[f"main_ffn_norm{idx}"].weight, f"main_ffn_norm{idx}")
        for fn in ("gate", "up", "down"):
            bind(
                getattr(ref.main_ffns[idx], fn).weight,
                getattr(hndl_model[f"main_ffn{idx}"], fn).weight,
                f"main_ffn{idx}.{fn}",
            )
    bind(ref.main_out_norm.weight, hndl_model["main_out_norm"].weight, "main_out_norm")
    bind(ref.res_proj.weight, hndl_model["res_proj"].weight, "res_proj")
    bind(ref.dec_norm.weight, hndl_model["dec_norm"].weight, "dec_norm")
    pairs.extend(_copy_mamba2(ref.dec_mamba, hndl_model["dec_mamba"], "dec_mamba"))
    bind(ref.final_norm.weight, hndl_model["final_norm"].weight, "final_norm")
    bind(ref.lm_head.weight, hndl_model["lm_head"].weight, "lm_head")

    assert len(pairs) == len(list(ref.parameters())) == len(list(hndl_model.parameters()))

    gen = torch.Generator().manual_seed(2025)
    ids = torch.randint(0, 256, (2, 16), generator=gen, dtype=torch.int64).to(device)
    y_hndl = hndl_model(ids)
    y_ref = ref(ids)
    torch.testing.assert_close(y_hndl, y_ref, atol=2e-4, rtol=2e-4)

    grad_out = torch.randn(y_hndl.shape, generator=gen, dtype=y_hndl.dtype).to(device) / (y_hndl.numel() ** 0.5)
    y_hndl.backward(grad_out)
    y_ref.backward(grad_out)

    # Verify EVERY parameter gradient matches AND router/backbone receive non-zero gradients!
    for rp, hp, label in pairs:
        assert rp.grad is not None and hp.grad is not None, f"missing grad for {label}"
        torch.testing.assert_close(hp.grad, rp.grad, atol=2e-4, rtol=2e-4, msg=f"H-Net grad mismatch in {label}")
    assert hndl_model["router_q"].weight.grad.abs().sum().item() > 1e-6, "router_q must receive gradient via EMA + STE"
    assert hndl_model["router_k"].weight.grad.abs().sum().item() > 1e-6, "router_k must receive gradient via EMA + STE"
    assert hndl_model["main_attn0"].q_proj.weight.grad.abs().sum().item() > 1e-6, "main Transformer backbone must receive gradient"

    # Prepare, export preparation, and standalone codegen parity
    hndl_model.eval()
    with torch.no_grad():
        eager = hndl_model(ids)
        torch.testing.assert_close(hndl_model.prepare()(ids), eager, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(hndl_model.prepare_for_export()(ids), eager, atol=1e-4, rtol=1e-4)
        ns = {}
        exec(plan.to_python_source("StandaloneHNet"), ns)
        standalone = ns["StandaloneHNet"]().to(device).eval()
        standalone.load_state_dict(hndl_model.state_dict())
        torch.testing.assert_close(standalone(ids), eager, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 2. Qwen3-Next / Qwen3.5 (Qwen/Qwen3-Next-80B-A3B) Standalone PyTorch Reference
# ---------------------------------------------------------------------------


class _RefQwen3NextGDN(nn.Module):
    """Textbook Qwen3NextGatedDeltaNet with asymmetric v_heads, SiLU output gate, and dt_bias."""

    def __init__(self, dim: int = 64, k_heads: int = 2, v_heads: int = 4, head_dim: int = 16, conv_size: int = 4):
        super().__init__()
        self.k_heads = k_heads
        self.v_heads = v_heads
        self.head_dim = head_dim
        self.conv_size = conv_size
        qk_dim = k_heads * head_dim
        v_dim = v_heads * head_dim
        gate_rank = max(head_dim, max(1, dim // 16))

        self.q_proj = nn.Linear(dim, qk_dim, bias=False)
        self.k_proj = nn.Linear(dim, qk_dim, bias=False)
        self.v_proj = nn.Linear(dim, v_dim, bias=False)
        self.conv_q = nn.Conv1d(qk_dim, qk_dim, kernel_size=conv_size, groups=qk_dim, bias=True)
        self.conv_k = nn.Conv1d(qk_dim, qk_dim, kernel_size=conv_size, groups=qk_dim, bias=True)
        self.conv_v = nn.Conv1d(v_dim, v_dim, kernel_size=conv_size, groups=v_dim, bias=True)
        self.b_proj = nn.Linear(dim, v_heads, bias=False)
        self.alpha_proj = nn.Linear(dim, v_heads, bias=False)
        self.A_log = nn.Parameter(torch.zeros(v_heads))
        self.dt_bias = nn.Parameter(torch.ones(v_heads))
        self.gate_down = nn.Linear(dim, gate_rank, bias=False)
        self.gate_up = nn.Linear(gate_rank, v_dim, bias=False)
        self.rms_norm_weight = nn.Parameter(torch.ones(v_heads, head_dim))
        self.o_proj = nn.Linear(v_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        pad = (self.conv_size - 1, 0)
        q = F.silu(self.conv_q(F.pad(self.q_proj(x).transpose(1, 2), pad))[..., :t].transpose(1, 2))
        k = F.silu(self.conv_k(F.pad(self.k_proj(x).transpose(1, 2), pad))[..., :t].transpose(1, 2))
        v = F.silu(self.conv_v(F.pad(self.v_proj(x).transpose(1, 2), pad))[..., :t].transpose(1, 2))

        q = F.normalize(q.view(b, t, self.k_heads, self.head_dim).permute(0, 2, 1, 3), p=2.0, dim=-1, eps=1e-6)
        k = F.normalize(k.view(b, t, self.k_heads, self.head_dim).permute(0, 2, 1, 3), p=2.0, dim=-1, eps=1e-6)
        v = v.view(b, t, self.v_heads, self.head_dim).permute(0, 2, 1, 3)

        rep = self.v_heads // self.k_heads
        q = q.repeat_interleave(rep, dim=1)
        k = k.repeat_interleave(rep, dim=1)

        beta = torch.sigmoid(self.b_proj(x)).permute(0, 2, 1).float()
        a_logits = self.alpha_proj(x).permute(0, 2, 1).float() + self.dt_bias.float().view(1, self.v_heads, 1)
        alpha = torch.exp(-torch.exp(self.A_log.float()).view(1, self.v_heads, 1) * F.softplus(a_logits))

        z = F.silu(self.gate_up(F.silu(self.gate_down(x)))).view(b, t, self.v_heads, self.head_dim).float()

        S = torch.zeros(b, self.v_heads, self.head_dim, self.head_dim, device=x.device, dtype=torch.float32)
        q_f, k_f, v_f = q.float(), k.float(), v.float()
        outs = []
        for step in range(t):
            S_decay = alpha[:, :, step, None, None] * S
            v_pred = torch.matmul(k_f[:, :, step].unsqueeze(-2), S_decay).squeeze(-2)
            err = v_f[:, :, step] - v_pred
            S = S_decay + (beta[:, :, step].unsqueeze(-1) * k_f[:, :, step]).unsqueeze(-1) * err.unsqueeze(-2)
            outs.append(torch.matmul(q_f[:, :, step].unsqueeze(-2), S).squeeze(-2))

        out = torch.stack(outs, dim=2).permute(0, 2, 1, 3)
        out = F.rms_norm(out, (self.head_dim,), eps=1e-6) * self.rms_norm_weight.float()
        out = (out * z).to(x.dtype).reshape(b, t, self.v_heads * self.head_dim)
        return self.o_proj(out)


class _RefQwen3NextSparseMoE(nn.Module):
    def __init__(self, dim: int = 64, experts: int = 4, top_k: int = 2, hidden: int = 64):
        super().__init__()
        self.experts_n = experts
        self.top_k = top_k
        self.router = nn.Linear(dim, experts, bias=False)
        self.experts = nn.ModuleList([_RefSwiGLU(dim, hidden) for _ in range(experts)])
        self.shared_gate = nn.Linear(dim, 1, bias=False)
        self.shared_expert = _RefSwiGLU(dim, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.router(x)
        top_vals, top_idx = torch.topk(logits, self.top_k, dim=-1)
        weights = torch.softmax(top_vals, dim=-1)
        routed = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            ye = expert(x)
            for k_pos in range(self.top_k):
                mask = (top_idx[..., k_pos] == e).unsqueeze(-1)
                w = weights[..., k_pos].unsqueeze(-1)
                routed = routed + torch.where(mask, ye * w, torch.zeros_like(ye))
        shared = self.shared_expert(x) * torch.sigmoid(self.shared_gate(x))
        return routed + shared


class _RefQwen3NextGatedAttn(nn.Module):
    """Textbook Qwen3NextAttention: GQA + shared zero-centered QK-RMSNorm + 25% partial RoPE + sigmoid output gate."""

    def __init__(self, dim: int = 64, heads: int = 4, kv_heads: int = 2, head_dim: int = 16, rotary_dim: int = 4):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim
        self.q_proj = nn.Linear(dim, heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_heads * head_dim, bias=False)
        self.gate_proj = nn.Linear(dim, heads * head_dim, bias=False)
        self.q_norm = _RefRMSNorm(head_dim, zero_centered=True)
        self.k_norm = _RefRMSNorm(head_dim, zero_centered=True)
        self.o_proj = nn.Linear(heads * head_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        gate = torch.sigmoid(self.gate_proj(x))

        q = self.q_norm(q)
        k = self.k_norm(k)

        q_rot, q_pass = q[..., : self.rotary_dim], q[..., self.rotary_dim :]
        k_rot, k_pass = k[..., : self.rotary_dim], k[..., self.rotary_dim :]
        q = torch.cat((_apply_1d_rope(q_rot), q_pass), dim=-1)
        k = torch.cat((_apply_1d_rope(k_rot), k_pass), dim=-1)

        rep = self.heads // self.kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.ones((t, t), device=x.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attended = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(b, t, self.heads * self.head_dim)
        return self.o_proj(attended * gate)


class _RefQwen3NextLM(nn.Module):
    """Textbook 3:1 Qwen3-Next / Qwen3.5 LM matching qwen3_next_tiny.hndl."""

    def __init__(self, vocab: int = 256, dim: int = 64):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.gdn_norms = nn.ModuleList([_RefRMSNorm(dim, zero_centered=True) for _ in range(3)])
        self.gdns = nn.ModuleList([_RefQwen3NextGDN(dim, k_heads=2, v_heads=4, head_dim=16) for _ in range(3)])
        self.gdn_moe_norms = nn.ModuleList([_RefRMSNorm(dim, zero_centered=True) for _ in range(3)])
        self.gdn_moes = nn.ModuleList([_RefQwen3NextSparseMoE(dim, experts=4, top_k=2, hidden=64) for _ in range(3)])

        self.attn_norm = _RefRMSNorm(dim, zero_centered=True)
        self.attn = _RefQwen3NextGatedAttn(dim, heads=4, kv_heads=2, head_dim=16, rotary_dim=4)
        self.attn_moe_norm = _RefRMSNorm(dim, zero_centered=True)
        self.attn_moe = _RefQwen3NextSparseMoE(dim, experts=4, top_k=2, hidden=64)

        self.final_norm = _RefRMSNorm(dim, zero_centered=True)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(ids)
        for gn, gdn, mn, moe_blk in zip(self.gdn_norms, self.gdns, self.gdn_moe_norms, self.gdn_moes):
            h = h + gdn(gn(h))
            h = h + moe_blk(mn(h))
        h = h + self.attn(self.attn_norm(h))
        h = h + self.attn_moe(self.attn_moe_norm(h))
        return self.lm_head(self.final_norm(h))


def _copy_moe_pair(ref_moe: _RefQwen3NextSparseMoE, hndl_model: nn.Module, prefix: str, suffix: str):
    pairs = []
    routed = hndl_model[f"{prefix}_routed_moe{suffix}"]
    with torch.no_grad():
        ref_moe.router.weight.copy_(routed.router.weight)
    pairs.append((ref_moe.router.weight, routed.router.weight, f"{prefix}{suffix}.router"))
    for e_idx in range(4):
        for fn in ("gate", "up", "down"):
            rp = getattr(ref_moe.experts[e_idx], fn).weight
            hp = getattr(routed.experts[e_idx], fn).weight
            with torch.no_grad():
                rp.copy_(hp)
            pairs.append((rp, hp, f"{prefix}{suffix}.e{e_idx}.{fn}"))
    sg = hndl_model[f"{prefix}_shared_gate_proj{suffix}"]
    se = hndl_model[f"{prefix}_shared_expert{suffix}"]
    with torch.no_grad():
        ref_moe.shared_gate.weight.copy_(sg.weight)
    pairs.append((ref_moe.shared_gate.weight, sg.weight, f"{prefix}{suffix}.shared_gate"))
    for fn in ("gate", "up", "down"):
        rp = getattr(ref_moe.shared_expert, fn).weight
        hp = getattr(se, fn).weight
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, f"{prefix}{suffix}.shared.{fn}"))
    return pairs


@pytest.mark.parametrize("device", DEVICES)
def test_qwen3_next_paper_forward_backward_streaming_and_export_parity(device):
    """Exact Qwen3-Next 3:1 hybrid forward, backward (all params), streaming, prepare & export parity."""
    source = (NETWORKS_DIR / "qwen3_next_tiny.hndl").read_text(encoding="utf-8")
    t = 22  # Exceeds GDN chunk_size=16 to test multi-chunk + remainder
    plan = resolve(source, input_shape=("B", t), output_shape=("B", t, 256), input_dtype="int64")
    hndl_model = build(plan, device=device, initialization_seed=202)

    ref = _RefQwen3NextLM(vocab=256, dim=64).to(device)
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]] = []

    def bind(rp: nn.Parameter, hp: nn.Parameter, label: str) -> None:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, label))

    bind(ref.tok_emb.weight, hndl_model["tok_emb"].weight, "tok_emb")
    for idx in range(3):
        bind(ref.gdn_norms[idx].weight, hndl_model[f"gdn_norm{idx}"].weight, f"gdn_norm{idx}")
        hm = hndl_model[f"gdn{idx}"]
        rm = ref.gdns[idx]
        for pname in (
            "q_proj.weight",
            "k_proj.weight",
            "v_proj.weight",
            "conv_q.weight",
            "conv_q.bias",
            "conv_k.weight",
            "conv_k.bias",
            "conv_v.weight",
            "conv_v.bias",
            "b_proj.weight",
            "alpha_proj.weight",
            "A_log",
            "dt_bias",
            "gate_down.weight",
            "gate_up.weight",
            "rms_norm_weight",
            "o_proj.weight",
        ):
            bind(rm.get_parameter(pname), hm.get_parameter(pname), f"gdn{idx}.{pname}")
        bind(ref.gdn_moe_norms[idx].weight, hndl_model[f"gdn_moe_norm{idx}"].weight, f"gdn_moe_norm{idx}")
        pairs.extend(_copy_moe_pair(ref.gdn_moes[idx], hndl_model, "gdn", str(idx)))

    bind(ref.attn_norm.weight, hndl_model["attn_norm"].weight, "attn_norm")
    bind(ref.attn.q_proj.weight, hndl_model["attn_q_proj"].weight, "attn.q_proj")
    bind(ref.attn.k_proj.weight, hndl_model["attn_k_proj"].weight, "attn.k_proj")
    bind(ref.attn.v_proj.weight, hndl_model["attn_v_proj"].weight, "attn.v_proj")
    bind(ref.attn.gate_proj.weight, hndl_model["attn_gate_proj"].weight, "attn.gate_proj")
    bind(ref.attn.q_norm.weight, hndl_model["q_norm_0"].weight, "attn.q_norm")
    bind(ref.attn.k_norm.weight, hndl_model["k_norm_0"].weight, "attn.k_norm")
    bind(ref.attn.o_proj.weight, hndl_model["attn_o_proj"].weight, "attn.o_proj")
    bind(ref.attn_moe_norm.weight, hndl_model["attn_moe_norm"].weight, "attn_moe_norm")
    pairs.extend(_copy_moe_pair(ref.attn_moe, hndl_model, "attn", ""))
    bind(ref.final_norm.weight, hndl_model["final_norm"].weight, "final_norm")
    bind(ref.lm_head.weight, hndl_model["lm_head"].weight, "lm_head")

    assert len(pairs) == len(list(ref.parameters())) == len(list(hndl_model.parameters()))

    gen = torch.Generator().manual_seed(3031)
    ids = torch.randint(0, 256, (2, t), generator=gen, dtype=torch.int64).to(device)
    y_hndl = hndl_model(ids)
    y_ref = ref(ids)
    torch.testing.assert_close(y_hndl, y_ref, atol=3e-4, rtol=3e-4)

    grad_out = torch.randn(y_hndl.shape, generator=gen, dtype=y_hndl.dtype).to(device) / (y_hndl.numel() ** 0.5)
    y_hndl.backward(grad_out)
    y_ref.backward(grad_out)
    for rp, hp, label in pairs:
        assert rp.grad is not None and hp.grad is not None, f"missing grad for {label}"
        torch.testing.assert_close(hp.grad, rp.grad, atol=5e-4, rtol=5e-4, msg=f"Qwen3-Next grad mismatch in {label}")

    # Exact InferenceCache streaming parity + exact static kv_cache_bytes match
    hndl_model.eval()
    prof = plan.profile(batch_size=2, cache_capacity=32)
    with torch.no_grad():
        full = hndl_model(ids)
        for splits in ((1,) * t, (7, 1, 9, 5), (16, 6)):
            cache = InferenceCache(max_seq_len=32)
            streamed = torch.cat([hndl_model(chunk, cache=cache) for chunk in ids.split(splits, dim=1)], dim=1)
            torch.testing.assert_close(streamed, full, atol=2e-4, rtol=2e-4)
            assert prof.kv_cache_bytes == cache.allocated_bytes

        torch.testing.assert_close(hndl_model.prepare()(ids), full, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(hndl_model.prepare_for_export()(ids), full, atol=2e-4, rtol=2e-4)
        ns = {}
        exec(plan.to_python_source("StandaloneQwen3Next"), ns)
        standalone = ns["StandaloneQwen3Next"]().to(device).eval()
        standalone.load_state_dict(hndl_model.state_dict())
        torch.testing.assert_close(standalone(ids), full, atol=2e-4, rtol=2e-4)


# ---------------------------------------------------------------------------
# 3. DeltaProduct (arXiv:2502.10297, NeurIPS 2025) Standalone PyTorch Reference
# ---------------------------------------------------------------------------


class _RefDeltaProductLayer(nn.Module):
    """Explicit n_h-product Householder transition matrix reference (NO token interleaving!):

    Forms the explicit d x d transition product at each token t:
        H_{t,j} = I - beta_{t,j} k_{t,j} k_{t,j}^T    (j = 1..n_h, beta in (0, 2))
        A_t     = prod_{j=1}^{n_h} H_{t,j}
        S_t     = g_t S_{t-1} A_t + sum_{j=1}^{n_h} beta_{t,j} v_{t,j} k_{t,j}^T (prod_{m=j+1}^{n_h} H_{t,m})
        o_t     = S_t q_t
    """

    def __init__(self, dim: int = 32, heads: int = 2, n_h: int = 2):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.n_h = n_h
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, n_h * dim, bias=False)
        self.v_proj = nn.Linear(dim, n_h * dim, bias=False)
        self.beta_proj = nn.Linear(dim, n_h * heads, bias=True)
        self.g_proj = nn.Linear(dim, heads, bias=True)
        self.out_norm = _RefRMSNorm(dim)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        H, d_h, n_h = self.heads, self.head_dim, self.n_h
        q = F.normalize(self.q_proj(x).view(b, t, H, d_h), p=2.0, dim=-1, eps=1e-6).float()
        k = F.normalize(self.k_proj(x).view(b, t, n_h, H, d_h), p=2.0, dim=-1, eps=1e-6).float()
        v = self.v_proj(x).view(b, t, n_h, H, d_h).float()
        beta = (2.0 * torch.sigmoid(self.beta_proj(x))).view(b, t, n_h, H).float()
        g = torch.exp(-F.softplus(self.g_proj(x))).float()  # [B, T, H]

        eye = torch.eye(d_h, device=x.device, dtype=torch.float32).view(1, 1, d_h, d_h)
        # Paper state convention S_paper in [B, H, d_v, d_k]
        S = torch.zeros(b, H, d_h, d_h, device=x.device, dtype=torch.float32)
        outs = []
        for step in range(t):
            # Build explicit Householder matrices H_{t,j} = I - beta_{t,j} k_{t,j} k_{t,j}^T
            Hs = []
            for j in range(n_h):
                kj = k[:, step, j]  # [B, H, d_h]
                bj = beta[:, step, j].unsqueeze(-1).unsqueeze(-1)  # [B, H, 1, 1]
                Hs.append(eye - bj * (kj.unsqueeze(-1) @ kj.unsqueeze(-2)))
            # Explicit product A_t = H_{t,1} @ H_{t,2} @ ... @ H_{t,n_h}
            A_t = Hs[0]
            for j in range(1, n_h):
                A_t = A_t @ Hs[j]

            # Suffix products for value injection terms
            S_next = g[:, step, :, None, None] * (S @ A_t)
            for j in range(n_h):
                kj = k[:, step, j]
                vj = v[:, step, j]
                bj = beta[:, step, j].unsqueeze(-1).unsqueeze(-1)
                write_j = bj * (vj.unsqueeze(-1) @ kj.unsqueeze(-2))
                for m in range(j + 1, n_h):
                    write_j = write_j @ Hs[m]
                S_next = S_next + write_j
            S = S_next
            o_t = (S @ q[:, step].unsqueeze(-1)).squeeze(-1)  # [B, H, d_h]
            outs.append(o_t)

        y = torch.stack(outs, dim=1).reshape(b, t, d).to(x.dtype)
        return self.o_proj(self.out_norm(y))


class _RefDeltaProductLM(nn.Module):
    """Textbook 2-layer DeltaProduct LM matching deltaproduct_tiny.hndl."""

    def __init__(self, vocab: int = 256, dim: int = 32, layers: int = 2):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.dp_norms = nn.ModuleList([_RefRMSNorm(dim) for _ in range(layers)])
        self.dps = nn.ModuleList([_RefDeltaProductLayer(dim, heads=2, n_h=2) for _ in range(layers)])
        self.ffn_norms = nn.ModuleList([_RefRMSNorm(dim) for _ in range(layers)])
        self.ffns = nn.ModuleList([_RefSwiGLU(dim, 64) for _ in range(layers)])
        self.final_norm = _RefRMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(ids)
        for dn, dp, fn, ffn in zip(self.dp_norms, self.dps, self.ffn_norms, self.ffns):
            h = h + dp(dn(h))
            h = h + ffn(fn(h))
        return self.lm_head(self.final_norm(h))


@pytest.mark.parametrize("device", DEVICES)
def test_deltaproduct_paper_householder_matrix_product_forward_backward_causality_and_export(device):
    """Exact DeltaProduct (arXiv:2502.10297) parity vs explicit n_h-product Householder matrix reference."""
    source = (NETWORKS_DIR / "deltaproduct_tiny.hndl").read_text(encoding="utf-8")
    plan = resolve(source, input_shape=("B", 16), output_shape=("B", 16, 256), input_dtype="int64")
    hndl_model = build(plan, device=device, initialization_seed=303)

    ref = _RefDeltaProductLM(vocab=256, dim=32, layers=2).to(device)
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]] = []

    def bind(rp: nn.Parameter, hp: nn.Parameter, label: str) -> None:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, label))

    bind(ref.tok_emb.weight, hndl_model["tok_emb"].weight, "tok_emb")
    for idx in range(2):
        bind(ref.dp_norms[idx].weight, hndl_model[f"dp_norm{idx}"].weight, f"dp_norm{idx}")
        dp = ref.dps[idx]
        bind(dp.q_proj.weight, hndl_model[f"dp_q_proj{idx}"].weight, f"l{idx}.q_proj")
        bind(dp.k_proj.weight, hndl_model[f"dp_k_proj{idx}"].weight, f"l{idx}.k_proj")
        bind(dp.v_proj.weight, hndl_model[f"dp_v_proj{idx}"].weight, f"l{idx}.v_proj")
        bind(dp.beta_proj.weight, hndl_model[f"dp_beta_proj{idx}"].weight, f"l{idx}.beta_proj.w")
        bind(dp.beta_proj.bias, hndl_model[f"dp_beta_proj{idx}"].bias, f"l{idx}.beta_proj.b")
        bind(dp.g_proj.weight, hndl_model[f"dp_g_proj{idx}"].weight, f"l{idx}.g_proj.w")
        bind(dp.g_proj.bias, hndl_model[f"dp_g_proj{idx}"].bias, f"l{idx}.g_proj.b")
        bind(dp.out_norm.weight, hndl_model[f"dp_out_norm{idx}"].weight, f"l{idx}.out_norm")
        bind(dp.o_proj.weight, hndl_model[f"dp_o_proj{idx}"].weight, f"l{idx}.o_proj")
        bind(ref.ffn_norms[idx].weight, hndl_model[f"ffn_norm{idx}"].weight, f"ffn_norm{idx}")
        for fn in ("gate", "up", "down"):
            bind(getattr(ref.ffns[idx], fn).weight, getattr(hndl_model[f"ffn{idx}"], fn).weight, f"l{idx}.ffn.{fn}")
    bind(ref.final_norm.weight, hndl_model["final_norm"].weight, "final_norm")
    bind(ref.lm_head.weight, hndl_model["lm_head"].weight, "lm_head")

    assert len(pairs) == len(list(ref.parameters())) == len(list(hndl_model.parameters()))

    gen = torch.Generator().manual_seed(4041)
    ids = torch.randint(0, 256, (2, 16), generator=gen, dtype=torch.int64).to(device)
    y_hndl = hndl_model(ids)
    y_ref = ref(ids)
    torch.testing.assert_close(y_hndl, y_ref, atol=2e-4, rtol=2e-4)

    grad_out = torch.randn(y_hndl.shape, generator=gen, dtype=y_hndl.dtype).to(device) / (y_hndl.numel() ** 0.5)
    y_hndl.backward(grad_out)
    y_ref.backward(grad_out)
    for rp, hp, label in pairs:
        assert rp.grad is not None and hp.grad is not None, f"missing grad for {label}"
        torch.testing.assert_close(hp.grad, rp.grad, atol=3e-4, rtol=3e-4, msg=f"DeltaProduct grad mismatch in {label}")

    # Strict causality: perturbing future tokens does not alter earlier predictions
    hndl_model.eval()
    with torch.no_grad():
        ids_pert = ids.clone()
        ids_pert[:, 10:] = (ids_pert[:, 10:] + 7) % 256
        y_base = hndl_model(ids)
        y_pert = hndl_model(ids_pert)
        torch.testing.assert_close(y_base[:, :10], y_pert[:, :10], atol=0.0, rtol=0.0)
        assert (y_base[:, 10:] - y_pert[:, 10:]).abs().max().item() > 1e-3

        torch.testing.assert_close(hndl_model.prepare()(ids), y_base, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(hndl_model.prepare_for_export()(ids), y_base, atol=1e-4, rtol=1e-4)
        ns = {}
        exec(plan.to_python_source("StandaloneDeltaProduct"), ns)
        standalone = ns["StandaloneDeltaProduct"]().to(device).eval()
        standalone.load_state_dict(hndl_model.state_dict())
        torch.testing.assert_close(standalone(ids), y_base, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_deltaproduct_beta_2_exact_so_d_orthogonality_invariant(device):
    """At beta = 2, n_h = 2 Householder product A_t = H_{t,1} H_{t,2} lies in SO(d) (orthogonal, det = +1)
    and matches interleaved delta_scan exactly."""
    torch.manual_seed(505)
    b, t, h, d, n_h = 2, 6, 2, 8, 2
    eye = torch.eye(d, device=device, dtype=torch.float64)

    # Seed S_0 with an initial token write (beta = 1 on orthonormal basis), then apply t orthogonal n_h=2 products
    k_seed = eye.view(1, d, 1, d).expand(b, d, h, d).reshape(b, d, h * d)
    v_seed = torch.randn(b, d, h * d, device=device, dtype=torch.float64)
    beta_seed = torch.ones(b, d, h, device=device, dtype=torch.float64)

    k_steps = F.normalize(torch.randn(b, t, n_h, h, d, device=device, dtype=torch.float64), p=2.0, dim=-1)
    q_steps = F.normalize(torch.randn(b, t, h, d, device=device, dtype=torch.float64), p=2.0, dim=-1)

    # Verify explicit A_t = H_{t,1} H_{t,2} is strictly in SO(d): A_t^T A_t = I and det(A_t) = +1
    S_paper = v_seed.view(b, d, h, d).permute(0, 2, 3, 1).contiguous()  # S_0^T = S_paper [B, H, d_v, d_k]
    expected_outs = []
    for step in range(t):
        k1, k2 = k_steps[:, step, 0], k_steps[:, step, 1]
        H1 = eye - 2.0 * (k1.unsqueeze(-1) @ k1.unsqueeze(-2))
        H2 = eye - 2.0 * (k2.unsqueeze(-1) @ k2.unsqueeze(-2))
        A_t = H1 @ H2
        torch.testing.assert_close(A_t.transpose(-2, -1) @ A_t, eye.expand_as(A_t), atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(torch.linalg.det(A_t), torch.ones(b, h, device=device, dtype=torch.float64), atol=1e-12, rtol=1e-12)
        S_paper = S_paper @ A_t
        expected_outs.append((S_paper @ q_steps[:, step].unsqueeze(-1)).squeeze(-1))
    expected = torch.stack(expected_outs, dim=1).reshape(b, t, h * d)

    # Run interleaved delta_scan (via HNDL plan, zero direct hndl.operators import) with beta = 2, v = 0
    q_inter = q_steps.unsqueeze(2).expand(b, t, n_h, h, d).reshape(b, t * n_h, h * d)
    k_inter = k_steps.reshape(b, t * n_h, h * d)
    v_inter = torch.zeros(b, t * n_h, h * d, device=device, dtype=torch.float64)
    beta_inter = torch.full((b, t * n_h, h), 2.0, device=device, dtype=torch.float64)

    total_len = d + t * n_h
    scan_plan = resolve(
        f'delta_scan(q, k, v, beta, {h}, chunk_size=4, name="scan")',
        input_shape={
            "q": ("B", total_len, h * d),
            "k": ("B", total_len, h * d),
            "v": ("B", total_len, h * d),
            "beta": ("B", total_len, h),
        },
        output_shape=("B", total_len, h * d),
    )
    scan_mod = build(scan_plan, device=device)["scan"].double()
    q_all = torch.cat((torch.zeros_like(k_seed), q_inter), dim=1)
    k_all = torch.cat((k_seed, k_inter), dim=1)
    v_all = torch.cat((v_seed, v_inter), dim=1)
    beta_all = torch.cat((beta_seed, beta_inter), dim=1)

    out_all = scan_mod(q_all, k_all, v_all, beta_all)
    actual = out_all[:, d:].view(b, t, n_h, h * d)[:, :, -1, :]
    torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)
