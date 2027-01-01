"""Reference-PyTorch paper parity tests for Wave 3B frontier sequence scan kernels:

1. Log-Linear Attention (arXiv:2506.04761, Guo, Yang, Goel, Xing, Dao, Kim, Jun 2025 / ICLR 2026):
   2-layer causal Log-Linear Attention + SwiGLU LM (`examples/networks/log_linear_tiny.hndl`),
   verified against a textbook dense Fenwick-tree hierarchical kernel matrix
   `O = ((Q K^T) * M_H(lam, g)) V` reference and exact O(log T) Fenwick-bucket
   `InferenceCache` streaming parity (including extrapolation beyond 2^L).
2. MesaNet (arXiv:2506.05233, von Oswald, Scherrer, Kobayashi, Versari, Yang, Pascanu,
   Sacramento et al., Jun 2025 / Jun 2026):
   2-layer causal MesaNet LM (`examples/networks/mesanet_tiny.hndl`: short causal
   depthwise conv1d + SiLU + L2-norm on Q/K, chunkwise CG `mesa_scan`, output gating,
   SwiGLU), verified against an explicit sequential `(H_t, G_t)` CG oracle, exact O(1)
   `InferenceCache` streaming parity, AND exact convergence of the full 2-layer model to
   `torch.linalg.solve(H_t + diag(softplus(lambda)), q_t)` as `cg_steps -> D_k`.
"""

from __future__ import annotations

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
# Shared SwiGLU reference helper
# ---------------------------------------------------------------------------


class _RefSwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


# ---------------------------------------------------------------------------
# 1. Log-Linear Attention (arXiv:2506.04761) Textbook Dense Fenwick Reference
# ---------------------------------------------------------------------------


def _dense_fenwick_kernel_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lam: torch.Tensor,
    log_decay: torch.Tensor,
    heads: int,
    levels: int,
) -> torch.Tensor:
    """Textbook dense O(T^2) Fenwick-tree hierarchical kernel matrix evaluation:
    o_{t,h} = sum_{s <= t} lam_{t, h, ell(t, s)} * exp(sum_{tau = s+1}^t g_{tau, h}) * (q_{t,h}^T k_{s,h}) v_{s,h}.
    """
    b, t, d = q.shape
    hd = d // heads
    qh = q.view(b, t, heads, hd).transpose(1, 2).float()
    kh = k.view(b, t, heads, hd).transpose(1, 2).float()
    vh = v.view(b, t, heads, hd).transpose(1, 2).float()
    lh = lam.view(b, t, heads, levels).transpose(1, 2).float()
    gh = log_decay.transpose(1, 2).float()

    # Construct explicit Fenwick dyadic bucket index ell(t, s) for every pair (t, s).
    M = torch.zeros(b, heads, t, t, device=q.device, dtype=torch.float32)
    for ti in range(t):
        for si in range(ti + 1):
            ell = 0 if si == ti else min((ti ^ si).bit_length() - 1, levels - 1)
            if si == ti:
                decay = torch.ones(b, heads, device=q.device, dtype=torch.float32)
            else:
                decay = torch.exp(gh[:, :, si + 1 : ti + 1].sum(dim=-1))
            M[:, :, ti, si] = lh[:, :, ti, ell] * decay

    scores = torch.matmul(qh, kh.transpose(-2, -1)) * M
    out = torch.matmul(scores, vh)
    return out.to(q.dtype).transpose(1, 2).reshape(b, t, d)


class _RefLogLinearBlock(nn.Module):
    def __init__(self, dim: int = 64, heads: int = 4, levels: int = 4, ffn_hidden: int = 192):
        super().__init__()
        self.heads = heads
        self.levels = levels
        self.attn_norm = nn.RMSNorm(dim, eps=1e-6)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.lam_proj = nn.Linear(dim, heads * levels, bias=True)
        self.decay_proj = nn.Linear(dim, heads, bias=True)
        self.out_norm = nn.RMSNorm(dim, eps=1e-6)
        self.gate_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.ffn_norm = nn.RMSNorm(dim, eps=1e-6)
        self.ffn = _RefSwiGLU(dim, ffn_hidden)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        u = self.attn_norm(h)
        q = F.silu(self.q_proj(u))
        k = F.silu(self.k_proj(u))
        v = self.v_proj(u)
        lam = torch.sigmoid(self.lam_proj(u))
        log_decay = -F.softplus(self.decay_proj(u))
        y = _dense_fenwick_kernel_attention(q, k, v, lam, log_decay, self.heads, self.levels)
        y = self.out_norm(y) * F.silu(self.gate_proj(u))
        h = h + self.o_proj(y)
        h = h + self.ffn(self.ffn_norm(h))
        return h


class _RefLogLinearLM(nn.Module):
    """Exact textbook PyTorch reference matching examples/networks/log_linear_tiny.hndl."""

    def __init__(self, vocab: int = 128, dim: int = 64, layers: int = 2, heads: int = 4, levels: int = 4, ffn_hidden: int = 192):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList([_RefLogLinearBlock(dim, heads, levels, ffn_hidden) for _ in range(layers)])
        self.final_norm = nn.RMSNorm(dim, eps=1e-6)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(ids)
        for blk in self.blocks:
            h = blk(h)
        return self.lm_head(self.final_norm(h))


def _bind_log_linear(ref: _RefLogLinearLM, hndl_model: nn.Module) -> list[tuple[nn.Parameter, nn.Parameter, str]]:
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]] = []

    def bind(rp: nn.Parameter, hp: nn.Parameter, label: str) -> None:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, label))

    bind(ref.tok_emb.weight, hndl_model["tok_emb"].weight, "tok_emb")
    for idx, blk in enumerate(ref.blocks):
        pfx = f"log_linear_block_{idx}"
        bind(blk.attn_norm.weight, hndl_model[f"{pfx}_attn_norm{idx}"].weight, f"l{idx}.attn_norm")
        for proj in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"):
            bind(getattr(blk, proj).weight, hndl_model[f"{pfx}_{proj}{idx}"].weight, f"l{idx}.{proj}.w")
        for proj in ("lam_proj", "decay_proj"):
            bind(getattr(blk, proj).weight, hndl_model[f"{pfx}_{proj}{idx}"].weight, f"l{idx}.{proj}.w")
            bind(getattr(blk, proj).bias, hndl_model[f"{pfx}_{proj}{idx}"].bias, f"l{idx}.{proj}.b")
        bind(blk.out_norm.weight, hndl_model[f"{pfx}_out_norm{idx}"].weight, f"l{idx}.out_norm")
        bind(blk.ffn_norm.weight, hndl_model[f"{pfx}_ffn_norm{idx}"].weight, f"l{idx}.ffn_norm")
        for fn in ("gate", "up", "down"):
            bind(getattr(blk.ffn, fn).weight, getattr(hndl_model[f"{pfx}_ffn{idx}"], fn).weight, f"l{idx}.ffn.{fn}")
    bind(ref.final_norm.weight, hndl_model["final_norm"].weight, "final_norm")
    bind(ref.lm_head.weight, hndl_model["lm_head"].weight, "lm_head")
    return pairs


@pytest.mark.parametrize("device", DEVICES)
def test_log_linear_tiny_forward_backward_causality_streaming_and_export_parity(device):
    """Verify log_linear_tiny.hndl against dense Fenwick matrix reference + O(log T) streaming parity."""
    source = (NETWORKS_DIR / "log_linear_tiny.hndl").read_text(encoding="utf-8")
    seq_len = 16
    plan = resolve(source, input_shape=("B", seq_len), output_shape=("B", seq_len, 128), input_dtype="int64")
    hndl_model = build(plan, device=device, initialization_seed=31)
    ref = _RefLogLinearLM().to(device)
    pairs = _bind_log_linear(ref, hndl_model)
    assert len(pairs) == len(list(ref.parameters())) == len(list(hndl_model.parameters()))

    gen = torch.Generator().manual_seed(301)
    ids = torch.randint(0, 128, (2, seq_len), generator=gen, dtype=torch.int64).to(device)

    # 1. Exact forward parity against explicit dense Fenwick kernel matrix.
    y_hndl = hndl_model(ids)
    y_ref = ref(ids)
    torch.testing.assert_close(y_hndl, y_ref, atol=1e-4, rtol=1e-4)

    # 2. Exact backward gradient parity on every parameter.
    grad_out = torch.randn(y_hndl.shape, generator=gen, dtype=y_hndl.dtype).to(device) / (y_hndl.numel() ** 0.5)
    y_hndl.backward(grad_out)
    y_ref.backward(grad_out)
    for rp, hp, label in pairs:
        assert hp.grad is not None and rp.grad is not None
        torch.testing.assert_close(hp.grad, rp.grad, atol=2e-4, rtol=2e-4, msg=f"grad mismatch in {label}")

    hndl_model.eval()
    ref.eval()

    with torch.no_grad():
        # 3. Strict causality: mutating future tokens never alters earlier logits.
        ids_pert = ids.clone()
        ids_pert[:, 9:] = (ids_pert[:, 9:] + 17) % 128
        y_base = hndl_model(ids)
        y_pert = hndl_model(ids_pert)
        torch.testing.assert_close(y_pert[:, :9], y_base[:, :9], atol=1e-5, rtol=1e-5)

        # 4. Exact O(log T) Fenwick-bucket InferenceCache streaming parity + exact cache byte match.
        prof = plan.profile(batch_size=2, cache_capacity=32)
        assert prof.total_parameters == sum(p.numel() for p in hndl_model.parameters())
        for splits in ((1,) * seq_len, (5, 3, 1, 7), (8, 8)):
            cache = InferenceCache(max_seq_len=32)
            streamed = torch.cat([hndl_model(chunk, cache=cache) for chunk in ids.split(splits, dim=1)], dim=1)
            torch.testing.assert_close(streamed, y_base, atol=1e-5, rtol=1e-4)
            assert cache.allocated_bytes == prof.kv_cache_bytes

        # 5. Extrapolation past 2^L = 16 (T = 23): full-sequence vs dense Fenwick vs O(log T) streaming.
        t_ext = 23
        plan_ext = resolve(source, input_shape=("B", t_ext), output_shape=("B", t_ext, 128), input_dtype="int64")
        model_ext = build(plan_ext, device=device, initialization_seed=31).eval()
        model_ext.load_state_dict(hndl_model.state_dict())
        ids_ext = torch.randint(0, 128, (2, t_ext), generator=gen, dtype=torch.int64).to(device)
        y_ext = model_ext(ids_ext)
        torch.testing.assert_close(y_ext, ref(ids_ext), atol=1e-4, rtol=1e-4)
        cache_ext = InferenceCache(max_seq_len=32)
        streamed_ext = torch.cat([model_ext(chunk, cache=cache_ext) for chunk in ids_ext.split((6, 1, 5, 4, 7), dim=1)], dim=1)
        torch.testing.assert_close(streamed_ext, y_ext, atol=1e-5, rtol=1e-4)

        # 6. Prepared execution, static export preparation, and standalone PyTorch export parity.
        fast = hndl_model.prepare()
        torch.testing.assert_close(fast(ids), y_base, atol=1e-5, rtol=1e-5)

        exported = hndl_model.prepare_for_export(ids)
        torch.testing.assert_close(exported(ids), y_base, atol=1e-5, rtol=1e-5)

        ns = {}
        exec(plan.to_python_source(), ns)
        standalone = ns["Model"]().to(device).eval()
        standalone.load_state_dict(hndl_model.state_dict())
        torch.testing.assert_close(standalone(ids), y_base, atol=1e-5, rtol=1e-5)


def test_log_linear_fenwick_level_isolation_invariant():
    """Perturbing lambda at level ell changes output ONLY at positions t with at least one key in bucket ell."""
    from hndl.operators.log_linear_scan import LogLinearScan

    torch.manual_seed(77)
    mod = LogLinearScan(heads=2, head_dim=8, v_head_dim=8, max_levels=4).double()
    q = torch.randn(1, 16, 16, dtype=torch.float64)
    k = torch.randn(1, 16, 16, dtype=torch.float64)
    v = torch.randn(1, 16, 16, dtype=torch.float64)
    lam = torch.sigmoid(torch.randn(1, 16, 8, dtype=torch.float64))

    base = mod(q, k, v, lam)
    # Perturb level 3 (covers s < t with msb(t^s) == 3, which ONLY exists for t >= 8!).
    lam_p = lam.clone()
    lam_p[:, :, 3::4] += 0.5
    pert = mod(q, k, v, lam_p)
    torch.testing.assert_close(pert[:, :8], base[:, :8], atol=0.0, rtol=0.0)
    assert (pert[:, 8:] - base[:, 8:]).abs().max().item() > 1e-2


# ---------------------------------------------------------------------------
# 2. MesaNet (arXiv:2506.05233) Textbook Sequential CG & Exact Solve Reference
# ---------------------------------------------------------------------------


def _ref_causal_dw_conv1d(x: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
    left_pad = conv.kernel_size[0] - 1
    y = F.conv1d(F.pad(x.transpose(1, 2), (left_pad, 0)), conv.weight, conv.bias, groups=conv.groups)
    return y.transpose(1, 2)


class _RefMesaBlock(nn.Module):
    def __init__(self, dim: int = 32, heads: int = 4, conv_k: int = 4, cg_steps: int = 4, ffn_hidden: int = 96):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.cg_steps = cg_steps
        self.exact_solve = False
        self.eps = 1e-6

        self.mesa_norm = nn.RMSNorm(dim, eps=1e-6)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.conv_q = nn.Conv1d(dim, dim, kernel_size=conv_k, groups=dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.conv_k = nn.Conv1d(dim, dim, kernel_size=conv_k, groups=dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.forget_proj = nn.Linear(dim, heads, bias=True)
        self.beta_proj = nn.Linear(dim, heads, bias=True)
        self.lambda_raw = nn.Parameter(torch.zeros(heads, self.head_dim))
        self.out_norm = nn.RMSNorm(dim, eps=1e-6)
        self.gate_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.ffn_norm = nn.RMSNorm(dim, eps=1e-6)
        self.ffn = _RefSwiGLU(dim, ffn_hidden)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, t, d = h.shape
        H_num, hd = self.heads, self.head_dim
        u = self.mesa_norm(h)
        q = F.normalize(F.silu(_ref_causal_dw_conv1d(self.q_proj(u), self.conv_q)), p=2.0, dim=-1, eps=1e-6)
        k = F.normalize(F.silu(_ref_causal_dw_conv1d(self.k_proj(u), self.conv_k)), p=2.0, dim=-1, eps=1e-6)
        v = self.v_proj(u)
        forget = torch.sigmoid(self.forget_proj(u))
        beta = torch.sigmoid(self.beta_proj(u))

        qh = q.view(b, t, H_num, hd).transpose(1, 2).float()
        kh = k.view(b, t, H_num, hd).transpose(1, 2).float()
        vh = v.view(b, t, H_num, hd).transpose(1, 2).float()
        fh = forget.transpose(1, 2).float()
        bh = beta.transpose(1, 2).float()
        reg_eye = torch.diag_embed(F.softplus(self.lambda_raw.float())).unsqueeze(0)

        H_mat = torch.zeros(b, H_num, hd, hd, device=h.device, dtype=torch.float32)
        G_mat = torch.zeros(b, H_num, hd, hd, device=h.device, dtype=torch.float32)
        outs = []
        for step in range(t):
            gt = fh[:, :, step, None, None]
            bt = bh[:, :, step, None, None]
            kt = kh[:, :, step]
            vt = vh[:, :, step]
            qt = qh[:, :, step]
            H_mat = gt * H_mat + bt * (kt.unsqueeze(-1) * kt.unsqueeze(-2))
            G_mat = gt * G_mat + bt * (vt.unsqueeze(-1) * kt.unsqueeze(-2))
            A = H_mat + reg_eye
            if self.exact_solve:
                x_star = torch.linalg.solve(A, qt.unsqueeze(-1)).squeeze(-1)
            else:
                x_star = torch.zeros_like(qt)
                r = qt
                p = r
                rho = (r * r).sum(dim=-1, keepdim=True)
                for it in range(self.cg_steps):
                    w = torch.matmul(A, p.unsqueeze(-1)).squeeze(-1)
                    delta = (p * w).sum(dim=-1, keepdim=True)
                    alpha = rho / (delta + self.eps)
                    x_star = x_star + alpha * p
                    if it + 1 < self.cg_steps:
                        r = r - alpha * w
                        rho_new = (r * r).sum(dim=-1, keepdim=True)
                        p = r + (rho_new / (rho + self.eps)) * p
                        rho = rho_new
            outs.append(torch.matmul(G_mat, x_star.unsqueeze(-1)).squeeze(-1))

        y = torch.stack(outs, dim=2).to(h.dtype).transpose(1, 2).reshape(b, t, d)
        y = self.out_norm(y) * F.silu(self.gate_proj(u))
        h = h + self.o_proj(y)
        h = h + self.ffn(self.ffn_norm(h))
        return h


class _RefMesaNetLM(nn.Module):
    """Exact textbook PyTorch reference matching examples/networks/mesanet_tiny.hndl."""

    def __init__(self, vocab: int = 128, dim: int = 32, layers: int = 2, heads: int = 4, conv_k: int = 4, cg_steps: int = 4, ffn_hidden: int = 96):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList([_RefMesaBlock(dim, heads, conv_k, cg_steps, ffn_hidden) for _ in range(layers)])
        self.final_norm = nn.RMSNorm(dim, eps=1e-6)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(ids)
        for blk in self.blocks:
            h = blk(h)
        return self.lm_head(self.final_norm(h))


def _bind_mesanet(ref: _RefMesaNetLM, hndl_model: nn.Module) -> list[tuple[nn.Parameter, nn.Parameter, str]]:
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]] = []

    def bind(rp: nn.Parameter, hp: nn.Parameter, label: str) -> None:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, label))

    bind(ref.tok_emb.weight, hndl_model["tok_emb"].weight, "tok_emb")
    for idx, blk in enumerate(ref.blocks):
        pfx = f"mesa_block_{idx}"
        bind(blk.mesa_norm.weight, hndl_model[f"{pfx}_mesa_norm{idx}"].weight, f"l{idx}.mesa_norm")
        for proj in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"):
            bind(getattr(blk, proj).weight, hndl_model[f"{pfx}_{proj}{idx}"].weight, f"l{idx}.{proj}.w")
        for conv in ("conv_q", "conv_k"):
            bind(getattr(blk, conv).weight, hndl_model[f"{pfx}_{conv}{idx}"].weight, f"l{idx}.{conv}.w")
            bind(getattr(blk, conv).bias, hndl_model[f"{pfx}_{conv}{idx}"].bias, f"l{idx}.{conv}.b")
        for proj in ("forget_proj", "beta_proj"):
            bind(getattr(blk, proj).weight, hndl_model[f"{pfx}_{proj}{idx}"].weight, f"l{idx}.{proj}.w")
            bind(getattr(blk, proj).bias, hndl_model[f"{pfx}_{proj}{idx}"].bias, f"l{idx}.{proj}.b")
        bind(blk.lambda_raw, hndl_model[f"{pfx}_mesa{idx}"].lambda_raw, f"l{idx}.mesa.lambda_raw")
        bind(blk.out_norm.weight, hndl_model[f"{pfx}_out_norm{idx}"].weight, f"l{idx}.out_norm")
        bind(blk.ffn_norm.weight, hndl_model[f"{pfx}_ffn_norm{idx}"].weight, f"l{idx}.ffn_norm")
        for fn in ("gate", "up", "down"):
            bind(getattr(blk.ffn, fn).weight, getattr(hndl_model[f"{pfx}_ffn{idx}"], fn).weight, f"l{idx}.ffn.{fn}")
    bind(ref.final_norm.weight, hndl_model["final_norm"].weight, "final_norm")
    bind(ref.lm_head.weight, hndl_model["lm_head"].weight, "lm_head")
    return pairs


@pytest.mark.parametrize("device", DEVICES)
def test_mesanet_tiny_forward_backward_streaming_export_and_exact_solve_convergence(device):
    """Verify mesanet_tiny.hndl against sequential CG oracle, O(1) streaming, AND exact linalg.solve convergence."""
    source = (NETWORKS_DIR / "mesanet_tiny.hndl").read_text(encoding="utf-8")
    seq_len = 18  # Exceeds chunk_size=8 (2 full chunks + remainder=2)
    plan = resolve(source, input_shape=("B", seq_len), output_shape=("B", seq_len, 128), input_dtype="int64")
    hndl_model = build(plan, device=device, initialization_seed=53)
    # Give non-zero initial lambda_raw variation so gradients and solve test non-uniform per-head ridge.
    with torch.no_grad():
        for idx in range(2):
            hndl_model[f"mesa_block_{idx}_mesa{idx}"].lambda_raw.uniform_(-0.3, 0.5)

    ref = _RefMesaNetLM().to(device)
    pairs = _bind_mesanet(ref, hndl_model)
    assert len(pairs) == len(list(ref.parameters())) == len(list(hndl_model.parameters()))

    gen = torch.Generator().manual_seed(509)
    ids = torch.randint(0, 128, (2, seq_len), generator=gen, dtype=torch.int64).to(device)

    # 1. Exact forward parity against explicit sequential (H_t, G_t) CG oracle.
    y_hndl = hndl_model(ids)
    y_ref = ref(ids)
    torch.testing.assert_close(y_hndl, y_ref, atol=1e-4, rtol=1e-4)

    # 2. Exact backward gradient parity across all parameters (including lambda_raw & conv1d).
    grad_out = torch.randn(y_hndl.shape, generator=gen, dtype=y_hndl.dtype).to(device) / (y_hndl.numel() ** 0.5)
    y_hndl.backward(grad_out)
    y_ref.backward(grad_out)
    for rp, hp, label in pairs:
        assert hp.grad is not None and rp.grad is not None
        torch.testing.assert_close(hp.grad, rp.grad, atol=2e-4, rtol=2e-4, msg=f"grad mismatch in {label}")

    hndl_model.eval()
    ref.eval()

    with torch.no_grad():
        # 3. Strict causality: mutating future tokens never alters earlier logits.
        ids_pert = ids.clone()
        ids_pert[:, 10:] = (ids_pert[:, 10:] + 23) % 128
        y_base = hndl_model(ids)
        y_pert = hndl_model(ids_pert)
        torch.testing.assert_close(y_pert[:, :10], y_base[:, :10], atol=1e-5, rtol=1e-5)

        # 4. Exact O(1) InferenceCache streaming parity (conv1d history + mesa_scan H, G) + exact bytes.
        prof = plan.profile(batch_size=2, cache_capacity=32)
        assert prof.total_parameters == sum(p.numel() for p in hndl_model.parameters())
        for splits in ((1,) * seq_len, (5, 1, 6, 2, 4), (8, 8, 2)):
            cache = InferenceCache(max_seq_len=32)
            streamed = torch.cat([hndl_model(chunk, cache=cache) for chunk in ids.split(splits, dim=1)], dim=1)
            torch.testing.assert_close(streamed, y_base, atol=2e-5, rtol=1e-4)
            assert cache.allocated_bytes == prof.kv_cache_bytes

        # 5. Prepared execution, static export preparation, and standalone PyTorch export parity.
        fast = hndl_model.prepare()
        torch.testing.assert_close(fast(ids), y_base, atol=1e-5, rtol=1e-5)

        exported = hndl_model.prepare_for_export(ids)
        torch.testing.assert_close(exported(ids), y_base, atol=1e-5, rtol=1e-5)

        ns = {}
        exec(plan.to_python_source(), ns)
        standalone = ns["Model"]().to(device).eval()
        standalone.load_state_dict(hndl_model.state_dict())
        torch.testing.assert_close(standalone(ids), y_base, atol=1e-5, rtol=1e-5)

        # 6. Full-model convergence to exact torch.linalg.solve(H_t + diag(softplus(lambda)), q_t) as cg_steps -> D_k.
        for blk in ref.blocks:
            blk.exact_solve = True
        y_exact_solve = ref(ids)

        # Tighten eps slightly on the MesaScan modules to observe full machine-level convergence at K = D_k = 8.
        errs = {}
        for idx in range(2):
            hndl_model[f"mesa_block_{idx}_mesa{idx}"].eps = 1e-10
        for k_steps in (1, 2, 4, 8):
            for idx in range(2):
                hndl_model[f"mesa_block_{idx}_mesa{idx}"].configure_cg_steps(k_steps)
            y_k = hndl_model(ids)
            errs[k_steps] = (y_k - y_exact_solve).abs().max().item()

        assert errs[1] > errs[2] > errs[4] > errs[8]
        assert errs[8] < 1e-4
