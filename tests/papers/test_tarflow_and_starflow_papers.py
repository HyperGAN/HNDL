"""Exact forward (z + log_det), backward (input + all parameter gradients), sequential
inverse sampling (KV-cached & prefix-fallback), PreparedNetwork, prepare_for_export,
and standalone-codegen parity tests against standalone reference PyTorch implementations for:

- Apple TarFlow: "Normalizing Flows are Capable Generative Models"
  (Zhai et al., arXiv:2412.06329, Dec 2024)
- Apple STARFlow: "STARFlow: Scaling Latent Normalizing Flows for High-resolution Image Synthesis"
  (Gu et al., arXiv:2506.06276, Jun 2025)
"""

from __future__ import annotations

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hndl import invert_flow, prepare_for_export, resolve
from hndl.torch import build
from tests._network_examples import load as load_recipe

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _tol(device: str) -> dict[str, float]:
    return {"atol": 1e-4, "rtol": 1e-4} if device == "cuda:0" else {"atol": 1e-5, "rtol": 1e-5}


def _compile_standalone(plan, reference_model, device):
    source = plan.to_python_source()
    assert "import hndl" not in source and "from hndl" not in source
    ns: dict = {}
    exec(compile(source, "<standalone>", "exec"), ns)
    gen = ns["Model"]().to(device=device).eval()
    gen.load_state_dict(reference_model.state_dict(), strict=True)
    return gen


def _ref_rope_1d(t: int, head_dim: int, device, dtype, theta: float = 10000.0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(t, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype)[None, None], emb.sin().to(dtype)[None, None]


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rot * sin


class _RefCausalAttention(nn.Module):
    """Reference causal multi-head self-attention with 1D RoPE and QK-RMSNorm."""

    def __init__(self, d: int, heads: int, eps: float = 1e-6):
        super().__init__()
        self.d = d
        self.heads = heads
        self.head_dim = d // heads
        self.eps = eps
        self.q_proj = nn.Linear(d, d, bias=True)
        self.k_proj = nn.Linear(d, d, bias=True)
        self.v_proj = nn.Linear(d, d, bias=True)
        self.o_proj = nn.Linear(d, d, bias=True)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        cos, sin = _ref_rope_1d(t, self.head_dim, x.device, q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, d)
        return self.o_proj(out)


class _RefSwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class _RefAdaLNZero(nn.Module):
    def __init__(self, d: int, d_cond: int, gate: bool = True, eps: float = 1e-6):
        super().__init__()
        self.d = d
        self.gate = gate
        self.eps = eps
        self.modulation = nn.Linear(d_cond, (3 if gate else 2) * d, bias=True)

    def forward(self, x: torch.Tensor, cond: torch.Tensor):
        params = self.modulation(F.silu(cond))
        normed = F.layer_norm(x, (self.d,), eps=self.eps)
        if self.gate:
            shift, scale, gate = params.chunk(3, dim=-1)
            out = (1.0 + scale.unsqueeze(1)) * normed + shift.unsqueeze(1)
            return out, gate.unsqueeze(1).expand_as(x)
        shift, scale = params.chunk(2, dim=-1)
        return (1.0 + scale.unsqueeze(1)) * normed + shift.unsqueeze(1)


# ==============================================================================
# 1. Apple TarFlow (arXiv:2412.06329): Alternating Causal Transformer Flow Blocks
# ==============================================================================


class ReferenceTarFlowBlock(nn.Module):
    """Single TarFlow autoregressive normalizing-flow block with causal Transformer conditioner."""

    def __init__(
        self,
        d_in: int,
        d_model: int,
        heads: int,
        ffn_hidden: int,
        seq_len: int,
        *,
        reverse: bool,
        scale_clamp: float | None = 5.0,
    ):
        super().__init__()
        self.reverse = reverse
        self.scale_clamp = scale_clamp
        self.in_proj = nn.Linear(d_in, d_model)
        self.pos_emb = nn.Parameter(torch.empty(seq_len, d_model))
        self.norm1 = nn.RMSNorm(d_model, eps=1e-6)
        self.attn = _RefCausalAttention(d_model, heads, eps=1e-6)
        self.norm2 = nn.RMSNorm(d_model, eps=1e-6)
        self.ffn = _RefSwiGLU(d_model, ffn_hidden)
        self.final_norm = nn.RMSNorm(d_model, eps=1e-6)
        self.out_proj = nn.Linear(d_model, 2 * d_in)

    def _conditioner(self, u_shift: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(u_shift) + self.pos_emb[: u_shift.shape[1]]
        h = h + self.attn(self.norm1(h))
        h = h + self.ffn(self.norm2(h))
        h = self.final_norm(h)
        return self.out_proj(h).chunk(2, dim=-1)

    def _clamp(self, ls: torch.Tensor) -> torch.Tensor:
        if self.scale_clamp is None:
            return ls
        return self.scale_clamp * torch.tanh(ls / self.scale_clamp)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u = x.flip(1) if self.reverse else x
        u_shift = torch.cat((torch.zeros_like(u[:, :1]), u[:, :-1]), dim=1)
        mu, raw_ls = self._conditioner(u_shift)
        acc = torch.float64 if x.dtype == torch.float64 else torch.float32
        u_acc = u.to(acc)
        mu_tail = mu[:, 1:].to(acc)
        ls_tail = self._clamp(raw_ls[:, 1:].to(acc))
        z_tail = (u_acc[:, 1:] - mu_tail) * torch.exp(-ls_tail)
        z_scan = torch.cat((u_acc[:, :1], z_tail), dim=1).to(x.dtype)
        log_det = (-ls_tail.sum(dim=(1, 2))).unsqueeze(-1).to(x.dtype)
        return (z_scan.flip(1) if self.reverse else z_scan), log_det

    @torch.no_grad()
    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        z_scan = z.flip(1) if self.reverse else z
        _, t_len, _ = z_scan.shape
        x_scan = torch.empty_like(z_scan)
        x_scan[:, 0] = z_scan[:, 0]
        u_buf = torch.zeros_like(z_scan)
        acc = torch.float64 if z.dtype == torch.float64 else torch.float32
        for t in range(1, t_len):
            u_buf[:, t] = x_scan[:, t - 1]
            mu, raw_ls = self._conditioner(u_buf)
            ls_t = self._clamp(raw_ls[:, t].to(acc))
            x_scan[:, t] = (mu[:, t].to(acc) + torch.exp(ls_t) * z_scan[:, t].to(acc)).to(z.dtype)
        return x_scan.flip(1) if self.reverse else x_scan


class ReferenceTarFlow(nn.Module):
    """4-block alternating-direction Apple TarFlow model (arXiv:2412.06329)."""

    def __init__(self, d_in: int, d_model: int, heads: int, ffn_hidden: int, seq_len: int):
        super().__init__()
        self.blocks = nn.ModuleList([
            ReferenceTarFlowBlock(
                d_in, d_model, heads, ffn_hidden, seq_len, reverse=(i % 2 == 1), scale_clamp=5.0
            )
            for i in range(4)
        ])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = x
        total_ld = None
        for blk in self.blocks:
            h, ld = blk(h)
            total_ld = ld if total_ld is None else (total_ld + ld)
        return h, total_ld

    @torch.no_grad()
    def inverse(self, z: torch.Tensor) -> torch.Tensor:
        h = z
        for blk in reversed(self.blocks):
            h = blk.inverse(h)
        return h


TARFLOW_HNDL = """
def tarflow_cond(h):
    h = linear(h, 32, name="in_proj")
    h = pos_embed(h, 8, name="pos_emb")
    a = attention(rms_norm(h, name="norm1"), 4, causal=True, rope=True, qk_norm="rms_norm", name="attn")
    h = add(h, a, name="res1")
    f = swiglu(rms_norm(h, name="norm2"), 64, bias=False, name="ffn")
    h = add(h, f, name="res2")
    h = rms_norm(h, name="final_norm")
    return linear(h, 16, name="out_proj")

z0, ld0 = affine_flow(tarflow_cond, x, reverse=False, scale_clamp=5.0, name="f0")
z1, ld1 = affine_flow(tarflow_cond, z0, reverse=True, scale_clamp=5.0, name="f1")
z2, ld2 = affine_flow(tarflow_cond, z1, reverse=False, scale_clamp=5.0, name="f2")
z, ld3 = affine_flow(tarflow_cond, z2, reverse=True, scale_clamp=5.0, name="f3")
log_det = add(add(ld0, ld1), add(ld2, ld3))
"""


def _copy_tarflow_weights(hndl_model, ref_model: ReferenceTarFlow) -> list[tuple[nn.Parameter, nn.Parameter]]:
    pairs: list[tuple[nn.Parameter, nn.Parameter]] = []

    def _copy_param(dst: nn.Parameter, src: nn.Parameter):
        with torch.no_grad():
            dst.copy_(src)
        pairs.append((dst, src))

    def _copy_linear(dst: nn.Linear, src: nn.Linear):
        _copy_param(dst.weight, src.weight)
        if dst.bias is not None:
            _copy_param(dst.bias, src.bias)

    for idx, ref_blk in enumerate(ref_model.blocks):
        cond = hndl_model[f"f{idx}"].conditioner
        _copy_linear(ref_blk.in_proj, cond["in_proj"])
        _copy_param(ref_blk.pos_emb, cond["pos_emb"].weight)
        _copy_param(ref_blk.norm1.weight, cond["norm1"].weight)
        attn_src = cond["attn"]
        _copy_linear(ref_blk.attn.q_proj, attn_src.q_proj)
        _copy_linear(ref_blk.attn.k_proj, attn_src.k_proj)
        _copy_linear(ref_blk.attn.v_proj, attn_src.v_proj)
        _copy_linear(ref_blk.attn.o_proj, attn_src.o_proj)
        _copy_param(ref_blk.attn.q_norm.weight, attn_src.q_norm.weight)
        _copy_param(ref_blk.attn.k_norm.weight, attn_src.k_norm.weight)
        _copy_param(ref_blk.norm2.weight, cond["norm2"].weight)
        _copy_linear(ref_blk.ffn.gate, cond["ffn"].gate)
        _copy_linear(ref_blk.ffn.up, cond["ffn"].up)
        _copy_linear(ref_blk.ffn.down, cond["ffn"].down)
        _copy_param(ref_blk.final_norm.weight, cond["final_norm"].weight)
        _copy_linear(ref_blk.out_proj, cond["out_proj"])
    return pairs


@pytest.mark.parametrize("device", DEVICES)
def test_apple_tarflow_paper_exact_parity(device):
    plan = resolve(
        TARFLOW_HNDL,
        input_shape=("B", 8, 8),
        output_shape={"z": ("B", 8, 8), "log_det": ("B", 1)},
    )
    hndl_model = build(plan, device=device, initialization_seed=101)
    ref_model = ReferenceTarFlow(d_in=8, d_model=32, heads=4, ffn_hidden=64, seq_len=8).to(device=device)
    param_pairs = _copy_tarflow_weights(hndl_model, ref_model)
    assert len(param_pairs) == len(list(hndl_model.parameters())) == len(list(ref_model.parameters()))

    torch.manual_seed(7)
    x_base = torch.randn(2, 8, 8, device=device)
    x_hndl = x_base.clone().requires_grad_()
    x_ref = x_base.clone().requires_grad_()
    tol = _tol(device)

    # 1. Exact forward parity (z AND log_det)
    h_out = hndl_model(x=x_hndl)
    r_z, r_ld = ref_model(x_ref)
    torch.testing.assert_close(h_out["z"], r_z, **tol)
    torch.testing.assert_close(h_out["log_det"], r_ld, **tol)

    # 2. Exact backward parity (Gaussian NLL objective: 0.5*||z||^2 - log_det)
    loss_h = (0.5 * h_out["z"].square().sum(dim=(1, 2)) - h_out["log_det"].squeeze(-1)).mean()
    loss_r = (0.5 * r_z.square().sum(dim=(1, 2)) - r_ld.squeeze(-1)).mean()
    loss_h.backward()
    loss_r.backward()

    torch.testing.assert_close(x_hndl.grad, x_ref.grad, **tol)
    for p_ref, p_hndl in param_pairs:
        assert p_ref.grad is not None and p_hndl.grad is not None
        torch.testing.assert_close(p_hndl.grad, p_ref.grad, **tol)

    # 3. Exact sequential .inverse(z) sampling parity (KV-cached, prefix, reference PyTorch, and round-trip x)
    hndl_model.eval()
    ref_model.eval()
    with torch.no_grad():
        z_sample = torch.randn(2, 8, 8, device=device)
        x_h_cached = invert_flow(hndl_model, z_sample, use_cache=True)
        x_h_prefix = invert_flow(hndl_model, z_sample, use_cache=False)
        x_ref_inv = ref_model.inverse(z_sample)
        torch.testing.assert_close(x_h_cached, x_ref_inv, **tol)
        torch.testing.assert_close(x_h_prefix, x_ref_inv, **tol)
        torch.testing.assert_close(x_h_cached, x_h_prefix, **tol)

        # Round-trip forward -> inverse == identity
        out_eval = hndl_model(x=x_base)
        torch.testing.assert_close(invert_flow(hndl_model, out_eval["z"], use_cache=True), x_base, **tol)

        # 4. PreparedNetwork parity
        prepared = hndl_model.prepare()
        prep_out = prepared(x=x_base)
        torch.testing.assert_close(prep_out["z"], r_z.detach(), **tol)
        torch.testing.assert_close(prep_out["log_det"], r_ld.detach(), **tol)

        # 5. prepare_for_export + dynamic-batch torch.export parity
        em = prepare_for_export(hndl_model, (x_base,), freeze_caches=True)
        em_out = em(x_base)
        torch.testing.assert_close(em_out["z"], r_z.detach(), **tol)
        torch.testing.assert_close(em_out["log_det"], r_ld.detach(), **tol)
        batch_dim = torch.export.Dim("batch", min=1)
        ep = torch.export.export(em, (x_base,), dynamic_shapes={"x": {0: batch_dim}}, strict=False)
        ep_out = ep.module()(x_base)
        torch.testing.assert_close(ep_out["z"], r_z.detach(), **tol)
        torch.testing.assert_close(ep_out["log_det"], r_ld.detach(), **tol)

        # 6. Standalone zero-HNDL-dependency codegen parity (BOTH forward AND inverse!)
        gen = _compile_standalone(plan, hndl_model, device)
        g_out = gen(x_base)
        torch.testing.assert_close(g_out["z"], r_z.detach(), **tol)
        torch.testing.assert_close(g_out["log_det"], r_ld.detach(), **tol)
        torch.testing.assert_close(gen.inverse(z_sample), x_ref_inv, **tol)


# ==============================================================================
# 2. Apple STARFlow (arXiv:2506.06276): 1 Deep + 2 Shallow Latent Flow Blocks
#    with Class/Context AdaLN-Zero Conditioning
# ==============================================================================


class _RefAdaLNCausalLayer(nn.Module):
    def __init__(self, d: int, d_cond: int, heads: int, ffn_hidden: int):
        super().__init__()
        self.attn_adaln = _RefAdaLNZero(d, d_cond, gate=True, eps=1e-6)
        self.attn = _RefCausalAttention(d, heads, eps=1e-6)
        self.ffn_adaln = _RefAdaLNZero(d, d_cond, gate=True, eps=1e-6)
        self.ffn = _RefSwiGLU(d, ffn_hidden)

    def forward(self, h: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        h_a, g_a = self.attn_adaln(h, c)
        h = h + self.attn(h_a) * g_a
        h_f, g_f = self.ffn_adaln(h, c)
        h = h + self.ffn(h_f) * g_f
        return h


class ReferenceSTARFlowBlock(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_model: int,
        d_cond: int,
        heads: int,
        ffn_hidden: int,
        num_layers: int,
        seq_len: int,
        *,
        reverse: bool,
        scale_clamp: float = 5.0,
    ):
        super().__init__()
        self.reverse = reverse
        self.scale_clamp = scale_clamp
        self.in_proj = nn.Linear(d_in, d_model)
        self.pos_emb = nn.Parameter(torch.empty(seq_len, d_model))
        self.layers = nn.ModuleList([
            _RefAdaLNCausalLayer(d_model, d_cond, heads, ffn_hidden) for _ in range(num_layers)
        ])
        self.out_adaln = _RefAdaLNZero(d_model, d_cond, gate=False, eps=1e-6)
        self.out_proj = nn.Linear(d_model, 2 * d_in)

    def _conditioner(self, u_shift: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.in_proj(u_shift) + self.pos_emb[: u_shift.shape[1]]
        for layer in self.layers:
            h = layer(h, c)
        h = self.out_adaln(h, c)
        return self.out_proj(h).chunk(2, dim=-1)

    def _clamp(self, ls: torch.Tensor) -> torch.Tensor:
        return self.scale_clamp * torch.tanh(ls / self.scale_clamp)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u = x.flip(1) if self.reverse else x
        u_shift = torch.cat((torch.zeros_like(u[:, :1]), u[:, :-1]), dim=1)
        mu, raw_ls = self._conditioner(u_shift, c)
        acc = torch.float64 if x.dtype == torch.float64 else torch.float32
        u_acc = u.to(acc)
        mu_tail = mu[:, 1:].to(acc)
        ls_tail = self._clamp(raw_ls[:, 1:].to(acc))
        z_tail = (u_acc[:, 1:] - mu_tail) * torch.exp(-ls_tail)
        z_scan = torch.cat((u_acc[:, :1], z_tail), dim=1).to(x.dtype)
        log_det = (-ls_tail.sum(dim=(1, 2))).unsqueeze(-1).to(x.dtype)
        return (z_scan.flip(1) if self.reverse else z_scan), log_det

    @torch.no_grad()
    def inverse(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        z_scan = z.flip(1) if self.reverse else z
        _, t_len, _ = z_scan.shape
        x_scan = torch.empty_like(z_scan)
        x_scan[:, 0] = z_scan[:, 0]
        u_buf = torch.zeros_like(z_scan)
        acc = torch.float64 if z.dtype == torch.float64 else torch.float32
        for t in range(1, t_len):
            u_buf[:, t] = x_scan[:, t - 1]
            mu, raw_ls = self._conditioner(u_buf, c)
            ls_t = self._clamp(raw_ls[:, t].to(acc))
            x_scan[:, t] = (mu[:, t].to(acc) + torch.exp(ls_t) * z_scan[:, t].to(acc)).to(z.dtype)
        return x_scan.flip(1) if self.reverse else x_scan


class ReferenceSTARFlow(nn.Module):
    """Deep-Shallow Apple STARFlow (arXiv:2506.06276): 1 deep + 2 shallow blocks with class conditioning."""

    def __init__(self, d_in: int = 8, d_cond: int = 24, seq_len: int = 8):
        super().__init__()
        self.cond_proj = nn.Linear(d_cond, d_cond)
        self.blocks = nn.ModuleList([
            ReferenceSTARFlowBlock(d_in, 32, d_cond, heads=4, ffn_hidden=64, num_layers=2, seq_len=seq_len, reverse=False),
            ReferenceSTARFlowBlock(d_in, 16, d_cond, heads=2, ffn_hidden=32, num_layers=1, seq_len=seq_len, reverse=True),
            ReferenceSTARFlowBlock(d_in, 16, d_cond, heads=2, ffn_hidden=32, num_layers=1, seq_len=seq_len, reverse=False),
        ])

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c = F.silu(self.cond_proj(cond))
        h = x
        total_ld = None
        for blk in self.blocks:
            h, ld = blk(h, c)
            total_ld = ld if total_ld is None else (total_ld + ld)
        return h, total_ld

    @torch.no_grad()
    def inverse(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        c = F.silu(self.cond_proj(cond))
        h = z
        for blk in reversed(self.blocks):
            h = blk.inverse(h, c)
        return h


STARFLOW_HNDL = """
def deep_block(h, c):
    h = linear(h, 32, name="in_proj")
    h = pos_embed(h, 8, name="pos_emb")
    for _ in range(2):
        h_a, g_a = adaln_zero(h, c, name="attn_adaln")
        a = attention(h_a, 4, causal=True, rope=True, qk_norm="rms_norm", name="attn")
        h = add(h, mul(a, g_a), name="attn_res")
        h_f, g_f = adaln_zero(h, c, name="ffn_adaln")
        f = swiglu(h_f, 64, bias=False, name="ffn")
        h = add(h, mul(f, g_f), name="ffn_res")
    h = adaln_zero(h, c, gate=False, name="out_adaln")
    return linear(h, 16, name="out_proj")

def shallow_block(h, c):
    h = linear(h, 16, name="in_proj")
    h = pos_embed(h, 8, name="pos_emb")
    h_a, g_a = adaln_zero(h, c, name="attn_adaln")
    a = attention(h_a, 2, causal=True, rope=True, qk_norm="rms_norm", name="attn")
    h = add(h, mul(a, g_a), name="attn_res")
    h_f, g_f = adaln_zero(h, c, name="ffn_adaln")
    f = swiglu(h_f, 32, bias=False, name="ffn")
    h = add(h, mul(f, g_f), name="ffn_res")
    h = adaln_zero(h, c, gate=False, name="out_adaln")
    return linear(h, 16, name="out_proj")

c = silu(linear(cond, 24, name="cond_proj"))
z0, ld0 = affine_flow(deep_block, x, const={"c": c}, reverse=False, scale_clamp=5.0, name="f0")
z1, ld1 = affine_flow(shallow_block, z0, const={"c": c}, reverse=True, scale_clamp=5.0, name="f1")
z, ld2 = affine_flow(shallow_block, z1, const={"c": c}, reverse=False, scale_clamp=5.0, name="f2")
log_det = add(add(ld0, ld1), ld2)
"""


def _copy_starflow_weights(hndl_model, ref_model: ReferenceSTARFlow) -> list[tuple[nn.Parameter, nn.Parameter]]:
    pairs: list[tuple[nn.Parameter, nn.Parameter]] = []

    def _copy_param(dst: nn.Parameter, src: nn.Parameter):
        with torch.no_grad():
            dst.copy_(src)
        pairs.append((dst, src))

    def _copy_linear(dst: nn.Linear, src: nn.Linear):
        _copy_param(dst.weight, src.weight)
        if dst.bias is not None:
            _copy_param(dst.bias, src.bias)

    _copy_linear(ref_model.cond_proj, hndl_model["cond_proj"])
    for b_idx, ref_blk in enumerate(ref_model.blocks):
        cond = hndl_model[f"f{b_idx}"].conditioner
        _copy_linear(ref_blk.in_proj, cond["in_proj"])
        _copy_param(ref_blk.pos_emb, cond["pos_emb"].weight)
        for l_idx, layer in enumerate(ref_blk.layers):
            suf = str(l_idx) if len(ref_blk.layers) > 1 else ""
            _copy_linear(layer.attn_adaln.modulation, cond[f"attn_adaln{suf}"].modulation)
            attn_src = cond[f"attn{suf}"]
            _copy_linear(layer.attn.q_proj, attn_src.q_proj)
            _copy_linear(layer.attn.k_proj, attn_src.k_proj)
            _copy_linear(layer.attn.v_proj, attn_src.v_proj)
            _copy_linear(layer.attn.o_proj, attn_src.o_proj)
            _copy_param(layer.attn.q_norm.weight, attn_src.q_norm.weight)
            _copy_param(layer.attn.k_norm.weight, attn_src.k_norm.weight)
            _copy_linear(layer.ffn_adaln.modulation, cond[f"ffn_adaln{suf}"].modulation)
            _copy_linear(layer.ffn.gate, cond[f"ffn{suf}"].gate)
            _copy_linear(layer.ffn.up, cond[f"ffn{suf}"].up)
            _copy_linear(layer.ffn.down, cond[f"ffn{suf}"].down)
        _copy_linear(ref_blk.out_adaln.modulation, cond["out_adaln"].modulation)
        _copy_linear(ref_blk.out_proj, cond["out_proj"])
    return pairs


@pytest.mark.parametrize("device", DEVICES)
def test_apple_starflow_paper_exact_parity(device):
    plan = resolve(
        STARFLOW_HNDL,
        input_shape={"x": ("B", 8, 8), "cond": ("B", 24)},
        output_shape={"z": ("B", 8, 8), "log_det": ("B", 1)},
    )
    hndl_model = build(plan, device=device, initialization_seed=202)
    # Give AdaLN-Zero modulations non-zero weights so every attention/FFN modulation branch is active!
    gen_init = torch.Generator().manual_seed(55)
    with torch.no_grad():
        for name, p in hndl_model.named_parameters():
            if "modulation" in name:
                p.copy_(torch.randn(p.shape, generator=gen_init).to(device=p.device, dtype=p.dtype) * 0.15)

    ref_model = ReferenceSTARFlow(d_in=8, d_cond=24, seq_len=8).to(device=device)
    param_pairs = _copy_starflow_weights(hndl_model, ref_model)
    assert len(param_pairs) == len(list(hndl_model.parameters())) == len(list(ref_model.parameters()))

    torch.manual_seed(11)
    x_base = torch.randn(2, 8, 8, device=device)
    c_base = torch.randn(2, 24, device=device)
    x_h, c_h = x_base.clone().requires_grad_(), c_base.clone().requires_grad_()
    x_r, c_r = x_base.clone().requires_grad_(), c_base.clone().requires_grad_()
    tol = _tol(device)

    # 1. Exact forward parity (z AND log_det)
    h_out = hndl_model(x=x_h, cond=c_h)
    r_z, r_ld = ref_model(x_r, c_r)
    torch.testing.assert_close(h_out["z"], r_z, **tol)
    torch.testing.assert_close(h_out["log_det"], r_ld, **tol)

    # 2. Exact backward parity (x, cond, AND all parameter gradients!)
    loss_h = (0.5 * h_out["z"].square().sum(dim=(1, 2)) - h_out["log_det"].squeeze(-1)).mean()
    loss_r = (0.5 * r_z.square().sum(dim=(1, 2)) - r_ld.squeeze(-1)).mean()
    loss_h.backward()
    loss_r.backward()

    torch.testing.assert_close(x_h.grad, x_r.grad, **tol)
    torch.testing.assert_close(c_h.grad, c_r.grad, **tol)
    for p_ref, p_hndl in param_pairs:
        assert p_ref.grad is not None and p_hndl.grad is not None
        torch.testing.assert_close(p_hndl.grad, p_ref.grad, **tol)

    # 3. Exact sequential .inverse(z, cond) sampling parity (KV-cached, prefix, reference PyTorch, and round-trip!)
    hndl_model.eval()
    ref_model.eval()
    with torch.no_grad():
        z_sample = torch.randn(2, 8, 8, device=device)
        x_h_cached = invert_flow(hndl_model, z_sample, cond=c_base, use_cache=True)
        x_h_prefix = invert_flow(hndl_model, z_sample, cond=c_base, use_cache=False)
        x_ref_inv = ref_model.inverse(z_sample, c_base)
        torch.testing.assert_close(x_h_cached, x_ref_inv, **tol)
        torch.testing.assert_close(x_h_prefix, x_ref_inv, **tol)
        torch.testing.assert_close(x_h_cached, x_h_prefix, **tol)

        # Round-trip x -> z -> x
        out_eval = hndl_model(x=x_base, cond=c_base)
        torch.testing.assert_close(invert_flow(hndl_model, out_eval["z"], cond=c_base, use_cache=True), x_base, **tol)

        # 4. PreparedNetwork parity
        prepared = hndl_model.prepare()
        prep_out = prepared(x=x_base, cond=c_base)
        torch.testing.assert_close(prep_out["z"], r_z.detach(), **tol)
        torch.testing.assert_close(prep_out["log_det"], r_ld.detach(), **tol)

        # 5. prepare_for_export + dynamic-batch torch.export + invert_flow(ExportModule) parity
        em = prepare_for_export(hndl_model, {"x": x_base, "cond": c_base}, freeze_caches=True)
        em_out = em(x_base, c_base)
        torch.testing.assert_close(em_out["z"], r_z.detach(), **tol)
        torch.testing.assert_close(em_out["log_det"], r_ld.detach(), **tol)
        torch.testing.assert_close(invert_flow(em, z_sample, cond=c_base), x_ref_inv, **tol)

        batch_dim = torch.export.Dim("batch", min=1)
        ep = torch.export.export(
            em, (x_base, c_base), dynamic_shapes={"x": {0: batch_dim}, "cond": {0: batch_dim}}, strict=False
        )
        ep_out = ep.module()(x_base, c_base)
        torch.testing.assert_close(ep_out["z"], r_z.detach(), **tol)
        torch.testing.assert_close(ep_out["log_det"], r_ld.detach(), **tol)

        # 6. Standalone zero-HNDL-dependency codegen parity (BOTH forward AND inverse!)
        gen = _compile_standalone(plan, hndl_model, device)
        g_out = gen(x_base, c_base)
        torch.testing.assert_close(g_out["z"], r_z.detach(), **tol)
        torch.testing.assert_close(g_out["log_det"], r_ld.detach(), **tol)
        torch.testing.assert_close(gen.inverse(z_sample, c_base), x_ref_inv, **tol)


# ==============================================================================
# 3. Bundled Recipe Parity: examples/networks/tarflow_tiny.hndl
# ==============================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_shipped_tarflow_tiny_recipe_forward_inverse_export_standalone(device):
    source, meta, kwargs = load_recipe("tarflow_tiny")
    plan = resolve(source, **kwargs)
    model = build(plan, device=device, initialization_seed=303).eval()
    assert sum(p.numel() for p in model.parameters()) == meta["parameters"]

    # Activate AdaLN-Zero weights so all 4 flow blocks perform rich conditional transforms
    gen_init = torch.Generator().manual_seed(77)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "modulation" in name:
                p.copy_(torch.randn(p.shape, generator=gen_init).to(device=p.device, dtype=p.dtype) * 0.1)

    torch.manual_seed(19)
    x = torch.randn(2, 16, 32, device=device)
    cond = torch.randn(2, 64, device=device)
    tol = _tol(device)

    with torch.no_grad():
        out = model(x=x, cond=cond)
        z, log_det = out["z"], out["log_det"]
        assert z.shape == (2, 16, 32) and log_det.shape == (2, 1)

        # KV-cached vs prefix-fallback round-trip parity
        x_cached = invert_flow(model, z, cond=cond, use_cache=True)
        x_prefix = invert_flow(model, z, cond=cond, use_cache=False)
        torch.testing.assert_close(x_cached, x, **tol)
        torch.testing.assert_close(x_prefix, x, **tol)
        torch.testing.assert_close(x_cached, x_prefix, **tol)

        # PreparedNetwork + prepare_for_export + standalone codegen
        prep_out = model.prepare()(x=x, cond=cond)
        torch.testing.assert_close(prep_out["z"], z, **tol)
        torch.testing.assert_close(prep_out["log_det"], log_det, **tol)

        em = prepare_for_export(model, {"x": x, "cond": cond}, freeze_caches=True)
        em_out = em(x, cond)
        torch.testing.assert_close(em_out["z"], z, **tol)
        torch.testing.assert_close(em_out["log_det"], log_det, **tol)
        torch.testing.assert_close(invert_flow(em, z, cond=cond), x, **tol)

        gen = _compile_standalone(plan, model, device)
        g_out = gen(x, cond)
        torch.testing.assert_close(g_out["z"], z, **tol)
        torch.testing.assert_close(g_out["log_det"], log_det, **tol)
        torch.testing.assert_close(gen.inverse(z, cond), x, **tol)
