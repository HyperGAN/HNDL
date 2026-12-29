"""Exact forward, backward, PreparedNetwork, prepare_for_export, and standalone-export
parity tests against standalone reference PyTorch implementations for 4 recent papers:

- ComRoPE (Yu et al., arXiv:2506.03737) — Trainable Commuting Lie-Group RoPE attention
- VGGT (Wang et al., arXiv:2503.11651, CVPR 2025 Best Paper) — Alternating-Attention multi-view transformer
- VMamba / 2D-Mamba2 (Liu et al., arXiv:2401.10166, NeurIPS 2024) — 4-way Cross-Scan visual SSM
- Moshi (Défossez et al., arXiv:2410.00037, Kyutai) — Hierarchical Temporal + Depth audio transformer
"""

import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hndl import resolve
from hndl.export import prepare_for_export
from hndl.torch import build
from tests._network_examples import load as load_recipe

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _tol(device):
    return {"atol": 2e-5, "rtol": 1e-4} if device == "cuda:0" else {"atol": 1e-5, "rtol": 1e-4}


def _compile_standalone(plan, reference_model, device):
    ns = {}
    exec(plan.to_python_source(), ns)
    gen = ns["Model"]().to(device=device).eval()
    gen.load_state_dict(reference_model.state_dict())
    return gen


def _assert_prepared_export_and_standalone(plan, hndl_model, inputs, device):
    tol = _tol(device)
    hndl_model.eval()
    prepared = hndl_model.prepare()
    standalone = _compile_standalone(plan, hndl_model, device)
    exported = prepare_for_export(hndl_model, inputs if isinstance(inputs, tuple) else (inputs,))
    args = inputs if isinstance(inputs, tuple) else (inputs,)
    with torch.no_grad():
        full = hndl_model(*args)
        torch.testing.assert_close(prepared(*args), full, **tol)
        torch.testing.assert_close(exported(*args), full, **tol)
        torch.testing.assert_close(standalone(*args), full, **tol)


# ---------------------------------------------------------------------------
# Shared plain-PyTorch reference helpers (zero HNDL internals)
# ---------------------------------------------------------------------------


def _ref_rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _ref_rope_1d(x: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    # x: [B, H, T, D_h]
    _, _, t, dh = x.shape
    exp = torch.arange(0, dh, 2, device=x.device, dtype=torch.float32) / dh
    freqs = theta ** (-exp)
    angles = torch.arange(t, device=x.device, dtype=torch.float32)[:, None] * freqs[None, :]
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(x.dtype)[None, None, :, :]
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(x.dtype)[None, None, :, :]
    return x * cos + _ref_rotate_half(x) * sin


class _RefRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class _RefSwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class _RefTransformerBlock(nn.Module):
    """Plain-PyTorch Pre-RMSNorm + QK-RMSNorm + optional 1D RoPE + SwiGLU block."""

    def __init__(self, dim: int, heads: int, mlp_ratio: int = 2, causal: bool = False, rope: bool = False):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.causal = causal
        self.rope = rope
        self.norm1 = _RefRMSNorm(dim, eps=1e-5)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = _RefRMSNorm(self.head_dim, eps=1e-5)
        self.k_norm = _RefRMSNorm(self.head_dim, eps=1e-5)
        self.norm2 = _RefRMSNorm(dim, eps=1e-5)
        self.ffn = _RefSwiGLU(dim, dim * mlp_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        if self.rope:
            q = _ref_rope_1d(q)
            k = _ref_rope_1d(k)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self.causal:
            mask = torch.ones((t, t), device=x.device, dtype=torch.bool).triu(1)
            scores = scores.masked_fill(mask, float("-inf"))
        attn = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(b, t, d)
        x = x + self.o_proj(attn)
        x = x + self.ffn(self.norm2(x))
        return x


def _copy_transformer_block(dst: _RefTransformerBlock, src) -> None:
    with torch.no_grad():
        dst.norm1.weight.copy_(src.norm1.weight)
        dst.q_proj.weight.copy_(src.attn.q_proj.weight)
        dst.k_proj.weight.copy_(src.attn.k_proj.weight)
        dst.v_proj.weight.copy_(src.attn.v_proj.weight)
        dst.o_proj.weight.copy_(src.attn.o_proj.weight)
        dst.q_norm.weight.copy_(src.attn.q_norm.weight)
        dst.k_norm.weight.copy_(src.attn.k_norm.weight)
        dst.norm2.weight.copy_(src.norm2.weight)
        dst.ffn.w_gate.weight.copy_(src.ffn.gate.weight)
        dst.ffn.w_up.weight.copy_(src.ffn.up.weight)
        dst.ffn.w_down.weight.copy_(src.ffn.down.weight)


def _assert_transformer_block_grads(dst: _RefTransformerBlock, src, tol) -> None:
    pairs = [
        (src.norm1.weight, dst.norm1.weight),
        (src.attn.q_proj.weight, dst.q_proj.weight),
        (src.attn.k_proj.weight, dst.k_proj.weight),
        (src.attn.v_proj.weight, dst.v_proj.weight),
        (src.attn.o_proj.weight, dst.o_proj.weight),
        (src.attn.q_norm.weight, dst.q_norm.weight),
        (src.attn.k_norm.weight, dst.k_norm.weight),
        (src.norm2.weight, dst.norm2.weight),
        (src.ffn.gate.weight, dst.ffn.w_gate.weight),
        (src.ffn.up.weight, dst.ffn.w_up.weight),
        (src.ffn.down.weight, dst.ffn.w_down.weight),
    ]
    for hp, rp in pairs:
        torch.testing.assert_close(hp.grad, rp.grad, **tol)


# ---------------------------------------------------------------------------
# 1. ComRoPE (Yu et al., arXiv:2506.03737) Commuting Lie-Group Attention Block
# ---------------------------------------------------------------------------


class ReferenceComRoPEAttention(nn.Module):
    """Exact standalone ComRoPE attention block (arXiv:2506.03737).

    Explicitly constructs block-diagonal skew-symmetric generators A_i in
    R^{D_h x D_h} satisfying [A_i, A_k] = 0 and computes R(x) = exp(sum_i x_i A_i)
    via full matrix_exp on R^{D_h x D_h}, rotating Q and K identically.
    """

    def __init__(self, d_model: int, heads: int, coord_dim: int, mode: str, block_size: int):
        super().__init__()
        self.heads = heads
        self.head_dim = d_model // heads
        self.coord_dim = coord_dim
        self.mode = mode
        self.block_size = block_size
        self.num_blocks = self.head_dim // block_size

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.skew_bases = nn.Parameter(torch.zeros(heads, self.num_blocks, block_size, block_size))
        if mode == "commuting_ld":
            self.axis_scales = nn.Parameter(torch.zeros(heads, self.num_blocks, coord_dim))

    def _rotation_matrix(self, coords: torch.Tensor) -> torch.Tensor:
        # Build explicit D_h x D_h commuting generators A_i = diag(B_{i,0}, ..., B_{i,m-1})
        c = coords.float()
        skew = self.skew_bases.float()
        skew = skew - skew.transpose(-1, -2)
        generators = torch.zeros(
            self.heads, self.coord_dim, self.head_dim, self.head_dim,
            device=coords.device, dtype=torch.float32,
        )
        for j in range(self.num_blocks):
            s = j * self.block_size
            e = s + self.block_size
            if self.mode == "commuting_ap":
                axis_i = j % self.coord_dim
                generators[:, axis_i, s:e, s:e] = skew[:, j]
            else:
                scales = self.axis_scales.float()
                for axis_i in range(self.coord_dim):
                    generators[:, axis_i, s:e, s:e] = scales[:, j, axis_i : axis_i + 1, None] * skew[:, j]
        mat = torch.einsum("btn,hnij->bhtij", c, generators).contiguous()
        return torch.matrix_exp(mat)

    def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        rot = self._rotation_matrix(coords).to(x.dtype)
        q = torch.matmul(rot, q.unsqueeze(-1)).squeeze(-1)
        k = torch.matmul(rot, k.unsqueeze(-1)).squeeze(-1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        out = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(b, t, d)
        return self.o_proj(out)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["commuting_ap", "commuting_ld"])
def test_paper_comrope_attention_parity(device, mode):
    b, t, d, heads, coord_dim, block_size = 2, 6, 24, 2, 3, 4
    tol = _tol(device)
    # Tie Q and K ComRoPE generators so both share the exact same Lie-group parameters
    tie_spec = '{"skew_bases": "rope_q.skew_bases"}' if mode == "commuting_ap" else '{"skew_bases": "rope_q.skew_bases", "axis_scales": "rope_q.axis_scales"}'
    src = f"""
    q = linear(x, {d}, bias=False, name="q_proj")
    k = linear(x, {d}, bias=False, name="k_proj")
    v = linear(x, {d}, bias=False, name="v_proj")
    qr = rope(q, {heads}, coords=coords, mode="{mode}", block_size={block_size}, name="rope_q")
    kr = rope(k, {heads}, coords=coords, mode="{mode}", block_size={block_size}, name="rope_k", tie={tie_spec})
    y = sdpa(qr, kr, v, {heads}, name="sdpa")
    linear(y, {d}, bias=False, name="o_proj")
    """
    plan = resolve(
        src,
        input_shape={"x": ("B", t, d), "coords": ("B", t, coord_dim)},
        output_shape=("B", t, d),
    )
    hndl_model = build(plan, device=device, initialization_seed=201)
    ref = ReferenceComRoPEAttention(d, heads, coord_dim, mode, block_size).to(device)
    with torch.no_grad():
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            getattr(ref, name).weight.copy_(hndl_model[name].weight)
        ref.skew_bases.copy_(hndl_model["rope_q"].skew_bases)
        if mode == "commuting_ld":
            ref.axis_scales.copy_(hndl_model["rope_q"].axis_scales)

    torch.manual_seed(202)
    x_base = torch.randn(b, t, d, device=device)
    c_base = torch.randn(b, t, coord_dim, device=device)
    xh, ch = x_base.clone().requires_grad_(), c_base.clone().requires_grad_()
    xr, cr = x_base.clone().requires_grad_(), c_base.clone().requires_grad_()
    w = torch.randn(b, t, d, device=device)

    yh = hndl_model(x=xh, coords=ch)["output"]
    yr = ref(xr, cr)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).sum().backward()
    (yr * w).sum().backward()
    torch.testing.assert_close(xh.grad, xr.grad, **tol)
    torch.testing.assert_close(ch.grad, cr.grad, **tol)
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        torch.testing.assert_close(hndl_model[name].weight.grad, getattr(ref, name).weight.grad, **tol)
    torch.testing.assert_close(hndl_model["rope_q"].skew_bases.grad, ref.skew_bases.grad, **tol)
    if mode == "commuting_ld":
        torch.testing.assert_close(hndl_model["rope_q"].axis_scales.grad, ref.axis_scales.grad, **tol)

    _assert_prepared_export_and_standalone(plan, hndl_model, (x_base, c_base), device)


# ---------------------------------------------------------------------------
# 2. VGGT (Wang et al., arXiv:2503.11651, CVPR 2025 Best Paper)
# ---------------------------------------------------------------------------


class ReferenceVGGT(nn.Module):
    """Exact plain-PyTorch VGGT Alternating-Attention multi-view backbone."""

    def __init__(self, views: int = 4, tokens: int = 16, dim: int = 32, heads: int = 4, stages: int = 2):
        super().__init__()
        self.views = views
        self.tokens = tokens
        self.dim = dim
        self.frame_blocks = nn.ModuleList([_RefTransformerBlock(dim, heads, mlp_ratio=2, rope=True) for _ in range(stages)])
        self.global_blocks = nn.ModuleList([_RefTransformerBlock(dim, heads, mlp_ratio=2, rope=True) for _ in range(stages)])
        self.final_norm = _RefRMSNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, m, d = x.shape
        h = x
        for f_blk, g_blk in zip(self.frame_blocks, self.global_blocks):
            h = f_blk(h.reshape(b * s, m, d)).reshape(b, s, m, d)
            h = g_blk(h.reshape(b, s * m, d)).reshape(b, s, m, d)
        h = self.head(self.final_norm(h.reshape(b * s, m, d))).reshape(b, s, m, d)
        return h


@pytest.mark.parametrize("device", DEVICES)
def test_paper_vggt_alternating_attention_parity(device):
    tol = _tol(device)
    source, _, kwargs = load_recipe("vggt_tiny")
    plan = resolve(source, **kwargs)
    hndl_model = build(plan, device=device, initialization_seed=301)
    ref = ReferenceVGGT(views=4, tokens=16, dim=32, heads=4, stages=2).to(device)

    for i in range(2):
        _copy_transformer_block(ref.frame_blocks[i], hndl_model[f"frame_block{i}"])
        _copy_transformer_block(ref.global_blocks[i], hndl_model[f"global_block{i}"])
    with torch.no_grad():
        ref.final_norm.weight.copy_(hndl_model["final_norm"].weight)
        ref.head.weight.copy_(hndl_model["head"].weight)

    torch.manual_seed(302)
    x_base = torch.randn(2, 4, 16, 32, device=device)
    xh = x_base.clone().requires_grad_()
    xr = x_base.clone().requires_grad_()
    w = torch.randn_like(x_base)

    yh = hndl_model(x=xh)["output"]
    yr = ref(xr)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).sum().backward()
    (yr * w).sum().backward()
    torch.testing.assert_close(xh.grad, xr.grad, **tol)
    for i in range(2):
        _assert_transformer_block_grads(ref.frame_blocks[i], hndl_model[f"frame_block{i}"], tol)
        _assert_transformer_block_grads(ref.global_blocks[i], hndl_model[f"global_block{i}"], tol)
    torch.testing.assert_close(hndl_model["final_norm"].weight.grad, ref.final_norm.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["head"].weight.grad, ref.head.weight.grad, **tol)

    _assert_prepared_export_and_standalone(plan, hndl_model, x_base, device)


# ---------------------------------------------------------------------------
# 3. VMamba / 2D-Mamba2 (Liu et al., arXiv:2401.10166, NeurIPS 2024)
# ---------------------------------------------------------------------------


class _RefMamba2SSD(nn.Module):
    """Plain-PyTorch step-by-step Mamba-2 State Space Duality reference."""

    def __init__(self, d_model=32, d_state=8, d_conv=4, heads=4, head_dim=16):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.heads = heads
        self.head_dim = head_dim
        self.inner_dim = heads * head_dim
        self.bc_dim = heads * d_state
        in_proj_dim = 2 * self.inner_dim + 2 * self.bc_dim + heads
        conv_dim = self.inner_dim + 2 * self.bc_dim
        self.in_proj = nn.Linear(d_model, in_proj_dim, bias=False)
        self.conv1d = nn.Conv1d(conv_dim, conv_dim, kernel_size=d_conv, groups=conv_dim, padding=d_conv - 1, bias=True)
        self.A_log = nn.Parameter(torch.zeros(heads))
        self.dt_bias = nn.Parameter(torch.zeros(heads))
        self.D = nn.Parameter(torch.ones(heads))
        self.norm = _RefRMSNorm(self.inner_dim, eps=1e-5)
        self.out_proj = nn.Linear(self.inner_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        zxbcdt = self.in_proj(x)
        z = zxbcdt[..., : self.inner_dim]
        conv_in = zxbcdt[..., self.inner_dim : 2 * self.inner_dim + 2 * self.bc_dim].transpose(1, 2)
        conv_out = F.silu(self.conv1d(conv_in)[..., :t]).transpose(1, 2)
        x_h = conv_out[..., : self.inner_dim].view(b, t, self.heads, self.head_dim).float()
        b_h = conv_out[..., self.inner_dim : self.inner_dim + self.bc_dim].view(b, t, self.heads, self.d_state).float()
        c_h = conv_out[..., self.inner_dim + self.bc_dim :].view(b, t, self.heads, self.d_state).float()
        dt = F.softplus(zxbcdt[..., -self.heads :].float() + self.dt_bias.float())
        decay = torch.exp(dt * (-torch.exp(self.A_log.float())))

        state = torch.zeros(b, self.heads, self.head_dim, self.d_state, device=x.device, dtype=torch.float32)
        outs = []
        for step in range(t):
            state = state * decay[:, step, :, None, None] + x_h[:, step, :, :, None] * b_h[:, step, :, None, :]
            yt = (state * c_h[:, step, :, None, :]).sum(dim=-1) + x_h[:, step] * self.D.float()[None, :, None]
            outs.append(yt.to(x.dtype))
        y = torch.stack(outs, dim=1).reshape(b, t, self.inner_dim)
        return self.out_proj(self.norm(y) * F.silu(z))


class ReferenceVMamba2(nn.Module):
    """Plain-PyTorch VMamba / 2D-Mamba2 4-way Cross-Scan classifier."""

    def __init__(self, depth: int = 2, dim: int = 32, grid: int = 4, num_classes: int = 10):
        super().__init__()
        self.grid = grid
        self.dim = dim
        self.stem = nn.Conv2d(3, dim, kernel_size=4, stride=4)
        self.scan_norms = nn.ModuleList([_RefRMSNorm(dim, eps=1e-6) for _ in range(depth)])
        self.ss2ds = nn.ModuleList([_RefMamba2SSD(d_model=dim, d_state=8, d_conv=4, heads=4, head_dim=16) for _ in range(depth)])
        self.ffn_norms = nn.ModuleList([_RefRMSNorm(dim, eps=1e-6) for _ in range(depth)])
        self.ffns = nn.ModuleList([_RefSwiGLU(dim, 64) for _ in range(depth)])
        self.final_norm = _RefRMSNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        g, d = self.grid, self.dim
        h = self.stem(x).permute(0, 2, 3, 1).reshape(b, g * g, d)
        for sn, ss2d, fn, ffn in zip(self.scan_norms, self.ss2ds, self.ffn_norms, self.ffns):
            u = sn(h)
            s1 = u
            s2 = torch.flip(u, dims=(1,))
            u_t = u.view(b, g, g, d).permute(0, 2, 1, 3).reshape(b, g * g, d)
            s3 = u_t
            s4 = torch.flip(u_t, dims=(1,))
            y1, y2, y3, y4 = ss2d(torch.cat((s1, s2, s3, s4), dim=0)).chunk(4, dim=0)
            m1 = y1
            m2 = torch.flip(y2, dims=(1,))
            m3 = y3.view(b, g, g, d).permute(0, 2, 1, 3).reshape(b, g * g, d)
            m4 = torch.flip(y4, dims=(1,)).view(b, g, g, d).permute(0, 2, 1, 3).reshape(b, g * g, d)
            h = h + (m1 + m2 + m3 + m4)
            h = h + ffn(fn(h))
        return self.head(self.final_norm(h).mean(dim=1))


@pytest.mark.parametrize("device", DEVICES)
def test_paper_vmamba2_cross_scan_parity(device):
    tol = _tol(device)
    source, _, kwargs = load_recipe("vmamba2_tiny")
    plan = resolve(source, **kwargs)
    hndl_model = build(plan, device=device, initialization_seed=401)
    ref = ReferenceVMamba2(depth=2, dim=32, grid=4, num_classes=10).to(device)

    with torch.no_grad():
        ref.stem.weight.copy_(hndl_model["stem"].weight)
        ref.stem.bias.copy_(hndl_model["stem"].bias)
        for i in range(2):
            ref.scan_norms[i].weight.copy_(hndl_model[f"scan_norm{i}"].weight)
            src_s, dst_s = hndl_model[f"ss2d{i}"], ref.ss2ds[i]
            dst_s.in_proj.weight.copy_(src_s.in_proj.weight)
            dst_s.conv1d.weight.copy_(src_s.conv1d.weight)
            dst_s.conv1d.bias.copy_(src_s.conv1d.bias)
            dst_s.A_log.copy_(src_s.A_log)
            dst_s.dt_bias.copy_(src_s.dt_bias)
            dst_s.D.copy_(src_s.D)
            dst_s.norm.weight.copy_(src_s.norm.weight)
            dst_s.out_proj.weight.copy_(src_s.out_proj.weight)
            ref.ffn_norms[i].weight.copy_(hndl_model[f"ffn_norm{i}"].weight)
            ref.ffns[i].w_gate.weight.copy_(hndl_model[f"ffn{i}"].gate.weight)
            ref.ffns[i].w_up.weight.copy_(hndl_model[f"ffn{i}"].up.weight)
            ref.ffns[i].w_down.weight.copy_(hndl_model[f"ffn{i}"].down.weight)
        ref.final_norm.weight.copy_(hndl_model["final_norm"].weight)
        ref.head.weight.copy_(hndl_model["head"].weight)
        ref.head.bias.copy_(hndl_model["head"].bias)

    torch.manual_seed(402)
    x_base = torch.randn(2, 3, 16, 16, device=device)
    xh = x_base.clone().requires_grad_()
    xr = x_base.clone().requires_grad_()
    w = torch.randn(2, 10, device=device)

    yh = hndl_model(x=xh)["output"]
    yr = ref(xr)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).sum().backward()
    (yr * w).sum().backward()
    torch.testing.assert_close(xh.grad, xr.grad, **tol)
    torch.testing.assert_close(hndl_model["stem"].weight.grad, ref.stem.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["stem"].bias.grad, ref.stem.bias.grad, **tol)
    for i in range(2):
        torch.testing.assert_close(hndl_model[f"scan_norm{i}"].weight.grad, ref.scan_norms[i].weight.grad, **tol)
        src_s, dst_s = hndl_model[f"ss2d{i}"], ref.ss2ds[i]
        for attr in ("in_proj", "conv1d", "norm", "out_proj"):
            torch.testing.assert_close(getattr(src_s, attr).weight.grad, getattr(dst_s, attr).weight.grad, **tol)
        torch.testing.assert_close(src_s.conv1d.bias.grad, dst_s.conv1d.bias.grad, **tol)
        for pname in ("A_log", "dt_bias", "D"):
            torch.testing.assert_close(getattr(src_s, pname).grad, getattr(dst_s, pname).grad, **tol)
        torch.testing.assert_close(hndl_model[f"ffn_norm{i}"].weight.grad, ref.ffn_norms[i].weight.grad, **tol)
        for h_attr, r_attr in (("gate", "w_gate"), ("up", "w_up"), ("down", "w_down")):
            torch.testing.assert_close(
                getattr(hndl_model[f"ffn{i}"], h_attr).weight.grad,
                getattr(ref.ffns[i], r_attr).weight.grad,
                **tol,
            )
    torch.testing.assert_close(hndl_model["final_norm"].weight.grad, ref.final_norm.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["head"].weight.grad, ref.head.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["head"].bias.grad, ref.head.bias.grad, **tol)

    _assert_prepared_export_and_standalone(plan, hndl_model, x_base, device)


# ---------------------------------------------------------------------------
# 4. Moshi (Défossez et al., arXiv:2410.00037, Kyutai) Temporal + Depth
# ---------------------------------------------------------------------------


class ReferenceMoshi(nn.Module):
    """Plain-PyTorch Moshi hierarchical Temporal + Depth audio transformer."""

    def __init__(self, frames: int = 8, codebooks: int = 4, dim: int = 32, heads: int = 4, vocab: int = 16):
        super().__init__()
        self.frames = frames
        self.codebooks = codebooks
        self.dim = dim
        self.temporal_blocks = nn.ModuleList(
            [_RefTransformerBlock(dim, heads, mlp_ratio=2, causal=True, rope=True) for _ in range(2)]
        )
        self.temporal_norm = _RefRMSNorm(dim, eps=1e-6)
        self.depth_cond_proj = nn.Linear(dim, dim, bias=False)
        self.depth_pos = nn.Parameter(torch.zeros(codebooks, dim))
        self.depth_blocks = nn.ModuleList(
            [_RefTransformerBlock(dim, heads, mlp_ratio=2, causal=True, rope=False) for _ in range(2)]
        )
        self.depth_norm = _RefRMSNorm(dim, eps=1e-6)
        self.codebook_head = nn.Linear(dim, vocab)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, k, d = x.shape
        # Frame-level sum across codebooks -> Temporal Transformer
        h_temp = x.sum(dim=2)
        for blk in self.temporal_blocks:
            h_temp = blk(h_temp)
        h_temp = self.temporal_norm(h_temp)

        # Autoregressive shift across depth + temporal conditioning -> frame-parallel Depth Transformer
        h_cond = self.depth_cond_proj(h_temp).unsqueeze(2)  # [B, T, 1, D]
        zeros = x.new_zeros((b, t, 1, d))
        prev_cb = torch.cat((zeros, x[:, :, :-1, :]), dim=2)
        depth_in = (prev_cb + h_cond).reshape(b * t, k, d) + self.depth_pos
        h_depth = depth_in
        for blk in self.depth_blocks:
            h_depth = blk(h_depth)
        logits = self.codebook_head(self.depth_norm(h_depth))
        return logits.reshape(b, t, k, -1)


@pytest.mark.parametrize("device", DEVICES)
def test_paper_moshi_temporal_depth_parity(device):
    tol = _tol(device)
    source, _, kwargs = load_recipe("moshi_tiny")
    plan = resolve(source, **kwargs)
    hndl_model = build(plan, device=device, initialization_seed=501)
    ref = ReferenceMoshi(frames=8, codebooks=4, dim=32, heads=4, vocab=16).to(device)

    for i in range(2):
        _copy_transformer_block(ref.temporal_blocks[i], hndl_model[f"temporal_block{i}"])
        _copy_transformer_block(ref.depth_blocks[i], hndl_model[f"depth_block{i}"])
    with torch.no_grad():
        ref.temporal_norm.weight.copy_(hndl_model["temporal_norm"].weight)
        ref.depth_cond_proj.weight.copy_(hndl_model["depth_cond_proj"].weight)
        ref.depth_pos.copy_(hndl_model["depth_pos"].weight)
        ref.depth_norm.weight.copy_(hndl_model["depth_norm"].weight)
        ref.codebook_head.weight.copy_(hndl_model["codebook_head"].weight)
        ref.codebook_head.bias.copy_(hndl_model["codebook_head"].bias)

    torch.manual_seed(502)
    x_base = torch.randn(2, 8, 4, 32, device=device)
    xh = x_base.clone().requires_grad_()
    xr = x_base.clone().requires_grad_()
    w = torch.randn(2, 8, 4, 16, device=device)

    yh = hndl_model(x=xh)["output"]
    yr = ref(xr)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).sum().backward()
    (yr * w).sum().backward()
    torch.testing.assert_close(xh.grad, xr.grad, **tol)
    for i in range(2):
        _assert_transformer_block_grads(ref.temporal_blocks[i], hndl_model[f"temporal_block{i}"], tol)
        _assert_transformer_block_grads(ref.depth_blocks[i], hndl_model[f"depth_block{i}"], tol)
    torch.testing.assert_close(hndl_model["temporal_norm"].weight.grad, ref.temporal_norm.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["depth_cond_proj"].weight.grad, ref.depth_cond_proj.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["depth_pos"].weight.grad, ref.depth_pos.grad, **tol)
    torch.testing.assert_close(hndl_model["depth_norm"].weight.grad, ref.depth_norm.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["codebook_head"].weight.grad, ref.codebook_head.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["codebook_head"].bias.grad, ref.codebook_head.bias.grad, **tol)

    _assert_prepared_export_and_standalone(plan, hndl_model, x_base, device)
