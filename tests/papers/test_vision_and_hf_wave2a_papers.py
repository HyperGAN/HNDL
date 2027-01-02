"""Exact forward, backward (input + all parameters), invariant, PreparedNetwork,
prepare_for_export, and standalone-codegen parity tests against independent
textbook plain-PyTorch nn.Module references for all 5 Wave 2A architectures:

1. DINOv3 (Siméoni et al., arXiv:2508.10104 / modeling_dinov3_vit.py)
   - [CLS] + R=4 learnable register tokens, 2D Axial RoPE with skip_prefix=5,
     LayerScale, SwiGLU, and L2-normalized patch Gram matrix invariants.
2. JiT + Derf (Li & He, arXiv:2511.13720; Chen et al., arXiv:2512.10938)
   - Raw-pixel patch_unfold -> low-rank bottleneck patch embed (192->16->64),
     in-context class tokens, Derf gamma * erf(alpha * x + s) + beta, AdaLN,
     2D RoPE with skip_prefix=4, predicting clean pixels x_0 directly.
3. DC-AE / DC-AE 1.5 (Chen et al., arXiv:2410.10733 / arXiv:2508.00413)
   - Non-parametric space-to-channel pixel_unshuffle + channel-group-mean
     encoder shortcuts, DC-AE 1.5 coarse latent prefix slicing, and symmetric
     channel-duplicating pixel_shuffle decoder shortcuts.
4. FLUX.2 (Black Forest Labs, black-forest-labs/FLUX.2-dev / transformer_flux2.py)
   - Shared global Flux2Modulation (AdaLN-Single), non-uniform 4D [T, H, W, L]
     RoPE (axes_dims=(2, 6, 6, 2)), double-stream MMDiT blocks, and fused
     parallel single-stream blocks ([Q, K, V, g, u] parallel SDPA + SwiGLU).
5. Gemma 3n (Google DeepMind, google/gemma-3n-E4B-it / modeling_gemma3n.py)
   - AltUp K=4 multi-stream predict/correct, LAuReL low-rank residual,
     Per-Layer Embeddings (PLE), alternating sliding-window / full causal GQA
     with cross-layer KV sharing, and Gaussian top-k sparse GeGLU.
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


def _assert_prepared_export_and_standalone(plan, hndl_model, inputs_dict, device):
    tol = _tol(device)
    hndl_model.eval()
    prepared = hndl_model.prepare()
    standalone = _compile_standalone(plan, hndl_model, device)
    det_dict = {k: v.detach() for k, v in inputs_dict.items()}
    args = tuple(det_dict[k] for k in plan.inputs)
    exported = prepare_for_export(hndl_model, det_dict)
    with torch.no_grad():
        full = hndl_model(*args)
        prep_out = prepared(*args)
        exp_out = exported(*args)
        gen_out = standalone(**det_dict)
        if isinstance(full, dict):
            for key in full:
                torch.testing.assert_close(prep_out[key], full[key], **tol)
                torch.testing.assert_close(exp_out[key], full[key], **tol)
                torch.testing.assert_close(gen_out[key], full[key], **tol)
        else:
            torch.testing.assert_close(prep_out, full, **tol)
            torch.testing.assert_close(exp_out, full, **tol)
            torch.testing.assert_close(gen_out, full, **tol)


# ---------------------------------------------------------------------------
# Textbook plain-PyTorch helpers (zero HNDL internals)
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


def _ref_rope_2d_with_skip(
    x: torch.Tensor, h_grid: int, w_grid: int, skip_prefix: int, theta: float = 10000.0
) -> torch.Tensor:
    # x: [B, H, skip_prefix + H*W, D_h]
    _, _, _, dh = x.shape
    prefix = x[:, :, :skip_prefix, :]
    body = x[:, :, skip_prefix:, :]
    n_tok = h_grid * w_grid
    d_axis = dh // 2
    exp = torch.arange(0, d_axis, 2, device=x.device, dtype=torch.float32) / d_axis
    freqs = theta ** (-exp)
    idx = torch.arange(n_tok, device=x.device, dtype=torch.float32)
    rows = idx // w_grid
    cols = idx % w_grid
    angles = torch.cat((rows[:, None] * freqs[None, :], cols[:, None] * freqs[None, :]), dim=-1)
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(x.dtype)[None, None, :, :]
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(x.dtype)[None, None, :, :]
    rot_body = body * cos + _ref_rotate_half(body) * sin
    return torch.cat((prefix, rot_body), dim=2)


def _ref_rope_nd_axes_dims(
    x: torch.Tensor, coords: torch.Tensor, axes_dims: tuple[int, ...], theta: float = 10000.0
) -> torch.Tensor:
    # x: [B, H, T, D_h], coords: [B, T, N]
    c = coords.float()
    parts = []
    for i, d_i in enumerate(axes_dims):
        exp = torch.arange(0, d_i, 2, device=x.device, dtype=torch.float32) / d_i
        freqs = theta ** (-exp)
        parts.append(c[..., i : i + 1] * freqs.view(1, 1, -1))
    angles = torch.cat(parts, dim=-1)
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(x.dtype).unsqueeze(1)
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(x.dtype).unsqueeze(1)
    return x * cos + _ref_rotate_half(x) * sin


def _ref_sdpa(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, causal: bool = False, window_size: int = 0
) -> torch.Tensor:
    # q: [B, H, T, D_h], k/v: [B, H_kv, T_kv, D_h]
    b, h, t, dh = q.shape
    h_kv = k.shape[1]
    if h_kv != h:
        rep = h // h_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(dh)
    t_kv = k.shape[2]
    if window_size > 0:
        row = torch.arange(t, device=q.device)[:, None]
        col = torch.arange(t_kv, device=q.device)[None, :]
        if causal:
            disallow = (col > row) | ((row - col) >= window_size)
        else:
            disallow = (row - col).abs() >= window_size
        scores = scores.masked_fill(disallow, float("-inf"))
    elif causal:
        mask = torch.ones((t, t_kv), device=q.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(mask, float("-inf"))
    return scores.softmax(dim=-1) @ v


class _RefRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, zero_centered: bool = False):
        super().__init__()
        self.eps = eps
        self.zero_centered = zero_centered
        self.weight = nn.Parameter(torch.zeros(dim) if zero_centered else torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = (1.0 + self.weight) if self.zero_centered else self.weight
        return F.rms_norm(x, (x.shape[-1],), w, self.eps)


class _RefDerf(nn.Module):
    """Textbook Derf (arXiv:2512.10938): gamma * erf(alpha * x + s) + beta."""

    def __init__(self, dim: int, init_alpha: float = 0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(init_alpha))
        self.shift = nn.Parameter(torch.tensor(0.0))
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.erf(self.alpha * x + self.shift) * self.gamma + self.beta


# ---------------------------------------------------------------------------
# 1. DINOv3 (arXiv:2508.10104)
# ---------------------------------------------------------------------------


class _RefDINOv3Block(nn.Module):
    def __init__(self, dim: int = 64, heads: int = 4, hidden: int = 128):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.o_proj = nn.Linear(dim, dim, bias=True)
        self.ls1 = nn.Parameter(torch.full((1, 1, dim), 0.1))
        self.norm2 = nn.LayerNorm(dim)
        self.w_gate = nn.Linear(dim, hidden, bias=True)
        self.w_up = nn.Linear(dim, hidden, bias=True)
        self.w_down = nn.Linear(hidden, dim, bias=True)
        self.ls2 = nn.Parameter(torch.full((1, 1, dim), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        n1 = self.norm1(x)
        q = self.q_proj(n1).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(n1).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(n1).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        q = _ref_rope_2d_with_skip(q, 4, 4, skip_prefix=5)
        k = _ref_rope_2d_with_skip(k, 4, 4, skip_prefix=5)
        attn = _ref_sdpa(q, k, v).transpose(1, 2).reshape(b, t, d)
        x = x + self.ls1 * self.o_proj(attn)
        n2 = self.norm2(x)
        ffn = self.w_down(F.silu(self.w_gate(n2)) * self.w_up(n2))
        return x + self.ls2 * ffn


class ReferenceDINOv3(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_proj = nn.Conv2d(3, 64, kernel_size=8, stride=8)
        self.prefix_tokens = nn.Parameter(torch.zeros(1, 5, 64))
        self.blocks = nn.ModuleList([_RefDINOv3Block(), _RefDINOv3Block()])
        self.final_norm = nn.LayerNorm(64)

    def forward(self, x: torch.Tensor):
        b = x.shape[0]
        patches = self.patch_proj(x).flatten(2).transpose(1, 2)
        h = torch.cat((self.prefix_tokens.expand(b, 5, 64), patches), dim=1)
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)
        cls = h[:, 0, :]
        p_norm = F.normalize(h[:, 5:, :], p=2.0, dim=-1)
        gram = p_norm @ p_norm.transpose(1, 2)
        return {"cls": cls, "gram": gram}


@pytest.mark.parametrize("device", DEVICES)
def test_paper_dinov3_parity_and_gram_invariants(device):
    tol = _tol(device)
    src, _, kwargs = load_recipe("dinov3_tiny")
    plan = resolve(src, **kwargs)
    hndl_model = build(plan, device=device, initialization_seed=17)
    ref_model = ReferenceDINOv3().to(device)

    pairs = [
        (hndl_model["patch_embed"].proj.weight, ref_model.patch_proj.weight),
        (hndl_model["patch_embed"].proj.bias, ref_model.patch_proj.bias),
        (hndl_model["prefix_tokens"].weight, ref_model.prefix_tokens),
        (hndl_model["final_norm"].weight, ref_model.final_norm.weight),
        (hndl_model["final_norm"].bias, ref_model.final_norm.bias),
    ]
    for i, blk in enumerate(ref_model.blocks):
        pfx = f"block_{i}"
        pairs.extend([
            (hndl_model[f"{pfx}_norm1"].weight, blk.norm1.weight),
            (hndl_model[f"{pfx}_norm1"].bias, blk.norm1.bias),
            (hndl_model[f"{pfx}_q_proj"].weight, blk.q_proj.weight),
            (hndl_model[f"{pfx}_q_proj"].bias, blk.q_proj.bias),
            (hndl_model[f"{pfx}_k_proj"].weight, blk.k_proj.weight),
            (hndl_model[f"{pfx}_v_proj"].weight, blk.v_proj.weight),
            (hndl_model[f"{pfx}_v_proj"].bias, blk.v_proj.bias),
            (hndl_model[f"{pfx}_o_proj"].weight, blk.o_proj.weight),
            (hndl_model[f"{pfx}_o_proj"].bias, blk.o_proj.bias),
            (hndl_model[f"{pfx}_ls1"].gamma, blk.ls1),
            (hndl_model[f"{pfx}_norm2"].weight, blk.norm2.weight),
            (hndl_model[f"{pfx}_norm2"].bias, blk.norm2.bias),
            (hndl_model[f"{pfx}_ffn"].gate.weight, blk.w_gate.weight),
            (hndl_model[f"{pfx}_ffn"].gate.bias, blk.w_gate.bias),
            (hndl_model[f"{pfx}_ffn"].up.weight, blk.w_up.weight),
            (hndl_model[f"{pfx}_ffn"].up.bias, blk.w_up.bias),
            (hndl_model[f"{pfx}_ffn"].down.weight, blk.w_down.weight),
            (hndl_model[f"{pfx}_ffn"].down.bias, blk.w_down.bias),
            (hndl_model[f"{pfx}_ls2"].gamma, blk.ls2),
        ])
    assert len(pairs) == len(list(hndl_model.parameters())) == len(list(ref_model.parameters()))
    with torch.no_grad():
        for hp, rp in pairs:
            rp.copy_(hp)

    torch.manual_seed(101)
    x = torch.randn(2, 3, 32, 32, device=device, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    out_h = hndl_model(x=x)
    out_r = ref_model(x_ref)
    torch.testing.assert_close(out_h["cls"], out_r["cls"], **tol)
    torch.testing.assert_close(out_h["gram"], out_r["gram"], **tol)

    # DINOv3 Gram matrix invariants: symmetric, unit diagonal, PSD
    gram = out_h["gram"].detach()
    torch.testing.assert_close(gram, gram.transpose(1, 2), **tol)
    diag = torch.diagonal(gram, dim1=1, dim2=2)
    torch.testing.assert_close(diag, torch.ones_like(diag), **tol)
    eigvals = torch.linalg.eigvalsh(gram.float())
    assert (eigvals >= -1e-4).all()

    # Backward parity across input and ALL 43 parameter tensors
    (out_h["cls"].square().mean() + out_h["gram"].square().mean()).backward()
    (out_r["cls"].square().mean() + out_r["gram"].square().mean()).backward()
    torch.testing.assert_close(x.grad, x_ref.grad, **tol)
    for hp, rp in pairs:
        assert hp.grad is not None and rp.grad is not None
        torch.testing.assert_close(hp.grad, rp.grad, **tol)

    _assert_prepared_export_and_standalone(plan, hndl_model, {"x": x}, device)


# ---------------------------------------------------------------------------
# 2. JiT + Derf (arXiv:2511.13720 + arXiv:2512.10938)
# ---------------------------------------------------------------------------


class _RefJiTDerfBlock(nn.Module):
    def __init__(self, dim: int = 64, heads: int = 4, hidden: int = 128):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.mod_proj = nn.Linear(dim, 6 * dim, bias=True)
        self.derf_attn = _RefDerf(dim, init_alpha=0.5)
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.q_norm = _RefRMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = _RefRMSNorm(self.head_dim, eps=1e-6)
        self.o_proj = nn.Linear(dim, dim, bias=True)
        self.derf_ffn = _RefDerf(dim, init_alpha=0.5)
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

    def forward(self, h: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        b, t, d = h.shape
        sh_a, sc_a, g_a, sh_m, sc_m, g_m = self.mod_proj(F.silu(c)).chunk(6, dim=1)
        h_a = self.derf_attn(h) * (1.0 + sc_a[:, None, :]) + sh_a[:, None, :]
        q = self.q_norm(self.q_proj(h_a).view(b, t, self.heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h_a).view(b, t, self.heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h_a).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        q = _ref_rope_2d_with_skip(q, 4, 4, skip_prefix=4)
        k = _ref_rope_2d_with_skip(k, 4, 4, skip_prefix=4)
        attn = self.o_proj(_ref_sdpa(q, k, v).transpose(1, 2).reshape(b, t, d))
        h = h + attn * g_a[:, None, :]
        h_m = self.derf_ffn(h) * (1.0 + sc_m[:, None, :]) + sh_m[:, None, :]
        ffn = self.w_down(F.silu(self.w_gate(h_m)) * self.w_up(h_m))
        return h + ffn * g_m[:, None, :]


class ReferenceJiTDerf(nn.Module):
    def __init__(self):
        super().__init__()
        self.bottleneck_down = nn.Linear(192, 16, bias=False)
        self.bottleneck_up = nn.Linear(16, 64, bias=True)
        self.ic_tokens = nn.Parameter(torch.zeros(1, 4, 64))
        self.ic_cond_proj = nn.Linear(64, 64, bias=True)
        self.blocks = nn.ModuleList([_RefJiTDerfBlock(), _RefJiTDerfBlock()])
        self.final_mod_proj = nn.Linear(64, 128, bias=True)
        self.final_derf = _RefDerf(64, init_alpha=0.5)
        self.head = nn.Linear(64, 192, bias=True)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        # Raw pixel 8x8 patch_unfold: [B, 3, 32, 32] -> [B, 16, 192]
        raw = x.reshape(b, 3, 4, 8, 4, 8).permute(0, 2, 4, 1, 3, 5).reshape(b, 16, 192)
        patches = self.bottleneck_up(self.bottleneck_down(raw))
        ic_tok = self.ic_tokens.expand(b, 4, 64) + self.ic_cond_proj(cond)[:, None, :]
        h = torch.cat((ic_tok, patches), dim=1)
        for blk in self.blocks:
            h = blk(h, cond)
        h_patch = h[:, 4:, :]
        f_sh, f_sc = self.final_mod_proj(F.silu(cond)).chunk(2, dim=1)
        h_out = self.final_derf(h_patch) * (1.0 + f_sc[:, None, :]) + f_sh[:, None, :]
        pred = self.head(h_out)
        # patch_fold: [B, 16, 192] -> [B, 3, 32, 32]
        return pred.reshape(b, 4, 4, 3, 8, 8).permute(0, 3, 1, 4, 2, 5).reshape(b, 3, 32, 32)


@pytest.mark.parametrize("device", DEVICES)
def test_paper_jit_derf_parity(device):
    tol = _tol(device)
    src, _, kwargs = load_recipe("jit_derf_tiny")
    plan = resolve(src, **kwargs)
    hndl_model = build(plan, device=device, initialization_seed=23)
    # Set non-zero Derf shifts so shift forward + backward paths are actively exercised
    with torch.no_grad():
        for name in ("block_0_derf_attn", "block_0_derf_ffn", "block_1_derf_attn", "block_1_derf_ffn", "final_derf"):
            hndl_model[name].shift.fill_(0.15)
    ref_model = ReferenceJiTDerf().to(device)

    pairs = [
        (hndl_model["bottleneck_down"].weight, ref_model.bottleneck_down.weight),
        (hndl_model["bottleneck_up"].weight, ref_model.bottleneck_up.weight),
        (hndl_model["bottleneck_up"].bias, ref_model.bottleneck_up.bias),
        (hndl_model["ic_tokens"].weight, ref_model.ic_tokens),
        (hndl_model["ic_cond_proj"].weight, ref_model.ic_cond_proj.weight),
        (hndl_model["ic_cond_proj"].bias, ref_model.ic_cond_proj.bias),
        (hndl_model["final_mod_proj"].weight, ref_model.final_mod_proj.weight),
        (hndl_model["final_mod_proj"].bias, ref_model.final_mod_proj.bias),
        (hndl_model["final_derf"].alpha, ref_model.final_derf.alpha),
        (hndl_model["final_derf"].shift, ref_model.final_derf.shift),
        (hndl_model["final_derf"].gamma, ref_model.final_derf.gamma),
        (hndl_model["final_derf"].beta, ref_model.final_derf.beta),
        (hndl_model["head"].weight, ref_model.head.weight),
        (hndl_model["head"].bias, ref_model.head.bias),
    ]
    for i, blk in enumerate(ref_model.blocks):
        pfx = f"block_{i}"
        pairs.extend([
            (hndl_model[f"{pfx}_mod_proj"].weight, blk.mod_proj.weight),
            (hndl_model[f"{pfx}_mod_proj"].bias, blk.mod_proj.bias),
            (hndl_model[f"{pfx}_derf_attn"].alpha, blk.derf_attn.alpha),
            (hndl_model[f"{pfx}_derf_attn"].shift, blk.derf_attn.shift),
            (hndl_model[f"{pfx}_derf_attn"].gamma, blk.derf_attn.gamma),
            (hndl_model[f"{pfx}_derf_attn"].beta, blk.derf_attn.beta),
            (hndl_model[f"{pfx}_q_proj"].weight, blk.q_proj.weight),
            (hndl_model[f"{pfx}_q_proj"].bias, blk.q_proj.bias),
            (hndl_model[f"{pfx}_k_proj"].weight, blk.k_proj.weight),
            (hndl_model[f"{pfx}_k_proj"].bias, blk.k_proj.bias),
            (hndl_model[f"{pfx}_v_proj"].weight, blk.v_proj.weight),
            (hndl_model[f"{pfx}_v_proj"].bias, blk.v_proj.bias),
            (hndl_model[f"{pfx}_q_norm"].weight, blk.q_norm.weight),
            (hndl_model[f"{pfx}_k_norm"].weight, blk.k_norm.weight),
            (hndl_model[f"{pfx}_o_proj"].weight, blk.o_proj.weight),
            (hndl_model[f"{pfx}_o_proj"].bias, blk.o_proj.bias),
            (hndl_model[f"{pfx}_derf_ffn"].alpha, blk.derf_ffn.alpha),
            (hndl_model[f"{pfx}_derf_ffn"].shift, blk.derf_ffn.shift),
            (hndl_model[f"{pfx}_derf_ffn"].gamma, blk.derf_ffn.gamma),
            (hndl_model[f"{pfx}_derf_ffn"].beta, blk.derf_ffn.beta),
            (hndl_model[f"{pfx}_ffn"].gate.weight, blk.w_gate.weight),
            (hndl_model[f"{pfx}_ffn"].up.weight, blk.w_up.weight),
            (hndl_model[f"{pfx}_ffn"].down.weight, blk.w_down.weight),
        ])
    assert len(pairs) == len(list(hndl_model.parameters())) == len(list(ref_model.parameters()))
    with torch.no_grad():
        for hp, rp in pairs:
            rp.copy_(hp)

    torch.manual_seed(102)
    x = torch.randn(2, 3, 32, 32, device=device, requires_grad=True)
    cond = torch.randn(2, 64, device=device, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    c_ref = cond.detach().clone().requires_grad_(True)

    out_h = hndl_model(x=x, cond=cond)["output"]
    out_r = ref_model(x_ref, c_ref)
    torch.testing.assert_close(out_h, out_r, **tol)

    out_h.square().mean().backward()
    out_r.square().mean().backward()
    torch.testing.assert_close(x.grad, x_ref.grad, **tol)
    torch.testing.assert_close(cond.grad, c_ref.grad, **tol)
    for hp, rp in pairs:
        assert hp.grad is not None and rp.grad is not None
        torch.testing.assert_close(hp.grad, rp.grad, **tol)

    _assert_prepared_export_and_standalone(plan, hndl_model, {"x": x, "cond": cond}, device)


# ---------------------------------------------------------------------------
# 3. DC-AE / DC-AE 1.5 (arXiv:2410.10733 / arXiv:2508.00413)
# ---------------------------------------------------------------------------


class ReferenceDCAE(nn.Module):
    """Textbook DC-AE with exact PixelUnshuffleChannelAveraging and
    ChannelDuplicatingPixelShuffle residual shortcuts + DC-AE 1.5 prefix slice.
    """

    def __init__(self):
        super().__init__()
        self.enc_stem = nn.Conv2d(3, 16, 3, padding=1)
        self.enc1_c1 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
        self.enc1_gn = nn.GroupNorm(4, 32)
        self.enc1_c2 = nn.Conv2d(32, 32, 3, padding=1)
        self.enc2_c1 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.enc2_gn = nn.GroupNorm(4, 64)
        self.enc2_c2 = nn.Conv2d(64, 64, 3, padding=1)
        self.enc3_c1 = nn.Conv2d(64, 32, 3, stride=2, padding=1)
        self.enc3_gn = nn.GroupNorm(4, 32)
        self.enc3_c2 = nn.Conv2d(32, 32, 3, padding=1)

        self.dec1_c1 = nn.Conv2d(32, 64, 3, padding=1)
        self.dec1_gn = nn.GroupNorm(4, 64)
        self.dec1_c2 = nn.Conv2d(64, 64, 3, padding=1)
        self.dec2_c1 = nn.Conv2d(64, 32, 3, padding=1)
        self.dec2_gn = nn.GroupNorm(4, 32)
        self.dec2_c2 = nn.Conv2d(32, 32, 3, padding=1)
        self.dec3_c1 = nn.Conv2d(32, 16, 3, padding=1)
        self.dec3_gn = nn.GroupNorm(4, 16)
        self.dec3_c2 = nn.Conv2d(16, 16, 3, padding=1)
        self.dec_out_gn = nn.GroupNorm(4, 16)
        self.dec_head = nn.Conv2d(16, 3, 3, padding=1)

    @staticmethod
    def _s2c_shortcut(x: torch.Tensor, c_out: int) -> torch.Tensor:
        u = F.pixel_unshuffle(x, 2)
        b, c4, h, w = u.shape
        return u.view(b, c_out, c4 // c_out, h, w).mean(dim=2)

    @staticmethod
    def _c2s_shortcut(x: torch.Tensor, repeats: int) -> torch.Tensor:
        return F.pixel_shuffle(x.repeat_interleave(repeats, dim=1), 2)

    def forward(self, x: torch.Tensor):
        h = self.enc_stem(x)
        h = self.enc1_c2(F.silu(self.enc1_gn(self.enc1_c1(F.silu(h))))) + self._s2c_shortcut(h, 32)
        h = self.enc2_c2(F.silu(self.enc2_gn(self.enc2_c1(F.silu(h))))) + self._s2c_shortcut(h, 64)
        latent = self.enc3_c2(F.silu(self.enc3_gn(self.enc3_c1(F.silu(h))))) + self._s2c_shortcut(h, 32)
        coarse_latent = latent[:, :16, :, :]

        d = self.dec1_c2(F.silu(self.dec1_gn(self.dec1_c1(F.interpolate(latent, scale_factor=2, mode="nearest"))))) + self._c2s_shortcut(latent, 8)
        d = self.dec2_c2(F.silu(self.dec2_gn(self.dec2_c1(F.interpolate(d, scale_factor=2, mode="nearest"))))) + self._c2s_shortcut(d, 2)
        d = self.dec3_c2(F.silu(self.dec3_gn(self.dec3_c1(F.interpolate(d, scale_factor=2, mode="nearest"))))) + self._c2s_shortcut(d, 2)
        recon = self.dec_head(F.silu(self.dec_out_gn(d)))
        return {"recon": recon, "coarse_latent": coarse_latent}


@pytest.mark.parametrize("device", DEVICES)
def test_paper_dcae_parity_and_shortcut_invariants(device):
    tol = _tol(device)
    src, _, kwargs = load_recipe("dcae_tiny")
    plan = resolve(src, **kwargs)
    hndl_model = build(plan, device=device, initialization_seed=29)
    ref_model = ReferenceDCAE().to(device)

    mod_map = [
        ("enc_stem", ref_model.enc_stem),
        ("enc1_conv1", ref_model.enc1_c1), ("enc1_gn", ref_model.enc1_gn), ("enc1_conv2", ref_model.enc1_c2),
        ("enc2_conv1", ref_model.enc2_c1), ("enc2_gn", ref_model.enc2_gn), ("enc2_conv2", ref_model.enc2_c2),
        ("enc3_conv1", ref_model.enc3_c1), ("enc3_gn", ref_model.enc3_gn), ("enc3_conv2", ref_model.enc3_c2),
        ("dec1_conv1", ref_model.dec1_c1), ("dec1_gn", ref_model.dec1_gn), ("dec1_conv2", ref_model.dec1_c2),
        ("dec2_conv1", ref_model.dec2_c1), ("dec2_gn", ref_model.dec2_gn), ("dec2_conv2", ref_model.dec2_c2),
        ("dec3_conv1", ref_model.dec3_c1), ("dec3_gn", ref_model.dec3_gn), ("dec3_conv2", ref_model.dec3_c2),
        ("dec_out_gn", ref_model.dec_out_gn), ("dec_head", ref_model.dec_head),
    ]
    pairs = []
    for h_name, r_mod in mod_map:
        h_mod = hndl_model[h_name]
        pairs.append((h_mod.weight, r_mod.weight))
        pairs.append((h_mod.bias, r_mod.bias))
    assert len(pairs) == len(list(hndl_model.parameters())) == len(list(ref_model.parameters()))
    with torch.no_grad():
        for hp, rp in pairs:
            rp.copy_(hp)

    torch.manual_seed(103)
    x = torch.randn(2, 3, 32, 32, device=device, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    out_h = hndl_model(x=x)
    out_r = ref_model(x_ref)
    torch.testing.assert_close(out_h["recon"], out_r["recon"], **tol)
    torch.testing.assert_close(out_h["coarse_latent"], out_r["coarse_latent"], **tol)

    (out_h["recon"].square().mean() + out_h["coarse_latent"].square().mean()).backward()
    (out_r["recon"].square().mean() + out_r["coarse_latent"].square().mean()).backward()
    torch.testing.assert_close(x.grad, x_ref.grad, **tol)
    for hp, rp in pairs:
        assert hp.grad is not None and rp.grad is not None
        torch.testing.assert_close(hp.grad, rp.grad, **tol)

    _assert_prepared_export_and_standalone(plan, hndl_model, {"x": x}, device)


# ---------------------------------------------------------------------------
# 4. FLUX.2 (black-forest-labs/FLUX.2-dev / diffusers Flux2Transformer2DModel)
# ---------------------------------------------------------------------------


class _RefFlux2DoubleBlock(nn.Module):
    def __init__(self, dim: int = 64, heads: int = 4, hidden: int = 128, axes_dims=(2, 6, 6, 2)):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.axes_dims = axes_dims
        self.img_q = nn.Linear(dim, dim, bias=False)
        self.img_k = nn.Linear(dim, dim, bias=False)
        self.img_v = nn.Linear(dim, dim, bias=False)
        self.img_q_norm = _RefRMSNorm(self.head_dim, eps=1e-6)
        self.img_k_norm = _RefRMSNorm(self.head_dim, eps=1e-6)
        self.txt_q = nn.Linear(dim, dim, bias=False)
        self.txt_k = nn.Linear(dim, dim, bias=False)
        self.txt_v = nn.Linear(dim, dim, bias=False)
        self.txt_q_norm = _RefRMSNorm(self.head_dim, eps=1e-6)
        self.txt_k_norm = _RefRMSNorm(self.head_dim, eps=1e-6)
        self.txt_out = nn.Linear(dim, dim, bias=False)
        self.img_out = nn.Linear(dim, dim, bias=False)
        self.txt_gate = nn.Linear(dim, hidden, bias=False)
        self.txt_up = nn.Linear(dim, hidden, bias=False)
        self.txt_down = nn.Linear(hidden, dim, bias=False)
        self.img_gate = nn.Linear(dim, hidden, bias=False)
        self.img_up = nn.Linear(dim, hidden, bias=False)
        self.img_down = nn.Linear(hidden, dim, bias=False)

    def forward(self, img, txt, coords, i_mod, t_mod):
        b, n_img, d = img.shape
        n_txt = txt.shape[1]
        i_sh1, i_sc1, i_g1, i_sh2, i_sc2, i_g2 = i_mod
        t_sh1, t_sc1, t_g1, t_sh2, t_sc2, t_g2 = t_mod

        img_n = F.layer_norm(img, (d,)) * (1.0 + i_sc1) + i_sh1
        txt_n = F.layer_norm(txt, (d,)) * (1.0 + t_sc1) + t_sh1

        iq = self.img_q_norm(self.img_q(img_n).view(b, n_img, self.heads, self.head_dim))
        ik = self.img_k_norm(self.img_k(img_n).view(b, n_img, self.heads, self.head_dim))
        iv = self.img_v(img_n).view(b, n_img, self.heads, self.head_dim)

        tq = self.txt_q_norm(self.txt_q(txt_n).view(b, n_txt, self.heads, self.head_dim))
        tk = self.txt_k_norm(self.txt_k(txt_n).view(b, n_txt, self.heads, self.head_dim))
        tv = self.txt_v(txt_n).view(b, n_txt, self.heads, self.head_dim)

        q = _ref_rope_nd_axes_dims(torch.cat((tq, iq), dim=1).transpose(1, 2), coords, self.axes_dims)
        k = _ref_rope_nd_axes_dims(torch.cat((tk, ik), dim=1).transpose(1, 2), coords, self.axes_dims)
        v = torch.cat((tv, iv), dim=1).transpose(1, 2)

        attn = _ref_sdpa(q, k, v).transpose(1, 2).reshape(b, n_txt + n_img, d)
        txt = txt + self.txt_out(attn[:, :n_txt]) * t_g1
        img = img + self.img_out(attn[:, n_txt:]) * i_g1

        txt_m = F.layer_norm(txt, (d,)) * (1.0 + t_sc2) + t_sh2
        img_m = F.layer_norm(img, (d,)) * (1.0 + i_sc2) + i_sh2
        txt = txt + self.txt_down(F.silu(self.txt_gate(txt_m)) * self.txt_up(txt_m)) * t_g2
        img = img + self.img_down(F.silu(self.img_gate(img_m)) * self.img_up(img_m)) * i_g2
        return img, txt


class _RefFlux2SingleBlock(nn.Module):
    def __init__(self, dim: int = 64, heads: int = 4, hidden: int = 128, axes_dims=(2, 6, 6, 2)):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.axes_dims = axes_dims
        self.to_qkv_mlp = nn.Linear(dim, 3 * dim + 2 * hidden, bias=False)
        self.q_norm = _RefRMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = _RefRMSNorm(self.head_dim, eps=1e-6)
        self.to_out = nn.Linear(dim + hidden, dim, bias=False)

    def forward(self, x, coords, s_mod):
        b, t, d = x.shape
        s_sh, s_sc, s_g = s_mod
        x_n = F.layer_norm(x, (d,)) * (1.0 + s_sc) + s_sh
        proj = self.to_qkv_mlp(x_n)
        q, k, v, g, u = torch.split(proj, (64, 64, 64, 128, 128), dim=-1)
        q = _ref_rope_nd_axes_dims(
            self.q_norm(q.view(b, t, self.heads, self.head_dim)).transpose(1, 2), coords, self.axes_dims
        )
        k = _ref_rope_nd_axes_dims(
            self.k_norm(k.view(b, t, self.heads, self.head_dim)).transpose(1, 2), coords, self.axes_dims
        )
        v = v.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        attn_out = _ref_sdpa(q, k, v).transpose(1, 2).reshape(b, t, d)
        mlp_out = F.silu(g) * u
        fused = self.to_out(torch.cat((attn_out, mlp_out), dim=-1))
        return x + fused * s_g


class ReferenceFlux2(nn.Module):
    def __init__(self):
        super().__init__()
        self.double_img_mod = nn.Linear(64, 384, bias=False)
        self.double_txt_mod = nn.Linear(64, 384, bias=False)
        self.single_mod = nn.Linear(64, 192, bias=False)
        self.final_mod = nn.Linear(64, 128, bias=False)
        self.double_blocks = nn.ModuleList([_RefFlux2DoubleBlock(), _RefFlux2DoubleBlock()])
        self.single_blocks = nn.ModuleList([_RefFlux2SingleBlock(), _RefFlux2SingleBlock()])
        self.proj_out = nn.Linear(64, 64, bias=False)

    def forward(self, img, txt, cond, coords):
        c = F.silu(cond)
        i_mod = tuple(t[:, None, :] for t in self.double_img_mod(c).chunk(6, dim=1))
        t_mod = tuple(t[:, None, :] for t in self.double_txt_mod(c).chunk(6, dim=1))
        s_mod = tuple(t[:, None, :] for t in self.single_mod(c).chunk(3, dim=1))
        f_sh, f_sc = tuple(t[:, None, :] for t in self.final_mod(c).chunk(2, dim=1))

        for blk in self.double_blocks:
            img, txt = blk(img, txt, coords, i_mod, t_mod)
        x_all = torch.cat((txt, img), dim=1)
        for blk in self.single_blocks:
            x_all = blk(x_all, coords, s_mod)
        img_out = x_all[:, 8:, :]
        img_out = F.layer_norm(img_out, (64,)) * (1.0 + f_sc) + f_sh
        return self.proj_out(img_out)


@pytest.mark.parametrize("device", DEVICES)
def test_paper_flux2_parity(device):
    tol = _tol(device)
    src, _, kwargs = load_recipe("flux2_tiny")
    plan = resolve(src, **kwargs)
    hndl_model = build(plan, device=device, initialization_seed=37)
    ref_model = ReferenceFlux2().to(device)

    pairs = [
        (hndl_model["double_img_mod"].weight, ref_model.double_img_mod.weight),
        (hndl_model["double_txt_mod"].weight, ref_model.double_txt_mod.weight),
        (hndl_model["single_mod"].weight, ref_model.single_mod.weight),
        (hndl_model["final_mod"].weight, ref_model.final_mod.weight),
        (hndl_model["proj_out"].weight, ref_model.proj_out.weight),
    ]
    for i, blk in enumerate(ref_model.double_blocks):
        pfx = f"double_{i}"
        pairs.extend([
            (hndl_model[f"{pfx}_img_q"].weight, blk.img_q.weight),
            (hndl_model[f"{pfx}_img_q_norm"].weight, blk.img_q_norm.weight),
            (hndl_model[f"{pfx}_img_k"].weight, blk.img_k.weight),
            (hndl_model[f"{pfx}_img_k_norm"].weight, blk.img_k_norm.weight),
            (hndl_model[f"{pfx}_img_v"].weight, blk.img_v.weight),
            (hndl_model[f"{pfx}_txt_q"].weight, blk.txt_q.weight),
            (hndl_model[f"{pfx}_txt_q_norm"].weight, blk.txt_q_norm.weight),
            (hndl_model[f"{pfx}_txt_k"].weight, blk.txt_k.weight),
            (hndl_model[f"{pfx}_txt_k_norm"].weight, blk.txt_k_norm.weight),
            (hndl_model[f"{pfx}_txt_v"].weight, blk.txt_v.weight),
            (hndl_model[f"{pfx}_txt_out"].weight, blk.txt_out.weight),
            (hndl_model[f"{pfx}_img_out"].weight, blk.img_out.weight),
            (hndl_model[f"{pfx}_txt_ffn"].gate.weight, blk.txt_gate.weight),
            (hndl_model[f"{pfx}_txt_ffn"].up.weight, blk.txt_up.weight),
            (hndl_model[f"{pfx}_txt_ffn"].down.weight, blk.txt_down.weight),
            (hndl_model[f"{pfx}_img_ffn"].gate.weight, blk.img_gate.weight),
            (hndl_model[f"{pfx}_img_ffn"].up.weight, blk.img_up.weight),
            (hndl_model[f"{pfx}_img_ffn"].down.weight, blk.img_down.weight),
        ])
    for i, blk in enumerate(ref_model.single_blocks):
        pfx = f"single_{i}"
        pairs.extend([
            (hndl_model[f"{pfx}_to_qkv_mlp"].weight, blk.to_qkv_mlp.weight),
            (hndl_model[f"{pfx}_q_norm"].weight, blk.q_norm.weight),
            (hndl_model[f"{pfx}_k_norm"].weight, blk.k_norm.weight),
            (hndl_model[f"{pfx}_to_out"].weight, blk.to_out.weight),
        ])
    assert len(pairs) == len(list(hndl_model.parameters())) == len(list(ref_model.parameters()))
    with torch.no_grad():
        for hp, rp in pairs:
            rp.copy_(hp)

    torch.manual_seed(104)
    img = torch.randn(2, 16, 64, device=device, requires_grad=True)
    txt = torch.randn(2, 8, 64, device=device, requires_grad=True)
    cond = torch.randn(2, 64, device=device, requires_grad=True)
    coords = torch.randn(2, 24, 4, device=device, requires_grad=True)

    img_r = img.detach().clone().requires_grad_(True)
    txt_r = txt.detach().clone().requires_grad_(True)
    cond_r = cond.detach().clone().requires_grad_(True)
    coords_r = coords.detach().clone().requires_grad_(True)

    out_h = hndl_model(img=img, txt=txt, cond=cond, coords=coords)["output"]
    out_r = ref_model(img_r, txt_r, cond_r, coords_r)
    torch.testing.assert_close(out_h, out_r, **tol)

    out_h.square().mean().backward()
    out_r.square().mean().backward()
    for t_h, t_r in ((img, img_r), (txt, txt_r), (cond, cond_r), (coords, coords_r)):
        torch.testing.assert_close(t_h.grad, t_r.grad, **tol)
    for hp, rp in pairs:
        assert hp.grad is not None and rp.grad is not None
        torch.testing.assert_close(hp.grad, rp.grad, **tol)

    _assert_prepared_export_and_standalone(
        plan, hndl_model, {"img": img, "txt": txt, "cond": cond, "coords": coords}, device
    )


# ---------------------------------------------------------------------------
# 5. Gemma 3n (google/gemma-3n-E4B-it / modeling_gemma3n.py)
# ---------------------------------------------------------------------------


class _RefGemma3nLayer(nn.Module):
    def __init__(self, *, share_kv: bool, window_size: int, sparse_ffn: bool):
        super().__init__()
        self.share_kv = share_kv
        self.window_size = window_size
        self.sparse_ffn = sparse_ffn
        # AltUp predict
        self.pred_router = nn.Linear(32, 4, bias=False)
        self.pred_coefs = nn.Linear(4, 16, bias=False)
        # LAuReL
        self.laurel_l = nn.Linear(32, 8, bias=False)
        self.laurel_r = nn.Linear(8, 32, bias=False)
        self.laurel_norm = _RefRMSNorm(32, eps=1e-6, zero_centered=True)
        # Attention
        self.attn_norm = _RefRMSNorm(32, eps=1e-6, zero_centered=True)
        self.q_proj = nn.Linear(32, 32, bias=False)
        self.q_norm = _RefRMSNorm(8, eps=1e-6, zero_centered=True)
        if not share_kv:
            self.k_proj = nn.Linear(32, 16, bias=False)
            self.k_norm = _RefRMSNorm(8, eps=1e-6, zero_centered=True)
            self.v_proj = nn.Linear(32, 16, bias=False)
        self.o_proj = nn.Linear(32, 32, bias=False)
        self.post_attn_norm = _RefRMSNorm(32, eps=1e-6, zero_centered=True)
        # FFN (Gaussian top-k sparse or dense GeGLU)
        self.ffn_norm = _RefRMSNorm(32, eps=1e-6, zero_centered=True)
        self.gate_proj = nn.Linear(32, 64, bias=False)
        self.up_proj = nn.Linear(32, 64, bias=False)
        self.down_proj = nn.Linear(64, 32, bias=False)
        self.post_ffn_norm = _RefRMSNorm(32, eps=1e-6, zero_centered=True)
        # AltUp correct + PLE
        self.corr_router = nn.Linear(32, 4, bias=False)
        self.corr_coefs = nn.Linear(4, 4, bias=False)
        self.corr_scale = nn.Parameter(torch.ones(1, 1, 32))
        self.ple_gate = nn.Linear(32, 16, bias=False)
        self.ple_out = nn.Linear(16, 32, bias=False)
        self.ple_norm = _RefRMSNorm(32, eps=1e-6, zero_centered=True)

    def forward(self, H: torch.Tensor, e_l: torch.Tensor, shared_kv=None):
        b, t, _, d = H.shape
        # AltUp Predict
        h_act = H[:, :, 0, :]
        m = torch.tanh(self.pred_router(F.rms_norm(h_act, (d,), None, 1e-6) * (1.0 / d)))
        c_p = self.pred_coefs(m).view(b, t, 4, 4)
        H_hat = H + torch.matmul(H.transpose(2, 3), c_p).transpose(2, 3)
        x = H_hat[:, :, 0, :]

        # LAuReL
        h_laurel = x + self.laurel_norm(self.laurel_r(self.laurel_l(x)))

        # Attention with QK-RMSNorm, unweighted V-norm, and cross-layer KV sharing
        xn = self.attn_norm(x)
        q = _ref_rope_1d(self.q_norm(self.q_proj(xn).view(b, t, 4, 8)).transpose(1, 2))
        if self.share_kv:
            k, v = shared_kv
        else:
            k = _ref_rope_1d(self.k_norm(self.k_proj(xn).view(b, t, 2, 8)).transpose(1, 2))
            v = F.rms_norm(self.v_proj(xn).view(b, t, 2, 8), (8,), None, 1e-6).transpose(1, 2)
        attn = self.o_proj(_ref_sdpa(q, k, v, causal=True, window_size=self.window_size).transpose(1, 2).reshape(b, t, d))
        u = h_laurel + self.post_attn_norm(attn)

        # FFN (Gaussian top-k sparse GeGLU on layers 0-1, dense GeGLU on layers 2-3)
        uf = self.ffn_norm(u)
        gate = self.gate_proj(uf)
        up = self.up_proj(uf)
        if self.sparse_ffn:
            z_p = 0.6744897501960817  # sqrt(2) * erfinv(2 * 0.75 - 1)
            mu = gate.mean(dim=-1, keepdim=True)
            std = torch.sqrt(((gate - mu) ** 2).mean(dim=-1, keepdim=True) + 1e-6)
            gate = F.relu(gate - (mu + z_p * std))
            self._last_sparsity = float((gate == 0).float().mean().item())
        y_act = u + self.post_ffn_norm(self.down_proj(F.gelu(gate, approximate="tanh") * up))

        # AltUp Correct + PLE
        delta = y_act - x
        m_c = torch.tanh(self.corr_router(F.rms_norm(y_act, (d,), None, 1e-6) * (1.0 / d)))
        coefs = self.corr_coefs(m_c) + 1.0
        H_upd = H_hat + coefs.unsqueeze(-1) * delta.unsqueeze(2)
        h0 = self.corr_scale * H_upd[:, :, 0, :]
        h0 = h0 + self.ple_norm(self.ple_out(F.gelu(self.ple_gate(h0), approximate="tanh") * e_l))
        H_new = torch.cat((h0.unsqueeze(2), H_upd[:, :, 1:, :]), dim=2)
        return H_new, (k, v)


class ReferenceGemma3n(nn.Module):
    def __init__(self):
        super().__init__()
        self.altup_in = nn.ModuleList([nn.Linear(32, 32, bias=False) for _ in range(3)])
        self.layers = nn.ModuleList([
            _RefGemma3nLayer(share_kv=False, window_size=4, sparse_ffn=True),
            _RefGemma3nLayer(share_kv=False, window_size=0, sparse_ffn=True),
            _RefGemma3nLayer(share_kv=True, window_size=4, sparse_ffn=False),
            _RefGemma3nLayer(share_kv=True, window_size=0, sparse_ffn=False),
        ])
        self.final_norm = _RefRMSNorm(32, eps=1e-6, zero_centered=True)
        self.out_proj = nn.Linear(32, 32, bias=False)

    def forward(self, x: torch.Tensor, ple: torch.Tensor) -> torch.Tensor:
        H = torch.stack((x, self.altup_in[0](x), self.altup_in[1](x), self.altup_in[2](x)), dim=2)
        H, kv_local = self.layers[0](H, ple[:, :, 0:16])
        H, kv_global = self.layers[1](H, ple[:, :, 16:32])
        H, _ = self.layers[2](H, ple[:, :, 32:48], shared_kv=kv_local)
        H, _ = self.layers[3](H, ple[:, :, 48:64], shared_kv=kv_global)
        return self.out_proj(self.final_norm(H.mean(dim=2)))


@pytest.mark.parametrize("device", DEVICES)
def test_paper_gemma3n_parity_and_sparsity_invariants(device):
    tol = _tol(device)
    src, _, kwargs = load_recipe("gemma3n_tiny")
    plan = resolve(src, **kwargs)
    hndl_model = build(plan, device=device, initialization_seed=43)
    ref_model = ReferenceGemma3n().to(device)

    pairs = [
        (hndl_model["altup_in_1"].weight, ref_model.altup_in[0].weight),
        (hndl_model["altup_in_2"].weight, ref_model.altup_in[1].weight),
        (hndl_model["altup_in_3"].weight, ref_model.altup_in[2].weight),
        (hndl_model["final_norm"].weight, ref_model.final_norm.weight),
        (hndl_model["out_proj"].weight, ref_model.out_proj.weight),
    ]
    for i, layer in enumerate(ref_model.layers):
        p = f"l{i}"
        pairs.extend([
            (hndl_model[f"{p}_pred_router"].weight, layer.pred_router.weight),
            (hndl_model[f"{p}_pred_pred_coefs"].weight, layer.pred_coefs.weight),
            (hndl_model[f"{p}_laurel_w_l"].weight, layer.laurel_l.weight),
            (hndl_model[f"{p}_laurel_w_r"].weight, layer.laurel_r.weight),
            (hndl_model[f"{p}_laurel_norm"].weight, layer.laurel_norm.weight),
            (hndl_model[f"{p}_attn_norm"].weight, layer.attn_norm.weight),
            (hndl_model[f"{p}_q"].weight, layer.q_proj.weight),
            (hndl_model[f"{p}_q_norm"].weight, layer.q_norm.weight),
            (hndl_model[f"{p}_o"].weight, layer.o_proj.weight),
            (hndl_model[f"{p}_post_attn_norm"].weight, layer.post_attn_norm.weight),
            (hndl_model[f"{p}_ffn_ffn_norm"].weight, layer.ffn_norm.weight),
            (hndl_model[f"{p}_ffn_gate_proj"].weight, layer.gate_proj.weight),
            (hndl_model[f"{p}_ffn_up_proj"].weight, layer.up_proj.weight),
            (hndl_model[f"{p}_ffn_down_proj"].weight, layer.down_proj.weight),
            (hndl_model[f"{p}_ffn_post_ffn_norm"].weight, layer.post_ffn_norm.weight),
            (hndl_model[f"{p}_corr_corr_router"].weight, layer.corr_router.weight),
            (hndl_model[f"{p}_corr_corr_coefs"].weight, layer.corr_coefs.weight),
            (hndl_model[f"{p}_corr_corr_scale"].gamma, layer.corr_scale),
            (hndl_model[f"{p}_corr_ple_gate"].weight, layer.ple_gate.weight),
            (hndl_model[f"{p}_corr_ple_out"].weight, layer.ple_out.weight),
            (hndl_model[f"{p}_corr_ple_norm"].weight, layer.ple_norm.weight),
        ])
        if not layer.share_kv:
            pairs.extend([
                (hndl_model[f"{p}_k"].weight, layer.k_proj.weight),
                (hndl_model[f"{p}_k_norm"].weight, layer.k_norm.weight),
                (hndl_model[f"{p}_v"].weight, layer.v_proj.weight),
            ])
    assert len(pairs) == len(list(hndl_model.parameters())) == len(list(ref_model.parameters()))
    with torch.no_grad():
        for hp, rp in pairs:
            rp.copy_(hp)

    torch.manual_seed(105)
    x = torch.randn(2, 8, 32, device=device, requires_grad=True)
    ple = torch.randn(2, 8, 64, device=device, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    ple_ref = ple.detach().clone().requires_grad_(True)

    out_h = hndl_model(x=x, ple=ple)["output"]
    out_r = ref_model(x_ref, ple_ref)
    torch.testing.assert_close(out_h, out_r, **tol)

    # Confirm Gaussian top-k genuinely induces substantial sparsity on early layers (~75% target)
    assert 0.5 < ref_model.layers[0]._last_sparsity < 0.95
    assert 0.5 < ref_model.layers[1]._last_sparsity < 0.95

    out_h.square().mean().backward()
    out_r.square().mean().backward()
    torch.testing.assert_close(x.grad, x_ref.grad, **tol)
    torch.testing.assert_close(ple.grad, ple_ref.grad, **tol)
    for hp, rp in pairs:
        assert hp.grad is not None and rp.grad is not None
        torch.testing.assert_close(hp.grad, rp.grad, **tol)

    _assert_prepared_export_and_standalone(plan, hndl_model, {"x": x, "ple": ple}, device)
