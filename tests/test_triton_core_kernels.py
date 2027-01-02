"""Exhaustive training parity, composability, and fallback tests for built-in Triton core kernels."""

from __future__ import annotations

import copy
from unittest import mock

import pytest
import torch
from torch import nn

import hndl
from hndl.inference import InferenceCache
from hndl.kernels._triton_core import (
    TRITON_CORE_AVAILABLE,
    _fused_adaln_zero_mod_fwd_op,
    _fused_residual_rms_norm_fwd_op,
    _fused_rms_norm_fwd_op,
    _fused_rope_fwd_op,
    _fused_swiglu_act_fwd_op,
    fused_adaln_zero_mod,
    fused_residual_rms_norm,
    fused_rms_norm,
    fused_rope,
    fused_swiglu_act,
    prepare_fused_core_kernels,
)
from hndl.operators.adaln_zero import AdaLNZero, _reference as adaln_ref
from hndl.operators.rms_norm import RMSNorm, _reference as rms_norm_ref
from hndl.operators.rope import RoPE, _reference as rope_ref
from hndl.operators.swiglu import SwiGLU, _reference as swiglu_ref
from hndl.operators.transformer_block import TransformerBlock, _reference as tblock_ref
from hndl.torch import build, network

CUDA_TRITON = pytest.mark.skipif(
    not (torch.cuda.is_available() and TRITON_CORE_AVAILABLE),
    reason="CUDA + Triton required",
)

DTYPE_TOLS = {
    torch.float32: (1e-4, 1e-4, 2e-4, 2e-4),
    torch.float16: (5e-3, 5e-3, 1.5e-2, 1.5e-2),
    torch.bfloat16: (2e-2, 2e-2, 3e-2, 3e-2),
}


def _randomize_non_linear_params(module: nn.Module, seed: int = 123) -> None:
    """Randomize unit/zero-initialized norm and AdaLN weights so gradients are non-trivial."""
    gen = torch.Generator(device=next(module.parameters()).device) if list(module.parameters()) else None
    if gen is not None:
        gen.manual_seed(seed)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if any(k in name for k in ("norm", "weight", "modulation", "bias")) and param.ndim == 1:
                param.copy_(torch.randn(param.shape, generator=gen, device=param.device, dtype=param.dtype) * 0.3 + 0.5)
            elif "modulation.weight" in name:
                param.copy_(torch.randn(param.shape, generator=gen, device=param.device, dtype=param.dtype) * 0.15)


# ---------------------------------------------------------------------------
# 1. torch.library.opcheck compliance for all 5 custom ops
# ---------------------------------------------------------------------------


@CUDA_TRITON
def test_opcheck_all_five_custom_ops():
    torch.manual_seed(0)
    dev = "cuda"

    x = torch.randn(4, 17, 63, device=dev, dtype=torch.float32, requires_grad=True)
    w = torch.randn(63, device=dev, dtype=torch.float32, requires_grad=True)
    torch.library.opcheck(_fused_rms_norm_fwd_op, (x, w, 1e-6, False))
    torch.library.opcheck(_fused_rms_norm_fwd_op, (x, w, 1e-6, True))
    torch.library.opcheck(_fused_rms_norm_fwd_op, (x, None, 1e-6, False))

    r = torch.randn_like(x, requires_grad=True)
    torch.library.opcheck(_fused_residual_rms_norm_fwd_op, (x, r, w, 1e-6, False))
    torch.library.opcheck(_fused_residual_rms_norm_fwd_op, (x, r, w, 1e-6, True))
    torch.library.opcheck(_fused_residual_rms_norm_fwd_op, (x, r, None, 1e-6, False))

    g = torch.randn(4, 17, 130, device=dev, dtype=torch.float32, requires_grad=True)
    u = torch.randn_like(g, requires_grad=True)
    torch.library.opcheck(_fused_swiglu_act_fwd_op, (g, u))

    xq = torch.randn(2, 6, 17, 64, device=dev, dtype=torch.float32, requires_grad=True)
    ang = torch.randn(1, 1, 17, 32, device=dev, dtype=torch.float32)
    cos = torch.cat((ang.cos(), ang.cos()), dim=-1)
    sin = torch.cat((ang.sin(), ang.sin()), dim=-1)
    torch.library.opcheck(_fused_rope_fwd_op, (xq, cos, sin, False))
    xq_bthd = torch.randn(2, 17, 6, 64, device=dev, dtype=torch.float32, requires_grad=True)
    torch.library.opcheck(_fused_rope_fwd_op, (xq_bthd, cos, sin, True))

    xa = torch.randn(3, 19, 63, device=dev, dtype=torch.float32, requires_grad=True)
    sh2 = torch.randn(3, 63, device=dev, dtype=torch.float32, requires_grad=True)
    sc2 = torch.randn(3, 63, device=dev, dtype=torch.float32, requires_grad=True)
    torch.library.opcheck(_fused_adaln_zero_mod_fwd_op, (xa, sh2, sc2, 1e-6))
    sh3 = torch.randn(3, 19, 63, device=dev, dtype=torch.float32, requires_grad=True)
    sc3 = torch.randn(3, 19, 63, device=dev, dtype=torch.float32, requires_grad=True)
    torch.library.opcheck(_fused_adaln_zero_mod_fwd_op, (xa, sh3, sc3, 1e-6))


# ---------------------------------------------------------------------------
# 2. Standalone kernel forward + backward gradient parity across dtypes & shapes
# ---------------------------------------------------------------------------


@CUDA_TRITON
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("dim", [63, 128, 768, 2048, 4096])
@pytest.mark.parametrize("affine,zero_centered", [(True, False), (True, True), (False, False)])
def test_fused_rms_norm_parity_fwd_bwd(dtype, dim, affine, zero_centered):
    torch.manual_seed(11)
    rtol_f, atol_f, rtol_b, atol_b = DTYPE_TOLS[dtype]
    mod = RMSNorm(eps=1e-6, affine=affine, D=dim, zero_centered=zero_centered).to(device="cuda", dtype=dtype)
    if affine:
        with torch.no_grad():
            mod.weight.normal_(0.0, 0.5)
    ref_fn = rms_norm_ref(mod)

    x_ref = torch.randn(3, 19, dim, device="cuda", dtype=dtype, requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_()
    w_tri = mod.weight.detach().clone().requires_grad_() if affine else None

    y_ref = ref_fn(x_ref)
    y_tri = fused_rms_norm(x_tri, w_tri, eps=mod.eps, zero_centered=zero_centered)
    torch.testing.assert_close(y_tri, y_ref, rtol=rtol_f, atol=atol_f)

    grad_out = torch.randn_like(y_ref) * 0.25
    (y_ref * grad_out).sum().backward()
    (y_tri * grad_out).sum().backward()
    torch.testing.assert_close(x_tri.grad, x_ref.grad, rtol=rtol_b, atol=atol_b)
    if affine:
        torch.testing.assert_close(w_tri.grad, mod.weight.grad, rtol=rtol_b, atol=atol_b)


@CUDA_TRITON
def test_fused_rms_norm_tiled_large_dim_and_fp16_no_overflow():
    torch.manual_seed(12)
    # Tiled path: D > 8192
    dim = 10000
    mod = RMSNorm(eps=1e-5, affine=True, D=dim, zero_centered=True).to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        mod.weight.normal_(0.0, 0.2)
    ref_fn = rms_norm_ref(mod)
    x_ref = torch.randn(2, 7, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_()
    w_tri = mod.weight.detach().clone().requires_grad_()
    y_ref = ref_fn(x_ref)
    y_tri = fused_rms_norm(x_tri, w_tri, eps=mod.eps, zero_centered=True)
    torch.testing.assert_close(y_tri, y_ref, rtol=2e-2, atol=2e-2)
    g = torch.randn_like(y_ref) * 0.1
    (y_ref * g).sum().backward()
    (y_tri * g).sum().backward()
    torch.testing.assert_close(x_tri.grad, x_ref.grad, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(w_tri.grad, mod.weight.grad, rtol=3e-2, atol=3e-2)

    # fp16 large magnitude: x^2 = 90000 > fp16 max 65504 -> must stay finite via fp32 accumulation
    x_big = torch.full((2, 63), 300.0, device="cuda", dtype=torch.float16, requires_grad=True)
    y_big = fused_rms_norm(x_big, None, eps=1e-6)
    assert y_big.isfinite().all()
    torch.testing.assert_close(y_big.float(), torch.ones(2, 63, device="cuda"), atol=1e-2, rtol=1e-2)
    y_big.sum().backward()
    assert x_big.grad.isfinite().all()


@CUDA_TRITON
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("dim", [63, 128, 768, 2048, 4096])
@pytest.mark.parametrize("zero_centered", [False, True])
@pytest.mark.parametrize("loss_mode", ["both", "norm_only", "residual_only"])
def test_fused_residual_rms_norm_parity_fwd_bwd(dtype, dim, zero_centered, loss_mode):
    torch.manual_seed(21)
    rtol_f, atol_f, rtol_b, atol_b = DTYPE_TOLS[dtype]
    mod = RMSNorm(eps=1e-6, affine=True, D=dim, zero_centered=zero_centered).to(device="cuda", dtype=dtype)
    with torch.no_grad():
        mod.weight.normal_(0.0, 0.5)
    ref_fn = rms_norm_ref(mod)

    x_ref = torch.randn(3, 17, dim, device="cuda", dtype=dtype, requires_grad=True)
    r_ref = torch.randn(3, 17, dim, device="cuda", dtype=dtype, requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_()
    r_tri = r_ref.detach().clone().requires_grad_()
    w_tri = mod.weight.detach().clone().requires_grad_()

    h_ref = x_ref + r_ref
    y_ref = ref_fn(h_ref)
    y_tri, h_tri = fused_residual_rms_norm(x_tri, r_tri, w_tri, eps=mod.eps, zero_centered=zero_centered)

    torch.testing.assert_close(h_tri, h_ref, rtol=rtol_f, atol=atol_f)
    torch.testing.assert_close(y_tri, y_ref, rtol=rtol_f, atol=atol_f)

    gy = torch.randn_like(y_ref) * 0.25
    gh = torch.randn_like(h_ref) * 0.25
    if loss_mode == "both":
        ((y_ref * gy).sum() + (h_ref * gh).sum()).backward()
        ((y_tri * gy).sum() + (h_tri * gh).sum()).backward()
    elif loss_mode == "norm_only":
        (y_ref * gy).sum().backward()
        (y_tri * gy).sum().backward()
    else:
        (h_ref * gh).sum().backward()
        (h_tri * gh).sum().backward()

    torch.testing.assert_close(x_tri.grad, x_ref.grad, rtol=rtol_b, atol=atol_b)
    torch.testing.assert_close(r_tri.grad, r_ref.grad, rtol=rtol_b, atol=atol_b)
    if loss_mode == "residual_only":
        assert w_tri.grad is None and mod.weight.grad is None
    else:
        torch.testing.assert_close(w_tri.grad, mod.weight.grad, rtol=rtol_b, atol=atol_b)


@CUDA_TRITON
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("dim", [63, 128, 768, 2048, 4096])
@pytest.mark.parametrize("strided_chunk", [False, True])
def test_fused_swiglu_act_parity_fwd_bwd(dtype, dim, strided_chunk):
    torch.manual_seed(31)
    rtol_f, atol_f, rtol_b, atol_b = DTYPE_TOLS[dtype]
    if strided_chunk:
        base_ref = torch.randn(3, 17, 2 * dim, device="cuda", dtype=dtype, requires_grad=True)
        base_tri = base_ref.detach().clone().requires_grad_()
        g_ref, u_ref = base_ref.chunk(2, dim=-1)
        g_tri, u_tri = base_tri.chunk(2, dim=-1)
    else:
        g_ref = torch.randn(3, 17, dim, device="cuda", dtype=dtype, requires_grad=True)
        u_ref = torch.randn(3, 17, dim, device="cuda", dtype=dtype, requires_grad=True)
        g_tri = g_ref.detach().clone().requires_grad_()
        u_tri = u_ref.detach().clone().requires_grad_()

    y_ref = torch.nn.functional.silu(g_ref) * u_ref
    y_tri = fused_swiglu_act(g_tri, u_tri)
    torch.testing.assert_close(y_tri, y_ref, rtol=rtol_f, atol=atol_f)

    grad_out = torch.randn_like(y_ref) * 0.25
    (y_ref * grad_out).sum().backward()
    (y_tri * grad_out).sum().backward()
    if strided_chunk:
        torch.testing.assert_close(base_tri.grad, base_ref.grad, rtol=rtol_b, atol=atol_b)
    else:
        torch.testing.assert_close(g_tri.grad, g_ref.grad, rtol=rtol_b, atol=atol_b)
        torch.testing.assert_close(u_tri.grad, u_ref.grad, rtol=rtol_b, atol=atol_b)


@CUDA_TRITON
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("heads,t_len,head_dim,partial", [
    (1, 1, 64, 1.0),
    (3, 7, 62, 1.0),
    (12, 33, 64, 1.0),
    (4, 130, 128, 0.5),
    (8, 19, 96, 0.25),
])
@pytest.mark.parametrize("non_contiguous", [False, True])
def test_fused_rope_parity_fwd_bwd(dtype, heads, t_len, head_dim, partial, non_contiguous):
    torch.manual_seed(41)
    rtol_f, atol_f, rtol_b, atol_b = DTYPE_TOLS[dtype]
    mod = RoPE(heads=heads, partial_rotary_factor=partial).to("cuda")
    ref_fn = rope_ref(mod)

    if non_contiguous:
        base_ref = torch.randn(2, t_len, heads, head_dim, device="cuda", dtype=dtype, requires_grad=True)
        base_tri = base_ref.detach().clone().requires_grad_()
        x_ref = base_ref.transpose(1, 2)
        x_tri = base_tri.transpose(1, 2)
    else:
        x_ref = torch.randn(2, heads, t_len, head_dim, device="cuda", dtype=dtype, requires_grad=True)
        x_tri = x_ref.detach().clone().requires_grad_()

    rdim = int(head_dim * partial + 1e-9)
    cos, sin = mod._tables_4d(t_len, rdim, x_ref.device, dtype)

    y_ref = ref_fn(x_ref)
    y_tri = fused_rope(x_tri, cos, sin, is_bthd=False)
    torch.testing.assert_close(y_tri, y_ref, rtol=rtol_f, atol=atol_f)

    grad_out = torch.randn_like(y_ref) * 0.25
    (y_ref * grad_out).sum().backward()
    (y_tri * grad_out).sum().backward()
    if non_contiguous:
        torch.testing.assert_close(base_tri.grad, base_ref.grad, rtol=rtol_b, atol=atol_b)
    else:
        torch.testing.assert_close(x_tri.grad, x_ref.grad, rtol=rtol_b, atol=atol_b)


@CUDA_TRITON
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("dim", [63, 128, 768, 2048, 4096])
@pytest.mark.parametrize("per_token", [False, True])
def test_fused_adaln_zero_mod_parity_fwd_bwd(dtype, dim, per_token):
    torch.manual_seed(51)
    rtol_f, atol_f, rtol_b, atol_b = DTYPE_TOLS[dtype]
    b, t = 3, 33
    x_ref = torch.randn(b, t, dim, device="cuda", dtype=dtype, requires_grad=True)
    mod_shape = (b, t, 2 * dim) if per_token else (b, 2 * dim)
    p_ref = (torch.randn(*mod_shape, device="cuda", dtype=dtype) * 0.3).requires_grad_()
    x_tri = x_ref.detach().clone().requires_grad_()
    p_tri = p_ref.detach().clone().requires_grad_()

    sh_ref, sc_ref = p_ref.chunk(2, dim=-1)
    sh_tri, sc_tri = p_tri.chunk(2, dim=-1)

    normed = torch.nn.functional.layer_norm(x_ref, (dim,), eps=1e-6)
    if not per_token:
        y_ref = (1.0 + sc_ref.unsqueeze(1)) * normed + sh_ref.unsqueeze(1)
    else:
        y_ref = (1.0 + sc_ref) * normed + sh_ref
    y_tri = fused_adaln_zero_mod(x_tri, sh_tri, sc_tri, eps=1e-6)
    torch.testing.assert_close(y_tri, y_ref, rtol=rtol_f, atol=atol_f)

    grad_out = torch.randn_like(y_ref) * 0.2
    (y_ref * grad_out).sum().backward()
    (y_tri * grad_out).sum().backward()
    torch.testing.assert_close(x_tri.grad, x_ref.grad, rtol=rtol_b, atol=atol_b)
    torch.testing.assert_close(p_tri.grad, p_ref.grad, rtol=rtol_b, atol=atol_b)


# ---------------------------------------------------------------------------
# 3. Full HNDL operator module integration vs exact `_reference` oracle
# ---------------------------------------------------------------------------


@CUDA_TRITON
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_operator_modules_match_exact_reference_oracle(dtype):
    torch.manual_seed(61)
    rtol_f, atol_f, rtol_b, atol_b = DTYPE_TOLS[dtype]

    # 3a. RMSNorm
    for affine, zc in [(True, False), (True, True), (False, False)]:
        mod = RMSNorm(eps=1e-6, affine=affine, D=63, zero_centered=zc).to(device="cuda", dtype=dtype)
        if affine:
            with torch.no_grad():
                mod.weight.normal_(0.0, 0.5)
        mod_ref = copy.deepcopy(mod)
        prepare_fused_core_kernels(mod, backend="triton")
        x_r = torch.randn(3, 17, 63, device="cuda", dtype=dtype, requires_grad=True)
        x_t = x_r.detach().clone().requires_grad_()
        yr = rms_norm_ref(mod_ref)(x_r)
        yt = mod(x_t)
        assert mod._hndl_fused_kernel_backend == "triton"
        torch.testing.assert_close(yt, yr, rtol=rtol_f, atol=atol_f)
        g = torch.randn_like(yr) * 0.25
        (yr * g).sum().backward()
        (yt * g).sum().backward()
        torch.testing.assert_close(x_t.grad, x_r.grad, rtol=rtol_b, atol=atol_b)
        if affine:
            torch.testing.assert_close(mod.weight.grad, mod_ref.weight.grad, rtol=rtol_b, atol=atol_b)

    # 3b. SwiGLU (unpacked and packed)
    for bias in (False, True):
        mod = SwiGLU(hidden=130, bias=bias, D=63).to(device="cuda", dtype=dtype)
        mod_ref = copy.deepcopy(mod)
        prepare_fused_core_kernels(mod, backend="triton")
        x_r = torch.randn(3, 17, 63, device="cuda", dtype=dtype, requires_grad=True)
        x_t = x_r.detach().clone().requires_grad_()
        yr = swiglu_ref(mod_ref)(x_r)
        yt = mod(x_t)
        assert mod._hndl_fused_kernel_backend == "triton"
        torch.testing.assert_close(yt, yr, rtol=rtol_f, atol=atol_f)
        g = torch.randn_like(yr) * 0.25
        (yr * g).sum().backward()
        (yt * g).sum().backward()
        torch.testing.assert_close(x_t.grad, x_r.grad, rtol=rtol_b, atol=atol_b)
        for (_, pt), (_, pr) in zip(mod.named_parameters(), mod_ref.named_parameters()):
            torch.testing.assert_close(pt.grad, pr.grad, rtol=rtol_b, atol=atol_b)

    # 3c. RoPE (rank-3, rank-4, partial, skip_prefix, 2D spatial, 3D grid, axes_dims)
    for kw, shape in [
        ({"heads": 4}, (2, 17, 64)),
        ({"heads": 4, "partial_rotary_factor": 0.5, "skip_prefix": 3}, (2, 17, 64)),
        ({"heads": 6, "spatial_shape": (4, 4)}, (2, 6, 16, 32)),
        ({"heads": 2, "grid_shape": (2, 2, 2), "axes_dims": (2, 6, 4)}, (2, 8, 24)),
    ]:
        mod = RoPE(**kw).to("cuda")
        mod_ref = copy.deepcopy(mod)
        prepare_fused_core_kernels(mod, backend="triton")
        x_r = torch.randn(*shape, device="cuda", dtype=dtype, requires_grad=True)
        x_t = x_r.detach().clone().requires_grad_()
        yr = rope_ref(mod_ref)(x_r)
        yt = mod(x_t)
        assert mod._hndl_fused_kernel_backend == "triton"
        torch.testing.assert_close(yt, yr, rtol=rtol_f, atol=atol_f)
        g = torch.randn_like(yr) * 0.25
        (yr * g).sum().backward()
        (yt * g).sum().backward()
        torch.testing.assert_close(x_t.grad, x_r.grad, rtol=rtol_b, atol=atol_b)

    # 3d. AdaLNZero (global + per-token, gate=True/False)
    for gate_enabled in (True, False):
        for cond_shape in ((3, 32), (3, 17, 32)):
            mod = AdaLNZero(eps=1e-6, gate=gate_enabled, D=63, D_cond=32).to(device="cuda", dtype=dtype)
            with torch.no_grad():
                mod.modulation.weight.normal_(0.0, 0.15)
                mod.modulation.bias.normal_(0.0, 0.15)
            mod_ref = copy.deepcopy(mod)
            prepare_fused_core_kernels(mod, backend="triton")
            x_r = torch.randn(3, 17, 63, device="cuda", dtype=dtype, requires_grad=True)
            c_r = torch.randn(*cond_shape, device="cuda", dtype=dtype, requires_grad=True)
            x_t = x_r.detach().clone().requires_grad_()
            c_t = c_r.detach().clone().requires_grad_()
            out_r = adaln_ref(mod_ref)(x_r, c_r)
            out_t = mod(x_t, c_t)
            assert mod._hndl_fused_kernel_backend == "triton"
            if gate_enabled:
                yr, gr = out_r
                yt, gt = out_t
                torch.testing.assert_close(yt, yr, rtol=rtol_f, atol=atol_f)
                torch.testing.assert_close(gt, gr, rtol=rtol_f, atol=atol_f)
                loss_r = (yr * gt.detach()).sum() + (gr * 0.1).sum()
                loss_t = (yt * gt.detach()).sum() + (gt * 0.1).sum()
            else:
                torch.testing.assert_close(out_t, out_r, rtol=rtol_f, atol=atol_f)
                w_loss = torch.randn_like(out_r) * 0.25
                loss_r = (out_r * w_loss).sum()
                loss_t = (out_t * w_loss).sum()
            loss_r.backward()
            loss_t.backward()
            # AdaLNZero._reference computes LayerNorm in raw input dtype (no fp32 promotion),
            # whereas AdaLNZero.forward (F.layer_norm) and Triton accumulate LayerNorm stats in fp32.
            mod_ref_rtol = 6e-2 if dtype == torch.bfloat16 else rtol_b
            mod_ref_atol = 6e-2 if dtype == torch.bfloat16 else atol_b
            torch.testing.assert_close(x_t.grad, x_r.grad, rtol=mod_ref_rtol, atol=mod_ref_atol)
            torch.testing.assert_close(c_t.grad, c_r.grad, rtol=mod_ref_rtol, atol=mod_ref_atol)
            torch.testing.assert_close(mod.modulation.weight.grad, mod_ref.modulation.weight.grad, rtol=mod_ref_rtol, atol=mod_ref_atol)
            torch.testing.assert_close(mod.modulation.bias.grad, mod_ref.modulation.bias.grad, rtol=mod_ref_rtol, atol=mod_ref_atol)

    # 3e. TransformerBlock (pre-norm, post-norm, zero_centered)
    for post_norm, zc in [(False, False), (False, True), (True, False)]:
        mod = TransformerBlock(
            heads=4, mlp_ratio=2, activation="silu", norm="rms_norm", causal=True,
            dropout=0.0, layer_scale=False, layer_scale_init=1e-5, eps=1e-6, D=64,
            ffn_kind="swiglu", hidden=128, rope=True, kv_heads=2, bias=False,
            zero_centered=zc, post_norm=post_norm,
        ).to(device="cuda", dtype=dtype)
        with torch.no_grad():
            mod.norm1.weight.normal_(0.0, 0.3)
            mod.norm2.weight.normal_(0.0, 0.3)
        mod_ref = copy.deepcopy(mod)
        prepare_fused_core_kernels(mod, backend="triton")
        x_r = torch.randn(2, 17, 64, device="cuda", dtype=dtype, requires_grad=True)
        x_t = x_r.detach().clone().requires_grad_()
        yr = tblock_ref(mod_ref)(x_r)
        yt = mod(x_t)
        assert mod._hndl_fused_kernel_backend == "triton"
        assert mod.ffn._hndl_fused_kernel_backend == "triton"
        torch.testing.assert_close(yt, yr, rtol=rtol_f * 2, atol=atol_f * 2)
        g = torch.randn_like(yr) * 0.2
        (yr * g).sum().backward()
        (yt * g).sum().backward()
        torch.testing.assert_close(x_t.grad, x_r.grad, rtol=rtol_b * 2, atol=atol_b * 2)
        for (pn, pt), (_, pr) in zip(mod.named_parameters(), mod_ref.named_parameters()):
            torch.testing.assert_close(pt.grad, pr.grad, rtol=rtol_b * 2, atol=atol_b * 2, msg=f"param {pn}")


# ---------------------------------------------------------------------------
# 4. model.prepare(fused_kernels=...), InferenceCache, multi-step AdamW
# ---------------------------------------------------------------------------


@CUDA_TRITON
def test_prepare_fused_kernels_multistep_adamw_and_copy():
    torch.manual_seed(71)
    src = """
    for _ in range(2):
        transformer_block(4, norm="rms_norm", ffn_kind="swiglu", hidden=128, causal=True, rope=True, kv_heads=2, bias=False)
    rms_norm()
    """
    m_ref = network(src, input_shape=("B", 17, 64), output_shape=("B", 17, 64),
                    device="cuda", dtype="float32", initialization_seed=9)
    with torch.no_grad():
        for pn, p in m_ref.named_parameters():
            if "norm" in pn:
                p.normal_(1.0, 0.2)
    m_fused_src = copy.deepcopy(m_ref)
    prep = m_fused_src.prepare(fused_kernels="auto")
    assert prep._fused_kernels == "auto"

    # Copy & deepcopy preserve fused_kernels setting
    prep_copy = copy.copy(prep)
    prep_deep = copy.deepcopy(prep)
    assert prep_copy._fused_kernels == "auto"
    assert prep_deep._fused_kernels == "auto"

    opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=1e-3)
    opt_tri = torch.optim.AdamW(prep.parameters(), lr=1e-3)

    for step in range(3):
        x = torch.randn(2, 17, 64, device="cuda")
        target = torch.randn(2, 17, 64, device="cuda")
        opt_ref.zero_grad()
        opt_tri.zero_grad()
        yr = m_ref(x)
        yt = prep(x)
        torch.testing.assert_close(yt, yr, rtol=2e-4, atol=2e-4)
        ((yr - target) ** 2).mean().backward()
        ((yt - target) ** 2).mean().backward()
        opt_ref.step()
        opt_tri.step()

    for (pn, pr), (_, pt) in zip(m_ref.named_parameters(), prep.named_parameters()):
        torch.testing.assert_close(pt, pr, rtol=5e-4, atol=5e-4, msg=f"step drift on {pn}")


@CUDA_TRITON
def test_rope_and_transformer_block_incremental_cache_parity():
    torch.manual_seed(72)
    m_ref = network("rope(4)", input_shape=("B", 16, 64), output_shape=("B", 16, 64),
                    device="cuda", dtype="bfloat16").eval()
    m_tri = copy.deepcopy(m_ref)
    prepare_fused_core_kernels(m_tri, backend="triton")
    x = torch.randn(2, 16, 64, device="cuda", dtype=torch.bfloat16)
    cache = InferenceCache(max_seq_len=16)
    with torch.no_grad():
        expected = m_ref(x)
        chunks = [
            m_tri(x[:, :5], cache=cache),
            m_tri(x[:, 5:6], cache=cache),
            m_tri(x[:, 6:], cache=cache),
        ]
    torch.testing.assert_close(torch.cat(chunks, dim=1), expected, rtol=1e-2, atol=1e-2)


# ---------------------------------------------------------------------------
# 5. torch.compile(fullgraph=True), torch.export, checkpointing, CUDA graphs, zero-sync
# ---------------------------------------------------------------------------


@CUDA_TRITON
def test_torch_compile_fullgraph_training_all_ops():
    torch.manual_seed(81)
    src = """
    x = rope(x, 4)
    x = transformer_block(x, 4, norm="rms_norm", ffn_kind="swiglu", hidden=128, causal=True, rope=True, kv_heads=2, bias=False)
    normed, gate = adaln_zero(x, cond)
    x = add(x, mul(normed, gate))
    rms_norm(x)
    """
    m_ref = network(
        src,
        input_shape={"x": ("B", 17, 64), "cond": ("B", 32)},
        output_shape=("B", 17, 64),
        device="cuda",
        dtype="bfloat16",
        initialization_seed=3,
    )
    _randomize_non_linear_params(m_ref, seed=3)
    m_tri = copy.deepcopy(m_ref)
    prepare_fused_core_kernels(m_tri, backend="triton")
    m_compiled = torch.compile(m_tri, fullgraph=True)

    x_r = torch.randn(3, 17, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    c_r = torch.randn(3, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_c = x_r.detach().clone().requires_grad_()
    c_c = c_r.detach().clone().requires_grad_()

    yr = m_ref(x=x_r, cond=c_r)
    yc = m_compiled(x=x_c, cond=c_c)
    torch.testing.assert_close(yc, yr, rtol=3e-2, atol=3e-2)

    g = torch.randn_like(yr) * 0.2
    (yr * g).sum().backward()
    (yc * g).sum().backward()
    torch.testing.assert_close(x_c.grad, x_r.grad, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(c_c.grad, c_r.grad, rtol=5e-2, atol=5e-2)


@CUDA_TRITON
def test_torch_export_activation_checkpointing_and_cuda_graph():
    torch.manual_seed(82)
    src = """
    x = rope(x, 4)
    x = transformer_block(x, 4, norm="rms_norm", ffn_kind="swiglu", hidden=128, causal=True, rope=True, bias=False)
    normed, gate = adaln_zero(x, cond)
    rms_norm(add(x, mul(normed, gate)))
    """
    plan = hndl.resolve(
        src,
        input_shape={"x": ("B", 16, 64), "cond": ("B", 32)},
        output_shape=("B", 16, 64),
        dtype="bfloat16",
    )

    # Activation checkpointing training parity
    m_ckpt = build(plan, device="cuda", checkpoint=True, initialization_seed=5)
    _randomize_non_linear_params(m_ckpt, seed=5)
    m_ref = build(plan, device="cuda", checkpoint=False, initialization_seed=5)
    m_ref.load_state_dict(m_ckpt.state_dict())
    prepare_fused_core_kernels(m_ckpt, backend="triton")

    x_r = torch.randn(2, 16, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    c_r = torch.randn(2, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x_c = x_r.detach().clone().requires_grad_()
    c_c = c_r.detach().clone().requires_grad_()
    yr = m_ref(x=x_r, cond=c_r)["output"]
    yc = m_ckpt(x=x_c, cond=c_c)["output"]
    torch.testing.assert_close(yc, yr, rtol=3e-2, atol=3e-2)
    g = torch.randn_like(yr) * 0.2
    (yr * g).sum().backward()
    (yc * g).sum().backward()
    torch.testing.assert_close(x_c.grad, x_r.grad, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(c_c.grad, c_r.grad, rtol=5e-2, atol=5e-2)

    # CUDA Graph capture & replay
    m_eval = copy.deepcopy(m_ref).eval()
    prep_cg = m_eval.prepare(backend="cuda_graph", fused_kernels="triton")
    xe = torch.randn(2, 16, 64, device="cuda", dtype=torch.bfloat16)
    ce = torch.randn(2, 32, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        y_expected = m_ref.eval()(x=xe, cond=ce)["output"]
        y_cg1 = prep_cg(x=xe, cond=ce)["output"]
        y_cg2 = prep_cg(x=xe, cond=ce)["output"]
    assert prep_cg.cache_info["graphs"] == 1
    torch.testing.assert_close(y_cg1, y_expected, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(y_cg2, y_expected, rtol=3e-2, atol=3e-2)

    # torch.export.export on standalone wrapper using all 5 custom ops
    class AllFiveExportModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.w1 = nn.Parameter(torch.ones(64, device="cuda", dtype=torch.bfloat16))
            self.w2 = nn.Parameter(torch.ones(64, device="cuda", dtype=torch.bfloat16))
            ang = torch.randn(1, 1, 16, 8, device="cuda", dtype=torch.bfloat16)
            self.register_buffer("cos", torch.cat((ang.cos(), ang.cos()), dim=-1))
            self.register_buffer("sin", torch.cat((ang.sin(), ang.sin()), dim=-1))

        def forward(self, x, r, sh, sc):
            y1 = fused_rms_norm(x, self.w1, 1e-6, False)
            y2, h = fused_residual_rms_norm(y1, r, self.w2, 1e-6, True)
            y3 = fused_swiglu_act(y2, h)
            y4 = fused_rope(y3.view(2, 4, 16, 16), self.cos, self.sin).reshape(2, 16, 64)
            return fused_adaln_zero_mod(y4, sh, sc, 1e-6)

    exp_mod = AllFiveExportModule().eval()
    args = (
        torch.randn(2, 16, 64, device="cuda", dtype=torch.bfloat16),
        torch.randn(2, 16, 64, device="cuda", dtype=torch.bfloat16),
        torch.randn(2, 64, device="cuda", dtype=torch.bfloat16),
        torch.randn(2, 64, device="cuda", dtype=torch.bfloat16),
    )
    ep = torch.export.export(exp_mod, args)
    with torch.no_grad():
        torch.testing.assert_close(ep.module()(*args), exp_mod(*args))


@CUDA_TRITON
def test_zero_cuda_host_syncs_in_training_fwd_bwd():
    torch.manual_seed(83)
    src = """
    x = rope(x, 4)
    x = transformer_block(x, 4, norm="rms_norm", ffn_kind="swiglu", hidden=128, causal=True, rope=True, bias=False)
    normed, gate = adaln_zero(x, cond)
    rms_norm(add(x, mul(normed, gate)))
    """
    m = network(
        src,
        input_shape={"x": ("B", 16, 64), "cond": ("B", 32)},
        output_shape=("B", 16, 64),
        device="cuda",
        dtype="bfloat16",
        initialization_seed=4,
    )
    prepare_fused_core_kernels(m, backend="triton")

    # Warm up Triton compilation outside sync debug mode
    x = torch.randn(2, 16, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    c = torch.randn(2, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    m(x=x, cond=c).sum().backward()
    m.zero_grad()
    x.grad = None
    c.grad = None
    torch.cuda.synchronize()

    torch.cuda.set_sync_debug_mode("error")
    try:
        out = m(x=x, cond=c)
        out.sum().backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert x.grad is not None and c.grad is not None


# ---------------------------------------------------------------------------
# 6. Higher-order AD (create_graph=True, grad_block, jvp_block, fwAD, vmap)
# ---------------------------------------------------------------------------


@CUDA_TRITON
def test_double_backward_create_graph_exact_parity_all_five_ops():
    torch.manual_seed(91)
    dev = "cuda"

    # 1) fused_rms_norm
    x1 = torch.randn(2, 8, 31, device=dev, requires_grad=True)
    w1 = torch.randn(31, device=dev, requires_grad=True)
    x1r, w1r = x1.detach().clone().requires_grad_(), w1.detach().clone().requires_grad_()
    y1 = fused_rms_norm(x1, w1, 1e-5, True)
    y1r = (x1r * torch.rsqrt(x1r.square().mean(-1, keepdim=True) + 1e-5)) * (1.0 + w1r)
    gx1, gw1 = torch.autograd.grad((y1 ** 2).sum(), (x1, w1), create_graph=True)
    gx1r, gw1r = torch.autograd.grad((y1r ** 2).sum(), (x1r, w1r), create_graph=True)
    ((gx1 ** 2).sum() + (gw1 ** 2).sum()).backward()
    ((gx1r ** 2).sum() + (gw1r ** 2).sum()).backward()
    torch.testing.assert_close(x1.grad, x1r.grad, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(w1.grad, w1r.grad, rtol=1e-3, atol=1e-3)

    # 2) fused_residual_rms_norm
    x2 = torch.randn(2, 8, 31, device=dev, requires_grad=True)
    r2 = torch.randn(2, 8, 31, device=dev, requires_grad=True)
    w2 = torch.randn(31, device=dev, requires_grad=True)
    x2r = x2.detach().clone().requires_grad_()
    r2r = r2.detach().clone().requires_grad_()
    w2r = w2.detach().clone().requires_grad_()
    y2, h2 = fused_residual_rms_norm(x2, r2, w2, 1e-5, False)
    h2r = x2r + r2r
    y2r = (h2r * torch.rsqrt(h2r.square().mean(-1, keepdim=True) + 1e-5)) * w2r
    gx2, gr2, gw2 = torch.autograd.grad((y2 ** 2).sum() + 0.5 * (h2 ** 2).sum(), (x2, r2, w2), create_graph=True)
    gx2r, gr2r, gw2r = torch.autograd.grad((y2r ** 2).sum() + 0.5 * (h2r ** 2).sum(), (x2r, r2r, w2r), create_graph=True)
    ((gx2 ** 2).sum() + (gr2 ** 2).sum() + (gw2 ** 2).sum()).backward()
    ((gx2r ** 2).sum() + (gr2r ** 2).sum() + (gw2r ** 2).sum()).backward()
    torch.testing.assert_close(x2.grad, x2r.grad, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(r2.grad, r2r.grad, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(w2.grad, w2r.grad, rtol=1e-3, atol=1e-3)

    # 3) fused_swiglu_act
    g3 = torch.randn(2, 8, 31, device=dev, requires_grad=True)
    u3 = torch.randn(2, 8, 31, device=dev, requires_grad=True)
    g3r, u3r = g3.detach().clone().requires_grad_(), u3.detach().clone().requires_grad_()
    y3 = fused_swiglu_act(g3, u3)
    y3r = torch.nn.functional.silu(g3r) * u3r
    gg3, gu3 = torch.autograd.grad((y3 ** 2).sum(), (g3, u3), create_graph=True)
    gg3r, gu3r = torch.autograd.grad((y3r ** 2).sum(), (g3r, u3r), create_graph=True)
    ((gg3 ** 2).sum() + (gu3 ** 2).sum()).backward()
    ((gg3r ** 2).sum() + (gu3r ** 2).sum()).backward()
    torch.testing.assert_close(g3.grad, g3r.grad, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(u3.grad, u3r.grad, rtol=1e-3, atol=1e-3)

    # 4) fused_rope
    x4 = torch.randn(2, 4, 8, 16, device=dev, requires_grad=True)
    x4r = x4.detach().clone().requires_grad_()
    ang = torch.randn(1, 1, 8, 8, device=dev)
    cos = torch.cat((ang.cos(), ang.cos()), dim=-1)
    sin = torch.cat((ang.sin(), ang.sin()), dim=-1)
    y4 = fused_rope(x4, cos, sin)
    y4r = x4r * cos + torch.cat((-x4r[..., 8:], x4r[..., :8]), dim=-1) * sin
    (gx4,) = torch.autograd.grad((y4 ** 3).sum(), (x4,), create_graph=True)
    (gx4r,) = torch.autograd.grad((y4r ** 3).sum(), (x4r,), create_graph=True)
    (gx4 ** 2).sum().backward()
    (gx4r ** 2).sum().backward()
    torch.testing.assert_close(x4.grad, x4r.grad, rtol=1e-3, atol=1e-3)

    # 5) fused_adaln_zero_mod (global)
    x5 = torch.randn(2, 8, 31, device=dev, requires_grad=True)
    sh5 = torch.randn(2, 31, device=dev, requires_grad=True)
    sc5 = torch.randn(2, 31, device=dev, requires_grad=True)
    x5r = x5.detach().clone().requires_grad_()
    sh5r = sh5.detach().clone().requires_grad_()
    sc5r = sc5.detach().clone().requires_grad_()
    y5 = fused_adaln_zero_mod(x5, sh5, sc5, 1e-5)
    y5r = torch.nn.functional.layer_norm(x5r, (31,), eps=1e-5) * (1.0 + sc5r.unsqueeze(1)) + sh5r.unsqueeze(1)
    gx5, gsh5, gsc5 = torch.autograd.grad((y5 ** 2).sum(), (x5, sh5, sc5), create_graph=True)
    gx5r, gsh5r, gsc5r = torch.autograd.grad((y5r ** 2).sum(), (x5r, sh5r, sc5r), create_graph=True)
    ((gx5 ** 2).sum() + (gsh5 ** 2).sum() + (gsc5 ** 2).sum()).backward()
    ((gx5r ** 2).sum() + (gsh5r ** 2).sum() + (gsc5r ** 2).sum()).backward()
    torch.testing.assert_close(x5.grad, x5r.grad, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(sh5.grad, sh5r.grad, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(sc5.grad, sc5r.grad, rtol=1e-3, atol=1e-3)


@CUDA_TRITON
def test_grad_block_jvp_block_and_fwad_fallback_safety():
    torch.manual_seed(92)
    # HNDL input_grad (GradBlockModule) with RMSNorm + SwiGLU + RoPE + AdaLNZero inside body
    grad_src = """
    def energy(z, c):
        z = rope(z, 2)
        n, g = adaln_zero(z, c)
        z = add(z, mul(n, g))
        z = swiglu(rms_norm(z), 48, bias=False)
        mean(z, 1)
        linear(1)

    e, grad_x = input_grad(energy, x, const=cond)
    identity(grad_x)
    """
    m_grad_ref = network(
        grad_src,
        input_shape={"x": ("B", 8, 32), "cond": ("B", 16)},
        output_shape=("B", 8, 32),
        device="cuda",
        dtype="float32",
        initialization_seed=7,
    )
    _randomize_non_linear_params(m_grad_ref, seed=7)
    m_grad_tri = copy.deepcopy(m_grad_ref)
    prepare_fused_core_kernels(m_grad_tri, backend="triton")

    x_r = torch.randn(2, 8, 32, device="cuda", requires_grad=True)
    c_r = torch.randn(2, 16, device="cuda", requires_grad=True)
    x_t, c_t = x_r.detach().clone().requires_grad_(), c_r.detach().clone().requires_grad_()
    yr = m_grad_ref(x=x_r, cond=c_r)
    yt = m_grad_tri(x=x_t, cond=c_t)
    torch.testing.assert_close(yt, yr, rtol=1e-3, atol=1e-3)
    (yr ** 2).sum().backward()
    (yt ** 2).sum().backward()
    torch.testing.assert_close(x_t.grad, x_r.grad, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(c_t.grad, c_r.grad, rtol=2e-3, atol=2e-3)
    for (pn, pt), (_, pr) in zip(m_grad_tri.named_parameters(), m_grad_ref.named_parameters()):
        if pr.grad is not None or pt.grad is not None:
            torch.testing.assert_close(pt.grad, pr.grad, rtol=2e-3, atol=2e-3, msg=f"grad_block param {pn}")

    # HNDL jvp (JVPBlockModule) with stop_tangent_grad=False (differentiable JVP!)
    jvp_src = """
    def field(z, c):
        z = rope(z, 2)
        n, g = adaln_zero(z, c)
        z = add(z, mul(n, g))
        return swiglu(rms_norm(z), 48, bias=False)

    y_p, dy_p = jvp(field, x, v, const=cond)
    add(y_p, dy_p)
    """
    m_jvp_ref = network(
        jvp_src,
        input_shape={"x": ("B", 8, 32), "v": ("B", 8, 32), "cond": ("B", 16)},
        output_shape=("B", 8, 32),
        device="cuda",
        dtype="float32",
        initialization_seed=8,
    )
    _randomize_non_linear_params(m_jvp_ref, seed=8)
    m_jvp_tri = copy.deepcopy(m_jvp_ref)
    prepare_fused_core_kernels(m_jvp_tri, backend="triton")

    xr = torch.randn(2, 8, 32, device="cuda", requires_grad=True)
    vr = torch.randn(2, 8, 32, device="cuda", requires_grad=True)
    cr = torch.randn(2, 16, device="cuda", requires_grad=True)
    xt, vt, ct = xr.detach().clone().requires_grad_(), vr.detach().clone().requires_grad_(), cr.detach().clone().requires_grad_()
    yr = m_jvp_ref(x=xr, v=vr, cond=cr)
    yt = m_jvp_tri(x=xt, v=vt, cond=ct)
    torch.testing.assert_close(yt, yr, rtol=1e-3, atol=1e-3)
    (yr ** 2).sum().backward()
    (yt ** 2).sum().backward()
    torch.testing.assert_close(xt.grad, xr.grad, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(vt.grad, vr.grad, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(ct.grad, cr.grad, rtol=2e-3, atol=2e-3)

    # Direct forward_ad dual_level fallback
    mod = RMSNorm(eps=1e-6, affine=True, D=32).to("cuda")
    prepare_fused_core_kernels(mod, backend="triton")
    p = torch.randn(2, 8, 32, device="cuda")
    t = torch.randn(2, 8, 32, device="cuda")
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(p, t)
        out = mod(dual)
        primal_out, tangent_out = torch.autograd.forward_ad.unpack_dual(out)
    assert mod._hndl_fused_kernel_backend == "reference"
    assert tangent_out is not None and tangent_out.isfinite().all()
    assert primal_out.shape == p.shape

    # torch.func.vmap and torch.func.jvp fallback safety
    xv = torch.randn(3, 4, 32, device="cuda")
    yv = torch.func.vmap(lambda z: mod(z))(xv)
    assert yv.shape == xv.shape and yv.isfinite().all()
    yp, yt_jvp = torch.func.jvp(lambda z: mod(z), (p,), (t,))
    assert yp.shape == p.shape and yt_jvp.shape == t.shape and yt_jvp.isfinite().all()


# ---------------------------------------------------------------------------
# 7. Hook preservation, CPU / fp64 / empty-batch / unsupported variant fallbacks
# ---------------------------------------------------------------------------


@CUDA_TRITON
def test_hooks_trigger_reference_fallback_and_fire_normally():
    torch.manual_seed(101)
    # TransformerBlock norm2 hook must still fire!
    blk = TransformerBlock(
        heads=4, mlp_ratio=2, activation="silu", norm="rms_norm", causal=True,
        dropout=0.0, layer_scale=False, layer_scale_init=1e-5, eps=1e-6, D=32,
        ffn_kind="swiglu", hidden=64, rope=True, bias=False,
    ).to("cuda")
    blk_ref = copy.deepcopy(blk)
    prepare_fused_core_kernels(blk, backend="triton")

    seen = []
    h = blk.norm2.register_forward_hook(lambda *args: seen.append("norm2"))
    x = torch.randn(2, 8, 32, device="cuda", requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    y = blk(x)
    yr = blk_ref(xr)
    assert seen == ["norm2"]
    assert blk._hndl_fused_kernel_backend == "reference"
    torch.testing.assert_close(y, yr, rtol=1e-4, atol=1e-4)
    y.sum().backward()
    yr.sum().backward()
    torch.testing.assert_close(x.grad, xr.grad, rtol=1e-4, atol=1e-4)
    h.remove()

    # After removing hook, Triton activates again
    blk(x.detach())
    assert blk._hndl_fused_kernel_backend == "triton"

    # Backward hook on RMSNorm falls back cleanly
    rn = RMSNorm(eps=1e-6, affine=True, D=32).to("cuda")
    prepare_fused_core_kernels(rn, backend="triton")
    bwd_seen = []
    bh = rn.register_full_backward_hook(lambda *args: bwd_seen.append("bwd"))
    x2 = torch.randn(2, 8, 32, device="cuda", requires_grad=True)
    rn(x2).sum().backward()
    assert bwd_seen == ["bwd"]
    assert rn._hndl_fused_kernel_backend == "reference"
    bh.remove()


def test_cpu_fp64_empty_and_unsupported_fallbacks():
    # CPU fallback works identically for both auto and triton (when triton installed)
    m_cpu = network(
        'transformer_block(2, norm="rms_norm", ffn_kind="swiglu", hidden=32, rope=True, bias=False)\nrms_norm()',
        input_shape=("B", 6, 16),
        output_shape=("B", 6, 16),
        device="cpu",
        initialization_seed=2,
    )
    m_cpu_ref = copy.deepcopy(m_cpu)
    prep = m_cpu.prepare(fused_kernels="auto")
    x = torch.randn(2, 6, 16, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    torch.testing.assert_close(prep(x), m_cpu_ref(xr))
    prep(x).sum().backward()
    m_cpu_ref(xr).sum().backward()
    torch.testing.assert_close(x.grad, xr.grad)

    # Standalone functional wrappers work seamlessly on CPU too
    w = torch.randn(16, requires_grad=True)
    r = torch.randn(2, 6, 16, requires_grad=True)
    y_rn = fused_rms_norm(x.detach().requires_grad_(), w, 1e-6, True)
    y_res, h_res = fused_residual_rms_norm(x.detach().requires_grad_(), r, w, 1e-6)
    y_sw = fused_swiglu_act(x.detach().requires_grad_(), r)
    ang = torch.randn(1, 1, 6, 4)
    cos, sin = torch.cat((ang.cos(), ang.cos()), -1), torch.cat((ang.sin(), ang.sin()), -1)
    y_rp = fused_rope(x.detach().view(2, 2, 6, 8).requires_grad_(), cos, sin)
    y_ad = fused_adaln_zero_mod(x.detach().requires_grad_(), torch.randn(2, 16), torch.randn(2, 16))
    for t in (y_rn, y_res, h_res, y_sw, y_rp, y_ad):
        assert t.isfinite().all()

    # Invalid backend validation
    with pytest.raises(ValueError, match="fused_kernels"):
        prepare_fused_core_kernels(m_cpu, backend="invalid")
    with pytest.raises(ValueError, match="fused_kernels"):
        m_cpu.prepare(fused_kernels="invalid")

    # Missing Triton raises only for backend='triton', not backend='auto'
    with mock.patch("hndl.kernels._triton_core.TRITON_CORE_AVAILABLE", False):
        prepare_fused_core_kernels(m_cpu, backend="auto")
        with pytest.raises(RuntimeError, match="Triton is not available"):
            prepare_fused_core_kernels(m_cpu, backend="triton")

    # fp64 & empty-batch & channel_first fallback on CUDA
    if torch.cuda.is_available():
        rn64 = RMSNorm(eps=1e-6, affine=True, D=16).double().to("cuda")
        prepare_fused_core_kernels(rn64, backend="triton")
        x64 = torch.randn(2, 6, 16, device="cuda", dtype=torch.float64, requires_grad=True)
        out64 = rn64(x64)
        assert rn64._hndl_fused_kernel_backend == "reference"
        assert "unsupported dtype" in rn64._hndl_fused_kernel_fallback_reason
        out64.sum().backward()
        assert x64.grad.isfinite().all()

        rn_cf = RMSNorm(eps=1e-6, affine=True, D=8, channel_first=True, input_shapes={"x": (2, 8, 4, 4)}).to("cuda")
        prepare_fused_core_kernels(rn_cf, backend="triton")
        xcf = torch.randn(2, 8, 4, 4, device="cuda")
        assert rn_cf(xcf).shape == xcf.shape
        assert rn_cf._hndl_fused_kernel_backend == "reference"
        assert rn_cf._hndl_fused_kernel_fallback_reason == "channel_first=True"

        rn_empty = RMSNorm(eps=1e-6, affine=True, D=16).to("cuda")
        prepare_fused_core_kernels(rn_empty, backend="triton")
        xe = torch.empty(0, 6, 16, device="cuda")
        assert rn_empty(xe).shape == (0, 6, 16)
        assert rn_empty._hndl_fused_kernel_backend == "reference"


# ---------------------------------------------------------------------------
# 8. Peak activation VRAM savings verification (SwiGLU & AdaLNZero)
# ---------------------------------------------------------------------------


@CUDA_TRITON
def test_swiglu_and_adaln_reduce_saved_activation_vram():
    torch.manual_seed(111)

    # SwiGLU activation: fused avoids saving silu(gate)
    g1 = torch.randn(8, 512, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    u1 = torch.randn(8, 512, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    # Warmup
    fused_swiglu_act(g1, u1).sum().backward()
    g1.grad = None
    u1.grad = None

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    y_ref = torch.nn.functional.silu(g1) * u1
    ref_saved_bytes = torch.cuda.memory_allocated() - base_mem
    del y_ref

    torch.cuda.synchronize()
    base_mem = torch.cuda.memory_allocated()
    y_tri = fused_swiglu_act(g1, u1)
    tri_saved_bytes = torch.cuda.memory_allocated() - base_mem
    del y_tri

    # Eager saves silu(gate) (+16 MiB) + output (+16 MiB); fused saves only output (+16 MiB)
    assert tri_saved_bytes < ref_saved_bytes

    # AdaLNZero modulation: fused avoids saving normed & scaled intermediates
    x = torch.randn(8, 512, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    sh = torch.randn(8, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    sc = torch.randn(8, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    fused_adaln_zero_mod(x, sh, sc).sum().backward()
    x.grad = None
    sh.grad = None
    sc.grad = None

    torch.cuda.synchronize()
    base_mem = torch.cuda.memory_allocated()
    normed = torch.nn.functional.layer_norm(x, (1024,), eps=1e-6)
    y_ref = (1.0 + sc.unsqueeze(1)) * normed + sh.unsqueeze(1)
    ref_adaln_bytes = torch.cuda.memory_allocated() - base_mem
    del normed, y_ref

    torch.cuda.synchronize()
    base_mem = torch.cuda.memory_allocated()
    y_tri = fused_adaln_zero_mod(x, sh, sc, eps=1e-6)
    tri_adaln_bytes = torch.cuda.memory_allocated() - base_mem
    del y_tri

    assert tri_adaln_bytes < ref_adaln_bytes


# ---------------------------------------------------------------------------
# 9. Edge cases: D=1, T=1, 1D RMSNorm, mixed requires_grad, autocast, packed, non-contiguous
# ---------------------------------------------------------------------------


@CUDA_TRITON
def test_edge_cases_dim1_t1_mixed_grad_autocast_packed_and_non_contiguous():
    torch.manual_seed(202)
    dev = "cuda"

    # D=1, B=1, T=1 and mixed requires_grad across RMSNorm and AdaLNZero
    for dim in (1, 63):
        for req_x in (False, True):
            for req_w in (False, True):
                if not req_x and not req_w:
                    continue
                x = torch.randn(1, 1, dim, device=dev, dtype=torch.bfloat16, requires_grad=req_x)
                w = torch.randn(dim, device=dev, dtype=torch.bfloat16, requires_grad=req_w)
                xr = x.detach().clone().requires_grad_(req_x)
                wr = w.detach().clone().requires_grad_(req_w)
                y = fused_rms_norm(x, w, 1e-6, True)
                yr = (xr.float() * torch.rsqrt(xr.float().square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * (1.0 + wr)
                g = torch.randn_like(y)
                (y * g).sum().backward()
                (yr * g).sum().backward()
                if req_x:
                    torch.testing.assert_close(x.grad, xr.grad, rtol=2e-2, atol=2e-2)
                else:
                    assert x.grad is None
                if req_w:
                    torch.testing.assert_close(w.grad, wr.grad, rtol=2e-2, atol=2e-2)
                else:
                    assert w.grad is None

        for req_x, req_sh, req_sc in ((True, False, False), (False, True, False), (False, False, True), (True, True, True)):
            x = torch.randn(2, 1, dim, device=dev, dtype=torch.bfloat16, requires_grad=req_x)
            sh = torch.randn(2, dim, device=dev, dtype=torch.bfloat16, requires_grad=req_sh)
            sc = torch.randn(2, dim, device=dev, dtype=torch.bfloat16, requires_grad=req_sc)
            xr = x.detach().clone().requires_grad_(req_x)
            shr = sh.detach().clone().requires_grad_(req_sh)
            scr = sc.detach().clone().requires_grad_(req_sc)
            y = fused_adaln_zero_mod(x, sh, sc, 1e-6)
            yr = (1.0 + scr.unsqueeze(1)) * torch.nn.functional.layer_norm(xr, (dim,), eps=1e-6) + shr.unsqueeze(1)
            torch.testing.assert_close(y, yr, rtol=2e-2, atol=2e-2)
            g = torch.randn_like(y)
            (y * g).sum().backward()
            (yr * g).sum().backward()
            if req_x:
                torch.testing.assert_close(x.grad, xr.grad, rtol=3e-2, atol=3e-2)
            if req_sh:
                torch.testing.assert_close(sh.grad, shr.grad, rtol=3e-2, atol=3e-2)
            if req_sc:
                torch.testing.assert_close(sc.grad, scr.grad, rtol=3e-2, atol=3e-2)

    # 1D RMSNorm + non-contiguous transposed inputs & grad_out
    x1d = torch.randn(63, device=dev, requires_grad=True)
    w1d = torch.randn(63, device=dev, requires_grad=True)
    x1dr, w1dr = x1d.detach().clone().requires_grad_(), w1d.detach().clone().requires_grad_()
    y1, y1r = fused_rms_norm(x1d, w1d, 1e-6, False), torch.nn.functional.rms_norm(x1dr, (63,), w1dr, 1e-6)
    torch.testing.assert_close(y1, y1r, rtol=1e-4, atol=1e-4)
    g1 = torch.randn_like(y1)
    (y1 * g1).sum().backward()
    (y1r * g1).sum().backward()
    torch.testing.assert_close(x1d.grad, x1dr.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(w1d.grad, w1dr.grad, rtol=1e-4, atol=1e-4)

    xn_base = torch.randn(3, 63, 17, device=dev, requires_grad=True)
    xnr_base = xn_base.detach().clone().requires_grad_()
    gn = torch.randn(3, 63, 17, device=dev).transpose(1, 2)
    wn = torch.randn(63, device=dev, requires_grad=True)
    wnr = wn.detach().clone().requires_grad_()
    yn = fused_rms_norm(xn_base.transpose(1, 2), wn, 1e-6, False)
    ynr = torch.nn.functional.rms_norm(xnr_base.transpose(1, 2), (63,), wnr, 1e-6)
    torch.testing.assert_close(yn, ynr, rtol=1e-4, atol=1e-4)
    yn.backward(gn)
    ynr.backward(gn)
    torch.testing.assert_close(xn_base.grad, xnr_base.grad, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(wn.grad, wnr.grad, rtol=2e-4, atol=2e-4)

    # torch.autocast(cuda, bf16) with fp32 weights across standalone operators
    for mod in (
        RMSNorm(eps=1e-6, affine=True, D=64).to(dev),
        SwiGLU(hidden=128, bias=True, D=64).to(dev),
        RoPE(heads=4).to(dev),
    ):
        m_tri = copy.deepcopy(mod)
        prepare_fused_core_kernels(m_tri, backend="triton")
        xa = torch.randn(2, 17, 64, device=dev, requires_grad=True)
        xat = xa.detach().clone().requires_grad_()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            yr = mod(xa)
            yt = m_tri(xat)
        assert yt.dtype == yr.dtype
        torch.testing.assert_close(yt, yr, rtol=3e-2, atol=3e-2)
        g = torch.randn_like(yr)
        (yr * g).sum().backward()
        (yt * g).sum().backward()
        torch.testing.assert_close(xat.grad, xa.grad, rtol=5e-2, atol=5e-2)

    # pack=True + fused_kernels='triton' and sandwich_norm / layer_scale TransformerBlock
    m_pk = network(
        'transformer_block(4, norm="rms_norm", ffn_kind="swiglu", hidden=128, rope=True, causal=True, bias=False)',
        input_shape=("B", 17, 64),
        output_shape=("B", 17, 64),
        device=dev,
        dtype="float32",
        initialization_seed=6,
    )
    m_pk_ref = copy.deepcopy(m_pk)
    prep_pk = m_pk.prepare(pack=True, fused_kernels="triton")
    xp = torch.randn(2, 17, 64, device=dev, requires_grad=True)
    xpr = xp.detach().clone().requires_grad_()
    yp, ypr = prep_pk(xp), m_pk_ref(xpr)
    torch.testing.assert_close(yp, ypr, rtol=5e-4, atol=5e-4)
    gp = torch.randn_like(yp)
    (yp * gp).sum().backward()
    (ypr * gp).sum().backward()
    torch.testing.assert_close(xp.grad, xpr.grad, rtol=1e-3, atol=1e-3)

    for kw in ({"sandwich_norm": True}, {"layer_scale": True}):
        blk = TransformerBlock(
            heads=4, mlp_ratio=2, activation="silu", norm="rms_norm", causal=True, dropout=0.0,
            layer_scale=kw.get("layer_scale", False), layer_scale_init=0.1, eps=1e-6, D=64,
            ffn_kind="swiglu", hidden=128, rope=True, bias=False,
            sandwich_norm=kw.get("sandwich_norm", False),
        ).to(dev)
        blk_ref = copy.deepcopy(blk)
        prepare_fused_core_kernels(blk, backend="triton")
        xb = torch.randn(2, 17, 64, device=dev, requires_grad=True)
        xbr = xb.detach().clone().requires_grad_()
        yb, ybr = blk(xb), blk_ref(xbr)
        torch.testing.assert_close(yb, ybr, rtol=5e-4, atol=5e-4)
        gb = torch.randn_like(yb)
        (yb * gb).sum().backward()
        (ybr * gb).sum().backward()
        torch.testing.assert_close(xb.grad, xbr.grad, rtol=1e-3, atol=1e-3)


@CUDA_TRITON
def test_prepare_for_export_resets_fused_core_kernels_to_pure_aten():
    from hndl.export import prepare_for_export

    src = """
    x = rope(x, 4)
    x = transformer_block(x, 4, norm="rms_norm", ffn_kind="swiglu", hidden=128, causal=True, rope=True, bias=False)
    rms_norm(x)
    """
    m_fused = network(
        src,
        input_shape=("B", 16, 64),
        output_shape=("B", 16, 64),
        device="cuda",
        dtype="bfloat16",
        initialization_seed=11,
    )
    prepare_fused_core_kernels(m_fused, backend="triton")
    x = torch.randn(2, 16, 64, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        y_live = m_fused.eval()(x)
    exported_mod = prepare_for_export(m_fused, (x,))
    for child in exported_mod.modules():
        assert not getattr(child, "_hndl_fused_kernels", False)
        assert getattr(child, "_hndl_fused_core", None) is None
    ep = torch.export.export(exported_mod, (x,))
    targets = [str(n.target) for n in ep.graph.nodes if n.op == "call_function"]
    assert not any("hndl.fused_" in t for t in targets), f"leaked custom ops into export: {targets}"
    with torch.no_grad():
        torch.testing.assert_close(ep.module()(x), y_live, rtol=2e-2, atol=2e-2)


@CUDA_TRITON
def test_deployment_implementation_fingerprint_preserved_with_fused_kernels():
    from hndl import deployment

    src = """
    x = rope(x, 4)
    x = transformer_block(x, 4, norm="rms_norm", ffn_kind="swiglu", hidden=128, causal=True, rope=True, bias=False)
    rms_norm(x)
    """
    m_base = network(
        src,
        input_shape=("B", 16, 64),
        output_shape=("B", 16, 64),
        device="cuda",
        dtype="bfloat16",
        initialization_seed=13,
    )
    m_fused = copy.deepcopy(m_base)
    base_fp = deployment._implementation(m_base)
    prep = m_fused.prepare(fused_kernels="auto")
    assert deployment._implementation(m_fused) == base_fp
    x = torch.randn(2, 16, 64, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        prep(x)
    assert deployment._implementation(m_fused) == base_fp


@CUDA_TRITON
@pytest.mark.parametrize("amp_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("param_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_cuda_autocast_amp_promotion_parity_all_core_ops(amp_dtype, param_dtype):
    torch.manual_seed(303)
    dev = "cuda"
    rtol, atol = (3e-2, 3e-2) if (amp_dtype == torch.bfloat16 or param_dtype == torch.bfloat16) else (1e-2, 1e-2)

    # 1. RMSNorm + standalone fused_rms_norm + standalone fused_residual_rms_norm
    rn_ref = RMSNorm(eps=1e-6, affine=True, D=64, zero_centered=True).to(device=dev, dtype=param_dtype)
    with torch.no_grad():
        rn_ref.weight.normal_(0.0, 0.3)
    rn_tri = copy.deepcopy(rn_ref)
    prepare_fused_core_kernels(rn_tri, backend="triton")

    x_r = torch.randn(2, 17, 64, device=dev, dtype=param_dtype, requires_grad=True)
    x_t = x_r.detach().clone().requires_grad_()
    with torch.autocast("cuda", dtype=amp_dtype):
        yr = rn_ref(x_r)
        yt = rn_tri(x_t)
    assert yt.dtype == yr.dtype
    torch.testing.assert_close(yt, yr, rtol=rtol, atol=atol)
    g = torch.randn_like(yr)
    (yr * g).sum().backward()
    (yt * g).sum().backward()
    torch.testing.assert_close(x_t.grad, x_r.grad, rtol=rtol * 2, atol=atol * 2)
    torch.testing.assert_close(rn_tri.weight.grad, rn_ref.weight.grad, rtol=rtol * 2, atol=atol * 2)

    # Standalone fused_rms_norm & fused_residual_rms_norm under autocast
    xs = torch.randn(2, 17, 64, device=dev, dtype=param_dtype, requires_grad=True)
    rs = torch.randn(2, 17, 64, device=dev, dtype=param_dtype, requires_grad=True)
    ws = torch.randn(64, device=dev, dtype=param_dtype, requires_grad=True)
    xsr, rsr, wsr = xs.detach().clone().requires_grad_(), rs.detach().clone().requires_grad_(), ws.detach().clone().requires_grad_()
    with torch.autocast("cuda", dtype=amp_dtype):
        y_rn_tri = fused_rms_norm(xs, ws, 1e-6, False)
        y_rn_ref = torch.nn.functional.rms_norm(xsr, (64,), wsr, 1e-6)
        y_res_tri, h_res_tri = fused_residual_rms_norm(xs, rs, ws, 1e-6, False)
        h_res_ref = xsr + rsr
        y_res_ref = torch.nn.functional.rms_norm(h_res_ref, (64,), wsr, 1e-6)
    assert y_rn_tri.dtype == y_rn_ref.dtype
    assert y_res_tri.dtype == y_res_ref.dtype and h_res_tri.dtype == h_res_ref.dtype
    torch.testing.assert_close(y_rn_tri, y_rn_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(y_res_tri, y_res_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(h_res_tri, h_res_ref, rtol=rtol, atol=atol)

    # 2. AdaLNZero under autocast
    ad_ref = AdaLNZero(eps=1e-6, gate=True, D=64, D_cond=32).to(device=dev, dtype=param_dtype)
    with torch.no_grad():
        ad_ref.modulation.weight.normal_(0.0, 0.15)
        ad_ref.modulation.bias.normal_(0.0, 0.15)
    ad_tri = copy.deepcopy(ad_ref)
    prepare_fused_core_kernels(ad_tri, backend="triton")
    xa_r = torch.randn(2, 17, 64, device=dev, dtype=param_dtype, requires_grad=True)
    ca_r = torch.randn(2, 32, device=dev, dtype=param_dtype, requires_grad=True)
    xa_t, ca_t = xa_r.detach().clone().requires_grad_(), ca_r.detach().clone().requires_grad_()
    with torch.autocast("cuda", dtype=amp_dtype):
        yr, gr = ad_ref(xa_r, ca_r)
        yt, gt = ad_tri(xa_t, ca_t)
    assert yt.dtype == yr.dtype and gt.dtype == gr.dtype
    torch.testing.assert_close(yt, yr, rtol=rtol, atol=atol)
    torch.testing.assert_close(gt, gr, rtol=rtol, atol=atol)
    ga = torch.randn_like(yr)
    ((yr * ga).sum() + (gr * 0.1).sum()).backward()
    ((yt * ga).sum() + (gt * 0.1).sum()).backward()
    torch.testing.assert_close(xa_t.grad, xa_r.grad, rtol=rtol * 2, atol=atol * 2)
    torch.testing.assert_close(ca_t.grad, ca_r.grad, rtol=rtol * 2, atol=atol * 2)

    # 3. TransformerBlock (post_norm=True and post_norm=False) under autocast
    for post_norm in (False, True):
        blk_ref = TransformerBlock(
            heads=4, mlp_ratio=2, activation="silu", norm="rms_norm", causal=True, dropout=0.0,
            layer_scale=False, layer_scale_init=1e-5, eps=1e-6, D=64,
            ffn_kind="swiglu", hidden=128, rope=True, bias=False, post_norm=post_norm,
        ).to(device=dev, dtype=param_dtype)
        blk_tri = copy.deepcopy(blk_ref)
        prepare_fused_core_kernels(blk_tri, backend="triton")
        xb_r = torch.randn(2, 17, 64, device=dev, dtype=param_dtype, requires_grad=True)
        xb_t = xb_r.detach().clone().requires_grad_()
        with torch.autocast("cuda", dtype=amp_dtype):
            yr = blk_ref(xb_r)
            yt = blk_tri(xb_t)
        assert yt.dtype == yr.dtype
        torch.testing.assert_close(yt, yr, rtol=rtol * 2, atol=atol * 2)
        gb = torch.randn_like(yr) * 0.2
        (yr * gb).sum().backward()
        (yt * gb).sum().backward()
        torch.testing.assert_close(xb_t.grad, xb_r.grad, rtol=rtol * 3, atol=atol * 3)


