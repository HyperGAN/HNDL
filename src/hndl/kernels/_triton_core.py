"""Built-in Triton 3.9 fused training kernels for core HNDL operators.

Implements training-complete (forward + backward) Triton kernels registered via
``torch.library.triton_op`` (a ``CustomOpDef`` supporting native TorchInductor
Triton lowering via ``wrap_triton``) + ``register_fake`` + ``register_autograd``,
paired with a zero-overhead cached ``CompiledKernel.run`` eager ``autograd.Function``
path so every kernel achieves speed-of-light training throughput in BOTH eager
execution and ``torch.compile(fullgraph=True)``, while composing cleanly with
``torch.export``, activation checkpointing, and CUDA graphs with zero host syncs:

- ``fused_rms_norm``: single-pass RMSNorm forward + persistent zero-atomic backward
  supporting ``affine=True/False``, ``zero_centered=True/False``, and fp32 variance
  accumulation for fp16/bf16.
- ``fused_residual_rms_norm``: fused ``h = x + residual; rms_norm(h)`` forward and
  fused ``dh = d_h_out + rms_norm_bwd(d_out_norm)`` backward in one pass.
- ``fused_swiglu_act``: fused ``silu(gate) * up`` forward + register-recomputed
  backward that avoids saving the extra ``silu(gate)`` activation tensor.
- ``fused_rope``: axial rotate-half forward + exact inverse-rotation backward in a
  single stride-aware kernel supporting arbitrary head counts, GQA, and partial RoPE.
- ``fused_adaln_zero_mod``: fused ``LayerNorm(x, affine=False) * (1 + scale) + shift``
  forward + backward supporting both global ``[B, D]`` and per-token ``[B, T, D]``
  conditioning without materializing intermediate ``normed`` or ``scaled`` tensors.
"""

from __future__ import annotations

import sys
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules import module as _torch_module

try:
    import triton
    import triton.language as tl

    TRITON_CORE_AVAILABLE = True
except Exception:  # pragma: no cover - CPU-only / Triton-absent environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_CORE_AVAILABLE = False

_triton_op = getattr(torch.library, "triton_op", None)
_wrap_triton = getattr(torch.library, "wrap_triton", None)
_HAS_TRITON_OP = _triton_op is not None and _wrap_triton is not None


def _register_triton_op(name: str):
    if _HAS_TRITON_OP:
        return _triton_op(name, mutates_args={})
    return torch.library.custom_op(name, mutates_args=())


def _launch_for_op(kernel):
    return _wrap_triton(kernel) if _HAS_TRITON_OP else kernel


VALID_FUSED_BACKENDS = ("auto", "triton", "reference")
_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_SINGLE_PASS_MAX_N = 8192
_TILED_BLOCK_N = 4096
_SM_COUNT_CACHE: dict[int, int] = {}
_COMPILED_KERNEL_CACHE: dict[tuple, tuple] = {}
_MAX_KERNEL_CACHE = 4096

_functorch_active = getattr(torch._C, "_are_functorch_transforms_active", lambda: False)
_get_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_fwad_mod = torch.autograd.forward_ad
_is_compiling = torch.compiler.is_compiling
_g_fwd_hooks = _torch_module._global_forward_hooks
_g_fwd_pre_hooks = _torch_module._global_forward_pre_hooks
_g_bwd_hooks = _torch_module._global_backward_hooks
_g_bwd_pre_hooks = _torch_module._global_backward_pre_hooks
_hndl_torch_ref = None


def _sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    count = _SM_COUNT_CACHE.get(idx)
    if count is None:
        count = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = count
    return count


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _row_launch_config(n_cols: int) -> tuple[int, int]:
    block_size = _next_pow2(max(n_cols, 16))
    if block_size <= 256:
        num_warps = 2
    elif block_size <= 1024:
        num_warps = 4
    elif block_size <= 4096:
        num_warps = 8
    else:
        num_warps = 16
    return block_size, num_warps


def _persistent_groups(n_rows: int, n_cols: int, device: torch.device) -> int:
    sms = _sm_count(device)
    if n_cols <= 256:
        target = sms * 4
    elif n_cols <= 1024:
        target = sms * 2
    else:
        target = sms
    return max(1, min(n_rows, target))


def _ispec(v: int) -> int:
    if v == 1:
        return 1
    if -2147483648 <= v <= 2147483647:
        return 16 if (v & 15) == 0 else 2
    return 64


def _fast_launch(
    kernel,
    dev_idx: int,
    gx: int,
    gy: int,
    gz: int,
    args: tuple,
    cache_key: tuple,
    **const_kwargs,
) -> None:
    """Launch a Triton kernel via its cached CompiledKernel C launcher in eager mode."""
    if _get_raw_stream is None:
        kernel[(gx, gy, gz)](*args, **const_kwargs)
        return
    entry = _COMPILED_KERNEL_CACHE.get(cache_key)
    if entry is not None:
        if len(entry) == 7:
            c_launch, cu_fn, coop, pdl, packed_meta, arg_ann, ksig = entry
            c_launch(
                gx, gy, gz, _get_raw_stream(dev_idx), cu_fn, coop, pdl,
                packed_meta, None, None, None, None, None, arg_ann, ksig, args,
            )
            return
        run_fn, cu_fn, packed_meta = entry
        run_fn(gx, gy, gz, _get_raw_stream(dev_idx), cu_fn, packed_meta, None, None, None, *args)
        return
    ck = kernel[(gx, gy, gz)](*args, **const_kwargs)
    if hasattr(ck, "_init_handles") and hasattr(ck, "run") and hasattr(ck, "packed_metadata"):
        ck._init_handles()
        if len(_COMPILED_KERNEL_CACHE) >= _MAX_KERNEL_CACHE:
            _COMPILED_KERNEL_CACHE.clear()
        runner = ck.run
        if (
            hasattr(runner, "launch")
            and getattr(runner, "global_scratch_size", 1) == 0
            and getattr(runner, "profile_scratch_size", 1) == 0
            and not getattr(runner, "gsan_enabled", True)
        ):
            _COMPILED_KERNEL_CACHE[cache_key] = (
                runner.launch,
                ck.function,
                runner.launch_cooperative_grid,
                runner.launch_pdl,
                ck.packed_metadata,
                runner.arg_annotations,
                runner.kernel_signature,
            )
        else:
            _COMPILED_KERNEL_CACHE[cache_key] = (runner, ck.function, ck.packed_metadata)


def _has_call_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
    )


def _global_call_hooks() -> bool:
    return bool(_g_fwd_hooks or _g_fwd_pre_hooks or _g_bwd_hooks or _g_bwd_pre_hooks)


def _is_forward_ad_active(*tensors: Optional[torch.Tensor]) -> bool:
    if _fwad_mod._current_level < 0 or _is_compiling():
        return False
    unpack = _fwad_mod.unpack_dual
    for tensor in tensors:
        if tensor is not None and unpack(tensor).tangent is not None:
            return True
    return False


def _is_higher_order_scope_active() -> bool:
    global _hndl_torch_ref
    rt = _hndl_torch_ref
    if rt is None:
        rt = sys.modules.get("hndl.torch")
        if rt is None:
            return False
        _hndl_torch_ref = rt
    return bool(rt._GRAD_MATH_SDPA_DEPTH or rt._JVP_ACTIVE_DEPTH) and bool(
        rt._is_grad_math_sdpa() or rt._is_jvp_active()
    )


def _record_backend(owner: Optional[nn.Module], backend: str, reason: Optional[str] = None) -> None:
    if owner is None or _is_compiling():
        return
    owner._hndl_fused_kernel_backend = backend
    if reason is None:
        if "_hndl_fused_kernel_fallback_reason" in owner.__dict__:
            del owner.__dict__["_hndl_fused_kernel_fallback_reason"]
    else:
        owner._hndl_fused_kernel_fallback_reason = reason


def prepare_fused_core_kernels(module: nn.Module, *, backend: str = "auto") -> nn.Module:
    """Configure built-in Triton core kernels on a module tree.

    ``auto`` enables fused Triton kernels whenever inputs, dtypes, devices,
    hooks, and autograd scopes are eligible, falling back transparently to
    reference PyTorch otherwise. ``triton`` requests the same path and raises
    if Triton is not installed. ``reference`` disables fused Triton kernels.
    """
    if backend not in VALID_FUSED_BACKENDS:
        raise ValueError(
            f"fused_kernels backend must be one of {VALID_FUSED_BACKENDS}, got {backend!r}"
        )
    if backend == "triton" and not TRITON_CORE_AVAILABLE:
        raise RuntimeError("Triton is not available for fused_kernels='triton'")
    enabled = backend != "reference"
    api = _FUSED_CORE_API if enabled else None
    for child in module.modules():
        child._hndl_fused_kernels = enabled
        child._hndl_fused_core = api
        child._hndl_fused_kernels_requested = backend
        child._hndl_fused_kernel_backend = "reference"
        child.__dict__.pop("_hndl_fused_kernel_fallback_reason", None)
    return module


def _is_cuda_autocast_active() -> bool:
    return bool(torch.is_autocast_enabled("cuda"))


def can_use_triton_core(
    owner: Optional[nn.Module],
    *tensors: Optional[torch.Tensor],
    extra_modules: tuple[nn.Module, ...] = (),
    require_same_dtype: bool = True,
    for_norm: bool = False,
) -> bool:
    """Return True if Triton core kernels are eligible for this call."""
    if owner is not None and not getattr(owner, "_hndl_fused_kernels", False):
        return False
    if not TRITON_CORE_AVAILABLE:
        _record_backend(owner, "reference", "triton unavailable")
        return False
    if _global_call_hooks():
        _record_backend(owner, "reference", "global hooks active")
        return False
    if owner is not None and _has_call_hooks(owner):
        _record_backend(owner, "reference", "module hooks active")
        return False
    for extra in extra_modules:
        if _has_call_hooks(extra):
            _record_backend(owner, "reference", "submodule hooks active")
            return False
    if _is_higher_order_scope_active():
        _record_backend(owner, "reference", "higher-order AD scope active")
        return False
    if _functorch_active():
        _record_backend(owner, "reference", "functorch transform active")
        return False
    if _is_forward_ad_active(*tensors):
        _record_backend(owner, "reference", "forward-mode AD active")
        return False

    ref_device = None
    ref_dtype = None
    for tensor in tensors:
        if tensor is None:
            continue
        if tensor.device.type != "cuda":
            _record_backend(owner, "reference", "non-CUDA device")
            return False
        if tensor.dtype not in _SUPPORTED_DTYPES:
            _record_backend(owner, "reference", f"unsupported dtype {tensor.dtype}")
            return False
        if tensor.numel() == 0:
            _record_backend(owner, "reference", "empty tensor")
            return False
        if ref_device is None:
            ref_device = tensor.device
            ref_dtype = tensor.dtype
        else:
            if tensor.device != ref_device:
                _record_backend(owner, "reference", "mixed devices")
                return False
            if require_same_dtype and tensor.dtype != ref_dtype:
                _record_backend(owner, "reference", "mixed dtypes")
                return False

    if ref_device is None:
        _record_backend(owner, "reference", "no tensor inputs")
        return False
    if for_norm and _is_cuda_autocast_active() and ref_dtype != torch.float32:
        _record_backend(owner, "reference", "CUDA autocast promotes norms to float32")
        return False
    return True


def mark_triton_used(owner: Optional[nn.Module]) -> None:
    _record_backend(owner, "triton", None)


def mark_reference_fallback(owner: Optional[nn.Module], reason: str) -> None:
    _record_backend(owner, "reference", reason)


# ---------------------------------------------------------------------------
# Reference pure-PyTorch math helpers (also used for double-backward / CPU)
# ---------------------------------------------------------------------------


def _rms_norm_ref(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    zero_centered: bool,
) -> torch.Tensor:
    w = (1.0 + weight) if (weight is not None and zero_centered) else weight
    if x.is_cuda and _is_cuda_autocast_active():
        return F.rms_norm(x, (x.shape[-1],), w, eps)
    calc = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    rstd = torch.rsqrt(calc.square().mean(dim=-1, keepdim=True) + eps)
    out = calc * rstd
    if w is not None:
        w_calc = w.float() if x.dtype in (torch.float16, torch.bfloat16) else w
        out = out * w_calc
    return out.to(x.dtype)


def _rms_norm_bwd_differentiable(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    zero_centered: bool,
    needs_dx: bool,
    needs_dw: bool,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    half = x.dtype in (torch.float16, torch.bfloat16)
    x_calc = x.float() if half else x
    dy_calc = grad_out.float() if half else grad_out
    rstd = torch.rsqrt(x_calc.square().mean(dim=-1, keepdim=True) + eps)
    x_hat = x_calc * rstd
    if weight is not None:
        w_calc = weight.float() if half else weight
        w_eff = (1.0 + w_calc) if zero_centered else w_calc
        m = dy_calc * w_eff
    else:
        m = dy_calc
    dx = None
    if needs_dx:
        c = (m * x_hat).mean(dim=-1, keepdim=True)
        dx = (rstd * (m - x_hat * c)).to(x.dtype)
    dw = None
    if needs_dw and weight is not None:
        reduce_dims = tuple(range(x.ndim - 1))
        dw = (
            (dy_calc * x_hat).sum(dim=reduce_dims).to(weight.dtype)
            if reduce_dims
            else (dy_calc * x_hat).to(weight.dtype)
        )
    return dx, dw


def _residual_rms_norm_ref(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    zero_centered: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    h = x + residual
    out_norm = _rms_norm_ref(h, weight, eps, zero_centered)
    return out_norm, h


def _swiglu_act_ref(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


def _swiglu_act_bwd_differentiable(
    grad_out: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    needs_dgate: bool,
    needs_dup: bool,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    half = gate.dtype in (torch.float16, torch.bfloat16)
    g = gate.float() if half else gate
    u = up.float() if half else up
    dy = grad_out.float() if half else grad_out
    sig = torch.sigmoid(g)
    silu_g = g * sig
    d_gate = (dy * u * (sig * (1.0 + g * (1.0 - sig)))).to(gate.dtype) if needs_dgate else None
    d_up = (dy * silu_g).to(up.dtype) if needs_dup else None
    return d_gate, d_up


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _normalize_rope_tables_ref(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, is_bthd: bool
) -> tuple[torch.Tensor, torch.Tensor, int]:
    t_len = x.shape[1] if is_bthd else x.shape[2]
    rdim = cos.shape[-1]
    c = cos.reshape(t_len, rdim)
    s = sin.reshape(t_len, rdim)
    if is_bthd:
        c = c.view(1, t_len, 1, rdim)
        s = s.view(1, t_len, 1, rdim)
    else:
        c = c.view(1, 1, t_len, rdim)
        s = s.view(1, 1, t_len, rdim)
    return c, s, rdim


def _rope_ref(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, is_bthd: bool) -> torch.Tensor:
    c, s, rdim = _normalize_rope_tables_ref(x, cos, sin, is_bthd)
    if rdim == x.shape[-1]:
        return x * c + _rotate_half(x) * s
    x_rot = x[..., :rdim]
    return torch.cat((x_rot * c + _rotate_half(x_rot) * s, x[..., rdim:]), dim=-1)


def _rope_bwd_ref(dy: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, is_bthd: bool) -> torch.Tensor:
    c, s, rdim = _normalize_rope_tables_ref(dy, cos, sin, is_bthd)
    if rdim == dy.shape[-1]:
        return dy * c - _rotate_half(dy) * s
    dy_rot = dy[..., :rdim]
    return torch.cat((dy_rot * c - _rotate_half(dy_rot) * s, dy[..., rdim:]), dim=-1)


def _adaln_zero_mod_ref(
    x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, eps: float
) -> torch.Tensor:
    normed = F.layer_norm(x, (x.shape[-1],), eps=eps)
    if shift.ndim == 2:
        shift = shift.unsqueeze(1)
        scale = scale.unsqueeze(1)
    return (1.0 + scale) * normed + shift


def _adaln_zero_mod_bwd_differentiable(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
    needs_dx: bool,
    needs_dshift: bool,
    needs_dscale: bool,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    half = x.dtype in (torch.float16, torch.bfloat16)
    x_calc = x.float() if half else x
    dy_calc = grad_out.float() if half else grad_out
    sc_calc = scale.float() if half else scale
    per_token = scale.ndim == 3
    mean = x_calc.mean(dim=-1, keepdim=True)
    xc = x_calc - mean
    rstd = torch.rsqrt(xc.square().mean(dim=-1, keepdim=True) + eps)
    x_hat = xc * rstd

    dx = None
    if needs_dx:
        one_plus_sc = (1.0 + sc_calc) if per_token else (1.0 + sc_calc).unsqueeze(1)
        m = dy_calc * one_plus_sc
        c1 = m.mean(dim=-1, keepdim=True)
        c2 = (m * x_hat).mean(dim=-1, keepdim=True)
        dx = (rstd * (m - c1 - x_hat * c2)).to(x.dtype)

    dshift = None
    if needs_dshift:
        dshift = dy_calc.to(scale.dtype) if per_token else dy_calc.sum(dim=1).to(scale.dtype)

    dscale = None
    if needs_dscale:
        prod = dy_calc * x_hat
        dscale = prod.to(scale.dtype) if per_token else prod.sum(dim=1).to(scale.dtype)

    return dx, dshift, dscale


# ---------------------------------------------------------------------------
# Triton 3.9 Kernels
# ---------------------------------------------------------------------------

if TRITON_CORE_AVAILABLE:

    @triton.jit
    def _reduce_rows_to_vec_kernel(
        PARTIAL_ptr,
        OUT_ptr,
        G,
        N,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = cols < N
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        for g in range(0, G):
            val = tl.load(PARTIAL_ptr + tl.cast(g, tl.int64) * N + cols, mask=mask, other=0.0)
            acc += val
        tl.store(OUT_ptr + cols, acc.to(OUT_ptr.dtype.element_ty), mask=mask)

    # ---- Kernel 1: RMSNorm Forward & Backward ----

    @triton.jit
    def _rms_norm_fwd_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        RSTD_ptr,
        stride_xm,
        stride_ym,
        N,
        eps,
        HAS_WEIGHT: tl.constexpr,
        ZERO_CENTERED: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = tl.rsqrt(mean_sq + eps)
        tl.store(RSTD_ptr + row, rstd)
        y = x * rstd
        if HAS_WEIGHT:
            w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            if ZERO_CENTERED:
                w = 1.0 + w
            y = y * w
        tl.store(Y_ptr + row * stride_ym + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rms_norm_fwd_tiled_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        RSTD_ptr,
        stride_xm,
        stride_ym,
        N,
        eps,
        HAS_WEIGHT: tl.constexpr,
        ZERO_CENTERED: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        sum_sq = 0.0
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            sum_sq += tl.sum(x * x, axis=0)
        rstd = tl.rsqrt(sum_sq / N + eps)
        tl.store(RSTD_ptr + row, rstd)
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            y = x * rstd
            if HAS_WEIGHT:
                w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                if ZERO_CENTERED:
                    w = 1.0 + w
                y = y * w
            tl.store(Y_ptr + row * stride_ym + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rms_norm_bwd_kernel(
        DY_ptr,
        X_ptr,
        W_ptr,
        RSTD_ptr,
        DX_ptr,
        PARTIAL_DW_ptr,
        stride_dym,
        stride_xm,
        stride_dxm,
        M,
        N,
        HAS_WEIGHT: tl.constexpr,
        ZERO_CENTERED: tl.constexpr,
        NEEDS_DX: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N

        if HAS_WEIGHT:
            w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            if ZERO_CENTERED:
                w = 1.0 + w

        if NEEDS_DW:
            dw_acc = tl.zeros([BLOCK_N], dtype=tl.float32)

        for row in range(pid, M, num_progs):
            row_i64 = tl.cast(row, tl.int64)
            x = tl.load(X_ptr + row_i64 * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + row_i64 * stride_dym + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(RSTD_ptr + row_i64)
            x_hat = x * rstd
            if NEEDS_DW:
                dw_acc += dy * x_hat
            if NEEDS_DX:
                if HAS_WEIGHT:
                    m = dy * w
                else:
                    m = dy
                c = tl.sum(m * x_hat, axis=0) / N
                dx = rstd * (m - x_hat * c)
                tl.store(DX_ptr + row_i64 * stride_dxm + cols, dx.to(DX_ptr.dtype.element_ty), mask=mask)

        if NEEDS_DW:
            tl.store(PARTIAL_DW_ptr + pid.to(tl.int64) * N + cols, dw_acc, mask=mask)

    @triton.jit
    def _rms_norm_bwd_tiled_dx_kernel(
        DY_ptr,
        X_ptr,
        W_ptr,
        RSTD_ptr,
        DX_ptr,
        stride_dym,
        stride_xm,
        stride_dxm,
        N,
        HAS_WEIGHT: tl.constexpr,
        ZERO_CENTERED: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        rstd = tl.load(RSTD_ptr + row)
        dot = 0.0
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + row * stride_dym + cols, mask=mask, other=0.0).to(tl.float32)
            x_hat = x * rstd
            if HAS_WEIGHT:
                w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                if ZERO_CENTERED:
                    w = 1.0 + w
                m = dy * w
            else:
                m = dy
            dot += tl.sum(m * x_hat, axis=0)
        c = dot / N
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + row * stride_dym + cols, mask=mask, other=0.0).to(tl.float32)
            x_hat = x * rstd
            if HAS_WEIGHT:
                w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                if ZERO_CENTERED:
                    w = 1.0 + w
                m = dy * w
            else:
                m = dy
            dx = rstd * (m - x_hat * c)
            tl.store(DX_ptr + row * stride_dxm + cols, dx.to(DX_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rms_norm_bwd_tiled_dw_kernel(
        DY_ptr,
        X_ptr,
        RSTD_ptr,
        DW_ptr,
        stride_dym,
        stride_xm,
        M,
        N,
        BLOCK_N: tl.constexpr,
    ):
        col_blk = tl.program_id(0)
        cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = cols < N
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        for row in range(0, M):
            row_i64 = tl.cast(row, tl.int64)
            x = tl.load(X_ptr + row_i64 * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + row_i64 * stride_dym + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(RSTD_ptr + row_i64)
            acc += dy * (x * rstd)
        tl.store(DW_ptr + cols, acc.to(DW_ptr.dtype.element_ty), mask=mask)

    # ---- Kernel 2: Residual + RMSNorm Forward & Backward ----

    @triton.jit
    def _residual_rms_norm_fwd_kernel(
        X_ptr,
        RES_ptr,
        W_ptr,
        Y_ptr,
        H_ptr,
        RSTD_ptr,
        stride_xm,
        stride_rm,
        stride_ym,
        stride_hm,
        N,
        eps,
        HAS_WEIGHT: tl.constexpr,
        ZERO_CENTERED: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(RES_ptr + row * stride_rm + cols, mask=mask, other=0.0).to(tl.float32)
        h_cast = (x + r).to(H_ptr.dtype.element_ty)
        tl.store(H_ptr + row * stride_hm + cols, h_cast, mask=mask)
        h_stat = h_cast.to(tl.float32)
        mean_sq = tl.sum(h_stat * h_stat, axis=0) / N
        rstd = tl.rsqrt(mean_sq + eps)
        tl.store(RSTD_ptr + row, rstd)
        y = h_stat * rstd
        if HAS_WEIGHT:
            w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            if ZERO_CENTERED:
                w = 1.0 + w
            y = y * w
        tl.store(Y_ptr + row * stride_ym + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _residual_rms_norm_fwd_tiled_kernel(
        X_ptr,
        RES_ptr,
        W_ptr,
        Y_ptr,
        H_ptr,
        RSTD_ptr,
        stride_xm,
        stride_rm,
        stride_ym,
        stride_hm,
        N,
        eps,
        HAS_WEIGHT: tl.constexpr,
        ZERO_CENTERED: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        sum_sq = 0.0
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            r = tl.load(RES_ptr + row * stride_rm + cols, mask=mask, other=0.0).to(tl.float32)
            h_cast = (x + r).to(H_ptr.dtype.element_ty)
            tl.store(H_ptr + row * stride_hm + cols, h_cast, mask=mask)
            h_stat = h_cast.to(tl.float32)
            sum_sq += tl.sum(h_stat * h_stat, axis=0)
        rstd = tl.rsqrt(sum_sq / N + eps)
        tl.store(RSTD_ptr + row, rstd)
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            h_stat = tl.load(H_ptr + row * stride_hm + cols, mask=mask, other=0.0).to(tl.float32)
            y = h_stat * rstd
            if HAS_WEIGHT:
                w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                if ZERO_CENTERED:
                    w = 1.0 + w
                y = y * w
            tl.store(Y_ptr + row * stride_ym + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _residual_rms_norm_bwd_kernel(
        DY_ptr,
        DH_IN_ptr,
        H_ptr,
        W_ptr,
        RSTD_ptr,
        DH_OUT_ptr,
        PARTIAL_DW_ptr,
        stride_dym,
        stride_dhm,
        stride_hm,
        stride_outm,
        M,
        N,
        HAS_WEIGHT: tl.constexpr,
        ZERO_CENTERED: tl.constexpr,
        HAS_DH_IN: tl.constexpr,
        NEEDS_DH: tl.constexpr,
        NEEDS_DW: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N

        if HAS_WEIGHT:
            w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            if ZERO_CENTERED:
                w = 1.0 + w

        if NEEDS_DW:
            dw_acc = tl.zeros([BLOCK_N], dtype=tl.float32)

        for row in range(pid, M, num_progs):
            row_i64 = tl.cast(row, tl.int64)
            h = tl.load(H_ptr + row_i64 * stride_hm + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + row_i64 * stride_dym + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(RSTD_ptr + row_i64)
            x_hat = h * rstd
            if NEEDS_DW:
                dw_acc += dy * x_hat
            if NEEDS_DH:
                if HAS_WEIGHT:
                    m = dy * w
                else:
                    m = dy
                c = tl.sum(m * x_hat, axis=0) / N
                dh = rstd * (m - x_hat * c)
                if HAS_DH_IN:
                    dh_in = tl.load(DH_IN_ptr + row_i64 * stride_dhm + cols, mask=mask, other=0.0).to(tl.float32)
                    dh = dh + dh_in
                tl.store(DH_OUT_ptr + row_i64 * stride_outm + cols, dh.to(DH_OUT_ptr.dtype.element_ty), mask=mask)

        if NEEDS_DW:
            tl.store(PARTIAL_DW_ptr + pid.to(tl.int64) * N + cols, dw_acc, mask=mask)

    @triton.jit
    def _residual_rms_norm_bwd_tiled_dh_kernel(
        DY_ptr,
        DH_IN_ptr,
        H_ptr,
        W_ptr,
        RSTD_ptr,
        DH_OUT_ptr,
        stride_dym,
        stride_dhm,
        stride_hm,
        stride_outm,
        N,
        HAS_WEIGHT: tl.constexpr,
        ZERO_CENTERED: tl.constexpr,
        HAS_DH_IN: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        rstd = tl.load(RSTD_ptr + row)
        dot = 0.0
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            h = tl.load(H_ptr + row * stride_hm + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + row * stride_dym + cols, mask=mask, other=0.0).to(tl.float32)
            x_hat = h * rstd
            if HAS_WEIGHT:
                w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                if ZERO_CENTERED:
                    w = 1.0 + w
                m = dy * w
            else:
                m = dy
            dot += tl.sum(m * x_hat, axis=0)
        c = dot / N
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            h = tl.load(H_ptr + row * stride_hm + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + row * stride_dym + cols, mask=mask, other=0.0).to(tl.float32)
            x_hat = h * rstd
            if HAS_WEIGHT:
                w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                if ZERO_CENTERED:
                    w = 1.0 + w
                m = dy * w
            else:
                m = dy
            dh = rstd * (m - x_hat * c)
            if HAS_DH_IN:
                dh_in = tl.load(DH_IN_ptr + row * stride_dhm + cols, mask=mask, other=0.0).to(tl.float32)
                dh = dh + dh_in
            tl.store(DH_OUT_ptr + row * stride_outm + cols, dh.to(DH_OUT_ptr.dtype.element_ty), mask=mask)

    # ---- Kernel 3: SwiGLU Activation Forward & Backward ----

    @triton.jit
    def _swiglu_act_fwd_1d_kernel(
        GATE_ptr,
        UP_ptr,
        OUT_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        g = tl.load(GATE_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(UP_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = (g * tl.sigmoid(g) * u).to(OUT_ptr.dtype.element_ty)
        tl.store(OUT_ptr + offs, out, mask=mask)

    @triton.jit
    def _swiglu_act_fwd_2d_kernel(
        GATE_ptr,
        UP_ptr,
        OUT_ptr,
        stride_gm,
        stride_um,
        stride_om,
        N,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col_blk = tl.program_id(1)
        cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = cols < N
        g = tl.load(GATE_ptr + row * stride_gm + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(UP_ptr + row * stride_um + cols, mask=mask, other=0.0).to(tl.float32)
        out = (g * tl.sigmoid(g) * u).to(OUT_ptr.dtype.element_ty)
        tl.store(OUT_ptr + row * stride_om + cols, out, mask=mask)

    @triton.jit
    def _swiglu_act_bwd_1d_kernel(
        DY_ptr,
        GATE_ptr,
        UP_ptr,
        DGATE_ptr,
        DUP_ptr,
        n_elements,
        NEEDS_DGATE: tl.constexpr,
        NEEDS_DUP: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        dy = tl.load(DY_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(GATE_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        if NEEDS_DUP:
            dup = (dy * (g * sig)).to(DUP_ptr.dtype.element_ty)
            tl.store(DUP_ptr + offs, dup, mask=mask)
        if NEEDS_DGATE:
            u = tl.load(UP_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            dgate = (dy * u * (sig * (1.0 + g * (1.0 - sig)))).to(DGATE_ptr.dtype.element_ty)
            tl.store(DGATE_ptr + offs, dgate, mask=mask)

    @triton.jit
    def _swiglu_act_bwd_2d_kernel(
        DY_ptr,
        GATE_ptr,
        UP_ptr,
        DGATE_ptr,
        DUP_ptr,
        stride_dym,
        stride_gm,
        stride_um,
        stride_dgm,
        stride_dum,
        N,
        NEEDS_DGATE: tl.constexpr,
        NEEDS_DUP: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col_blk = tl.program_id(1)
        cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = cols < N
        dy = tl.load(DY_ptr + row * stride_dym + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(GATE_ptr + row * stride_gm + cols, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        if NEEDS_DUP:
            dup = (dy * (g * sig)).to(DUP_ptr.dtype.element_ty)
            tl.store(DUP_ptr + row * stride_dum + cols, dup, mask=mask)
        if NEEDS_DGATE:
            u = tl.load(UP_ptr + row * stride_um + cols, mask=mask, other=0.0).to(tl.float32)
            dgate = (dy * u * (sig * (1.0 + g * (1.0 - sig)))).to(DGATE_ptr.dtype.element_ty)
            tl.store(DGATE_ptr + row * stride_dgm + cols, dgate, mask=mask)

    # ---- Kernel 4: Axial RoPE Forward & Inverse-Rotation Backward ----

    @triton.jit
    def _rope_kernel(
        X_ptr,
        COS_ptr,
        SIN_ptr,
        OUT_ptr,
        sxb,
        sxh,
        sxt,
        sxd,
        sob,
        soh,
        sot,
        sod,
        stride_ct,
        stride_st,
        T,
        H,
        HALF,
        ROTARY_DIM,
        HEAD_DIM,
        IS_BACKWARD: tl.constexpr,
        HAS_PASSTHROUGH: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bt = tl.program_id(0)
        h_blk = tl.program_id(1)
        b = (bt // T).to(tl.int64)
        t = (bt % T).to(tl.int64)

        h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < H
        h_i64 = h_offs[:, None].to(tl.int64)

        base_x = b * sxb + h_i64 * sxh + t * sxt
        base_o = b * sob + h_i64 * soh + t * sot

        for d_base in range(0, HALF, BLOCK_D):
            d_offs = d_base + tl.arange(0, BLOCK_D)
            d_mask = d_offs < HALF
            mask_2d = h_mask[:, None] & d_mask[None, :]
            d_i64 = d_offs[None, :].to(tl.int64)

            c = tl.load(COS_ptr + t * stride_ct + d_offs, mask=d_mask, other=1.0).to(tl.float32)
            s = tl.load(SIN_ptr + t * stride_st + d_offs, mask=d_mask, other=0.0).to(tl.float32)

            x1 = tl.load(X_ptr + base_x + d_i64 * sxd, mask=mask_2d, other=0.0).to(tl.float32)
            x2 = tl.load(X_ptr + base_x + (d_i64 + HALF) * sxd, mask=mask_2d, other=0.0).to(tl.float32)

            if IS_BACKWARD:
                y1 = x1 * c[None, :] + x2 * s[None, :]
                y2 = x2 * c[None, :] - x1 * s[None, :]
            else:
                y1 = x1 * c[None, :] - x2 * s[None, :]
                y2 = x2 * c[None, :] + x1 * s[None, :]

            tl.store(OUT_ptr + base_o + d_i64 * sod, y1.to(OUT_ptr.dtype.element_ty), mask=mask_2d)
            tl.store(OUT_ptr + base_o + (d_i64 + HALF) * sod, y2.to(OUT_ptr.dtype.element_ty), mask=mask_2d)

        if HAS_PASSTHROUGH:
            for p_base in range(ROTARY_DIM, HEAD_DIM, BLOCK_D):
                p_offs = p_base + tl.arange(0, BLOCK_D)
                p_mask = h_mask[:, None] & (p_offs[None, :] < HEAD_DIM)
                p_i64 = p_offs[None, :].to(tl.int64)
                xp = tl.load(X_ptr + base_x + p_i64 * sxd, mask=p_mask, other=0.0)
                tl.store(OUT_ptr + base_o + p_i64 * sod, xp, mask=p_mask)

    # ---- Kernel 5: AdaLN-Zero Modulation Forward & Backward ----

    @triton.jit
    def _adaln_zero_mod_fwd_kernel(
        X_ptr,
        SHIFT_ptr,
        SCALE_ptr,
        OUT_ptr,
        MEAN_ptr,
        RSTD_ptr,
        stride_xm,
        stride_sh_row,
        stride_sc_row,
        stride_om,
        T,
        D,
        eps,
        PER_TOKEN: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        mod_row = row if PER_TOKEN else (row // T)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D

        x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x, axis=0) / D
        xc = tl.where(mask, x - mean, 0.0)
        var = tl.sum(xc * xc, axis=0) / D
        rstd = tl.rsqrt(var + eps)
        x_hat = xc * rstd

        sh = tl.load(SHIFT_ptr + mod_row * stride_sh_row + cols, mask=mask, other=0.0).to(tl.float32)
        sc = tl.load(SCALE_ptr + mod_row * stride_sc_row + cols, mask=mask, other=0.0).to(tl.float32)
        out = (x_hat * (1.0 + sc) + sh).to(OUT_ptr.dtype.element_ty)

        tl.store(MEAN_ptr + row, mean)
        tl.store(RSTD_ptr + row, rstd)
        tl.store(OUT_ptr + row * stride_om + cols, out, mask=mask)

    @triton.jit
    def _adaln_zero_mod_fwd_tiled_kernel(
        X_ptr,
        SHIFT_ptr,
        SCALE_ptr,
        OUT_ptr,
        MEAN_ptr,
        RSTD_ptr,
        stride_xm,
        stride_sh_row,
        stride_sc_row,
        stride_om,
        T,
        D,
        eps,
        PER_TOKEN: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        mod_row = row if PER_TOKEN else (row // T)
        sum_x = 0.0
        for off in range(0, D, BLOCK_D):
            cols = off + tl.arange(0, BLOCK_D)
            mask = cols < D
            x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            sum_x += tl.sum(x, axis=0)
        mean = sum_x / D
        sum_sq = 0.0
        for off in range(0, D, BLOCK_D):
            cols = off + tl.arange(0, BLOCK_D)
            mask = cols < D
            x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            xc = tl.where(mask, x - mean, 0.0)
            sum_sq += tl.sum(xc * xc, axis=0)
        rstd = tl.rsqrt(sum_sq / D + eps)
        tl.store(MEAN_ptr + row, mean)
        tl.store(RSTD_ptr + row, rstd)
        for off in range(0, D, BLOCK_D):
            cols = off + tl.arange(0, BLOCK_D)
            mask = cols < D
            x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            x_hat = (x - mean) * rstd
            sh = tl.load(SHIFT_ptr + mod_row * stride_sh_row + cols, mask=mask, other=0.0).to(tl.float32)
            sc = tl.load(SCALE_ptr + mod_row * stride_sc_row + cols, mask=mask, other=0.0).to(tl.float32)
            out = (x_hat * (1.0 + sc) + sh).to(OUT_ptr.dtype.element_ty)
            tl.store(OUT_ptr + row * stride_om + cols, out, mask=mask)

    @triton.jit
    def _adaln_zero_mod_bwd_global_kernel(
        DY_ptr,
        X_ptr,
        SCALE_ptr,
        MEAN_ptr,
        RSTD_ptr,
        DX_ptr,
        PSHIFT_ptr,
        PSCALE_ptr,
        stride_dym,
        stride_xm,
        stride_sc_b,
        stride_dxm,
        T,
        D,
        T_BLOCKS,
        NEEDS_DX: tl.constexpr,
        NEEDS_DSHIFT: tl.constexpr,
        NEEDS_DSCALE: tl.constexpr,
        DIRECT_STORE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        tb = tl.program_id(1)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D

        if NEEDS_DX:
            sc = tl.load(SCALE_ptr + b * stride_sc_b + cols, mask=mask, other=0.0).to(tl.float32)
            one_plus_sc = 1.0 + sc

        if NEEDS_DSHIFT:
            dsh_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        if NEEDS_DSCALE:
            dsc_acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for t in range(tb, T, T_BLOCKS):
            row = b * T + t
            dy = tl.load(DY_ptr + row * stride_dym + cols, mask=mask, other=0.0).to(tl.float32)
            if NEEDS_DSHIFT:
                dsh_acc += dy
            if NEEDS_DX or NEEDS_DSCALE:
                x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
                mean = tl.load(MEAN_ptr + row)
                rstd = tl.load(RSTD_ptr + row)
                x_hat = tl.where(mask, (x - mean) * rstd, 0.0)
                if NEEDS_DSCALE:
                    dsc_acc += dy * x_hat
                if NEEDS_DX:
                    m = tl.where(mask, dy * one_plus_sc, 0.0)
                    c1 = tl.sum(m, axis=0) / D
                    c2 = tl.sum(m * x_hat, axis=0) / D
                    dx = rstd * (m - c1 - x_hat * c2)
                    tl.store(DX_ptr + row * stride_dxm + cols, dx.to(DX_ptr.dtype.element_ty), mask=mask)

        out_row = b if DIRECT_STORE else (b * T_BLOCKS + tb)
        if NEEDS_DSHIFT:
            val_sh = dsh_acc.to(PSHIFT_ptr.dtype.element_ty) if DIRECT_STORE else dsh_acc
            tl.store(PSHIFT_ptr + out_row * D + cols, val_sh, mask=mask)
        if NEEDS_DSCALE:
            val_sc = dsc_acc.to(PSCALE_ptr.dtype.element_ty) if DIRECT_STORE else dsc_acc
            tl.store(PSCALE_ptr + out_row * D + cols, val_sc, mask=mask)

    @triton.jit
    def _reduce_adaln_partials_kernel(
        PSHIFT_ptr,
        PSCALE_ptr,
        DSHIFT_ptr,
        DSCALE_ptr,
        T_BLOCKS,
        D,
        NEEDS_DSHIFT: tl.constexpr,
        NEEDS_DSCALE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        col_blk = tl.program_id(1)
        cols = col_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = cols < D
        base = b * T_BLOCKS * D

        if NEEDS_DSHIFT:
            acc_sh = tl.zeros([BLOCK_D], dtype=tl.float32)
        if NEEDS_DSCALE:
            acc_sc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for tb in range(0, T_BLOCKS):
            off = base + tl.cast(tb, tl.int64) * D + cols
            if NEEDS_DSHIFT:
                acc_sh += tl.load(PSHIFT_ptr + off, mask=mask, other=0.0)
            if NEEDS_DSCALE:
                acc_sc += tl.load(PSCALE_ptr + off, mask=mask, other=0.0)

        if NEEDS_DSHIFT:
            tl.store(DSHIFT_ptr + b * D + cols, acc_sh.to(DSHIFT_ptr.dtype.element_ty), mask=mask)
        if NEEDS_DSCALE:
            tl.store(DSCALE_ptr + b * D + cols, acc_sc.to(DSCALE_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _adaln_zero_mod_bwd_pertoken_kernel(
        DY_ptr,
        X_ptr,
        SCALE_ptr,
        MEAN_ptr,
        RSTD_ptr,
        DX_ptr,
        DSCALE_ptr,
        stride_dym,
        stride_xm,
        stride_scm,
        stride_dxm,
        stride_dscm,
        D,
        NEEDS_DX: tl.constexpr,
        NEEDS_DSCALE: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < D

        x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY_ptr + row * stride_dym + cols, mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(MEAN_ptr + row)
        rstd = tl.load(RSTD_ptr + row)
        x_hat = tl.where(mask, (x - mean) * rstd, 0.0)

        if NEEDS_DSCALE:
            dsc = (dy * x_hat).to(DSCALE_ptr.dtype.element_ty)
            tl.store(DSCALE_ptr + row * stride_dscm + cols, dsc, mask=mask)

        if NEEDS_DX:
            sc = tl.load(SCALE_ptr + row * stride_scm + cols, mask=mask, other=0.0).to(tl.float32)
            m = tl.where(mask, dy * (1.0 + sc), 0.0)
            c1 = tl.sum(m, axis=0) / D
            c2 = tl.sum(m * x_hat, axis=0) / D
            dx = rstd * (m - c1 - x_hat * c2)
            tl.store(DX_ptr + row * stride_dxm + cols, dx.to(DX_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _adaln_zero_mod_bwd_tiled_dx_kernel(
        DY_ptr,
        X_ptr,
        SCALE_ptr,
        MEAN_ptr,
        RSTD_ptr,
        DX_ptr,
        stride_dym,
        stride_xm,
        stride_sc_row,
        stride_dxm,
        T,
        D,
        PER_TOKEN: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        mod_row = row if PER_TOKEN else (row // T)
        mean = tl.load(MEAN_ptr + row)
        rstd = tl.load(RSTD_ptr + row)
        sum_m = 0.0
        sum_mx = 0.0
        for off in range(0, D, BLOCK_D):
            cols = off + tl.arange(0, BLOCK_D)
            mask = cols < D
            x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + row * stride_dym + cols, mask=mask, other=0.0).to(tl.float32)
            sc = tl.load(SCALE_ptr + mod_row * stride_sc_row + cols, mask=mask, other=0.0).to(tl.float32)
            x_hat = tl.where(mask, (x - mean) * rstd, 0.0)
            m = tl.where(mask, dy * (1.0 + sc), 0.0)
            sum_m += tl.sum(m, axis=0)
            sum_mx += tl.sum(m * x_hat, axis=0)
        c1 = sum_m / D
        c2 = sum_mx / D
        for off in range(0, D, BLOCK_D):
            cols = off + tl.arange(0, BLOCK_D)
            mask = cols < D
            x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + row * stride_dym + cols, mask=mask, other=0.0).to(tl.float32)
            sc = tl.load(SCALE_ptr + mod_row * stride_sc_row + cols, mask=mask, other=0.0).to(tl.float32)
            x_hat = tl.where(mask, (x - mean) * rstd, 0.0)
            m = tl.where(mask, dy * (1.0 + sc), 0.0)
            dx = rstd * (m - c1 - x_hat * c2)
            tl.store(DX_ptr + row * stride_dxm + cols, dx.to(DX_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# Internal helpers for 2D row-strided zero-copy views & shared launchers
# ---------------------------------------------------------------------------


def _as_2d_row_strided(t: torch.Tensor) -> tuple[torch.Tensor, int, int, int]:
    """Return a 2D view [M, N] with unit last-dim stride (zero-copy when possible)."""
    n_cols = t.shape[-1]
    n_rows = t.numel() // n_cols
    if t.is_contiguous():
        return t.reshape(n_rows, n_cols), n_rows, n_cols, n_cols
    if t.stride(-1) == 1 and t.ndim == 2:
        return t, n_rows, n_cols, t.stride(0)
    if t.stride(-1) == 1 and t.ndim == 3 and t.stride(0) == t.shape[1] * t.stride(1):
        t2 = torch.as_strided(t, (n_rows, n_cols), (t.stride(1), 1), t.storage_offset())
        return t2, n_rows, n_cols, t.stride(1)
    tc = t.contiguous()
    return tc.reshape(n_rows, n_cols), n_rows, n_cols, n_cols


def _dev_idx(t: torch.Tensor) -> int:
    idx = t.device.index
    return idx if idx is not None else torch.cuda.current_device()


# ---------------------------------------------------------------------------
# Shared Triton Launch Implementations (eager fast-launch OR compile wrap_triton)
# ---------------------------------------------------------------------------


def _run_rms_norm_fwd(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    zero_centered: bool,
    *,
    for_op: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_2d, m, n, stride_xm = _as_2d_row_strided(x)
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    rstd = torch.empty((m,), device=x.device, dtype=torch.float32)
    has_weight = weight is not None
    w_buf = weight.contiguous() if has_weight else x_2d

    if n <= _SINGLE_PASS_MAX_N:
        block_n, num_warps = _row_launch_config(n)
        if for_op:
            _launch_for_op(_rms_norm_fwd_kernel)[(m,)](
                x_2d, w_buf, out, rstd, stride_xm, n, n, eps,
                HAS_WEIGHT=has_weight, ZERO_CENTERED=zero_centered,
                BLOCK_N=block_n, num_warps=num_warps,
            )
        else:
            _fast_launch(
                _rms_norm_fwd_kernel, _dev_idx(x), m, 1, 1,
                (x_2d, w_buf, out, rstd, stride_xm, n, n, eps),
                (1, _dev_idx(x), x.dtype, has_weight, zero_centered, block_n, num_warps,
                 (x_2d.data_ptr() & 15) == 0, (w_buf.data_ptr() & 15) == 0,
                 _ispec(stride_xm), _ispec(n)),
                HAS_WEIGHT=has_weight, ZERO_CENTERED=zero_centered,
                BLOCK_N=block_n, num_warps=num_warps,
            )
    else:
        if for_op:
            _launch_for_op(_rms_norm_fwd_tiled_kernel)[(m,)](
                x_2d, w_buf, out, rstd, stride_xm, n, n, eps,
                HAS_WEIGHT=has_weight, ZERO_CENTERED=zero_centered,
                BLOCK_N=_TILED_BLOCK_N, num_warps=8,
            )
        else:
            _fast_launch(
                _rms_norm_fwd_tiled_kernel, _dev_idx(x), m, 1, 1,
                (x_2d, w_buf, out, rstd, stride_xm, n, n, eps),
                (2, _dev_idx(x), x.dtype, has_weight, zero_centered,
                 (x_2d.data_ptr() & 15) == 0, (w_buf.data_ptr() & 15) == 0,
                 _ispec(stride_xm), _ispec(n)),
                HAS_WEIGHT=has_weight, ZERO_CENTERED=zero_centered,
                BLOCK_N=_TILED_BLOCK_N, num_warps=8,
            )
    return out, rstd


def _run_rms_norm_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    rstd: torch.Tensor,
    zero_centered: bool,
    needs_dx: bool,
    needs_dw: bool,
    *,
    for_op: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    dy_2d, m, n, stride_dym = _as_2d_row_strided(dy)
    x_2d, _, _, stride_xm = _as_2d_row_strided(x)
    has_weight = weight is not None
    w_buf = weight.contiguous() if has_weight else x_2d
    compute_dw = bool(needs_dw and has_weight)
    dx = torch.empty(x.shape, device=x.device, dtype=x.dtype) if needs_dx else x.new_empty(0)
    didx = _dev_idx(x)

    if n <= _SINGLE_PASS_MAX_N:
        block_n, num_warps = _row_launch_config(n)
        if compute_dw:
            g = _persistent_groups(m, n, x.device)
            partial_dw = torch.empty((g, n), device=x.device, dtype=torch.float32)
        else:
            g = m
            partial_dw = x.new_empty(0, dtype=torch.float32)

        if for_op:
            _launch_for_op(_rms_norm_bwd_kernel)[(g,)](
                dy_2d, x_2d, w_buf, rstd, dx, partial_dw,
                stride_dym, stride_xm, n, m, n,
                HAS_WEIGHT=has_weight, ZERO_CENTERED=zero_centered,
                NEEDS_DX=needs_dx, NEEDS_DW=compute_dw,
                BLOCK_N=block_n, num_warps=num_warps,
            )
        else:
            _fast_launch(
                _rms_norm_bwd_kernel, didx, g, 1, 1,
                (dy_2d, x_2d, w_buf, rstd, dx, partial_dw, stride_dym, stride_xm, n, m, n),
                (3, didx, x.dtype, has_weight, zero_centered, needs_dx, compute_dw, block_n, num_warps,
                 (dy_2d.data_ptr() & 15) == 0, (x_2d.data_ptr() & 15) == 0, (w_buf.data_ptr() & 15) == 0,
                 _ispec(stride_dym), _ispec(stride_xm), _ispec(n), _ispec(m)),
                HAS_WEIGHT=has_weight, ZERO_CENTERED=zero_centered,
                NEEDS_DX=needs_dx, NEEDS_DW=compute_dw,
                BLOCK_N=block_n, num_warps=num_warps,
            )
        if compute_dw:
            if g == 1:
                dw = partial_dw.squeeze(0).to(weight.dtype)
            else:
                dw = torch.empty((n,), device=x.device, dtype=weight.dtype)
                rb = min(1024, _next_pow2(max(n, 16)))
                gx_r = (n + rb - 1) // rb
                if for_op:
                    _launch_for_op(_reduce_rows_to_vec_kernel)[(gx_r,)](
                        partial_dw, dw, g, n, BLOCK_N=rb, num_warps=4
                    )
                else:
                    _fast_launch(
                        _reduce_rows_to_vec_kernel, didx, gx_r, 1, 1,
                        (partial_dw, dw, g, n),
                        (4, didx, weight.dtype, rb, _ispec(g), _ispec(n)),
                        BLOCK_N=rb, num_warps=4,
                    )
        else:
            dw = x.new_empty(0)
    else:
        if needs_dx:
            if for_op:
                _launch_for_op(_rms_norm_bwd_tiled_dx_kernel)[(m,)](
                    dy_2d, x_2d, w_buf, rstd, dx, stride_dym, stride_xm, n, n,
                    HAS_WEIGHT=has_weight, ZERO_CENTERED=zero_centered,
                    BLOCK_N=_TILED_BLOCK_N, num_warps=8,
                )
            else:
                _fast_launch(
                    _rms_norm_bwd_tiled_dx_kernel, didx, m, 1, 1,
                    (dy_2d, x_2d, w_buf, rstd, dx, stride_dym, stride_xm, n, n),
                    (5, didx, x.dtype, has_weight, zero_centered,
                     (dy_2d.data_ptr() & 15) == 0, (x_2d.data_ptr() & 15) == 0, (w_buf.data_ptr() & 15) == 0,
                     _ispec(stride_dym), _ispec(stride_xm), _ispec(n)),
                    HAS_WEIGHT=has_weight, ZERO_CENTERED=zero_centered,
                    BLOCK_N=_TILED_BLOCK_N, num_warps=8,
                )
        if compute_dw:
            dw = torch.empty((n,), device=x.device, dtype=weight.dtype)
            block_dw = 1024
            gx_dw = (n + block_dw - 1) // block_dw
            if for_op:
                _launch_for_op(_rms_norm_bwd_tiled_dw_kernel)[(gx_dw,)](
                    dy_2d, x_2d, rstd, dw, stride_dym, stride_xm, m, n,
                    BLOCK_N=block_dw, num_warps=4,
                )
            else:
                _fast_launch(
                    _rms_norm_bwd_tiled_dw_kernel, didx, gx_dw, 1, 1,
                    (dy_2d, x_2d, rstd, dw, stride_dym, stride_xm, m, n),
                    (6, didx, x.dtype, (dy_2d.data_ptr() & 15) == 0, (x_2d.data_ptr() & 15) == 0,
                     _ispec(stride_dym), _ispec(stride_xm), _ispec(m), _ispec(n)),
                    BLOCK_N=block_dw, num_warps=4,
                )
        else:
            dw = x.new_empty(0)
    return dx, dw


def _run_residual_rms_norm_fwd(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    zero_centered: bool,
    *,
    for_op: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x_2d, m, n, stride_xm = _as_2d_row_strided(x)
    r_2d, _, _, stride_rm = _as_2d_row_strided(residual)
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    h_out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    rstd = torch.empty((m,), device=x.device, dtype=torch.float32)
    has_weight = weight is not None
    w_buf = weight.contiguous() if has_weight else x_2d
    didx = _dev_idx(x)

    if n <= _SINGLE_PASS_MAX_N:
        block_n, num_warps = _row_launch_config(n)
        if for_op:
            _launch_for_op(_residual_rms_norm_fwd_kernel)[(m,)](
                x_2d, r_2d, w_buf, out, h_out, rstd,
                stride_xm, stride_rm, n, n, n, eps,
                HAS_WEIGHT=has_weight, ZERO_CENTERED=zero_centered,
                BLOCK_N=block_n, num_warps=num_warps,
            )
        else:
            _fast_launch(
                _residual_rms_norm_fwd_kernel, didx, m, 1, 1,
                (x_2d, r_2d, w_buf, out, h_out, rstd, stride_xm, stride_rm, n, n, n, eps),
                (7, didx, x.dtype, has_weight, zero_centered, block_n, num_warps,
                 (x_2d.data_ptr() & 15) == 0, (r_2d.data_ptr() & 15) == 0, (w_buf.data_ptr() & 15) == 0,
                 _ispec(stride_xm), _ispec(stride_rm), _ispec(n)),
                HAS_WEIGHT=has_weight, ZERO_CENTERED=zero_centered,
                BLOCK_N=block_n, num_warps=num_warps,
            )
    else:
        if for_op:
            _launch_for_op(_residual_rms_norm_fwd_tiled_kernel)[(m,)](
                x_2d, r_2d, w_buf, out, h_out, rstd,
                stride_xm, stride_rm, n, n, n, eps,
                HAS_WEIGHT=has_weight, ZERO_CENTERED=zero_centered,
                BLOCK_N=_TILED_BLOCK_N, num_warps=8,
            )
        else:
            _fast_launch(
                _residual_rms_norm_fwd_tiled_kernel, didx, m, 1, 1,
                (x_2d, r_2d, w_buf, out, h_out, rstd, stride_xm, stride_rm, n, n, n, eps),
                (8, didx, x.dtype, has_weight, zero_centered,
                 (x_2d.data_ptr() & 15) == 0, (r_2d.data_ptr() & 15) == 0, (w_buf.data_ptr() & 15) == 0,
                 _ispec(stride_xm), _ispec(stride_rm), _ispec(n)),
                HAS_WEIGHT=has_weight, ZERO_CENTERED=zero_centered,
                BLOCK_N=_TILED_BLOCK_N, num_warps=8,
            )
    return out, h_out, rstd


def _run_residual_rms_norm_bwd(
    d_out_norm: torch.Tensor,
    d_h_out: Optional[torch.Tensor],
    h_out: torch.Tensor,
    weight: Optional[torch.Tensor],
    rstd: torch.Tensor,
    zero_centered: bool,
    needs_dh: bool,
    needs_dw: bool,
    *,
    for_op: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    dy_2d, m, n, stride_dym = _as_2d_row_strided(d_out_norm)
    h_2d, _, _, stride_hm = _as_2d_row_strided(h_out)
    has_dh_in = d_h_out is not None
    if has_dh_in:
        dhin_2d, _, _, stride_dhm = _as_2d_row_strided(d_h_out)
    else:
        dhin_2d, stride_dhm = dy_2d, stride_dym

    has_weight = weight is not None
    w_buf = weight.contiguous() if has_weight else h_2d
    compute_dw = bool(needs_dw and has_weight)
    dh = torch.empty(h_out.shape, device=h_out.device, dtype=h_out.dtype) if needs_dh else h_out.new_empty(0)
    didx = _dev_idx(h_out)

    if n <= _SINGLE_PASS_MAX_N:
        block_n, num_warps = _row_launch_config(n)
        if compute_dw:
            g = _persistent_groups(m, n, h_out.device)
            partial_dw = torch.empty((g, n), device=h_out.device, dtype=torch.float32)
        else:
            g = m
            partial_dw = h_out.new_empty(0, dtype=torch.float32)

        if for_op:
            _launch_for_op(_residual_rms_norm_bwd_kernel)[(g,)](
                dy_2d, dhin_2d, h_2d, w_buf, rstd, dh, partial_dw,
                stride_dym, stride_dhm, stride_hm, n, m, n,
                HAS_WEIGHT=has_weight, ZERO_CENTERED=zero_centered,
                HAS_DH_IN=has_dh_in, NEEDS_DH=needs_dh, NEEDS_DW=compute_dw,
                BLOCK_N=block_n, num_warps=num_warps,
            )
        else:
            _fast_launch(
                _residual_rms_norm_bwd_kernel, didx, g, 1, 1,
                (dy_2d, dhin_2d, h_2d, w_buf, rstd, dh, partial_dw,
                 stride_dym, stride_dhm, stride_hm, n, m, n),
                (9, didx, h_out.dtype, has_weight, zero_centered, has_dh_in, needs_dh, compute_dw, block_n, num_warps,
                 (dy_2d.data_ptr() & 15) == 0, (dhin_2d.data_ptr() & 15) == 0,
                 (h_2d.data_ptr() & 15) == 0, (w_buf.data_ptr() & 15) == 0,
                 _ispec(stride_dym), _ispec(stride_dhm), _ispec(stride_hm), _ispec(n), _ispec(m)),
                HAS_WEIGHT=has_weight, ZERO_CENTERED=zero_centered,
                HAS_DH_IN=has_dh_in, NEEDS_DH=needs_dh, NEEDS_DW=compute_dw,
                BLOCK_N=block_n, num_warps=num_warps,
            )
        if compute_dw:
            if g == 1:
                dw = partial_dw.squeeze(0).to(weight.dtype)
            else:
                dw = torch.empty((n,), device=h_out.device, dtype=weight.dtype)
                rb = min(1024, _next_pow2(max(n, 16)))
                gx_r = (n + rb - 1) // rb
                if for_op:
                    _launch_for_op(_reduce_rows_to_vec_kernel)[(gx_r,)](
                        partial_dw, dw, g, n, BLOCK_N=rb, num_warps=4
                    )
                else:
                    _fast_launch(
                        _reduce_rows_to_vec_kernel, didx, gx_r, 1, 1,
                        (partial_dw, dw, g, n),
                        (4, didx, weight.dtype, rb, _ispec(g), _ispec(n)),
                        BLOCK_N=rb, num_warps=4,
                    )
        else:
            dw = h_out.new_empty(0)
    else:
        if needs_dh:
            if for_op:
                _launch_for_op(_residual_rms_norm_bwd_tiled_dh_kernel)[(m,)](
                    dy_2d, dhin_2d, h_2d, w_buf, rstd, dh,
                    stride_dym, stride_dhm, stride_hm, n, n,
                    HAS_WEIGHT=has_weight, ZERO_CENTERED=zero_centered,
                    HAS_DH_IN=has_dh_in, BLOCK_N=_TILED_BLOCK_N, num_warps=8,
                )
            else:
                _fast_launch(
                    _residual_rms_norm_bwd_tiled_dh_kernel, didx, m, 1, 1,
                    (dy_2d, dhin_2d, h_2d, w_buf, rstd, dh,
                     stride_dym, stride_dhm, stride_hm, n, n),
                    (10, didx, h_out.dtype, has_weight, zero_centered, has_dh_in,
                     (dy_2d.data_ptr() & 15) == 0, (dhin_2d.data_ptr() & 15) == 0,
                     (h_2d.data_ptr() & 15) == 0, (w_buf.data_ptr() & 15) == 0,
                     _ispec(stride_dym), _ispec(stride_dhm), _ispec(stride_hm), _ispec(n)),
                    HAS_WEIGHT=has_weight, ZERO_CENTERED=zero_centered,
                    HAS_DH_IN=has_dh_in, BLOCK_N=_TILED_BLOCK_N, num_warps=8,
                )
        if compute_dw:
            dw = torch.empty((n,), device=h_out.device, dtype=weight.dtype)
            block_dw = 1024
            gx_dw = (n + block_dw - 1) // block_dw
            if for_op:
                _launch_for_op(_rms_norm_bwd_tiled_dw_kernel)[(gx_dw,)](
                    dy_2d, h_2d, rstd, dw, stride_dym, stride_hm, m, n,
                    BLOCK_N=block_dw, num_warps=4,
                )
            else:
                _fast_launch(
                    _rms_norm_bwd_tiled_dw_kernel, didx, gx_dw, 1, 1,
                    (dy_2d, h_2d, rstd, dw, stride_dym, stride_hm, m, n),
                    (6, didx, h_out.dtype, (dy_2d.data_ptr() & 15) == 0, (h_2d.data_ptr() & 15) == 0,
                     _ispec(stride_dym), _ispec(stride_hm), _ispec(m), _ispec(n)),
                    BLOCK_N=block_dw, num_warps=4,
                )
        else:
            dw = h_out.new_empty(0)
    return dh, dw


def _run_swiglu_act_fwd(gate: torch.Tensor, up: torch.Tensor, *, for_op: bool) -> torch.Tensor:
    out = torch.empty(gate.shape, device=gate.device, dtype=gate.dtype)
    didx = _dev_idx(gate)
    if gate.is_contiguous() and up.is_contiguous():
        n_el = gate.numel()
        block = 1024
        gx = (n_el + block - 1) // block
        if for_op:
            _launch_for_op(_swiglu_act_fwd_1d_kernel)[(gx,)](
                gate, up, out, n_el, BLOCK=block, num_warps=4
            )
        else:
            _fast_launch(
                _swiglu_act_fwd_1d_kernel, didx, gx, 1, 1,
                (gate, up, out, n_el),
                (11, didx, gate.dtype, (gate.data_ptr() & 15) == 0, (up.data_ptr() & 15) == 0, _ispec(n_el)),
                BLOCK=block, num_warps=4,
            )
    else:
        g2, m, n, sgm = _as_2d_row_strided(gate)
        u2, _, _, sum_ = _as_2d_row_strided(up)
        block_n = min(1024, _next_pow2(max(n, 16)))
        gy = (n + block_n - 1) // block_n
        if for_op:
            _launch_for_op(_swiglu_act_fwd_2d_kernel)[(m, gy)](
                g2, u2, out, sgm, sum_, n, n, BLOCK_N=block_n, num_warps=4
            )
        else:
            _fast_launch(
                _swiglu_act_fwd_2d_kernel, didx, m, gy, 1,
                (g2, u2, out, sgm, sum_, n, n),
                (12, didx, gate.dtype, block_n, (g2.data_ptr() & 15) == 0, (u2.data_ptr() & 15) == 0,
                 _ispec(sgm), _ispec(sum_), _ispec(n)),
                BLOCK_N=block_n, num_warps=4,
            )
    return out


def _run_swiglu_act_bwd(
    dy: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    needs_dgate: bool,
    needs_dup: bool,
    *,
    for_op: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    dgate = torch.empty(gate.shape, device=gate.device, dtype=gate.dtype) if needs_dgate else gate.new_empty(0)
    dup = torch.empty(up.shape, device=up.device, dtype=up.dtype) if needs_dup else up.new_empty(0)
    didx = _dev_idx(gate)

    if dy.is_contiguous() and gate.is_contiguous() and up.is_contiguous():
        n_el = gate.numel()
        block = 1024
        gx = (n_el + block - 1) // block
        if for_op:
            _launch_for_op(_swiglu_act_bwd_1d_kernel)[(gx,)](
                dy, gate, up, dgate, dup, n_el,
                NEEDS_DGATE=needs_dgate, NEEDS_DUP=needs_dup, BLOCK=block, num_warps=4,
            )
        else:
            _fast_launch(
                _swiglu_act_bwd_1d_kernel, didx, gx, 1, 1,
                (dy, gate, up, dgate, dup, n_el),
                (13, didx, gate.dtype, needs_dgate, needs_dup,
                 (dy.data_ptr() & 15) == 0, (gate.data_ptr() & 15) == 0, (up.data_ptr() & 15) == 0,
                 _ispec(n_el)),
                NEEDS_DGATE=needs_dgate, NEEDS_DUP=needs_dup, BLOCK=block, num_warps=4,
            )
    else:
        dy2, m, n, sdym = _as_2d_row_strided(dy)
        g2, _, _, sgm = _as_2d_row_strided(gate)
        u2, _, _, sum_ = _as_2d_row_strided(up)
        block_n = min(1024, _next_pow2(max(n, 16)))
        gy = (n + block_n - 1) // block_n
        if for_op:
            _launch_for_op(_swiglu_act_bwd_2d_kernel)[(m, gy)](
                dy2, g2, u2, dgate, dup, sdym, sgm, sum_, n, n, n,
                NEEDS_DGATE=needs_dgate, NEEDS_DUP=needs_dup, BLOCK_N=block_n, num_warps=4,
            )
        else:
            _fast_launch(
                _swiglu_act_bwd_2d_kernel, didx, m, gy, 1,
                (dy2, g2, u2, dgate, dup, sdym, sgm, sum_, n, n, n),
                (14, didx, gate.dtype, needs_dgate, needs_dup, block_n,
                 (dy2.data_ptr() & 15) == 0, (g2.data_ptr() & 15) == 0, (u2.data_ptr() & 15) == 0,
                 _ispec(sdym), _ispec(sgm), _ispec(sum_), _ispec(n)),
                NEEDS_DGATE=needs_dgate, NEEDS_DUP=needs_dup, BLOCK_N=block_n, num_warps=4,
            )
    return dgate, dup


def _prepare_rope_cos_sin_2d(
    cos: torch.Tensor, sin: torch.Tensor, t_len: int
) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
    rdim = cos.shape[-1]
    if cos.ndim == 2 and cos.stride(-1) == 1:
        c2 = cos
        s2 = sin if (sin.ndim == 2 and sin.stride(-1) == 1) else sin.reshape(t_len, rdim).contiguous()
    elif cos.ndim == 4 and cos.shape[0] == 1 and cos.stride(-1) == 1 and (cos.shape[1] == 1 or cos.shape[2] == 1):
        seq_axis = 2 if cos.shape[1] == 1 else 1
        c2 = torch.as_strided(cos, (t_len, rdim), (cos.stride(seq_axis), 1), cos.storage_offset())
        if sin.ndim == 4 and sin.shape[0] == 1 and sin.stride(-1) == 1 and sin.shape[seq_axis] == t_len:
            s2 = torch.as_strided(sin, (t_len, rdim), (sin.stride(seq_axis), 1), sin.storage_offset())
        else:
            s2 = sin.reshape(t_len, rdim).contiguous()
    else:
        c2 = cos.reshape(t_len, rdim).contiguous()
        s2 = sin.reshape(t_len, rdim).contiguous()
    return c2, s2, rdim, c2.stride(0), s2.stride(0)


def _run_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    is_bthd: bool,
    is_backward: bool,
    *,
    for_op: bool,
) -> torch.Tensor:
    if is_bthd:
        b, t, h, dh = x.shape
        sxb, sxt, sxh, sxd = x.stride()
    else:
        b, h, t, dh = x.shape
        sxb, sxh, sxt, sxd = x.stride()

    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    if is_bthd:
        sob, sot, soh, sod = out.stride()
    else:
        sob, soh, sot, sod = out.stride()

    c2, s2, rdim, stride_ct, stride_st = _prepare_rope_cos_sin_2d(cos, sin, t)
    half = rdim // 2
    has_passthrough = rdim < dh

    block_d = min(1024, _next_pow2(max(half, 16)))
    if b * t >= 64 and block_d <= 64 and h >= 4 and (h % 4 == 0):
        block_h = 4
    elif b * t >= 64 and block_d <= 64 and h >= 2 and (h % 2 == 0):
        block_h = 2
    else:
        block_h = 1
    num_warps = 4 if (block_h * block_d) >= 128 else 2

    gx = b * t
    gy = (h + block_h - 1) // block_h
    if for_op:
        _launch_for_op(_rope_kernel)[(gx, gy)](
            x, c2, s2, out,
            sxb, sxh, sxt, sxd, sob, soh, sot, sod,
            stride_ct, stride_st, t, h, half, rdim, dh,
            IS_BACKWARD=is_backward, HAS_PASSTHROUGH=has_passthrough,
            BLOCK_H=block_h, BLOCK_D=block_d, num_warps=num_warps,
        )
    else:
        _fast_launch(
            _rope_kernel, _dev_idx(x), gx, gy, 1,
            (x, c2, s2, out, sxb, sxh, sxt, sxd, sob, soh, sot, sod,
             stride_ct, stride_st, t, h, half, rdim, dh),
            (15, _dev_idx(x), x.dtype, is_backward, has_passthrough, block_h, block_d, num_warps,
             (x.data_ptr() & 15) == 0, (c2.data_ptr() & 15) == 0, (s2.data_ptr() & 15) == 0,
             _ispec(sxb), _ispec(sxh), _ispec(sxt), _ispec(sxd),
             _ispec(sob), _ispec(soh), _ispec(sot), _ispec(sod),
             _ispec(stride_ct), _ispec(stride_st), _ispec(t), _ispec(h), _ispec(half), _ispec(rdim), _ispec(dh)),
            IS_BACKWARD=is_backward, HAS_PASSTHROUGH=has_passthrough,
            BLOCK_H=block_h, BLOCK_D=block_d, num_warps=num_warps,
        )
    return out


def _run_adaln_zero_mod_fwd(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
    *,
    for_op: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, t, d = x.shape
    m = b * t
    per_token = shift.ndim == 3
    x_2d, _, _, stride_xm = _as_2d_row_strided(x)
    sh_2d, _, _, stride_sh = _as_2d_row_strided(shift)
    sc_2d, _, _, stride_sc = _as_2d_row_strided(scale)

    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    mean = torch.empty((m,), device=x.device, dtype=torch.float32)
    rstd = torch.empty((m,), device=x.device, dtype=torch.float32)
    didx = _dev_idx(x)

    if d <= _SINGLE_PASS_MAX_N:
        block_d, num_warps = _row_launch_config(d)
        if for_op:
            _launch_for_op(_adaln_zero_mod_fwd_kernel)[(m,)](
                x_2d, sh_2d, sc_2d, out, mean, rstd,
                stride_xm, stride_sh, stride_sc, d, t, d, eps,
                PER_TOKEN=per_token, BLOCK_D=block_d, num_warps=num_warps,
            )
        else:
            _fast_launch(
                _adaln_zero_mod_fwd_kernel, didx, m, 1, 1,
                (x_2d, sh_2d, sc_2d, out, mean, rstd, stride_xm, stride_sh, stride_sc, d, t, d, eps),
                (16, didx, x.dtype, per_token, block_d, num_warps,
                 (x_2d.data_ptr() & 15) == 0, (sh_2d.data_ptr() & 15) == 0, (sc_2d.data_ptr() & 15) == 0,
                 _ispec(stride_xm), _ispec(stride_sh), _ispec(stride_sc), _ispec(t), _ispec(d)),
                PER_TOKEN=per_token, BLOCK_D=block_d, num_warps=num_warps,
            )
    else:
        if for_op:
            _launch_for_op(_adaln_zero_mod_fwd_tiled_kernel)[(m,)](
                x_2d, sh_2d, sc_2d, out, mean, rstd,
                stride_xm, stride_sh, stride_sc, d, t, d, eps,
                PER_TOKEN=per_token, BLOCK_D=_TILED_BLOCK_N, num_warps=8,
            )
        else:
            _fast_launch(
                _adaln_zero_mod_fwd_tiled_kernel, didx, m, 1, 1,
                (x_2d, sh_2d, sc_2d, out, mean, rstd, stride_xm, stride_sh, stride_sc, d, t, d, eps),
                (17, didx, x.dtype, per_token,
                 (x_2d.data_ptr() & 15) == 0, (sh_2d.data_ptr() & 15) == 0, (sc_2d.data_ptr() & 15) == 0,
                 _ispec(stride_xm), _ispec(stride_sh), _ispec(stride_sc), _ispec(t), _ispec(d)),
                PER_TOKEN=per_token, BLOCK_D=_TILED_BLOCK_N, num_warps=8,
            )
    return out, mean, rstd


def _run_adaln_zero_mod_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    scale: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    needs_dx: bool,
    needs_dshift: bool,
    needs_dscale: bool,
    *,
    for_op: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, t, d = x.shape
    m = b * t
    per_token = scale.ndim == 3
    dy_2d, _, _, stride_dym = _as_2d_row_strided(dy)
    x_2d, _, _, stride_xm = _as_2d_row_strided(x)
    sc_2d, _, _, stride_sc = _as_2d_row_strided(scale)
    didx = _dev_idx(x)

    dx = torch.empty(x.shape, device=x.device, dtype=x.dtype) if needs_dx else x.new_empty(0)

    if per_token:
        dshift = scale.new_empty(0)
        dscale = torch.empty(scale.shape, device=scale.device, dtype=scale.dtype) if needs_dscale else scale.new_empty(0)
        if d <= _SINGLE_PASS_MAX_N:
            block_d, num_warps = _row_launch_config(d)
            if for_op:
                _launch_for_op(_adaln_zero_mod_bwd_pertoken_kernel)[(m,)](
                    dy_2d, x_2d, sc_2d, mean, rstd, dx, dscale,
                    stride_dym, stride_xm, stride_sc, d, d, d,
                    NEEDS_DX=needs_dx, NEEDS_DSCALE=needs_dscale,
                    BLOCK_D=block_d, num_warps=num_warps,
                )
            else:
                _fast_launch(
                    _adaln_zero_mod_bwd_pertoken_kernel, didx, m, 1, 1,
                    (dy_2d, x_2d, sc_2d, mean, rstd, dx, dscale,
                     stride_dym, stride_xm, stride_sc, d, d, d),
                    (18, didx, x.dtype, needs_dx, needs_dscale, block_d, num_warps,
                     (dy_2d.data_ptr() & 15) == 0, (x_2d.data_ptr() & 15) == 0, (sc_2d.data_ptr() & 15) == 0,
                     _ispec(stride_dym), _ispec(stride_xm), _ispec(stride_sc), _ispec(d)),
                    NEEDS_DX=needs_dx, NEEDS_DSCALE=needs_dscale,
                    BLOCK_D=block_d, num_warps=num_warps,
                )
        else:
            if needs_dx:
                if for_op:
                    _launch_for_op(_adaln_zero_mod_bwd_tiled_dx_kernel)[(m,)](
                        dy_2d, x_2d, sc_2d, mean, rstd, dx,
                        stride_dym, stride_xm, stride_sc, d, t, d,
                        PER_TOKEN=True, BLOCK_D=_TILED_BLOCK_N, num_warps=8,
                    )
                else:
                    _fast_launch(
                        _adaln_zero_mod_bwd_tiled_dx_kernel, didx, m, 1, 1,
                        (dy_2d, x_2d, sc_2d, mean, rstd, dx, stride_dym, stride_xm, stride_sc, d, t, d),
                        (19, didx, x.dtype, True,
                         (dy_2d.data_ptr() & 15) == 0, (x_2d.data_ptr() & 15) == 0, (sc_2d.data_ptr() & 15) == 0,
                         _ispec(stride_dym), _ispec(stride_xm), _ispec(stride_sc), _ispec(t), _ispec(d)),
                        PER_TOKEN=True, BLOCK_D=_TILED_BLOCK_N, num_warps=8,
                    )
            if needs_dscale:
                x_hat = (x.float() - mean.view(b, t, 1)) * rstd.view(b, t, 1)
                dscale.copy_((dy.float() * x_hat).to(scale.dtype))
        return dx, dshift, dscale

    dshift = torch.empty((b, d), device=scale.device, dtype=scale.dtype) if needs_dshift else scale.new_empty(0)
    dscale = torch.empty((b, d), device=scale.device, dtype=scale.dtype) if needs_dscale else scale.new_empty(0)

    if d <= _SINGLE_PASS_MAX_N:
        block_d, num_warps = _row_launch_config(d)
        sms = _sm_count(x.device)
        target_blocks = sms * 2 if d <= 1024 else sms
        t_blocks = max(1, min(t, max(1, target_blocks // max(b, 1))))
        direct_store = t_blocks == 1

        if direct_store:
            pshift = dshift
            pscale = dscale
        else:
            pshift = (
                torch.empty((b, t_blocks, d), device=x.device, dtype=torch.float32)
                if needs_dshift
                else x.new_empty(0, dtype=torch.float32)
            )
            pscale = (
                torch.empty((b, t_blocks, d), device=x.device, dtype=torch.float32)
                if needs_dscale
                else x.new_empty(0, dtype=torch.float32)
            )

        if for_op:
            _launch_for_op(_adaln_zero_mod_bwd_global_kernel)[(b, t_blocks)](
                dy_2d, x_2d, sc_2d, mean, rstd, dx, pshift, pscale,
                stride_dym, stride_xm, stride_sc, d, t, d, t_blocks,
                NEEDS_DX=needs_dx, NEEDS_DSHIFT=needs_dshift, NEEDS_DSCALE=needs_dscale,
                DIRECT_STORE=direct_store, BLOCK_D=block_d, num_warps=num_warps,
            )
        else:
            _fast_launch(
                _adaln_zero_mod_bwd_global_kernel, didx, b, t_blocks, 1,
                (dy_2d, x_2d, sc_2d, mean, rstd, dx, pshift, pscale,
                 stride_dym, stride_xm, stride_sc, d, t, d, t_blocks),
                (20, didx, x.dtype, needs_dx, needs_dshift, needs_dscale, direct_store, block_d, num_warps,
                 (dy_2d.data_ptr() & 15) == 0, (x_2d.data_ptr() & 15) == 0, (sc_2d.data_ptr() & 15) == 0,
                 _ispec(stride_dym), _ispec(stride_xm), _ispec(stride_sc), _ispec(t), _ispec(d), _ispec(t_blocks)),
                NEEDS_DX=needs_dx, NEEDS_DSHIFT=needs_dshift, NEEDS_DSCALE=needs_dscale,
                DIRECT_STORE=direct_store, BLOCK_D=block_d, num_warps=num_warps,
            )
        if not direct_store and (needs_dshift or needs_dscale):
            red_block = min(1024, _next_pow2(max(d, 16)))
            gy_r = (d + red_block - 1) // red_block
            if for_op:
                _launch_for_op(_reduce_adaln_partials_kernel)[(b, gy_r)](
                    pshift, pscale, dshift, dscale, t_blocks, d,
                    NEEDS_DSHIFT=needs_dshift, NEEDS_DSCALE=needs_dscale,
                    BLOCK_D=red_block, num_warps=4,
                )
            else:
                _fast_launch(
                    _reduce_adaln_partials_kernel, didx, b, gy_r, 1,
                    (pshift, pscale, dshift, dscale, t_blocks, d),
                    (21, didx, scale.dtype, needs_dshift, needs_dscale, red_block, _ispec(t_blocks), _ispec(d)),
                    NEEDS_DSHIFT=needs_dshift, NEEDS_DSCALE=needs_dscale,
                    BLOCK_D=red_block, num_warps=4,
                )
    else:
        if needs_dx:
            if for_op:
                _launch_for_op(_adaln_zero_mod_bwd_tiled_dx_kernel)[(m,)](
                    dy_2d, x_2d, sc_2d, mean, rstd, dx,
                    stride_dym, stride_xm, stride_sc, d, t, d,
                    PER_TOKEN=False, BLOCK_D=_TILED_BLOCK_N, num_warps=8,
                )
            else:
                _fast_launch(
                    _adaln_zero_mod_bwd_tiled_dx_kernel, didx, m, 1, 1,
                    (dy_2d, x_2d, sc_2d, mean, rstd, dx, stride_dym, stride_xm, stride_sc, d, t, d),
                    (19, didx, x.dtype, False,
                     (dy_2d.data_ptr() & 15) == 0, (x_2d.data_ptr() & 15) == 0, (sc_2d.data_ptr() & 15) == 0,
                     _ispec(stride_dym), _ispec(stride_xm), _ispec(stride_sc), _ispec(t), _ispec(d)),
                    PER_TOKEN=False, BLOCK_D=_TILED_BLOCK_N, num_warps=8,
                )
        if needs_dshift:
            dshift.copy_(dy.float().sum(dim=1).to(scale.dtype))
        if needs_dscale:
            x_hat = (x.float() - mean.view(b, t, 1)) * rstd.view(b, t, 1)
            dscale.copy_((dy.float() * x_hat).sum(dim=1).to(scale.dtype))

    return dx, dshift, dscale


# ---------------------------------------------------------------------------
# torch.library.triton_op (CustomOpDef) registrations + fake + autograd
# Used directly by torch.compile(fullgraph=True), torch.export, and opcheck!
# ---------------------------------------------------------------------------


# ==== 1. fused_rms_norm ====


@_register_triton_op("hndl::fused_rms_norm_fwd")
def _fused_rms_norm_fwd_op(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    zero_centered: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_rms_norm_fwd(x, weight, eps, zero_centered, for_op=True)


@_fused_rms_norm_fwd_op.register_fake
def _fused_rms_norm_fwd_fake(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    zero_centered: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = x.numel() // x.shape[-1] if x.shape[-1] > 0 else 0
    return torch.empty_like(x, memory_format=torch.contiguous_format), x.new_empty((m,), dtype=torch.float32)


@_register_triton_op("hndl::fused_rms_norm_bwd")
def _fused_rms_norm_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    rstd: torch.Tensor,
    zero_centered: bool,
    needs_dx: bool,
    needs_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_rms_norm_bwd(dy, x, weight, rstd, zero_centered, needs_dx, needs_dw, for_op=True)


@_fused_rms_norm_bwd_op.register_fake
def _fused_rms_norm_bwd_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    rstd: torch.Tensor,
    zero_centered: bool,
    needs_dx: bool,
    needs_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    dx = torch.empty_like(x, memory_format=torch.contiguous_format) if needs_dx else x.new_empty(0)
    dw = (
        torch.empty_like(weight, memory_format=torch.contiguous_format)
        if (needs_dw and weight is not None)
        else x.new_empty(0)
    )
    return dx, dw


def _rms_norm_setup_context(ctx, inputs, output) -> None:
    x, weight, eps, zero_centered = inputs
    _, rstd = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, weight, rstd)
    ctx.eps = eps
    ctx.zero_centered = zero_centered


def _rms_norm_autograd_bwd(ctx, grad_out, _grad_rstd):
    if grad_out is None:
        return None, None, None, None
    x, weight, rstd = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_dw = bool(weight is not None and ctx.needs_input_grad[1])
    if not needs_dx and not needs_dw:
        return None, None, None, None
    if torch.is_grad_enabled():
        dx, dw = _rms_norm_bwd_differentiable(
            grad_out, x, weight, ctx.eps, ctx.zero_centered, needs_dx, needs_dw
        )
        return dx, dw, None, None
    dx, dw = _fused_rms_norm_bwd_op(
        grad_out, x, weight, rstd, ctx.zero_centered, needs_dx, needs_dw
    )
    return (dx if needs_dx else None), (dw if needs_dw else None), None, None


_fused_rms_norm_fwd_op.register_autograd(_rms_norm_autograd_bwd, setup_context=_rms_norm_setup_context)


class _FusedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: Optional[torch.Tensor], eps: float, zero_centered: bool):
        out, rstd = _run_rms_norm_fwd(x, weight, eps, zero_centered, for_op=False)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, weight, rstd)
        ctx.eps = eps
        ctx.zero_centered = zero_centered
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return None, None, None, None
        x, weight, rstd = ctx.saved_tensors
        needs_dx = bool(ctx.needs_input_grad[0])
        needs_dw = bool(weight is not None and ctx.needs_input_grad[1])
        if not needs_dx and not needs_dw:
            return None, None, None, None
        if torch.is_grad_enabled():
            dx, dw = _rms_norm_bwd_differentiable(
                grad_out, x, weight, ctx.eps, ctx.zero_centered, needs_dx, needs_dw
            )
            return dx, dw, None, None
        dx, dw = _run_rms_norm_bwd(
            grad_out, x, weight, rstd, ctx.zero_centered, needs_dx, needs_dw, for_op=False
        )
        return (dx if needs_dx else None), (dw if needs_dw else None), None, None


def _dispatch_rms_norm(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    zero_centered: bool,
) -> torch.Tensor:
    if torch.compiler.is_compiling():
        return _fused_rms_norm_fwd_op(x, weight, eps, zero_centered)[0]
    if not torch.is_grad_enabled() or (not x.requires_grad and (weight is None or not weight.requires_grad)):
        return _run_rms_norm_fwd(x, weight, eps, zero_centered, for_op=False)[0]
    return _FusedRMSNormFn.apply(x, weight, eps, zero_centered)


def fused_rms_norm(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    zero_centered: bool = False,
) -> torch.Tensor:
    """Fused RMSNorm over the last axis with automatic safe PyTorch fallback."""
    if not can_use_triton_core(None, x, weight, for_norm=True):
        return _rms_norm_ref(x, weight, float(eps), bool(zero_centered))
    return _dispatch_rms_norm(x, weight, float(eps), bool(zero_centered))


# ==== 2. fused_residual_rms_norm ====


@_register_triton_op("hndl::fused_residual_rms_norm_fwd")
def _fused_residual_rms_norm_fwd_op(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    zero_centered: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _run_residual_rms_norm_fwd(x, residual, weight, eps, zero_centered, for_op=True)


@_fused_residual_rms_norm_fwd_op.register_fake
def _fused_residual_rms_norm_fwd_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    zero_centered: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = x.numel() // x.shape[-1] if x.shape[-1] > 0 else 0
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty_like(x, memory_format=torch.contiguous_format),
        x.new_empty((m,), dtype=torch.float32),
    )


@_register_triton_op("hndl::fused_residual_rms_norm_bwd")
def _fused_residual_rms_norm_bwd_op(
    d_out_norm: torch.Tensor,
    d_h_out: Optional[torch.Tensor],
    h_out: torch.Tensor,
    weight: Optional[torch.Tensor],
    rstd: torch.Tensor,
    zero_centered: bool,
    needs_dh: bool,
    needs_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_residual_rms_norm_bwd(
        d_out_norm, d_h_out, h_out, weight, rstd, zero_centered, needs_dh, needs_dw, for_op=True
    )


@_fused_residual_rms_norm_bwd_op.register_fake
def _fused_residual_rms_norm_bwd_fake(
    d_out_norm: torch.Tensor,
    d_h_out: Optional[torch.Tensor],
    h_out: torch.Tensor,
    weight: Optional[torch.Tensor],
    rstd: torch.Tensor,
    zero_centered: bool,
    needs_dh: bool,
    needs_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    dh = torch.empty_like(h_out, memory_format=torch.contiguous_format) if needs_dh else h_out.new_empty(0)
    dw = (
        torch.empty_like(weight, memory_format=torch.contiguous_format)
        if (needs_dw and weight is not None)
        else h_out.new_empty(0)
    )
    return dh, dw


def _residual_rms_norm_setup_context(ctx, inputs, output) -> None:
    _, _, weight, eps, zero_centered = inputs
    _, h_out, rstd = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(h_out, weight, rstd)
    ctx.eps = eps
    ctx.zero_centered = zero_centered


def _residual_rms_norm_autograd_bwd(ctx, d_out_norm, d_h_out, _d_rstd):
    h_out, weight, rstd = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_dres = bool(ctx.needs_input_grad[1])
    needs_dh = needs_dx or needs_dres
    needs_dw = bool(weight is not None and ctx.needs_input_grad[2])

    if not needs_dh and not needs_dw:
        return None, None, None, None, None
    if d_out_norm is None and d_h_out is None:
        return None, None, None, None, None
    if d_out_norm is None:
        dh = d_h_out if needs_dh else None
        return (dh if needs_dx else None), (dh if needs_dres else None), None, None, None

    if torch.is_grad_enabled():
        dh_norm, dw = _rms_norm_bwd_differentiable(
            d_out_norm, h_out, weight, ctx.eps, ctx.zero_centered, needs_dh, needs_dw
        )
        dh = ((dh_norm + d_h_out) if d_h_out is not None else dh_norm) if needs_dh else None
        return (dh if needs_dx else None), (dh if needs_dres else None), dw, None, None

    dh, dw = _fused_residual_rms_norm_bwd_op(
        d_out_norm, d_h_out, h_out, weight, rstd, ctx.zero_centered, needs_dh, needs_dw
    )
    return (
        (dh if needs_dx else None),
        (dh if needs_dres else None),
        (dw if needs_dw else None),
        None,
        None,
    )


_fused_residual_rms_norm_fwd_op.register_autograd(
    _residual_rms_norm_autograd_bwd, setup_context=_residual_rms_norm_setup_context
)


class _FusedResidualRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: Optional[torch.Tensor],
        eps: float,
        zero_centered: bool,
    ):
        out_norm, h_out, rstd = _run_residual_rms_norm_fwd(
            x, residual, weight, eps, zero_centered, for_op=False
        )
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(h_out, weight, rstd)
        ctx.eps = eps
        ctx.zero_centered = zero_centered
        return out_norm, h_out

    @staticmethod
    def backward(ctx, d_out_norm, d_h_out):
        h_out, weight, rstd = ctx.saved_tensors
        needs_dx = bool(ctx.needs_input_grad[0])
        needs_dres = bool(ctx.needs_input_grad[1])
        needs_dh = needs_dx or needs_dres
        needs_dw = bool(weight is not None and ctx.needs_input_grad[2])

        if not needs_dh and not needs_dw:
            return None, None, None, None, None
        if d_out_norm is None and d_h_out is None:
            return None, None, None, None, None
        if d_out_norm is None:
            dh = d_h_out if needs_dh else None
            return (dh if needs_dx else None), (dh if needs_dres else None), None, None, None

        if torch.is_grad_enabled():
            dh_norm, dw = _rms_norm_bwd_differentiable(
                d_out_norm, h_out, weight, ctx.eps, ctx.zero_centered, needs_dh, needs_dw
            )
            dh = ((dh_norm + d_h_out) if d_h_out is not None else dh_norm) if needs_dh else None
            return (dh if needs_dx else None), (dh if needs_dres else None), dw, None, None

        dh, dw = _run_residual_rms_norm_bwd(
            d_out_norm, d_h_out, h_out, weight, rstd, ctx.zero_centered, needs_dh, needs_dw, for_op=False
        )
        return (
            (dh if needs_dx else None),
            (dh if needs_dres else None),
            (dw if needs_dw else None),
            None,
            None,
        )


def _dispatch_residual_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    zero_centered: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if torch.compiler.is_compiling():
        out_norm, h_out, _ = _fused_residual_rms_norm_fwd_op(x, residual, weight, eps, zero_centered)
        return out_norm, h_out
    if not torch.is_grad_enabled() or (
        not x.requires_grad and not residual.requires_grad and (weight is None or not weight.requires_grad)
    ):
        out_norm, h_out, _ = _run_residual_rms_norm_fwd(x, residual, weight, eps, zero_centered, for_op=False)
        return out_norm, h_out
    return _FusedResidualRMSNormFn.apply(x, residual, weight, eps, zero_centered)


def fused_residual_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    zero_centered: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``h = x + residual; out_norm = rms_norm(h)`` with safe PyTorch fallback."""
    if x.shape != residual.shape or not can_use_triton_core(None, x, residual, weight, for_norm=True):
        return _residual_rms_norm_ref(x, residual, weight, float(eps), bool(zero_centered))
    return _dispatch_residual_rms_norm(x, residual, weight, float(eps), bool(zero_centered))


# ==== 3. fused_swiglu_act ====


@_register_triton_op("hndl::fused_swiglu_act_fwd")
def _fused_swiglu_act_fwd_op(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return _run_swiglu_act_fwd(gate, up, for_op=True)


@_fused_swiglu_act_fwd_op.register_fake
def _fused_swiglu_act_fwd_fake(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(gate, memory_format=torch.contiguous_format)


@_register_triton_op("hndl::fused_swiglu_act_bwd")
def _fused_swiglu_act_bwd_op(
    dy: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    needs_dgate: bool,
    needs_dup: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _run_swiglu_act_bwd(dy, gate, up, needs_dgate, needs_dup, for_op=True)


@_fused_swiglu_act_bwd_op.register_fake
def _fused_swiglu_act_bwd_fake(
    dy: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    needs_dgate: bool,
    needs_dup: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    dgate = torch.empty_like(gate, memory_format=torch.contiguous_format) if needs_dgate else gate.new_empty(0)
    dup = torch.empty_like(up, memory_format=torch.contiguous_format) if needs_dup else up.new_empty(0)
    return dgate, dup


def _swiglu_act_setup_context(ctx, inputs, output) -> None:
    gate, up = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(gate, up)


def _swiglu_act_autograd_bwd(ctx, grad_out):
    if grad_out is None:
        return None, None
    gate, up = ctx.saved_tensors
    needs_dgate = bool(ctx.needs_input_grad[0])
    needs_dup = bool(ctx.needs_input_grad[1])
    if not needs_dgate and not needs_dup:
        return None, None
    if torch.is_grad_enabled():
        return _swiglu_act_bwd_differentiable(grad_out, gate, up, needs_dgate, needs_dup)
    dgate, dup = _fused_swiglu_act_bwd_op(grad_out, gate, up, needs_dgate, needs_dup)
    return (dgate if needs_dgate else None), (dup if needs_dup else None)


_fused_swiglu_act_fwd_op.register_autograd(
    _swiglu_act_autograd_bwd, setup_context=_swiglu_act_setup_context
)


class _FusedSwiGLUActFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor):
        out = _run_swiglu_act_fwd(gate, up, for_op=False)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(gate, up)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return None, None
        gate, up = ctx.saved_tensors
        needs_dgate = bool(ctx.needs_input_grad[0])
        needs_dup = bool(ctx.needs_input_grad[1])
        if not needs_dgate and not needs_dup:
            return None, None
        if torch.is_grad_enabled():
            return _swiglu_act_bwd_differentiable(grad_out, gate, up, needs_dgate, needs_dup)
        dgate, dup = _run_swiglu_act_bwd(grad_out, gate, up, needs_dgate, needs_dup, for_op=False)
        return (dgate if needs_dgate else None), (dup if needs_dup else None)


def _dispatch_swiglu_act(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if torch.compiler.is_compiling():
        return _fused_swiglu_act_fwd_op(gate, up)
    if not torch.is_grad_enabled() or (not gate.requires_grad and not up.requires_grad):
        return _run_swiglu_act_fwd(gate, up, for_op=False)
    return _FusedSwiGLUActFn.apply(gate, up)


def fused_swiglu_act(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused ``silu(gate) * up`` with register-recomputed backward."""
    if gate.shape != up.shape or not can_use_triton_core(None, gate, up):
        return _swiglu_act_ref(gate, up)
    return _dispatch_swiglu_act(gate, up)


# ==== 4. fused_rope ====


@_register_triton_op("hndl::fused_rope_fwd")
def _fused_rope_fwd_op(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    is_bthd: bool,
) -> torch.Tensor:
    return _run_rope(x, cos, sin, is_bthd, is_backward=False, for_op=True)


@_fused_rope_fwd_op.register_fake
def _fused_rope_fwd_fake(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    is_bthd: bool,
) -> torch.Tensor:
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@_register_triton_op("hndl::fused_rope_bwd")
def _fused_rope_bwd_op(
    dy: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    is_bthd: bool,
) -> torch.Tensor:
    return _run_rope(dy, cos, sin, is_bthd, is_backward=True, for_op=True)


@_fused_rope_bwd_op.register_fake
def _fused_rope_bwd_fake(
    dy: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    is_bthd: bool,
) -> torch.Tensor:
    return torch.empty_like(dy, memory_format=torch.contiguous_format)


def _rope_setup_context(ctx, inputs, output) -> None:
    _, cos, sin, is_bthd = inputs
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(cos, sin)
    ctx.is_bthd = is_bthd


def _rope_autograd_bwd(ctx, grad_out):
    if grad_out is None or not ctx.needs_input_grad[0]:
        return None, None, None, None
    cos, sin = ctx.saved_tensors
    if torch.is_grad_enabled():
        return _rope_bwd_ref(grad_out, cos, sin, ctx.is_bthd), None, None, None
    dx = _fused_rope_bwd_op(grad_out, cos, sin, ctx.is_bthd)
    return dx, None, None, None


_fused_rope_fwd_op.register_autograd(_rope_autograd_bwd, setup_context=_rope_setup_context)


class _FusedRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, is_bthd: bool):
        out = _run_rope(x, cos, sin, is_bthd, is_backward=False, for_op=False)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(cos, sin)
        ctx.is_bthd = is_bthd
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None or not ctx.needs_input_grad[0]:
            return None, None, None, None
        cos, sin = ctx.saved_tensors
        if torch.is_grad_enabled():
            return _rope_bwd_ref(grad_out, cos, sin, ctx.is_bthd), None, None, None
        dx = _run_rope(grad_out, cos, sin, ctx.is_bthd, is_backward=True, for_op=False)
        return dx, None, None, None


def _dispatch_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, is_bthd: bool) -> torch.Tensor:
    if torch.compiler.is_compiling():
        return _fused_rope_fwd_op(x, cos, sin, is_bthd)
    if not torch.is_grad_enabled() or not x.requires_grad:
        return _run_rope(x, cos, sin, is_bthd, is_backward=False, for_op=False)
    return _FusedRoPEFn.apply(x, cos, sin, is_bthd)


def fused_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    is_bthd: bool = False,
) -> torch.Tensor:
    """Fused axial rotate-half RoPE for ``[B, H, T, D_h]`` (or ``[B, T, H, D_h]``)."""
    t_len = x.shape[1] if is_bthd else x.shape[2]
    dh = x.shape[-1]
    rdim = cos.shape[-1]
    eligible = (
        x.ndim == 4
        and cos.shape == sin.shape
        and rdim >= 2
        and rdim % 2 == 0
        and rdim <= dh
        and cos.numel() == t_len * rdim
        and not cos.requires_grad
        and not sin.requires_grad
        and can_use_triton_core(None, x, cos, sin)
    )
    if not eligible:
        return _rope_ref(x, cos, sin, is_bthd)
    return _dispatch_rope(x, cos, sin, is_bthd)


# ==== 5. fused_adaln_zero_mod ====


@_register_triton_op("hndl::fused_adaln_zero_mod_fwd")
def _fused_adaln_zero_mod_fwd_op(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _run_adaln_zero_mod_fwd(x, shift, scale, eps, for_op=True)


@_fused_adaln_zero_mod_fwd_op.register_fake
def _fused_adaln_zero_mod_fwd_fake(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = x.shape[0] * x.shape[1]
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        x.new_empty((m,), dtype=torch.float32),
        x.new_empty((m,), dtype=torch.float32),
    )


@_register_triton_op("hndl::fused_adaln_zero_mod_bwd")
def _fused_adaln_zero_mod_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    scale: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    needs_dx: bool,
    needs_dshift: bool,
    needs_dscale: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _run_adaln_zero_mod_bwd(
        dy, x, scale, mean, rstd, needs_dx, needs_dshift, needs_dscale, for_op=True
    )


@_fused_adaln_zero_mod_bwd_op.register_fake
def _fused_adaln_zero_mod_bwd_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    scale: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    needs_dx: bool,
    needs_dshift: bool,
    needs_dscale: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dx = torch.empty_like(x, memory_format=torch.contiguous_format) if needs_dx else x.new_empty(0)
    per_token = scale.ndim == 3
    dshift = (
        torch.empty_like(scale, memory_format=torch.contiguous_format)
        if (needs_dshift and not per_token)
        else scale.new_empty(0)
    )
    dscale = torch.empty_like(scale, memory_format=torch.contiguous_format) if needs_dscale else scale.new_empty(0)
    return dx, dshift, dscale


def _adaln_setup_context(ctx, inputs, output) -> None:
    x, _shift, scale, eps = inputs
    _, mean, rstd = output
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(x, scale, mean, rstd)
    ctx.eps = eps


def _adaln_autograd_bwd(ctx, grad_out, _g_mean, _g_rstd):
    if grad_out is None:
        return None, None, None, None
    x, scale, mean, rstd = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_dshift = bool(ctx.needs_input_grad[1])
    needs_dscale = bool(ctx.needs_input_grad[2])
    if not (needs_dx or needs_dshift or needs_dscale):
        return None, None, None, None
    if torch.is_grad_enabled():
        dx, dshift, dscale = _adaln_zero_mod_bwd_differentiable(
            grad_out, x, scale, ctx.eps, needs_dx, needs_dshift, needs_dscale
        )
        return dx, dshift, dscale, None

    per_token = scale.ndim == 3
    if per_token:
        dshift = grad_out.to(scale.dtype) if needs_dshift else None
        if not needs_dx and not needs_dscale:
            return None, dshift, None, None
        dx, _, dscale = _fused_adaln_zero_mod_bwd_op(
            grad_out, x, scale, mean, rstd, needs_dx, False, needs_dscale
        )
        return (dx if needs_dx else None), dshift, (dscale if needs_dscale else None), None

    dx, dshift, dscale = _fused_adaln_zero_mod_bwd_op(
        grad_out, x, scale, mean, rstd, needs_dx, needs_dshift, needs_dscale
    )
    return (
        (dx if needs_dx else None),
        (dshift if needs_dshift else None),
        (dscale if needs_dscale else None),
        None,
    )


_fused_adaln_zero_mod_fwd_op.register_autograd(
    _adaln_autograd_bwd, setup_context=_adaln_setup_context
)


class _FusedAdaLNZeroModFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, eps: float):
        out, mean, rstd = _run_adaln_zero_mod_fwd(x, shift, scale, eps, for_op=False)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, scale, mean, rstd)
        ctx.eps = eps
        return out

    @staticmethod
    def backward(ctx, grad_out):
        if grad_out is None:
            return None, None, None, None
        x, scale, mean, rstd = ctx.saved_tensors
        needs_dx = bool(ctx.needs_input_grad[0])
        needs_dshift = bool(ctx.needs_input_grad[1])
        needs_dscale = bool(ctx.needs_input_grad[2])
        if not (needs_dx or needs_dshift or needs_dscale):
            return None, None, None, None
        if torch.is_grad_enabled():
            dx, dshift, dscale = _adaln_zero_mod_bwd_differentiable(
                grad_out, x, scale, ctx.eps, needs_dx, needs_dshift, needs_dscale
            )
            return dx, dshift, dscale, None

        per_token = scale.ndim == 3
        if per_token:
            dshift = grad_out.to(scale.dtype) if needs_dshift else None
            if not needs_dx and not needs_dscale:
                return None, dshift, None, None
            dx, _, dscale = _run_adaln_zero_mod_bwd(
                grad_out, x, scale, mean, rstd, needs_dx, False, needs_dscale, for_op=False
            )
            return (dx if needs_dx else None), dshift, (dscale if needs_dscale else None), None

        dx, dshift, dscale = _run_adaln_zero_mod_bwd(
            grad_out, x, scale, mean, rstd, needs_dx, needs_dshift, needs_dscale, for_op=False
        )
        return (
            (dx if needs_dx else None),
            (dshift if needs_dshift else None),
            (dscale if needs_dscale else None),
            None,
        )


def _dispatch_adaln_zero_mod(
    x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, eps: float
) -> torch.Tensor:
    if torch.compiler.is_compiling():
        return _fused_adaln_zero_mod_fwd_op(x, shift, scale, eps)[0]
    if not torch.is_grad_enabled() or (not x.requires_grad and not shift.requires_grad and not scale.requires_grad):
        return _run_adaln_zero_mod_fwd(x, shift, scale, eps, for_op=False)[0]
    return _FusedAdaLNZeroModFn.apply(x, shift, scale, eps)


def fused_adaln_zero_mod(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused ``LayerNorm(x, affine=False) * (1 + scale) + shift`` for AdaLNZero."""
    valid_shapes = (
        x.ndim == 3
        and shift.shape == scale.shape
        and (
            (shift.ndim == 2 and shift.shape == (x.shape[0], x.shape[2]))
            or (shift.ndim == 3 and shift.shape == x.shape)
        )
    )
    if not valid_shapes or not can_use_triton_core(None, x, shift, scale, for_norm=True):
        return _adaln_zero_mod_ref(x, shift, scale, float(eps))
    return _dispatch_adaln_zero_mod(x, shift, scale, float(eps))


class _FusedCoreAPI:
    """Singleton dispatch handle attached to modules by ``prepare_fused_core_kernels``.

    Operators read ``getattr(self, "_hndl_fused_core", None)`` without importing
    this module at top level, keeping standalone PyTorch codegen (``SourceBundle``)
    100% Torch-only and avoiding Triton imports when fused kernels are unused.
    """

    can_use = staticmethod(can_use_triton_core)
    mark_triton = staticmethod(mark_triton_used)
    mark_fallback = staticmethod(mark_reference_fallback)
    rms_norm = staticmethod(_dispatch_rms_norm)
    residual_rms_norm = staticmethod(_dispatch_residual_rms_norm)
    swiglu_act = staticmethod(_dispatch_swiglu_act)
    rope = staticmethod(_dispatch_rope)
    adaln_zero_mod = staticmethod(_dispatch_adaln_zero_mod)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


_FUSED_CORE_API = _FusedCoreAPI()


__all__ = [
    "TRITON_CORE_AVAILABLE",
    "VALID_FUSED_BACKENDS",
    "can_use_triton_core",
    "fused_adaln_zero_mod",
    "fused_residual_rms_norm",
    "fused_rms_norm",
    "fused_rope",
    "fused_swiglu_act",
    "mark_reference_fallback",
    "mark_triton_used",
    "prepare_fused_core_kernels",
]
