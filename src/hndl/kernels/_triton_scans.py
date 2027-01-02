"""Built-in Triton 3.9 fused chunked scan training kernels (forward + backward).

Provides ``torch.library.custom_op`` + ``register_fake`` + ``register_autograd``
fused Triton chunked scan kernels for:

- ``mamba2`` (SSD chunkwise fused scan)
- ``delta_scan`` and ``gated_delta_attention`` (GDN / KDA chunkwise WY scan)
- ``mamba3`` (exponential-trapezoidal + 2x2 rotational + rank-R MIMO scan)

All custom ops are pure functional (zero input mutation), zero-sync on CUDA,
and ``torch.compile(fullgraph=True)`` / CUDA-graph safe, with transparent
fallback to exact PyTorch reference implementations on CPU, fp64, cached
inference, ``T <= 1``, higher-order AD (``fwAD`` / ``create_graph=True``),
or unsupported dimensions.
"""

from __future__ import annotations

from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - Triton absent on CPU-only installs
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

_VALID_BACKENDS = ("auto", "triton", "reference")
_GLOBAL_SCAN_BACKEND = "auto"


def get_scan_backend() -> str:
    """Return the global default scan backend (``'auto'``, ``'triton'``, or ``'reference'``)."""
    return _GLOBAL_SCAN_BACKEND


def configure_scan_backend(backend: str = "auto") -> str:
    """Set the global default scan backend and return the previous setting.

    Args:
        backend: One of ``'auto'`` (use Triton on eligible CUDA workloads,
            fall back transparently otherwise), ``'triton'`` (require Triton
            kernels and raise if unavailable/unsupported), or ``'reference'``
            (always use the pure-PyTorch chunked reference implementation).
    """
    global _GLOBAL_SCAN_BACKEND
    if backend not in _VALID_BACKENDS:
        raise ValueError(f"scan backend must be one of {_VALID_BACKENDS}, got {backend!r}")
    prev = _GLOBAL_SCAN_BACKEND
    _GLOBAL_SCAN_BACKEND = backend
    return prev


def prepare_fused_scans(module: torch.nn.Module, *, backend: str = "auto") -> torch.nn.Module:
    """Configure the scan backend on all supported sequence scan modules in ``module``."""
    if backend not in _VALID_BACKENDS:
        raise ValueError(f"scan backend must be one of {_VALID_BACKENDS}, got {backend!r}")
    for child in module.modules():
        if hasattr(child, "configure_scan_backend"):
            child.configure_scan_backend(backend)
        elif hasattr(child, "_hndl_scan_backend"):
            child._hndl_scan_backend = backend
    return module


def _is_forward_ad_active(*tensors: Optional[torch.Tensor]) -> bool:
    if torch.compiler.is_compiling():
        return False
    for tensor in tensors:
        if tensor is not None and torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None:
            return True
    return False


def _is_higher_order_or_functorch(*tensors: Optional[torch.Tensor]) -> bool:
    if torch.compiler.is_compiling():
        return False
    if _is_forward_ad_active(*tensors):
        return True
    for tensor in tensors:
        if tensor is not None and torch._C._functorch.is_functorch_wrapped_tensor(tensor):
            return True
    # Check HNDL's thread-local grad_block / jvp_block active scopes without hard import cycle.
    import sys

    hndl_torch = sys.modules.get("hndl.torch")
    if hndl_torch is not None:
        is_jvp = getattr(hndl_torch, "_is_jvp_active", None)
        if is_jvp is not None and is_jvp():
            return True
        is_grad_math = getattr(hndl_torch, "_is_grad_math_sdpa_active", None)
        if is_grad_math is not None and is_grad_math():
            return True
    return False


def _effective_backend(owner: Optional[torch.nn.Module]) -> str:
    if owner is not None:
        local = getattr(owner, "_hndl_scan_backend", None)
        if local is not None:
            return local
    return _GLOBAL_SCAN_BACKEND


def _record_scan_diag(owner: Optional[torch.nn.Module], used: str, reason: Optional[str] = None) -> None:
    if owner is None or torch.compiler.is_compiling():
        return
    owner._hndl_scan_backend_used = used
    if reason is None:
        owner.__dict__.pop("_hndl_scan_fallback_reason", None)
    else:
        owner._hndl_scan_fallback_reason = reason


def should_use_triton_scan(
    owner: Optional[torch.nn.Module],
    tensors: tuple[Optional[torch.Tensor], ...],
    *,
    seq_len: int,
    batch_size: int,
    has_cache: bool,
    supported_dims: bool = True,
    unsupported_reason: Optional[str] = None,
) -> bool:
    """Decide whether to dispatch to Triton fused scan kernels or fall back to reference PyTorch."""
    backend = _effective_backend(owner)
    if backend == "reference":
        _record_scan_diag(owner, "reference", "configured reference")
        return False

    ref_tensor = next((t for t in tensors if t is not None), None)
    reason: Optional[str] = None
    if not _TRITON_AVAILABLE:
        reason = "triton is not installed"
    elif ref_tensor is None or ref_tensor.device.type != "cuda":
        reason = "non-CUDA device"
    elif ref_tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        reason = f"unsupported dtype {ref_tensor.dtype}"
    elif has_cache:
        reason = "incremental inference cache active"
    elif batch_size <= 0 or seq_len <= 1:
        reason = "batch_size == 0 or seq_len <= 1"
    elif not supported_dims:
        reason = unsupported_reason or "unsupported head/state dimensions"
    elif _is_higher_order_or_functorch(*tensors):
        reason = "higher-order AD or functorch transform active"

    if reason is not None:
        _record_scan_diag(owner, "reference", reason)
        if backend == "triton" and not has_cache and batch_size > 0 and seq_len > 1:
            raise RuntimeError(f"Triton fused scan kernel is unavailable: {reason}")
        return False

    _record_scan_diag(owner, "triton", None)
    return True


def _next_pow2_min16(n: int) -> int:
    return max(16, triton.next_power_of_2(n))


def _choose_block_c(t: int, max_c: int = 64) -> int:
    if t <= 16:
        return 16
    if t <= 32:
        return min(32, max_c)
    return max_c


# =============================================================================
# 1. Mamba-2 SSD Chunkwise Fused Scan (Forward + Recomputed Backward)
# =============================================================================

if _TRITON_AVAILABLE:

    @triton.jit
    def _mamba2_chunk_cumsum_fwd_kernel(
        log_a_ptr,
        g_ptr,
        g_last_ptr,
        H,
        T,
        K,
        sla_b,
        sla_t,
        sla_h,
        BLOCK_C: tl.constexpr,
    ):
        bh = tl.program_id(0)
        k = tl.program_id(1)
        b_idx = bh // H
        h_idx = bh % H

        offs_c = tl.arange(0, BLOCK_C)
        offs_t = k * BLOCK_C + offs_c
        mask_t = offs_t < T

        la = tl.load(
            log_a_ptr + b_idx * sla_b + offs_t * sla_t + h_idx * sla_h,
            mask=mask_t,
            other=0.0,
        ).to(tl.float32)
        g = tl.cumsum(la, axis=0)
        tl.store(g_ptr + (bh * K + k) * BLOCK_C + offs_c, g)
        g_last = tl.sum(tl.where(offs_c == BLOCK_C - 1, g, 0.0), axis=0)
        tl.store(g_last_ptr + bh * K + k, g_last)

    @triton.jit
    def _mamba2_chunk_state_fwd_kernel(
        x_ptr,
        b_ptr,
        g_ptr,
        g_last_ptr,
        states_ptr,
        H,
        T,
        K,
        P,
        N,
        sx_b,
        sx_t,
        sx_h,
        sx_p,
        sb_b,
        sb_t,
        sb_h,
        sb_n,
        BLOCK_C: tl.constexpr,
        BP: tl.constexpr,
        BN: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        k = tl.program_id(1)
        pid_pn = tl.program_id(2)
        num_n = tl.cdiv(N, BN)
        pid_p = pid_pn // num_n
        pid_n = pid_pn % num_n

        b_idx = bh // H
        h_idx = bh % H

        offs_c = tl.arange(0, BLOCK_C)
        offs_t = k * BLOCK_C + offs_c
        mask_t = offs_t < T
        offs_p = pid_p * BP + tl.arange(0, BP)
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_p = offs_p < P
        mask_n = offs_n < N

        g = tl.load(g_ptr + (bh * K + k) * BLOCK_C + offs_c)
        g_end = tl.load(g_last_ptr + bh * K + k)
        last_valid = tl.minimum(BLOCK_C - 1, T - 1 - k * BLOCK_C)
        diff = tl.where(offs_c == last_valid, 0.0, tl.minimum(g_end - g, 0.0))
        scale = tl.where(mask_t, tl.exp(diff), 0.0)

        x_tile = tl.load(
            x_ptr + b_idx * sx_b + offs_t[:, None] * sx_t + h_idx * sx_h + offs_p[None, :] * sx_p,
            mask=mask_t[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)
        b_tile = tl.load(
            b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + offs_n[None, :] * sb_n,
            mask=mask_t[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.float32)

        x_scaled = x_tile * scale[:, None]
        acc = tl.dot(tl.trans(x_scaled), b_tile, input_precision=DOT_PREC)

        st_base = (bh * K + k) * P * N
        tl.store(
            states_ptr + st_base + offs_p[:, None] * N + offs_n[None, :],
            acc,
            mask=mask_p[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _mamba2_state_passing_fwd_kernel(
        states_ptr,
        g_last_ptr,
        K,
        PN,
        BLOCK_PN: tl.constexpr,
    ):
        bh = tl.program_id(0)
        pid_pn = tl.program_id(1)
        offs_pn = pid_pn * BLOCK_PN + tl.arange(0, BLOCK_PN)
        mask_pn = offs_pn < PN

        h = tl.zeros([BLOCK_PN], dtype=tl.float32)
        base = bh * K * PN + offs_pn
        for k in range(K):
            ptr = states_ptr + base + k * PN
            s_loc = tl.load(ptr, mask=mask_pn, other=0.0)
            tl.store(ptr, h, mask=mask_pn)
            decay = tl.exp(tl.minimum(tl.load(g_last_ptr + bh * K + k), 0.0))
            h = h * decay + s_loc

    @triton.jit
    def _mamba2_chunk_scan_fwd_kernel(
        x_ptr,
        b_ptr,
        c_ptr,
        g_ptr,
        states_ptr,
        D_ptr,
        y_ptr,
        H,
        T,
        K,
        P,
        N,
        sx_b,
        sx_t,
        sx_h,
        sx_p,
        sb_b,
        sb_t,
        sb_h,
        sb_n,
        sc_b,
        sc_t,
        sc_h,
        sc_n,
        sy_b,
        sy_t,
        sy_h,
        sy_p,
        HAS_D: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BP: tl.constexpr,
        BN: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        k = tl.program_id(1)
        pid_p = tl.program_id(2)

        b_idx = bh // H
        h_idx = bh % H

        offs_c = tl.arange(0, BLOCK_C)
        offs_t = k * BLOCK_C + offs_c
        mask_t = offs_t < T
        offs_p = pid_p * BP + tl.arange(0, BP)
        mask_p = offs_p < P

        g = tl.load(g_ptr + (bh * K + k) * BLOCK_C + offs_c)
        exp_g = tl.where(mask_t, tl.exp(tl.minimum(g, 0.0)), 0.0)

        acc_inter = tl.zeros([BLOCK_C, BP], dtype=tl.float32)
        cb = tl.zeros([BLOCK_C, BLOCK_C], dtype=tl.float32)
        st_base = (bh * K + k) * P * N

        for n_start in range(0, N, BN):
            offs_n = n_start + tl.arange(0, BN)
            mask_n = offs_n < N
            c_tile = tl.load(
                c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + offs_n[None, :] * sc_n,
                mask=mask_t[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.float32)
            b_tile = tl.load(
                b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + offs_n[None, :] * sb_n,
                mask=mask_t[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.float32)
            h_tile = tl.load(
                states_ptr + st_base + offs_p[:, None] * N + offs_n[None, :],
                mask=mask_p[:, None] & mask_n[None, :],
                other=0.0,
            )
            acc_inter += tl.dot(c_tile, tl.trans(h_tile), input_precision=DOT_PREC)
            cb += tl.dot(c_tile, tl.trans(b_tile), input_precision=DOT_PREC)

        acc = acc_inter * exp_g[:, None]

        ci = offs_c[:, None]
        cj = offs_c[None, :]
        diff = tl.where(ci > cj, tl.minimum(g[:, None] - g[None, :], 0.0), 0.0)
        L = tl.where((ci >= cj) & mask_t[:, None] & mask_t[None, :], tl.exp(diff), 0.0)

        x_tile = tl.load(
            x_ptr + b_idx * sx_b + offs_t[:, None] * sx_t + h_idx * sx_h + offs_p[None, :] * sx_p,
            mask=mask_t[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)

        acc += tl.dot(cb * L, x_tile, input_precision=DOT_PREC)
        if HAS_D:
            d_val = tl.load(D_ptr + h_idx).to(tl.float32)
            acc += x_tile * d_val

        tl.store(
            y_ptr + b_idx * sy_b + offs_t[:, None] * sy_t + h_idx * sy_h + offs_p[None, :] * sy_p,
            acc.to(y_ptr.dtype.element_ty),
            mask=mask_t[:, None] & mask_p[None, :],
        )

    @triton.jit
    def _mamba2_bwd_dh_out_kernel(
        dy_ptr,
        c_ptr,
        g_ptr,
        dstates_ptr,
        H,
        T,
        K,
        P,
        N,
        sdy_b,
        sdy_t,
        sdy_h,
        sdy_p,
        sc_b,
        sc_t,
        sc_h,
        sc_n,
        BLOCK_C: tl.constexpr,
        BP: tl.constexpr,
        BN: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        k = tl.program_id(1)
        pid_pn = tl.program_id(2)
        num_n = tl.cdiv(N, BN)
        pid_p = pid_pn // num_n
        pid_n = pid_pn % num_n

        b_idx = bh // H
        h_idx = bh % H

        offs_c = tl.arange(0, BLOCK_C)
        offs_t = k * BLOCK_C + offs_c
        mask_t = offs_t < T
        offs_p = pid_p * BP + tl.arange(0, BP)
        offs_n = pid_n * BN + tl.arange(0, BN)
        mask_p = offs_p < P
        mask_n = offs_n < N

        g = tl.load(g_ptr + (bh * K + k) * BLOCK_C + offs_c)
        exp_g = tl.where(mask_t, tl.exp(tl.minimum(g, 0.0)), 0.0)

        dy_tile = tl.load(
            dy_ptr + b_idx * sdy_b + offs_t[:, None] * sdy_t + h_idx * sdy_h + offs_p[None, :] * sdy_p,
            mask=mask_t[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)
        c_tile = tl.load(
            c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + offs_n[None, :] * sc_n,
            mask=mask_t[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.float32)

        c_scaled = c_tile * exp_g[:, None]
        dh_out = tl.dot(tl.trans(dy_tile), c_scaled, input_precision=DOT_PREC)

        st_base = (bh * K + k) * P * N
        tl.store(
            dstates_ptr + st_base + offs_p[:, None] * N + offs_n[None, :],
            dh_out,
            mask=mask_p[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _mamba2_state_passing_bwd_kernel(
        dstates_ptr,
        states_ptr,
        g_last_ptr,
        dg_decay_part_ptr,
        K,
        PN,
        num_pn_blocks,
        BLOCK_PN: tl.constexpr,
    ):
        bh = tl.program_id(0)
        pid_pn = tl.program_id(1)
        offs_pn = pid_pn * BLOCK_PN + tl.arange(0, BLOCK_PN)
        mask_pn = offs_pn < PN

        dh = tl.zeros([BLOCK_PN], dtype=tl.float32)
        base = bh * K * PN + offs_pn
        for k_rev in range(K):
            k = K - 1 - k_rev
            dptr = dstates_ptr + base + k * PN
            dh_out = tl.load(dptr, mask=mask_pn, other=0.0)
            tl.store(dptr, dh, mask=mask_pn)

            decay = tl.exp(tl.minimum(tl.load(g_last_ptr + bh * K + k), 0.0))
            h_before = tl.load(states_ptr + base + k * PN, mask=mask_pn, other=0.0)
            dg_part = tl.sum(dh * h_before * decay, axis=0)
            tl.store(dg_decay_part_ptr + (bh * K + k) * num_pn_blocks + pid_pn, dg_part)

            dh = dh * decay + dh_out

    @triton.jit
    def _mamba2_bwd_dx_dd_kernel(
        dy_ptr,
        x_ptr,
        b_ptr,
        c_ptr,
        g_ptr,
        g_last_ptr,
        dstates_ptr,
        D_ptr,
        dx_ptr,
        dD_part_ptr,
        H,
        T,
        K,
        P,
        N,
        num_p_blocks,
        sdy_b,
        sdy_t,
        sdy_h,
        sdy_p,
        sx_b,
        sx_t,
        sx_h,
        sx_p,
        sb_b,
        sb_t,
        sb_h,
        sb_n,
        sc_b,
        sc_t,
        sc_h,
        sc_n,
        sdx_b,
        sdx_t,
        sdx_h,
        sdx_p,
        HAS_D: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BP: tl.constexpr,
        BN: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        k = tl.program_id(1)
        pid_p = tl.program_id(2)

        b_idx = bh // H
        h_idx = bh % H

        offs_c = tl.arange(0, BLOCK_C)
        offs_t = k * BLOCK_C + offs_c
        mask_t = offs_t < T
        offs_p = pid_p * BP + tl.arange(0, BP)
        mask_p = offs_p < P

        g = tl.load(g_ptr + (bh * K + k) * BLOCK_C + offs_c)
        g_end = tl.load(g_last_ptr + bh * K + k)
        last_valid = tl.minimum(BLOCK_C - 1, T - 1 - k * BLOCK_C)
        scale_to_end = tl.where(
            mask_t,
            tl.exp(tl.where(offs_c == last_valid, 0.0, tl.minimum(g_end - g, 0.0))),
            0.0,
        )

        cb = tl.zeros([BLOCK_C, BLOCK_C], dtype=tl.float32)
        dx_state = tl.zeros([BLOCK_C, BP], dtype=tl.float32)
        st_base = (bh * K + k) * P * N

        for n_start in range(0, N, BN):
            offs_n = n_start + tl.arange(0, BN)
            mask_n = offs_n < N
            c_tile = tl.load(
                c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + offs_n[None, :] * sc_n,
                mask=mask_t[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.float32)
            b_tile = tl.load(
                b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + offs_n[None, :] * sb_n,
                mask=mask_t[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.float32)
            dh_tile = tl.load(
                dstates_ptr + st_base + offs_p[:, None] * N + offs_n[None, :],
                mask=mask_p[:, None] & mask_n[None, :],
                other=0.0,
            )
            cb += tl.dot(c_tile, tl.trans(b_tile), input_precision=DOT_PREC)
            dx_state += tl.dot(b_tile, tl.trans(dh_tile), input_precision=DOT_PREC)

        ci = offs_c[:, None]
        cj = offs_c[None, :]
        diff = tl.where(ci > cj, tl.minimum(g[:, None] - g[None, :], 0.0), 0.0)
        L = tl.where((ci >= cj) & mask_t[:, None] & mask_t[None, :], tl.exp(diff), 0.0)

        dy_tile = tl.load(
            dy_ptr + b_idx * sdy_b + offs_t[:, None] * sdy_t + h_idx * sdy_h + offs_p[None, :] * sdy_p,
            mask=mask_t[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)

        dx = dx_state * scale_to_end[:, None] + tl.dot(tl.trans(cb * L), dy_tile, input_precision=DOT_PREC)

        if HAS_D:
            d_val = tl.load(D_ptr + h_idx).to(tl.float32)
            dx += dy_tile * d_val
            x_tile = tl.load(
                x_ptr + b_idx * sx_b + offs_t[:, None] * sx_t + h_idx * sx_h + offs_p[None, :] * sx_p,
                mask=mask_t[:, None] & mask_p[None, :],
                other=0.0,
            ).to(tl.float32)
            dd_val = tl.sum(dy_tile * x_tile)
            tl.store(dD_part_ptr + (bh * K + k) * num_p_blocks + pid_p, dd_val)

        tl.store(
            dx_ptr + b_idx * sdx_b + offs_t[:, None] * sdx_t + h_idx * sdx_h + offs_p[None, :] * sdx_p,
            dx.to(dx_ptr.dtype.element_ty),
            mask=mask_t[:, None] & mask_p[None, :],
        )

    @triton.jit
    def _mamba2_bwd_db_dc_dg_kernel(
        dy_ptr,
        x_ptr,
        b_ptr,
        c_ptr,
        g_ptr,
        g_last_ptr,
        states_ptr,
        dstates_ptr,
        dg_decay_ptr,
        db_ptr,
        dc_ptr,
        d_log_a_ptr,
        H,
        T,
        K,
        P,
        N,
        sdy_b,
        sdy_t,
        sdy_h,
        sdy_p,
        sx_b,
        sx_t,
        sx_h,
        sx_p,
        sb_b,
        sb_t,
        sb_h,
        sb_n,
        sc_b,
        sc_t,
        sc_h,
        sc_n,
        sdb_b,
        sdb_t,
        sdb_h,
        sdb_n,
        sdc_b,
        sdc_t,
        sdc_h,
        sdc_n,
        sdla_b,
        sdla_t,
        sdla_h,
        BLOCK_C: tl.constexpr,
        BP: tl.constexpr,
        BN: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        k = tl.program_id(1)
        b_idx = bh // H
        h_idx = bh % H

        offs_c = tl.arange(0, BLOCK_C)
        offs_t = k * BLOCK_C + offs_c
        mask_t = offs_t < T

        g = tl.load(g_ptr + (bh * K + k) * BLOCK_C + offs_c)
        g_end = tl.load(g_last_ptr + bh * K + k)
        exp_g = tl.where(mask_t, tl.exp(tl.minimum(g, 0.0)), 0.0)
        last_valid = tl.minimum(BLOCK_C - 1, T - 1 - k * BLOCK_C)
        scale_to_end = tl.where(
            mask_t,
            tl.exp(tl.where(offs_c == last_valid, 0.0, tl.minimum(g_end - g, 0.0))),
            0.0,
        )

        M = tl.zeros([BLOCK_C, BLOCK_C], dtype=tl.float32)
        for p_start in range(0, P, BP):
            offs_p = p_start + tl.arange(0, BP)
            mask_p = offs_p < P
            dy_tile = tl.load(
                dy_ptr + b_idx * sdy_b + offs_t[:, None] * sdy_t + h_idx * sdy_h + offs_p[None, :] * sdy_p,
                mask=mask_t[:, None] & mask_p[None, :],
                other=0.0,
            ).to(tl.float32)
            x_tile = tl.load(
                x_ptr + b_idx * sx_b + offs_t[:, None] * sx_t + h_idx * sx_h + offs_p[None, :] * sx_p,
                mask=mask_t[:, None] & mask_p[None, :],
                other=0.0,
            ).to(tl.float32)
            M += tl.dot(dy_tile, tl.trans(x_tile), input_precision=DOT_PREC)

        ci = offs_c[:, None]
        cj = offs_c[None, :]
        diff = tl.where(ci > cj, tl.minimum(g[:, None] - g[None, :], 0.0), 0.0)
        L = tl.where((ci >= cj) & mask_t[:, None] & mask_t[None, :], tl.exp(diff), 0.0)
        dCB = M * L
        dCB_strict = tl.where(ci > cj, dCB, 0.0)

        cb = tl.zeros([BLOCK_C, BLOCK_C], dtype=tl.float32)
        dg_inter = tl.zeros([BLOCK_C], dtype=tl.float32)
        dg_state_neg = tl.zeros([BLOCK_C], dtype=tl.float32)
        st_base = (bh * K + k) * P * N

        for n_start in range(0, N, BN):
            offs_n = n_start + tl.arange(0, BN)
            mask_n = offs_n < N
            b_tile = tl.load(
                b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + offs_n[None, :] * sb_n,
                mask=mask_t[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.float32)
            c_tile = tl.load(
                c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + offs_n[None, :] * sc_n,
                mask=mask_t[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.float32)
            cb += tl.dot(c_tile, tl.trans(b_tile), input_precision=DOT_PREC)

            dc_inter_raw = tl.zeros([BLOCK_C, BN], dtype=tl.float32)
            db_state_raw = tl.zeros([BLOCK_C, BN], dtype=tl.float32)
            for p_start in range(0, P, BP):
                offs_p = p_start + tl.arange(0, BP)
                mask_p = offs_p < P
                dy_tile = tl.load(
                    dy_ptr + b_idx * sdy_b + offs_t[:, None] * sdy_t + h_idx * sdy_h + offs_p[None, :] * sdy_p,
                    mask=mask_t[:, None] & mask_p[None, :],
                    other=0.0,
                ).to(tl.float32)
                x_tile = tl.load(
                    x_ptr + b_idx * sx_b + offs_t[:, None] * sx_t + h_idx * sx_h + offs_p[None, :] * sx_p,
                    mask=mask_t[:, None] & mask_p[None, :],
                    other=0.0,
                ).to(tl.float32)
                h_tile = tl.load(
                    states_ptr + st_base + offs_p[:, None] * N + offs_n[None, :],
                    mask=mask_p[:, None] & mask_n[None, :],
                    other=0.0,
                )
                dh_tile = tl.load(
                    dstates_ptr + st_base + offs_p[:, None] * N + offs_n[None, :],
                    mask=mask_p[:, None] & mask_n[None, :],
                    other=0.0,
                )
                dc_inter_raw += tl.dot(dy_tile, h_tile, input_precision=DOT_PREC)
                db_state_raw += tl.dot(x_tile, dh_tile, input_precision=DOT_PREC)

            dc_inter = dc_inter_raw * exp_g[:, None]
            db_state = db_state_raw * scale_to_end[:, None]

            dc = dc_inter + tl.dot(dCB, b_tile, input_precision=DOT_PREC)
            db = db_state + tl.dot(tl.trans(dCB), c_tile, input_precision=DOT_PREC)

            tl.store(
                dc_ptr + b_idx * sdc_b + offs_t[:, None] * sdc_t + h_idx * sdc_h + offs_n[None, :] * sdc_n,
                dc.to(dc_ptr.dtype.element_ty),
                mask=mask_t[:, None] & mask_n[None, :],
            )
            tl.store(
                db_ptr + b_idx * sdb_b + offs_t[:, None] * sdb_t + h_idx * sdb_h + offs_n[None, :] * sdb_n,
                db.to(db_ptr.dtype.element_ty),
                mask=mask_t[:, None] & mask_n[None, :],
            )

            dg_inter += tl.sum(c_tile * dc_inter, axis=1)
            dg_state_neg += tl.sum(b_tile * db_state, axis=1)

        P_strict = dCB_strict * cb
        dg_intra = tl.sum(P_strict, axis=1) - tl.sum(P_strict, axis=0)
        dg = dg_inter + dg_intra - dg_state_neg

        if k < K - 1:
            dg_decay = tl.load(dg_decay_ptr + bh * K + k)
            dg_end = dg_decay + tl.sum(dg_state_neg, axis=0)
            dg = tl.where(offs_c == BLOCK_C - 1, dg + dg_end, dg)

        dg = tl.where(mask_t, dg, 0.0)
        d_log_a = tl.cumsum(dg, axis=0, reverse=True)
        tl.store(
            d_log_a_ptr + b_idx * sdla_b + offs_t * sdla_t + h_idx * sdla_h,
            d_log_a,
            mask=mask_t,
        )


def _mamba2_scan_reference_pytorch(
    x: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    log_a: torch.Tensor,
    D: Optional[torch.Tensor],
) -> torch.Tensor:
    """Differentiable pure-PyTorch Mamba-2 scan (used for double-backward fallback)."""
    B, T, H, P = x.shape
    N = b.shape[-1]
    calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(calc_dtype)
    bf = b.to(calc_dtype)
    cf = c.to(calc_dtype)
    laf = log_a.to(calc_dtype)
    Df = D.to(calc_dtype) if D is not None else None
    state = torch.zeros(B, H, P, N, device=x.device, dtype=calc_dtype)
    ys = []
    for i in range(T):
        xt = xf[:, i]
        bt = bf[:, i]
        ct = cf[:, i]
        decay = torch.exp(laf[:, i])[:, :, None, None]
        state = state * decay + xt.unsqueeze(-1) * bt.unsqueeze(-2)
        yt = torch.matmul(state, ct.unsqueeze(-1)).squeeze(-1)
        if Df is not None:
            yt = yt + xt * Df[None, :, None]
        ys.append(yt.to(x.dtype))
    return torch.stack(ys, dim=1)


@torch.library.custom_op("hndl_triton::mamba2_scan_fwd", mutates_args=())
def _mamba2_scan_fwd_op(
    x: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    log_a: torch.Tensor,
    D: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, P = x.shape
    N = b.shape[-1]
    BLOCK_C = _choose_block_c(T, 64)
    K = (T + BLOCK_C - 1) // BLOCK_C
    BP = min(64, _next_pow2_min16(P))
    BN = min(64, _next_pow2_min16(N))
    dot_prec = "ieee" if x.dtype == torch.float32 else "tf32"

    g = torch.empty((B * H, K, BLOCK_C), device=x.device, dtype=torch.float32)
    g_last = torch.empty((B * H, K), device=x.device, dtype=torch.float32)
    states = torch.empty((B * H, K, P, N), device=x.device, dtype=torch.float32)
    y = torch.empty((B, T, H, P), device=x.device, dtype=x.dtype)

    _mamba2_chunk_cumsum_fwd_kernel[(B * H, K)](
        log_a,
        g,
        g_last,
        H,
        T,
        K,
        log_a.stride(0),
        log_a.stride(1),
        log_a.stride(2),
        BLOCK_C=BLOCK_C,
    )

    num_p = triton.cdiv(P, BP)
    num_n = triton.cdiv(N, BN)
    _mamba2_chunk_state_fwd_kernel[(B * H, K, num_p * num_n)](
        x,
        b,
        g,
        g_last,
        states,
        H,
        T,
        K,
        P,
        N,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        b.stride(3),
        BLOCK_C=BLOCK_C,
        BP=BP,
        BN=BN,
        DOT_PREC=dot_prec,
    )

    PN = P * N
    BLOCK_PN = min(256, max(16, triton.next_power_of_2(PN)))
    _mamba2_state_passing_fwd_kernel[(B * H, triton.cdiv(PN, BLOCK_PN))](
        states,
        g_last,
        K,
        PN,
        BLOCK_PN=BLOCK_PN,
    )

    D_arg = D.contiguous() if D is not None else g_last
    _mamba2_chunk_scan_fwd_kernel[(B * H, K, num_p)](
        x,
        b,
        c,
        g,
        states,
        D_arg,
        y,
        H,
        T,
        K,
        P,
        N,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        b.stride(3),
        c.stride(0),
        c.stride(1),
        c.stride(2),
        c.stride(3),
        y.stride(0),
        y.stride(1),
        y.stride(2),
        y.stride(3),
        HAS_D=D is not None,
        BLOCK_C=BLOCK_C,
        BP=BP,
        BN=BN,
        DOT_PREC=dot_prec,
    )
    return y, g, g_last, states


@_mamba2_scan_fwd_op.register_fake
def _mamba2_scan_fwd_fake(
    x: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    log_a: torch.Tensor,
    D: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, P = x.shape
    N = b.shape[-1]
    BLOCK_C = 16 if T <= 16 else (32 if T <= 32 else 64)
    K = (T + BLOCK_C - 1) // BLOCK_C
    return (
        torch.empty((B, T, H, P), device=x.device, dtype=x.dtype),
        torch.empty((B * H, K, BLOCK_C), device=x.device, dtype=torch.float32),
        torch.empty((B * H, K), device=x.device, dtype=torch.float32),
        torch.empty((B * H, K, P, N), device=x.device, dtype=torch.float32),
    )


@torch.library.custom_op("hndl_triton::mamba2_scan_bwd", mutates_args=())
def _mamba2_scan_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    D: Optional[torch.Tensor],
    g: torch.Tensor,
    g_last: torch.Tensor,
    states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, P = x.shape
    N = b.shape[-1]
    K = g.shape[1]
    BLOCK_C = g.shape[2]
    BP = min(64, _next_pow2_min16(P))
    BN = min(64, _next_pow2_min16(N))
    dot_prec = "ieee" if x.dtype == torch.float32 else "tf32"

    dstates = torch.empty((B * H, K, P, N), device=x.device, dtype=torch.float32)
    num_p = triton.cdiv(P, BP)
    num_n = triton.cdiv(N, BN)

    _mamba2_bwd_dh_out_kernel[(B * H, K, num_p * num_n)](
        dy,
        c,
        g,
        dstates,
        H,
        T,
        K,
        P,
        N,
        dy.stride(0),
        dy.stride(1),
        dy.stride(2),
        dy.stride(3),
        c.stride(0),
        c.stride(1),
        c.stride(2),
        c.stride(3),
        BLOCK_C=BLOCK_C,
        BP=BP,
        BN=BN,
        DOT_PREC=dot_prec,
    )

    PN = P * N
    BLOCK_PN = min(256, max(16, triton.next_power_of_2(PN)))
    num_pn_blocks = triton.cdiv(PN, BLOCK_PN)
    dg_decay_part = torch.empty((B * H, K, num_pn_blocks), device=x.device, dtype=torch.float32)
    _mamba2_state_passing_bwd_kernel[(B * H, num_pn_blocks)](
        dstates,
        states,
        g_last,
        dg_decay_part,
        K,
        PN,
        num_pn_blocks,
        BLOCK_PN=BLOCK_PN,
    )
    dg_decay = dg_decay_part.sum(dim=-1).contiguous()

    dx = torch.empty((B, T, H, P), device=x.device, dtype=x.dtype)
    db = torch.empty((B, T, H, N), device=x.device, dtype=b.dtype)
    dc = torch.empty((B, T, H, N), device=x.device, dtype=c.dtype)
    d_log_a = torch.empty((B, T, H), device=x.device, dtype=torch.float32)

    has_d = D is not None
    dD_part = (
        torch.empty((B * H, K, num_p), device=x.device, dtype=torch.float32)
        if has_d
        else torch.empty((0,), device=x.device, dtype=torch.float32)
    )
    D_arg = D.contiguous() if has_d else g_last

    _mamba2_bwd_dx_dd_kernel[(B * H, K, num_p)](
        dy,
        x,
        b,
        c,
        g,
        g_last,
        dstates,
        D_arg,
        dx,
        dD_part,
        H,
        T,
        K,
        P,
        N,
        num_p,
        dy.stride(0),
        dy.stride(1),
        dy.stride(2),
        dy.stride(3),
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        b.stride(3),
        c.stride(0),
        c.stride(1),
        c.stride(2),
        c.stride(3),
        dx.stride(0),
        dx.stride(1),
        dx.stride(2),
        dx.stride(3),
        HAS_D=has_d,
        BLOCK_C=BLOCK_C,
        BP=BP,
        BN=BN,
        DOT_PREC=dot_prec,
    )

    BP_dbdc = min(32, _next_pow2_min16(P))
    BN_dbdc = min(32, _next_pow2_min16(N))
    _mamba2_bwd_db_dc_dg_kernel[(B * H, K)](
        dy,
        x,
        b,
        c,
        g,
        g_last,
        states,
        dstates,
        dg_decay,
        db,
        dc,
        d_log_a,
        H,
        T,
        K,
        P,
        N,
        dy.stride(0),
        dy.stride(1),
        dy.stride(2),
        dy.stride(3),
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        b.stride(3),
        c.stride(0),
        c.stride(1),
        c.stride(2),
        c.stride(3),
        db.stride(0),
        db.stride(1),
        db.stride(2),
        db.stride(3),
        dc.stride(0),
        dc.stride(1),
        dc.stride(2),
        dc.stride(3),
        d_log_a.stride(0),
        d_log_a.stride(1),
        d_log_a.stride(2),
        BLOCK_C=BLOCK_C,
        BP=BP_dbdc,
        BN=BN_dbdc,
        DOT_PREC=dot_prec,
        num_stages=2,
        num_warps=4,
    )

    if has_d:
        dD = dD_part.view(B, H, K, num_p).sum(dim=(0, 2, 3)).to(D.dtype)
    else:
        dD = torch.empty((0,), device=x.device, dtype=torch.float32)

    return dx, db, dc, d_log_a, dD


@_mamba2_scan_bwd_op.register_fake
def _mamba2_scan_bwd_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    D: Optional[torch.Tensor],
    g: torch.Tensor,
    g_last: torch.Tensor,
    states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, P = x.shape
    N = b.shape[-1]
    dD = torch.empty_like(D) if D is not None else torch.empty((0,), device=x.device, dtype=torch.float32)
    return (
        torch.empty((B, T, H, P), device=x.device, dtype=x.dtype),
        torch.empty((B, T, H, N), device=x.device, dtype=b.dtype),
        torch.empty((B, T, H, N), device=x.device, dtype=c.dtype),
        torch.empty((B, T, H), device=x.device, dtype=torch.float32),
        dD,
    )


def _mamba2_scan_setup_context(ctx, inputs, output):
    x, b, c, log_a, D = inputs
    _y, g, g_last, states = output
    ctx.has_D = D is not None
    ctx.log_a_dtype = log_a.dtype
    ctx.save_for_backward(x, b, c, log_a, D, g, g_last, states)


def _mamba2_scan_backward(ctx, dy, _dg, _dg_last, _dstates):
    x, b, c, log_a, D, g, g_last, states = ctx.saved_tensors
    if not torch.compiler.is_compiling() and torch.is_grad_enabled():
        with torch.enable_grad():
            y_ref = _mamba2_scan_reference_pytorch(x, b, c, log_a, D)
            req_tensors = [t for t in (x, b, c, log_a, D) if t is not None and t.requires_grad]
            grads = torch.autograd.grad(y_ref, req_tensors, dy, create_graph=True, allow_unused=True)
            grad_iter = iter(grads)
            return tuple(
                next(grad_iter) if (t is not None and t.requires_grad) else None
                for t in (x, b, c, log_a, D)
            )
    dx, db, dc, d_log_a, dD = _mamba2_scan_bwd_op(dy, x, b, c, D, g, g_last, states)
    return (
        dx,
        db,
        dc,
        d_log_a.to(ctx.log_a_dtype),
        dD if ctx.has_D else None,
    )


_mamba2_scan_fwd_op.register_autograd(_mamba2_scan_backward, setup_context=_mamba2_scan_setup_context)


def mamba2_triton_scan(
    x: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    log_a: torch.Tensor,
    D: Optional[torch.Tensor],
) -> torch.Tensor:
    """Run the fused Triton Mamba-2 SSD chunkwise scan (training-complete, fullgraph-safe)."""
    y, _g, _g_last, _states = _mamba2_scan_fwd_op(x, b, c, log_a, D)
    return y
