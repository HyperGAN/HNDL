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


def try_mamba2_scan(
    owner: Optional[torch.nn.Module],
    x_h: torch.Tensor,
    b_h: torch.Tensor,
    c_h: torch.Tensor,
    log_a: torch.Tensor,
    D_calc: Optional[torch.Tensor],
    *,
    has_cache: bool,
) -> Optional[torch.Tensor]:
    B, T, _H, _P = x_h.shape
    if not should_use_triton_scan(
        owner,
        (x_h, b_h, c_h, log_a, D_calc),
        seq_len=T,
        batch_size=B,
        has_cache=has_cache,
    ):
        return None
    return mamba2_triton_scan(x_h, b_h, c_h, log_a, D_calc)


# =============================================================================
# 2. Delta Scan & Gated Delta Attention (GDN / KDA) Fused Chunkwise WY Scan
# =============================================================================

if _TRITON_AVAILABLE:

    @triton.jit
    def _delta_check_fp64_kernel(
        k_ptr,
        beta_ptr,
        log_a_ptr,
        flags_ptr,
        H,
        T,
        K,
        sk_b,
        sk_h,
        sk_t,
        sk_d,
        sb_b,
        sb_h,
        sb_t,
        sla_b,
        sla_h,
        sla_t,
        sla_d,
        DECAY_MODE: tl.constexpr,
        BK: tl.constexpr,
    ):
        bh = tl.program_id(0)
        b_idx = bh // H
        h_idx = bh % H

        triggered = 0
        for t in range(T):
            b_val = tl.abs(tl.load(beta_ptr + b_idx * sb_b + h_idx * sb_h + t * sb_t).to(tl.float32))
            k_sq = 0.0
            for k_start in range(0, K, BK):
                offs_k = k_start + tl.arange(0, BK)
                mask_k = offs_k < K
                kv = tl.load(
                    k_ptr + b_idx * sk_b + h_idx * sk_h + t * sk_t + offs_k * sk_d,
                    mask=mask_k,
                    other=0.0,
                ).to(tl.float32)
                k_sq += tl.sum(kv * kv, axis=0)
            if b_val * k_sq > 2.5:
                triggered = 1
            if DECAY_MODE == 1:
                la = tl.load(log_a_ptr + b_idx * sla_b + h_idx * sla_h + t * sla_t).to(tl.float32)
                if la > 0.5:
                    triggered = 1
            elif DECAY_MODE == 2:
                for k_start in range(0, K, BK):
                    offs_k = k_start + tl.arange(0, BK)
                    mask_k = offs_k < K
                    la = tl.load(
                        log_a_ptr + b_idx * sla_b + h_idx * sla_h + t * sla_t + offs_k * sla_d,
                        mask=mask_k,
                        other=-1e9,
                    ).to(tl.float32)
                    if tl.max(la, axis=0) > 0.5:
                        triggered = 1
        tl.store(flags_ptr + bh, triggered)

    @triton.jit
    def _delta_seq_fp64_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        beta_ptr,
        log_a_ptr,
        flags_ptr,
        out_ptr,
        H,
        T,
        K,
        V,
        sq_b,
        sq_h,
        sq_t,
        sq_d,
        sk_b,
        sk_h,
        sk_t,
        sk_d,
        sv_b,
        sv_h,
        sv_t,
        sv_d,
        sb_b,
        sb_h,
        sb_t,
        sla_b,
        sla_h,
        sla_t,
        sla_d,
        so_b,
        so_t,
        so_h,
        so_v,
        DECAY_MODE: tl.constexpr,
        K_PAD: tl.constexpr,
        BV: tl.constexpr,
    ):
        bh = tl.program_id(0)
        if tl.load(flags_ptr + bh) == 0:
            return
        pid_v = tl.program_id(1)
        b_idx = bh // H
        h_idx = bh % H

        offs_k = tl.arange(0, K_PAD)
        mask_k = offs_k < K
        offs_v = pid_v * BV + tl.arange(0, BV)
        mask_v = offs_v < V

        S = tl.zeros([K_PAD, BV], dtype=tl.float64)
        for t in range(T):
            qt = tl.load(
                q_ptr + b_idx * sq_b + h_idx * sq_h + t * sq_t + offs_k * sq_d,
                mask=mask_k,
                other=0.0,
            ).to(tl.float64)
            kt = tl.load(
                k_ptr + b_idx * sk_b + h_idx * sk_h + t * sk_t + offs_k * sk_d,
                mask=mask_k,
                other=0.0,
            ).to(tl.float64)
            vt = tl.load(
                v_ptr + b_idx * sv_b + h_idx * sv_h + t * sv_t + offs_v * sv_d,
                mask=mask_v,
                other=0.0,
            ).to(tl.float64)
            bt = tl.load(beta_ptr + b_idx * sb_b + h_idx * sb_h + t * sb_t).to(tl.float64)

            if DECAY_MODE == 1:
                la = tl.load(log_a_ptr + b_idx * sla_b + h_idx * sla_h + t * sla_t).to(tl.float64)
                S = S * tl.exp(la)
            elif DECAY_MODE == 2:
                la = tl.load(
                    log_a_ptr + b_idx * sla_b + h_idx * sla_h + t * sla_t + offs_k * sla_d,
                    mask=mask_k,
                    other=0.0,
                ).to(tl.float64)
                S = S * tl.exp(la)[:, None]

            v_pred = tl.sum(kt[:, None] * S, axis=0)
            err = vt - v_pred
            S = S + (bt * kt)[:, None] * err[None, :]
            ot = tl.sum(qt[:, None] * S, axis=0)
            tl.store(
                out_ptr + b_idx * so_b + t * so_t + h_idx * so_h + offs_v * so_v,
                ot.to(out_ptr.dtype.element_ty),
                mask=mask_v,
            )

    @triton.jit
    def _delta_seq_fp64_bwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        beta_ptr,
        log_a_ptr,
        do_ptr,
        flags_ptr,
        dq_ptr,
        dk_ptr,
        dv_ptr,
        dbeta_ptr,
        d_log_a_ptr,
        H,
        T,
        K,
        V,
        sq_b,
        sq_h,
        sq_t,
        sq_d,
        sk_b,
        sk_h,
        sk_t,
        sk_d,
        sv_b,
        sv_h,
        sv_t,
        sv_d,
        sb_b,
        sb_h,
        sb_t,
        sla_b,
        sla_h,
        sla_t,
        sla_d,
        sdo_b,
        sdo_t,
        sdo_h,
        sdo_v,
        sdq_b,
        sdq_h,
        sdq_t,
        sdq_d,
        sdk_b,
        sdk_h,
        sdk_t,
        sdk_d,
        sdv_b,
        sdv_h,
        sdv_t,
        sdv_d,
        sdb_b,
        sdb_h,
        sdb_t,
        sdla_b,
        sdla_h,
        sdla_t,
        sdla_d,
        DECAY_MODE: tl.constexpr,
        K_PAD: tl.constexpr,
        V_PAD: tl.constexpr,
    ):
        bh = tl.program_id(0)
        if tl.load(flags_ptr + bh) == 0:
            return
        b_idx = bh // H
        h_idx = bh % H

        offs_k = tl.arange(0, K_PAD)
        mask_k = offs_k < K
        offs_v = tl.arange(0, V_PAD)
        mask_v = offs_v < V

        dS_next = tl.zeros([K_PAD, V_PAD], dtype=tl.float64)
        for rev in range(T):
            t = T - 1 - rev
            # Replay forward 0..t-1 in registers (zero extra HBM; only executes on rare unstable fp32 heads).
            S_prev = tl.zeros([K_PAD, V_PAD], dtype=tl.float64)
            for s in range(t):
                ks = tl.load(
                    k_ptr + b_idx * sk_b + h_idx * sk_h + s * sk_t + offs_k * sk_d,
                    mask=mask_k,
                    other=0.0,
                ).to(tl.float64)
                vs = tl.load(
                    v_ptr + b_idx * sv_b + h_idx * sv_h + s * sv_t + offs_v * sv_d,
                    mask=mask_v,
                    other=0.0,
                ).to(tl.float64)
                bs = tl.load(beta_ptr + b_idx * sb_b + h_idx * sb_h + s * sb_t).to(tl.float64)
                if DECAY_MODE == 1:
                    las = tl.load(log_a_ptr + b_idx * sla_b + h_idx * sla_h + s * sla_t).to(tl.float64)
                    S_prev = S_prev * tl.exp(las)
                elif DECAY_MODE == 2:
                    las = tl.load(
                        log_a_ptr + b_idx * sla_b + h_idx * sla_h + s * sla_t + offs_k * sla_d,
                        mask=mask_k,
                        other=0.0,
                    ).to(tl.float64)
                    S_prev = S_prev * tl.exp(las)[:, None]
                vp = tl.sum(ks[:, None] * S_prev, axis=0)
                S_prev = S_prev + (bs * ks)[:, None] * (vs - vp)[None, :]

            qt = tl.load(
                q_ptr + b_idx * sq_b + h_idx * sq_h + t * sq_t + offs_k * sq_d,
                mask=mask_k,
                other=0.0,
            ).to(tl.float64)
            kt = tl.load(
                k_ptr + b_idx * sk_b + h_idx * sk_h + t * sk_t + offs_k * sk_d,
                mask=mask_k,
                other=0.0,
            ).to(tl.float64)
            vt = tl.load(
                v_ptr + b_idx * sv_b + h_idx * sv_h + t * sv_t + offs_v * sv_d,
                mask=mask_v,
                other=0.0,
            ).to(tl.float64)
            bt = tl.load(beta_ptr + b_idx * sb_b + h_idx * sb_h + t * sb_t).to(tl.float64)
            dot = tl.load(
                do_ptr + b_idx * sdo_b + t * sdo_t + h_idx * sdo_h + offs_v * sdo_v,
                mask=mask_v,
                other=0.0,
            ).to(tl.float64)

            if DECAY_MODE == 1:
                la = tl.load(log_a_ptr + b_idx * sla_b + h_idx * sla_h + t * sla_t).to(tl.float64)
                alpha = tl.exp(la)
                S_decay = S_prev * alpha
            elif DECAY_MODE == 2:
                la = tl.load(
                    log_a_ptr + b_idx * sla_b + h_idx * sla_h + t * sla_t + offs_k * sla_d,
                    mask=mask_k,
                    other=0.0,
                ).to(tl.float64)
                alpha = tl.exp(la)
                S_decay = S_prev * alpha[:, None]
            else:
                S_decay = S_prev

            v_pred = tl.sum(kt[:, None] * S_decay, axis=0)
            et = vt - v_pred
            S_curr = S_decay + (bt * kt)[:, None] * et[None, :]

            dS_t = dS_next + qt[:, None] * dot[None, :]
            dqt = tl.sum(S_curr * dot[None, :], axis=1)
            pt = tl.sum(kt[:, None] * dS_t, axis=0)
            dbetat = tl.sum(pt * et, axis=0)
            det = bt * pt
            dS_decay = dS_t - kt[:, None] * det[None, :]
            dkt = bt * tl.sum(dS_t * et[None, :], axis=1) - tl.sum(S_decay * det[None, :], axis=1)

            tl.store(dq_ptr + b_idx * sdq_b + h_idx * sdq_h + t * sdq_t + offs_k * sdq_d, dqt.to(dq_ptr.dtype.element_ty), mask=mask_k)
            tl.store(dk_ptr + b_idx * sdk_b + h_idx * sdk_h + t * sdk_t + offs_k * sdk_d, dkt.to(dk_ptr.dtype.element_ty), mask=mask_k)
            tl.store(dv_ptr + b_idx * sdv_b + h_idx * sdv_h + t * sdv_t + offs_v * sdv_d, det.to(dv_ptr.dtype.element_ty), mask=mask_v)
            tl.store(dbeta_ptr + b_idx * sdb_b + h_idx * sdb_h + t * sdb_t, dbetat.to(dbeta_ptr.dtype.element_ty))

            if DECAY_MODE == 1:
                dla = tl.sum(dS_decay * S_decay)
                tl.store(d_log_a_ptr + b_idx * sdla_b + h_idx * sdla_h + t * sdla_t, dla.to(d_log_a_ptr.dtype.element_ty))
                dS_next = dS_decay * alpha
            elif DECAY_MODE == 2:
                dla = tl.sum(dS_decay * S_decay, axis=1)
                tl.store(
                    d_log_a_ptr + b_idx * sdla_b + h_idx * sdla_h + t * sdla_t + offs_k * sdla_d,
                    dla.to(d_log_a_ptr.dtype.element_ty),
                    mask=mask_k,
                )
                dS_next = dS_decay * alpha[:, None]
            else:
                dS_next = dS_decay

    @triton.jit
    def _delta_chunk_g_A_fwd_kernel(
        k_ptr,
        beta_ptr,
        log_a_ptr,
        flags_ptr,
        g_rel_ptr,
        g_full_ptr,
        A_ptr,
        H,
        T,
        N_c,
        K,
        sk_b,
        sk_h,
        sk_t,
        sk_d,
        sb_b,
        sb_h,
        sb_t,
        sla_b,
        sla_h,
        sla_t,
        sla_d,
        DECAY_MODE: tl.constexpr,
        CHECK_FP64: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BK: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        if CHECK_FP64:
            if tl.load(flags_ptr + bh) != 0:
                return
        c = tl.program_id(1)
        b_idx = bh // H
        h_idx = bh % H

        offs_c = tl.arange(0, BLOCK_C)
        offs_t = c * BLOCK_C + offs_c
        mask_t = offs_t < T
        ci = offs_c[:, None]
        cj = offs_c[None, :]
        strict_mask = (ci > cj) & mask_t[:, None] & mask_t[None, :]

        beta_c = tl.load(
            beta_ptr + b_idx * sb_b + h_idx * sb_h + offs_t * sb_t,
            mask=mask_t,
            other=0.0,
        ).to(tl.float32)

        A = tl.zeros([BLOCK_C, BLOCK_C], dtype=tl.float32)

        if DECAY_MODE == 0:
            for k_start in range(0, K, BK):
                offs_k = k_start + tl.arange(0, BK)
                mask_k = offs_k < K
                kt = tl.load(
                    k_ptr + b_idx * sk_b + h_idx * sk_h + offs_t[:, None] * sk_t + offs_k[None, :] * sk_d,
                    mask=mask_t[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.float32)
                kb = kt * beta_c[:, None]
                A += tl.dot(kt, tl.trans(kb), input_precision=DOT_PREC)
            A = tl.where(strict_mask, A, 0.0)
        elif DECAY_MODE == 1:
            la = tl.load(
                log_a_ptr + b_idx * sla_b + h_idx * sla_h + offs_t * sla_t,
                mask=mask_t,
                other=0.0,
            ).to(tl.float32)
            la0 = tl.sum(tl.where(offs_c == 0, la, 0.0), axis=0)
            la_tail = tl.where(offs_c == 0, 0.0, la)
            g_rel = tl.cumsum(la_tail, axis=0)
            g_full = la0 + g_rel
            g_base = (bh * N_c + c) * BLOCK_C + offs_c
            tl.store(g_rel_ptr + g_base, g_rel)
            tl.store(g_full_ptr + g_base, g_full)

            for k_start in range(0, K, BK):
                offs_k = k_start + tl.arange(0, BK)
                mask_k = offs_k < K
                kt = tl.load(
                    k_ptr + b_idx * sk_b + h_idx * sk_h + offs_t[:, None] * sk_t + offs_k[None, :] * sk_d,
                    mask=mask_t[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.float32)
                kb = kt * beta_c[:, None]
                A += tl.dot(kt, tl.trans(kb), input_precision=DOT_PREC)
            diff = tl.where(strict_mask, g_rel[:, None] - g_rel[None, :], 0.0)
            A = tl.where(strict_mask, A * tl.exp(diff), 0.0)
        else:
            # Channel decay: store g_rel / g_full and compute A with on-device overflow-safe dispatch!
            for k_start in range(0, K, BK):
                offs_k = k_start + tl.arange(0, BK)
                mask_k = offs_k < K
                la = tl.load(
                    log_a_ptr + b_idx * sla_b + h_idx * sla_h + offs_t[:, None] * sla_t + offs_k[None, :] * sla_d,
                    mask=mask_t[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.float32)
                la0 = tl.sum(tl.where(offs_c[:, None] == 0, la, 0.0), axis=0)
                la_tail = tl.where(offs_c[:, None] == 0, 0.0, la)
                g_rel = tl.cumsum(la_tail, axis=0)
                g_full = la0[None, :] + g_rel
                g_base = (bh * N_c + c) * BLOCK_C * K + offs_c[:, None] * K + offs_k[None, :]
                tl.store(g_rel_ptr + g_base, g_rel, mask=mask_k[None, :])
                tl.store(g_full_ptr + g_base, g_full, mask=mask_k[None, :])

                g_max = tl.max(g_rel, axis=0)
                g_min = tl.min(g_rel, axis=0)
                span = tl.max(g_max - g_min, axis=0)
                if span <= 70.0:
                    m = 0.5 * (g_max + g_min)
                    shift = g_rel - m[None, :]
                    kt = tl.load(
                        k_ptr + b_idx * sk_b + h_idx * sk_h + offs_t[:, None] * sk_t + offs_k[None, :] * sk_d,
                        mask=mask_t[:, None] & mask_k[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    k_pos = kt * tl.exp(shift)
                    k_neg = kt * (beta_c[:, None] * tl.exp(-shift))
                    A += tl.dot(k_pos, tl.trans(k_neg), input_precision=DOT_PREC)
                else:
                    for d_off in range(BK):
                        d_glob = k_start + d_off
                        if d_glob < K:
                            k_col = tl.load(
                                k_ptr + b_idx * sk_b + h_idx * sk_h + offs_t * sk_t + d_glob * sk_d,
                                mask=mask_t,
                                other=0.0,
                            ).to(tl.float32)
                            g_col = tl.load(
                                g_rel_ptr + (bh * N_c + c) * BLOCK_C * K + offs_c * K + d_glob,
                            )
                            diff = tl.where(strict_mask, g_col[:, None] - g_col[None, :], 0.0)
                            A += tl.where(
                                strict_mask,
                                k_col[:, None] * tl.exp(diff) * (k_col * beta_c)[None, :],
                                0.0,
                            )
            A = tl.where(strict_mask, A, 0.0)

        a_base = (bh * N_c + c) * BLOCK_C * BLOCK_C
        tl.store(A_ptr + a_base + ci * BLOCK_C + cj, A)

    @triton.jit
    def _delta_inv_16x16_blocks_kernel(
        A_ptr,
        T_ptr,
        flags_ptr,
        N_c,
        CHECK_FP64: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        cid = tl.program_id(0)
        if CHECK_FP64:
            if tl.load(flags_ptr + (cid // N_c)) != 0:
                return
        blk = tl.program_id(1)
        offs = tl.arange(0, 16)
        r = blk * 16 + offs
        base = cid * BLOCK_C * BLOCK_C
        a = tl.load(A_ptr + base + r[:, None] * BLOCK_C + r[None, :])
        T_blk = tl.where(offs[:, None] > offs[None, :], -a, 0.0)
        for i in range(1, 16):
            row_i = tl.sum(tl.where(offs[:, None] == i, T_blk, 0.0), axis=0)
            upd = tl.sum(row_i[:, None] * T_blk, axis=0)
            T_blk = tl.where(offs[:, None] == i, (row_i + upd)[None, :], T_blk)
        T_blk = tl.where(offs[:, None] == offs[None, :], 1.0, T_blk)
        tl.store(T_ptr + base + r[:, None] * BLOCK_C + r[None, :], T_blk)

    @triton.jit
    def _delta_merge_inv_kernel(
        A_ptr,
        T_ptr,
        flags_ptr,
        N_c,
        CHECK_FP64: tl.constexpr,
        BLOCK_C: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        cid = tl.program_id(0)
        if CHECK_FP64:
            if tl.load(flags_ptr + (cid // N_c)) != 0:
                return
        base = cid * BLOCK_C * BLOCK_C
        o16 = tl.arange(0, 16)
        T00 = tl.load(T_ptr + base + o16[:, None] * BLOCK_C + o16[None, :])
        T11 = tl.load(T_ptr + base + (16 + o16)[:, None] * BLOCK_C + (16 + o16)[None, :])
        A10 = tl.load(A_ptr + base + (16 + o16)[:, None] * BLOCK_C + o16[None, :])
        T10 = -tl.dot(T11, tl.dot(A10, T00, input_precision=DOT_PREC), input_precision=DOT_PREC)
        tl.store(T_ptr + base + (16 + o16)[:, None] * BLOCK_C + o16[None, :], T10)
        if BLOCK_C == 64:
            T22 = tl.load(T_ptr + base + (32 + o16)[:, None] * BLOCK_C + (32 + o16)[None, :])
            T33 = tl.load(T_ptr + base + (48 + o16)[:, None] * BLOCK_C + (48 + o16)[None, :])
            A32 = tl.load(A_ptr + base + (48 + o16)[:, None] * BLOCK_C + (32 + o16)[None, :])
            T32 = -tl.dot(T33, tl.dot(A32, T22, input_precision=DOT_PREC), input_precision=DOT_PREC)
            tl.store(T_ptr + base + (48 + o16)[:, None] * BLOCK_C + (32 + o16)[None, :], T32)

            o32 = tl.arange(0, 32)
            T_tl = tl.load(T_ptr + base + o32[:, None] * BLOCK_C + o32[None, :])
            T_br = tl.load(T_ptr + base + (32 + o32)[:, None] * BLOCK_C + (32 + o32)[None, :])
            A_bl = tl.load(A_ptr + base + (32 + o32)[:, None] * BLOCK_C + o32[None, :])
            T_bl = -tl.dot(T_br, tl.dot(A_bl, T_tl, input_precision=DOT_PREC), input_precision=DOT_PREC)
            tl.store(T_ptr + base + (32 + o32)[:, None] * BLOCK_C + o32[None, :], T_bl)

    @triton.jit
    def _delta_chunk_uw_fwd_kernel(
        k_ptr,
        v_ptr,
        g_full_ptr,
        T_ptr,
        flags_ptr,
        U_ptr,
        W_init_ptr,
        H,
        T,
        N_c,
        K,
        V,
        sk_b,
        sk_h,
        sk_t,
        sk_d,
        sv_b,
        sv_h,
        sv_t,
        sv_d,
        DECAY_MODE: tl.constexpr,
        CHECK_FP64: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        if CHECK_FP64:
            if tl.load(flags_ptr + bh) != 0:
                return
        c = tl.program_id(1)
        b_idx = bh // H
        h_idx = bh % H

        offs_c = tl.arange(0, BLOCK_C)
        offs_t = c * BLOCK_C + offs_c
        mask_t = offs_t < T

        t_base = (bh * N_c + c) * BLOCK_C * BLOCK_C
        T_mat = tl.load(T_ptr + t_base + offs_c[:, None] * BLOCK_C + offs_c[None, :])

        # U = T @ v
        for v_start in range(0, V, BV):
            offs_v = v_start + tl.arange(0, BV)
            mask_v = offs_v < V
            vt = tl.load(
                v_ptr + b_idx * sv_b + h_idx * sv_h + offs_t[:, None] * sv_t + offs_v[None, :] * sv_d,
                mask=mask_t[:, None] & mask_v[None, :],
                other=0.0,
            ).to(tl.float32)
            ut = tl.dot(T_mat, vt, input_precision=DOT_PREC)
            tl.store(
                U_ptr + (bh * N_c + c) * BLOCK_C * V + offs_c[:, None] * V + offs_v[None, :],
                ut,
                mask=mask_v[None, :],
            )

        # W_init = T @ (exp(g_full) * k)
        if DECAY_MODE == 1:
            g_full = tl.load(g_full_ptr + (bh * N_c + c) * BLOCK_C + offs_c)
            lam_h = tl.where(mask_t, tl.exp(g_full), 0.0)
        for k_start in range(0, K, BK):
            offs_k = k_start + tl.arange(0, BK)
            mask_k = offs_k < K
            kt = tl.load(
                k_ptr + b_idx * sk_b + h_idx * sk_h + offs_t[:, None] * sk_t + offs_k[None, :] * sk_d,
                mask=mask_t[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            if DECAY_MODE == 1:
                k_init = kt * lam_h[:, None]
            elif DECAY_MODE == 2:
                gf = tl.load(
                    g_full_ptr + (bh * N_c + c) * BLOCK_C * K + offs_c[:, None] * K + offs_k[None, :],
                    mask=mask_k[None, :],
                    other=0.0,
                )
                k_init = kt * tl.where(mask_t[:, None], tl.exp(gf), 0.0)
            else:
                k_init = kt
            wt = tl.dot(T_mat, k_init, input_precision=DOT_PREC)
            tl.store(
                W_init_ptr + (bh * N_c + c) * BLOCK_C * K + offs_c[:, None] * K + offs_k[None, :],
                wt,
                mask=mask_k[None, :],
            )

    @triton.jit
    def _delta_state_recurrence_fwd_kernel(
        k_ptr,
        beta_ptr,
        g_rel_ptr,
        g_full_ptr,
        U_ptr,
        W_init_ptr,
        flags_ptr,
        S_before_ptr,
        E_ptr,
        H,
        T,
        N_c,
        K,
        V,
        sk_b,
        sk_h,
        sk_t,
        sk_d,
        sb_b,
        sb_h,
        sb_t,
        DECAY_MODE: tl.constexpr,
        CHECK_FP64: tl.constexpr,
        BLOCK_C: tl.constexpr,
        K_PAD: tl.constexpr,
        BV: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        if CHECK_FP64:
            if tl.load(flags_ptr + bh) != 0:
                return
        pid_v = tl.program_id(1)
        b_idx = bh // H
        h_idx = bh % H

        offs_c = tl.arange(0, BLOCK_C)
        offs_k = tl.arange(0, K_PAD)
        mask_k = offs_k < K
        offs_v = pid_v * BV + tl.arange(0, BV)
        mask_v = offs_v < V

        S = tl.zeros([K_PAD, BV], dtype=tl.float32)

        for c in range(N_c):
            tl.store(
                S_before_ptr + (bh * N_c + c) * K * V + offs_k[:, None] * V + offs_v[None, :],
                S,
                mask=mask_k[:, None] & mask_v[None, :],
            )
            uc = tl.load(
                U_ptr + (bh * N_c + c) * BLOCK_C * V + offs_c[:, None] * V + offs_v[None, :],
                mask=mask_v[None, :],
                other=0.0,
            )
            wc = tl.load(
                W_init_ptr + (bh * N_c + c) * BLOCK_C * K + offs_c[:, None] * K + offs_k[None, :],
                mask=mask_k[None, :],
                other=0.0,
            )
            ec = uc - tl.dot(wc, S, input_precision=DOT_PREC)
            tl.store(
                E_ptr + (bh * N_c + c) * BLOCK_C * V + offs_c[:, None] * V + offs_v[None, :],
                ec,
                mask=mask_v[None, :],
            )

            if c < N_c - 1:
                offs_t = c * BLOCK_C + offs_c
                kt = tl.load(
                    k_ptr + b_idx * sk_b + h_idx * sk_h + offs_t[:, None] * sk_t + offs_k[None, :] * sk_d,
                    mask=mask_k[None, :],
                    other=0.0,
                ).to(tl.float32)
                bc = tl.load(beta_ptr + b_idx * sb_b + h_idx * sb_h + offs_t * sb_t).to(tl.float32)
                if DECAY_MODE == 0:
                    w_end = kt * bc[:, None]
                    S = S + tl.dot(tl.trans(w_end), ec, input_precision=DOT_PREC)
                elif DECAY_MODE == 1:
                    g_rel = tl.load(g_rel_ptr + (bh * N_c + c) * BLOCK_C + offs_c)
                    g_rel_end = tl.load(g_rel_ptr + (bh * N_c + c) * BLOCK_C + (BLOCK_C - 1))
                    g_full_end = tl.load(g_full_ptr + (bh * N_c + c) * BLOCK_C + (BLOCK_C - 1))
                    scale = tl.exp(tl.where(offs_c == BLOCK_C - 1, 0.0, g_rel_end - g_rel))
                    w_end = kt * (bc * scale)[:, None]
                    S = S * tl.exp(g_full_end) + tl.dot(tl.trans(w_end), ec, input_precision=DOT_PREC)
                else:
                    g_rel = tl.load(
                        g_rel_ptr + (bh * N_c + c) * BLOCK_C * K + offs_c[:, None] * K + offs_k[None, :],
                        mask=mask_k[None, :],
                        other=0.0,
                    )
                    g_rel_end = tl.load(
                        g_rel_ptr + (bh * N_c + c) * BLOCK_C * K + (BLOCK_C - 1) * K + offs_k,
                        mask=mask_k,
                        other=0.0,
                    )
                    g_full_end = tl.load(
                        g_full_ptr + (bh * N_c + c) * BLOCK_C * K + (BLOCK_C - 1) * K + offs_k,
                        mask=mask_k,
                        other=0.0,
                    )
                    scale = tl.exp(tl.where(offs_c[:, None] == BLOCK_C - 1, 0.0, g_rel_end[None, :] - g_rel))
                    w_end = kt * bc[:, None] * scale
                    S = S * tl.exp(g_full_end)[:, None] + tl.dot(tl.trans(w_end), ec, input_precision=DOT_PREC)

    @triton.jit
    def _delta_chunk_o_fwd_kernel(
        q_ptr,
        k_ptr,
        beta_ptr,
        g_rel_ptr,
        g_full_ptr,
        S_before_ptr,
        E_ptr,
        flags_ptr,
        out_ptr,
        H,
        T,
        N_c,
        K,
        V,
        sq_b,
        sq_h,
        sq_t,
        sq_d,
        sk_b,
        sk_h,
        sk_t,
        sk_d,
        sb_b,
        sb_h,
        sb_t,
        so_b,
        so_t,
        so_h,
        so_v,
        DECAY_MODE: tl.constexpr,
        CHECK_FP64: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        if CHECK_FP64:
            if tl.load(flags_ptr + bh) != 0:
                return
        c = tl.program_id(1)
        pid_v = tl.program_id(2)
        b_idx = bh // H
        h_idx = bh % H

        offs_c = tl.arange(0, BLOCK_C)
        offs_t = c * BLOCK_C + offs_c
        mask_t = offs_t < T
        offs_v = pid_v * BV + tl.arange(0, BV)
        mask_v = offs_v < V
        ci = offs_c[:, None]
        cj = offs_c[None, :]
        ge_mask = (ci >= cj) & mask_t[:, None] & mask_t[None, :]

        beta_c = tl.load(
            beta_ptr + b_idx * sb_b + h_idx * sb_h + offs_t * sb_t,
            mask=mask_t,
            other=0.0,
        ).to(tl.float32)

        o_inter = tl.zeros([BLOCK_C, BV], dtype=tl.float32)
        B_mat = tl.zeros([BLOCK_C, BLOCK_C], dtype=tl.float32)
        s_base = (bh * N_c + c) * K * V

        if DECAY_MODE == 1:
            g_rel = tl.load(g_rel_ptr + (bh * N_c + c) * BLOCK_C + offs_c)
            g_full = tl.load(g_full_ptr + (bh * N_c + c) * BLOCK_C + offs_c)
            lam_h = tl.where(mask_t, tl.exp(g_full), 0.0)

        for k_start in range(0, K, BK):
            offs_k = k_start + tl.arange(0, BK)
            mask_k = offs_k < K
            qt = tl.load(
                q_ptr + b_idx * sq_b + h_idx * sq_h + offs_t[:, None] * sq_t + offs_k[None, :] * sq_d,
                mask=mask_t[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            kt = tl.load(
                k_ptr + b_idx * sk_b + h_idx * sk_h + offs_t[:, None] * sk_t + offs_k[None, :] * sk_d,
                mask=mask_t[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            s_tile = tl.load(
                S_before_ptr + s_base + offs_k[:, None] * V + offs_v[None, :],
                mask=mask_k[:, None] & mask_v[None, :],
                other=0.0,
            )

            if DECAY_MODE == 0:
                o_inter += tl.dot(qt, s_tile, input_precision=DOT_PREC)
                B_mat += tl.dot(qt, tl.trans(kt * beta_c[:, None]), input_precision=DOT_PREC)
            elif DECAY_MODE == 1:
                o_inter += tl.dot(qt, s_tile, input_precision=DOT_PREC)
                B_mat += tl.dot(qt, tl.trans(kt * beta_c[:, None]), input_precision=DOT_PREC)
            else:
                gf = tl.load(
                    g_full_ptr + (bh * N_c + c) * BLOCK_C * K + offs_c[:, None] * K + offs_k[None, :],
                    mask=mask_k[None, :],
                    other=0.0,
                )
                o_inter += tl.dot(qt * tl.where(mask_t[:, None], tl.exp(gf), 0.0), s_tile, input_precision=DOT_PREC)
                gr = tl.load(
                    g_rel_ptr + (bh * N_c + c) * BLOCK_C * K + offs_c[:, None] * K + offs_k[None, :],
                    mask=mask_k[None, :],
                    other=0.0,
                )
                g_max = tl.max(gr, axis=0)
                g_min = tl.min(gr, axis=0)
                span = tl.max(g_max - g_min, axis=0)
                if span <= 70.0:
                    m = 0.5 * (g_max + g_min)
                    shift = gr - m[None, :]
                    q_pos = qt * tl.exp(shift)
                    k_neg = kt * (beta_c[:, None] * tl.exp(-shift))
                    B_mat += tl.dot(q_pos, tl.trans(k_neg), input_precision=DOT_PREC)
                else:
                    for d_off in range(BK):
                        d_glob = k_start + d_off
                        if d_glob < K:
                            q_col = tl.load(
                                q_ptr + b_idx * sq_b + h_idx * sq_h + offs_t * sq_t + d_glob * sq_d,
                                mask=mask_t,
                                other=0.0,
                            ).to(tl.float32)
                            k_col = tl.load(
                                k_ptr + b_idx * sk_b + h_idx * sk_h + offs_t * sk_t + d_glob * sk_d,
                                mask=mask_t,
                                other=0.0,
                            ).to(tl.float32)
                            g_col = tl.load(
                                g_rel_ptr + (bh * N_c + c) * BLOCK_C * K + offs_c * K + d_glob,
                            )
                            diff = tl.where(ci > cj, g_col[:, None] - g_col[None, :], 0.0)
                            B_mat += tl.where(
                                ge_mask,
                                q_col[:, None] * tl.exp(diff) * (k_col * beta_c)[None, :],
                                0.0,
                            )

        if DECAY_MODE == 1:
            o_inter = o_inter * lam_h[:, None]
            diff = tl.where(ci > cj, g_rel[:, None] - g_rel[None, :], 0.0)
            B_mat = tl.where(ge_mask, B_mat * tl.exp(diff), 0.0)
        else:
            B_mat = tl.where(ge_mask, B_mat, 0.0)

        ec = tl.load(
            E_ptr + (bh * N_c + c) * BLOCK_C * V + offs_c[:, None] * V + offs_v[None, :],
            mask=mask_v[None, :],
            other=0.0,
        )
        oc = o_inter + tl.dot(B_mat, ec, input_precision=DOT_PREC)
        tl.store(
            out_ptr + b_idx * so_b + offs_t[:, None] * so_t + h_idx * so_h + offs_v[None, :] * so_v,
            oc.to(out_ptr.dtype.element_ty),
            mask=mask_t[:, None] & mask_v[None, :],
        )

    @triton.jit
    def _delta_bwd_de_out_kernel(
        q_ptr,
        k_ptr,
        beta_ptr,
        g_rel_ptr,
        do_ptr,
        flags_ptr,
        dE_buf_ptr,
        H,
        T,
        N_c,
        K,
        V,
        sq_b,
        sq_h,
        sq_t,
        sq_d,
        sk_b,
        sk_h,
        sk_t,
        sk_d,
        sb_b,
        sb_h,
        sb_t,
        sdo_b,
        sdo_t,
        sdo_h,
        sdo_v,
        DECAY_MODE: tl.constexpr,
        CHECK_FP64: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        if CHECK_FP64:
            if tl.load(flags_ptr + bh) != 0:
                return
        c = tl.program_id(1)
        pid_v = tl.program_id(2)
        b_idx = bh // H
        h_idx = bh % H

        offs_c = tl.arange(0, BLOCK_C)
        offs_t = c * BLOCK_C + offs_c
        mask_t = offs_t < T
        offs_v = pid_v * BV + tl.arange(0, BV)
        mask_v = offs_v < V
        ci = offs_c[:, None]
        cj = offs_c[None, :]
        ge_mask = (ci >= cj) & mask_t[:, None] & mask_t[None, :]

        beta_c = tl.load(
            beta_ptr + b_idx * sb_b + h_idx * sb_h + offs_t * sb_t,
            mask=mask_t,
            other=0.0,
        ).to(tl.float32)

        B_mat = tl.zeros([BLOCK_C, BLOCK_C], dtype=tl.float32)
        if DECAY_MODE == 1:
            g_rel = tl.load(g_rel_ptr + (bh * N_c + c) * BLOCK_C + offs_c)

        for k_start in range(0, K, BK):
            offs_k = k_start + tl.arange(0, BK)
            mask_k = offs_k < K
            qt = tl.load(
                q_ptr + b_idx * sq_b + h_idx * sq_h + offs_t[:, None] * sq_t + offs_k[None, :] * sq_d,
                mask=mask_t[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            kt = tl.load(
                k_ptr + b_idx * sk_b + h_idx * sk_h + offs_t[:, None] * sk_t + offs_k[None, :] * sk_d,
                mask=mask_t[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            if DECAY_MODE != 2:
                B_mat += tl.dot(qt, tl.trans(kt * beta_c[:, None]), input_precision=DOT_PREC)
            else:
                gr = tl.load(
                    g_rel_ptr + (bh * N_c + c) * BLOCK_C * K + offs_c[:, None] * K + offs_k[None, :],
                    mask=mask_k[None, :],
                    other=0.0,
                )
                g_max = tl.max(gr, axis=0)
                g_min = tl.min(gr, axis=0)
                span = tl.max(g_max - g_min, axis=0)
                if span <= 70.0:
                    m = 0.5 * (g_max + g_min)
                    shift = gr - m[None, :]
                    B_mat += tl.dot(
                        qt * tl.exp(shift),
                        tl.trans(kt * (beta_c[:, None] * tl.exp(-shift))),
                        input_precision=DOT_PREC,
                    )
                else:
                    for d_off in range(BK):
                        d_glob = k_start + d_off
                        if d_glob < K:
                            q_col = tl.load(
                                q_ptr + b_idx * sq_b + h_idx * sq_h + offs_t * sq_t + d_glob * sq_d,
                                mask=mask_t,
                                other=0.0,
                            ).to(tl.float32)
                            k_col = tl.load(
                                k_ptr + b_idx * sk_b + h_idx * sk_h + offs_t * sk_t + d_glob * sk_d,
                                mask=mask_t,
                                other=0.0,
                            ).to(tl.float32)
                            g_col = tl.load(
                                g_rel_ptr + (bh * N_c + c) * BLOCK_C * K + offs_c * K + d_glob,
                            )
                            diff = tl.where(ci > cj, g_col[:, None] - g_col[None, :], 0.0)
                            B_mat += tl.where(
                                ge_mask,
                                q_col[:, None] * tl.exp(diff) * (k_col * beta_c)[None, :],
                                0.0,
                            )

        if DECAY_MODE == 1:
            diff = tl.where(ci > cj, g_rel[:, None] - g_rel[None, :], 0.0)
            B_mat = tl.where(ge_mask, B_mat * tl.exp(diff), 0.0)
        else:
            B_mat = tl.where(ge_mask, B_mat, 0.0)

        do_c = tl.load(
            do_ptr + b_idx * sdo_b + offs_t[:, None] * sdo_t + h_idx * sdo_h + offs_v[None, :] * sdo_v,
            mask=mask_t[:, None] & mask_v[None, :],
            other=0.0,
        ).to(tl.float32)
        de_out = tl.dot(tl.trans(B_mat), do_c, input_precision=DOT_PREC)
        tl.store(
            dE_buf_ptr + (bh * N_c + c) * BLOCK_C * V + offs_c[:, None] * V + offs_v[None, :],
            de_out,
            mask=mask_v[None, :],
        )

    @triton.jit
    def _delta_state_recurrence_bwd_kernel(
        q_ptr,
        k_ptr,
        beta_ptr,
        g_rel_ptr,
        g_full_ptr,
        do_ptr,
        S_before_ptr,
        W_init_ptr,
        dE_buf_ptr,
        flags_ptr,
        dS_after_ptr,
        dg_decay_part_ptr,
        H,
        T,
        N_c,
        K,
        V,
        num_v_blocks,
        sq_b,
        sq_h,
        sq_t,
        sq_d,
        sk_b,
        sk_h,
        sk_t,
        sk_d,
        sb_b,
        sb_h,
        sb_t,
        sdo_b,
        sdo_t,
        sdo_h,
        sdo_v,
        DECAY_MODE: tl.constexpr,
        CHECK_FP64: tl.constexpr,
        BLOCK_C: tl.constexpr,
        K_PAD: tl.constexpr,
        BV: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        if CHECK_FP64:
            if tl.load(flags_ptr + bh) != 0:
                return
        pid_v = tl.program_id(1)
        b_idx = bh // H
        h_idx = bh % H

        offs_c = tl.arange(0, BLOCK_C)
        offs_k = tl.arange(0, K_PAD)
        mask_k = offs_k < K
        offs_v = pid_v * BV + tl.arange(0, BV)
        mask_v = offs_v < V

        dS = tl.zeros([K_PAD, BV], dtype=tl.float32)

        for rev in range(N_c):
            c = N_c - 1 - rev
            offs_t = c * BLOCK_C + offs_c
            mask_t = offs_t < T

            tl.store(
                dS_after_ptr + (bh * N_c + c) * K * V + offs_k[:, None] * V + offs_v[None, :],
                dS,
                mask=mask_k[:, None] & mask_v[None, :],
            )

            de_out = tl.load(
                dE_buf_ptr + (bh * N_c + c) * BLOCK_C * V + offs_c[:, None] * V + offs_v[None, :],
                mask=mask_v[None, :],
                other=0.0,
            )

            if c < N_c - 1:
                kt = tl.load(
                    k_ptr + b_idx * sk_b + h_idx * sk_h + offs_t[:, None] * sk_t + offs_k[None, :] * sk_d,
                    mask=mask_k[None, :],
                    other=0.0,
                ).to(tl.float32)
                bc = tl.load(beta_ptr + b_idx * sb_b + h_idx * sb_h + offs_t * sb_t).to(tl.float32)
                if DECAY_MODE == 0:
                    w_end = kt * bc[:, None]
                elif DECAY_MODE == 1:
                    g_rel = tl.load(g_rel_ptr + (bh * N_c + c) * BLOCK_C + offs_c)
                    g_rel_end = tl.load(g_rel_ptr + (bh * N_c + c) * BLOCK_C + (BLOCK_C - 1))
                    scale = tl.exp(tl.where(offs_c == BLOCK_C - 1, 0.0, g_rel_end - g_rel))
                    w_end = kt * (bc * scale)[:, None]
                else:
                    g_rel = tl.load(
                        g_rel_ptr + (bh * N_c + c) * BLOCK_C * K + offs_c[:, None] * K + offs_k[None, :],
                        mask=mask_k[None, :],
                        other=0.0,
                    )
                    g_rel_end = tl.load(
                        g_rel_ptr + (bh * N_c + c) * BLOCK_C * K + (BLOCK_C - 1) * K + offs_k,
                        mask=mask_k,
                        other=0.0,
                    )
                    scale = tl.exp(tl.where(offs_c[:, None] == BLOCK_C - 1, 0.0, g_rel_end[None, :] - g_rel))
                    w_end = kt * bc[:, None] * scale
                de_tot = de_out + tl.dot(w_end, dS, input_precision=DOT_PREC)
            else:
                de_tot = de_out

            tl.store(
                dE_buf_ptr + (bh * N_c + c) * BLOCK_C * V + offs_c[:, None] * V + offs_v[None, :],
                de_tot,
                mask=mask_v[None, :],
            )

            # Accumulate state-decay gradient for c < N_c - 1 and update dS for c - 1
            if DECAY_MODE == 1:
                if c < N_c - 1:
                    g_full_end = tl.load(g_full_ptr + (bh * N_c + c) * BLOCK_C + (BLOCK_C - 1))
                    lam_end = tl.exp(g_full_end)
                    S_c = tl.load(
                        S_before_ptr + (bh * N_c + c) * K * V + offs_k[:, None] * V + offs_v[None, :],
                        mask=mask_k[:, None] & mask_v[None, :],
                        other=0.0,
                    )
                    dg_p = tl.sum(dS * S_c) * lam_end
                    tl.store(dg_decay_part_ptr + (bh * N_c + c) * num_v_blocks + pid_v, dg_p)
                    dS = dS * lam_end
                else:
                    tl.store(dg_decay_part_ptr + (bh * N_c + c) * num_v_blocks + pid_v, 0.0)
            elif DECAY_MODE == 2:
                if c < N_c - 1:
                    g_full_end = tl.load(
                        g_full_ptr + (bh * N_c + c) * BLOCK_C * K + (BLOCK_C - 1) * K + offs_k,
                        mask=mask_k,
                        other=0.0,
                    )
                    lam_end = tl.exp(g_full_end)
                    S_c = tl.load(
                        S_before_ptr + (bh * N_c + c) * K * V + offs_k[:, None] * V + offs_v[None, :],
                        mask=mask_k[:, None] & mask_v[None, :],
                        other=0.0,
                    )
                    dg_p = tl.sum(dS * S_c, axis=1) * lam_end
                    tl.store(
                        dg_decay_part_ptr + ((bh * N_c + c) * num_v_blocks + pid_v) * K + offs_k,
                        dg_p,
                        mask=mask_k,
                    )
                    dS = dS * lam_end[:, None]
                else:
                    tl.store(
                        dg_decay_part_ptr + ((bh * N_c + c) * num_v_blocks + pid_v) * K + offs_k,
                        tl.zeros([K_PAD], dtype=tl.float32),
                        mask=mask_k,
                    )

            if c > 0:
                qt = tl.load(
                    q_ptr + b_idx * sq_b + h_idx * sq_h + offs_t[:, None] * sq_t + offs_k[None, :] * sq_d,
                    mask=mask_t[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.float32)
                if DECAY_MODE == 1:
                    gf = tl.load(g_full_ptr + (bh * N_c + c) * BLOCK_C + offs_c)
                    q_init = qt * tl.where(mask_t, tl.exp(gf), 0.0)[:, None]
                elif DECAY_MODE == 2:
                    gf = tl.load(
                        g_full_ptr + (bh * N_c + c) * BLOCK_C * K + offs_c[:, None] * K + offs_k[None, :],
                        mask=mask_k[None, :],
                        other=0.0,
                    )
                    q_init = qt * tl.where(mask_t[:, None], tl.exp(gf), 0.0)
                else:
                    q_init = qt
                do_c = tl.load(
                    do_ptr + b_idx * sdo_b + offs_t[:, None] * sdo_t + h_idx * sdo_h + offs_v[None, :] * sdo_v,
                    mask=mask_t[:, None] & mask_v[None, :],
                    other=0.0,
                ).to(tl.float32)
                wc = tl.load(
                    W_init_ptr + (bh * N_c + c) * BLOCK_C * K + offs_c[:, None] * K + offs_k[None, :],
                    mask=mask_k[None, :],
                    other=0.0,
                )
                dS = dS + tl.dot(tl.trans(q_init), do_c, input_precision=DOT_PREC) - tl.dot(
                    tl.trans(wc), de_tot, input_precision=DOT_PREC
                )

    @triton.jit
    def _delta_bwd_dv_kernel(
        T_ptr,
        dE_buf_ptr,
        flags_ptr,
        dv_ptr,
        H,
        T,
        N_c,
        V,
        sdv_b,
        sdv_h,
        sdv_t,
        sdv_d,
        CHECK_FP64: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BV: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        if CHECK_FP64:
            if tl.load(flags_ptr + bh) != 0:
                return
        c = tl.program_id(1)
        pid_v = tl.program_id(2)
        b_idx = bh // H
        h_idx = bh % H

        offs_c = tl.arange(0, BLOCK_C)
        offs_t = c * BLOCK_C + offs_c
        mask_t = offs_t < T
        offs_v = pid_v * BV + tl.arange(0, BV)
        mask_v = offs_v < V

        T_mat = tl.load(
            T_ptr + (bh * N_c + c) * BLOCK_C * BLOCK_C + offs_c[:, None] * BLOCK_C + offs_c[None, :]
        )
        de_tot = tl.load(
            dE_buf_ptr + (bh * N_c + c) * BLOCK_C * V + offs_c[:, None] * V + offs_v[None, :],
            mask=mask_v[None, :],
            other=0.0,
        )
        dV_c = tl.dot(tl.trans(T_mat), de_tot, input_precision=DOT_PREC)
        # Overwrite dE_buf in-place with fp32 dV_c for B3b, and store dv in input dtype.
        tl.store(
            dE_buf_ptr + (bh * N_c + c) * BLOCK_C * V + offs_c[:, None] * V + offs_v[None, :],
            dV_c,
            mask=mask_v[None, :],
        )
        tl.store(
            dv_ptr + b_idx * sdv_b + h_idx * sdv_h + offs_t[:, None] * sdv_t + offs_v[None, :] * sdv_d,
            dV_c.to(dv_ptr.dtype.element_ty),
            mask=mask_t[:, None] & mask_v[None, :],
        )

    @triton.jit
    def _delta_bwd_dq_dk_dbeta_dg_kernel(
        q_ptr,
        k_ptr,
        beta_ptr,
        g_rel_ptr,
        g_full_ptr,
        do_ptr,
        E_ptr,
        dV_f32_ptr,
        S_before_ptr,
        dS_after_ptr,
        dg_decay_ptr,
        flags_ptr,
        dq_ptr,
        dk_ptr,
        dbeta_ptr,
        d_log_a_ptr,
        H,
        T,
        N_c,
        K,
        V,
        sq_b,
        sq_h,
        sq_t,
        sq_d,
        sk_b,
        sk_h,
        sk_t,
        sk_d,
        sb_b,
        sb_h,
        sb_t,
        sdo_b,
        sdo_t,
        sdo_h,
        sdo_v,
        sdq_b,
        sdq_h,
        sdq_t,
        sdq_d,
        sdk_b,
        sdk_h,
        sdk_t,
        sdk_d,
        sdb_b,
        sdb_h,
        sdb_t,
        sdla_b,
        sdla_h,
        sdla_t,
        sdla_d,
        DECAY_MODE: tl.constexpr,
        CHECK_FP64: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BK: tl.constexpr,
        BV: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        if CHECK_FP64:
            if tl.load(flags_ptr + bh) != 0:
                return
        c = tl.program_id(1)
        b_idx = bh // H
        h_idx = bh % H

        offs_c = tl.arange(0, BLOCK_C)
        offs_t = c * BLOCK_C + offs_c
        mask_t = offs_t < T
        ci = offs_c[:, None]
        cj = offs_c[None, :]
        ge_mask = (ci >= cj) & mask_t[:, None] & mask_t[None, :]
        gt_mask = (ci > cj) & mask_t[:, None] & mask_t[None, :]

        beta_c = tl.load(
            beta_ptr + b_idx * sb_b + h_idx * sb_h + offs_t * sb_t,
            mask=mask_t,
            other=0.0,
        ).to(tl.float32)

        # Compute dB = tril(do @ E^T, 0) and dA = -tril(dV @ E^T, -1) in SRAM
        dB_raw = tl.zeros([BLOCK_C, BLOCK_C], dtype=tl.float32)
        dA_raw = tl.zeros([BLOCK_C, BLOCK_C], dtype=tl.float32)
        for v_start in range(0, V, BV):
            offs_v = v_start + tl.arange(0, BV)
            mask_v = offs_v < V
            do_tile = tl.load(
                do_ptr + b_idx * sdo_b + offs_t[:, None] * sdo_t + h_idx * sdo_h + offs_v[None, :] * sdo_v,
                mask=mask_t[:, None] & mask_v[None, :],
                other=0.0,
            ).to(tl.float32)
            dv_tile = tl.load(
                dV_f32_ptr + (bh * N_c + c) * BLOCK_C * V + offs_c[:, None] * V + offs_v[None, :],
                mask=mask_t[:, None] & mask_v[None, :],
                other=0.0,
            )
            e_tile = tl.load(
                E_ptr + (bh * N_c + c) * BLOCK_C * V + offs_c[:, None] * V + offs_v[None, :],
                mask=mask_t[:, None] & mask_v[None, :],
                other=0.0,
            )
            dB_raw += tl.dot(do_tile, tl.trans(e_tile), input_precision=DOT_PREC)
            dA_raw -= tl.dot(dv_tile, tl.trans(e_tile), input_precision=DOT_PREC)

        dB = tl.where(ge_mask, dB_raw, 0.0)
        dB_strict = tl.where(gt_mask, dB_raw, 0.0)
        dA = tl.where(gt_mask, dA_raw, 0.0)

        if DECAY_MODE == 1:
            g_rel = tl.load(g_rel_ptr + (bh * N_c + c) * BLOCK_C + offs_c)
            g_full = tl.load(g_full_ptr + (bh * N_c + c) * BLOCK_C + offs_c)
            g_rel_end = tl.load(g_rel_ptr + (bh * N_c + c) * BLOCK_C + (BLOCK_C - 1))
            lam_h = tl.where(mask_t, tl.exp(g_full), 0.0)
            scale_end_h = tl.where(
                mask_t,
                tl.exp(tl.where(offs_c == BLOCK_C - 1, 0.0, g_rel_end - g_rel)),
                0.0,
            )
            diff_h = tl.where(gt_mask, g_rel[:, None] - g_rel[None, :], 0.0)
            L_ge_h = tl.where(ge_mask, tl.exp(diff_h), 0.0)
            L_gt_h = tl.where(gt_mask, tl.exp(diff_h), 0.0)
            dB_L = dB * L_ge_h
            dB_L_strict = dB * L_gt_h
            dA_L = dA * L_gt_h

        dbeta_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        dg_rel_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        d_la0_acc = 0.0
        dg_wend_end_acc = 0.0
        s_base = (bh * N_c + c) * K * V

        for k_start in range(0, K, BK):
            offs_k = k_start + tl.arange(0, BK)
            mask_k = offs_k < K

            dQ_init = tl.zeros([BLOCK_C, BK], dtype=tl.float32)
            dK_init = tl.zeros([BLOCK_C, BK], dtype=tl.float32)
            dW_end = tl.zeros([BLOCK_C, BK], dtype=tl.float32)
            for v_start in range(0, V, BV):
                offs_v = v_start + tl.arange(0, BV)
                mask_v = offs_v < V
                do_tile = tl.load(
                    do_ptr + b_idx * sdo_b + offs_t[:, None] * sdo_t + h_idx * sdo_h + offs_v[None, :] * sdo_v,
                    mask=mask_t[:, None] & mask_v[None, :],
                    other=0.0,
                ).to(tl.float32)
                dv_tile = tl.load(
                    dV_f32_ptr + (bh * N_c + c) * BLOCK_C * V + offs_c[:, None] * V + offs_v[None, :],
                    mask=mask_t[:, None] & mask_v[None, :],
                    other=0.0,
                )
                s_tile = tl.load(
                    S_before_ptr + s_base + offs_k[:, None] * V + offs_v[None, :],
                    mask=mask_k[:, None] & mask_v[None, :],
                    other=0.0,
                )
                dQ_init += tl.dot(do_tile, tl.trans(s_tile), input_precision=DOT_PREC)
                dK_init -= tl.dot(dv_tile, tl.trans(s_tile), input_precision=DOT_PREC)
                if c < N_c - 1:
                    e_tile = tl.load(
                        E_ptr + (bh * N_c + c) * BLOCK_C * V + offs_c[:, None] * V + offs_v[None, :],
                        mask=mask_t[:, None] & mask_v[None, :],
                        other=0.0,
                    )
                    ds_tile = tl.load(
                        dS_after_ptr + s_base + offs_k[:, None] * V + offs_v[None, :],
                        mask=mask_k[:, None] & mask_v[None, :],
                        other=0.0,
                    )
                    dW_end += tl.dot(e_tile, tl.trans(ds_tile), input_precision=DOT_PREC)

            qt = tl.load(
                q_ptr + b_idx * sq_b + h_idx * sq_h + offs_t[:, None] * sq_t + offs_k[None, :] * sq_d,
                mask=mask_t[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            kt = tl.load(
                k_ptr + b_idx * sk_b + h_idx * sk_h + offs_t[:, None] * sk_t + offs_k[None, :] * sk_d,
                mask=mask_t[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            k_beta = kt * beta_c[:, None]

            if DECAY_MODE == 0:
                dq_tile = dQ_init + tl.dot(dB, k_beta, input_precision=DOT_PREC)
                dk_B = tl.dot(tl.trans(dB), qt, input_precision=DOT_PREC)
                dk_A_row = tl.dot(dA, k_beta, input_precision=DOT_PREC)
                dk_A_col = tl.dot(tl.trans(dA), kt, input_precision=DOT_PREC)
                dk_beta_coeff = dW_end + dk_B + dk_A_col
                dk_tile = dK_init + dk_A_row + beta_c[:, None] * dk_beta_coeff

                tl.store(
                    dq_ptr + b_idx * sdq_b + h_idx * sdq_h + offs_t[:, None] * sdq_t + offs_k[None, :] * sdq_d,
                    dq_tile.to(dq_ptr.dtype.element_ty),
                    mask=mask_t[:, None] & mask_k[None, :],
                )
                tl.store(
                    dk_ptr + b_idx * sdk_b + h_idx * sdk_h + offs_t[:, None] * sdk_t + offs_k[None, :] * sdk_d,
                    dk_tile.to(dk_ptr.dtype.element_ty),
                    mask=mask_t[:, None] & mask_k[None, :],
                )
                dbeta_acc += tl.sum(kt * dk_beta_coeff, axis=1)
            elif DECAY_MODE == 1:
                dq_init = dQ_init * lam_h[:, None]
                dk_init = dK_init * lam_h[:, None]
                dk_wend = dW_end * scale_end_h[:, None]

                dq_B = tl.dot(dB_L, k_beta, input_precision=DOT_PREC)
                dq_B_strict = tl.dot(dB_L_strict, k_beta, input_precision=DOT_PREC)
                dk_B = tl.dot(tl.trans(dB_L), qt, input_precision=DOT_PREC)
                dk_B_strict = tl.dot(tl.trans(dB_L_strict), qt, input_precision=DOT_PREC)
                dk_A_row = tl.dot(dA_L, k_beta, input_precision=DOT_PREC)
                dk_A_col = tl.dot(tl.trans(dA_L), kt, input_precision=DOT_PREC)

                dq_tile = dq_init + dq_B
                dk_beta_coeff = dk_wend + dk_B + dk_A_col
                dk_tile = dk_init + dk_A_row + beta_c[:, None] * dk_beta_coeff

                tl.store(
                    dq_ptr + b_idx * sdq_b + h_idx * sdq_h + offs_t[:, None] * sdq_t + offs_k[None, :] * sdq_d,
                    dq_tile.to(dq_ptr.dtype.element_ty),
                    mask=mask_t[:, None] & mask_k[None, :],
                )
                tl.store(
                    dk_ptr + b_idx * sdk_b + h_idx * sdk_h + offs_t[:, None] * sdk_t + offs_k[None, :] * sdk_d,
                    dk_tile.to(dk_ptr.dtype.element_ty),
                    mask=mask_t[:, None] & mask_k[None, :],
                )
                dbeta_acc += tl.sum(kt * dk_beta_coeff, axis=1)

                dg_init = qt * dq_init + kt * dk_init
                dg_B = qt * dq_B_strict - k_beta * dk_B_strict
                dg_A = kt * dk_A_row - k_beta * dk_A_col
                dg_wend_neg = k_beta * dk_wend
                dg_rel_acc += tl.sum(dg_init + dg_B + dg_A - dg_wend_neg, axis=1)
                d_la0_acc += tl.sum(dg_init)
                dg_wend_end_acc += tl.sum(dg_wend_neg)
            else:
                # Channel decay
                gr = tl.load(
                    g_rel_ptr + (bh * N_c + c) * BLOCK_C * K + offs_c[:, None] * K + offs_k[None, :],
                    mask=mask_k[None, :],
                    other=0.0,
                )
                gf = tl.load(
                    g_full_ptr + (bh * N_c + c) * BLOCK_C * K + offs_c[:, None] * K + offs_k[None, :],
                    mask=mask_k[None, :],
                    other=0.0,
                )
                gr_end = tl.load(
                    g_rel_ptr + (bh * N_c + c) * BLOCK_C * K + (BLOCK_C - 1) * K + offs_k,
                    mask=mask_k,
                    other=0.0,
                )
                lam_c = tl.where(mask_t[:, None], tl.exp(gf), 0.0)
                scale_end_c = tl.where(
                    mask_t[:, None],
                    tl.exp(tl.where(offs_c[:, None] == BLOCK_C - 1, 0.0, gr_end[None, :] - gr)),
                    0.0,
                )
                dq_init = dQ_init * lam_c
                dk_init = dK_init * lam_c
                dk_wend = dW_end * scale_end_c

                g_max = tl.max(gr, axis=0)
                g_min = tl.min(gr, axis=0)
                span = tl.max(g_max - g_min, axis=0)
                if span <= 70.0:
                    m = 0.5 * (g_max + g_min)
                    shift = gr - m[None, :]
                    ep = tl.exp(shift)
                    en = tl.exp(-shift)

                    dq_B = ep * tl.dot(dB, k_beta * en, input_precision=DOT_PREC)
                    dq_B_strict = ep * tl.dot(dB_strict, k_beta * en, input_precision=DOT_PREC)
                    dk_B = en * tl.dot(tl.trans(dB), qt * ep, input_precision=DOT_PREC)
                    dk_B_strict = en * tl.dot(tl.trans(dB_strict), qt * ep, input_precision=DOT_PREC)
                    dk_A_row = ep * tl.dot(dA, k_beta * en, input_precision=DOT_PREC)
                    dk_A_col = en * tl.dot(tl.trans(dA), kt * ep, input_precision=DOT_PREC)

                    dq_tile = dq_init + dq_B
                    dk_beta_coeff = dk_wend + dk_B + dk_A_col
                    dk_tile = dk_init + dk_A_row + beta_c[:, None] * dk_beta_coeff

                    tl.store(
                        dq_ptr + b_idx * sdq_b + h_idx * sdq_h + offs_t[:, None] * sdq_t + offs_k[None, :] * sdq_d,
                        dq_tile.to(dq_ptr.dtype.element_ty),
                        mask=mask_t[:, None] & mask_k[None, :],
                    )
                    tl.store(
                        dk_ptr + b_idx * sdk_b + h_idx * sdk_h + offs_t[:, None] * sdk_t + offs_k[None, :] * sdk_d,
                        dk_tile.to(dk_ptr.dtype.element_ty),
                        mask=mask_t[:, None] & mask_k[None, :],
                    )
                    dbeta_acc += tl.sum(kt * dk_beta_coeff, axis=1)

                    dg_init = qt * dq_init + kt * dk_init
                    dg_B = qt * dq_B_strict - k_beta * dk_B_strict
                    dg_A = kt * dk_A_row - k_beta * dk_A_col
                    dg_wend_neg = k_beta * dk_wend
                    dg_tile = dg_init + dg_B + dg_A - dg_wend_neg
                    d_la0_col = tl.sum(dg_init, axis=0)
                    if c < N_c - 1:
                        dg_dec_col = tl.load(
                            dg_decay_ptr + (bh * N_c + c) * K + offs_k,
                            mask=mask_k,
                            other=0.0,
                        )
                        dg_end_col = dg_dec_col + tl.sum(dg_wend_neg, axis=0)
                        dg_tile = tl.where(offs_c[:, None] == BLOCK_C - 1, dg_tile + dg_end_col[None, :], dg_tile)
                        d_la0_col = d_la0_col + dg_dec_col
                    dg_tile = tl.where(mask_t[:, None], dg_tile, 0.0)
                    d_la_tile = tl.cumsum(dg_tile, axis=0, reverse=True)
                    d_la_tile = tl.where(offs_c[:, None] == 0, d_la0_col[None, :], d_la_tile)
                    tl.store(
                        d_log_a_ptr
                        + b_idx * sdla_b
                        + h_idx * sdla_h
                        + offs_t[:, None] * sdla_t
                        + offs_k[None, :] * sdla_d,
                        d_la_tile.to(d_log_a_ptr.dtype.element_ty),
                        mask=mask_t[:, None] & mask_k[None, :],
                    )
                else:
                    # Exact overflow-free column-wise path for extreme channel decay spans (span > 70)
                    # Temporarily store dq_init, dk_init, dk_wend? No, extract column directly via mask sum!
                    bk_offs = tl.arange(0, BK)
                    for d_off in range(BK):
                        d_glob = k_start + d_off
                        if d_glob < K:
                            col_m = bk_offs[None, :] == d_off
                            q_col = tl.sum(tl.where(col_m, qt, 0.0), axis=1)
                            k_col = tl.sum(tl.where(col_m, kt, 0.0), axis=1)
                            kb_col = k_col * beta_c
                            g_col = tl.sum(tl.where(col_m, gr, 0.0), axis=1)
                            dqi_col = tl.sum(tl.where(col_m, dq_init, 0.0), axis=1)
                            dki_col = tl.sum(tl.where(col_m, dk_init, 0.0), axis=1)
                            dkw_col = tl.sum(tl.where(col_m, dk_wend, 0.0), axis=1)

                            diff_d = tl.where(gt_mask, g_col[:, None] - g_col[None, :], 0.0)
                            L_ge_d = tl.where(ge_mask, tl.exp(diff_d), 0.0)
                            L_gt_d = tl.where(gt_mask, tl.exp(diff_d), 0.0)

                            dB_Ld = dB * L_ge_d
                            dB_Ls_d = dB * L_gt_d
                            dA_Ld = dA * L_gt_d

                            dq_B_d = tl.sum(dB_Ld * kb_col[None, :], axis=1)
                            dq_Bs_d = tl.sum(dB_Ls_d * kb_col[None, :], axis=1)
                            dk_B_d = tl.sum(dB_Ld * q_col[:, None], axis=0)
                            dk_Bs_d = tl.sum(dB_Ls_d * q_col[:, None], axis=0)
                            dk_Ar_d = tl.sum(dA_Ld * kb_col[None, :], axis=1)
                            dk_Ac_d = tl.sum(dA_Ld * k_col[:, None], axis=0)

                            dq_d = dqi_col + dq_B_d
                            dk_bc_d = dkw_col + dk_B_d + dk_Ac_d
                            dk_d = dki_col + dk_Ar_d + beta_c * dk_bc_d

                            tl.store(
                                dq_ptr + b_idx * sdq_b + h_idx * sdq_h + offs_t * sdq_t + d_glob * sdq_d,
                                dq_d.to(dq_ptr.dtype.element_ty),
                                mask=mask_t,
                            )
                            tl.store(
                                dk_ptr + b_idx * sdk_b + h_idx * sdk_h + offs_t * sdk_t + d_glob * sdk_d,
                                dk_d.to(dk_ptr.dtype.element_ty),
                                mask=mask_t,
                            )
                            dbeta_acc += k_col * dk_bc_d

                            dg_i_d = q_col * dqi_col + k_col * dki_col
                            dg_B_d = q_col * dq_Bs_d - kb_col * dk_Bs_d
                            dg_A_d = k_col * dk_Ar_d - kb_col * dk_Ac_d
                            dg_w_d = kb_col * dkw_col
                            dg_d = dg_i_d + dg_B_d + dg_A_d - dg_w_d
                            d_la0_d = tl.sum(dg_i_d, axis=0)
                            if c < N_c - 1:
                                dg_dec_d = tl.load(dg_decay_ptr + (bh * N_c + c) * K + d_glob)
                                dg_end_d = dg_dec_d + tl.sum(dg_w_d, axis=0)
                                dg_d = tl.where(offs_c == BLOCK_C - 1, dg_d + dg_end_d, dg_d)
                                d_la0_d = d_la0_d + dg_dec_d
                            dg_d = tl.where(mask_t, dg_d, 0.0)
                            d_la_d = tl.cumsum(dg_d, axis=0, reverse=True)
                            d_la_d = tl.where(offs_c == 0, d_la0_d, d_la_d)
                            tl.store(
                                d_log_a_ptr + b_idx * sdla_b + h_idx * sdla_h + offs_t * sdla_t + d_glob * sdla_d,
                                d_la_d.to(d_log_a_ptr.dtype.element_ty),
                                mask=mask_t,
                            )

        tl.store(
            dbeta_ptr + b_idx * sdb_b + h_idx * sdb_h + offs_t * sdb_t,
            dbeta_acc.to(dbeta_ptr.dtype.element_ty),
            mask=mask_t,
        )
        if DECAY_MODE == 1:
            if c < N_c - 1:
                dg_dec_val = tl.load(dg_decay_ptr + bh * N_c + c)
                dg_rel_acc = tl.where(offs_c == BLOCK_C - 1, dg_rel_acc + dg_dec_val + dg_wend_end_acc, dg_rel_acc)
                d_la0_acc = d_la0_acc + dg_dec_val
            dg_rel_acc = tl.where(mask_t, dg_rel_acc, 0.0)
            d_la = tl.cumsum(dg_rel_acc, axis=0, reverse=True)
            d_la = tl.where(offs_c == 0, d_la0_acc, d_la)
            tl.store(
                d_log_a_ptr + b_idx * sdla_b + h_idx * sdla_h + offs_t * sdla_t,
                d_la.to(d_log_a_ptr.dtype.element_ty),
                mask=mask_t,
            )


def _delta_scan_reference_pytorch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    log_a: Optional[torch.Tensor],
    out_fp32: bool,
) -> torch.Tensor:
    """Differentiable pure-PyTorch delta recurrence (used for double-backward fallback)."""
    B, H, T, K = q.shape
    V = v.shape[-1]
    calc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    qf = q.to(calc_dtype)
    kf = k.to(calc_dtype)
    vf = v.to(calc_dtype)
    bf = beta.to(calc_dtype)
    alpha = torch.exp(log_a.to(calc_dtype)) if log_a is not None else None
    S = torch.zeros((B, H, K, V), device=q.device, dtype=calc_dtype)
    outs = []
    for step in range(T):
        S_decay = (alpha[:, :, step, :, None] * S) if alpha is not None else S
        kt = kf[:, :, step]
        vt = vf[:, :, step]
        qt = qf[:, :, step]
        bt = bf[:, :, step]
        v_pred = torch.matmul(kt.unsqueeze(-2), S_decay).squeeze(-2)
        err = vt - v_pred
        S = S_decay + (bt.unsqueeze(-1) * kt).unsqueeze(-1) * err.unsqueeze(-2)
        ot = torch.matmul(qt.unsqueeze(-2), S).squeeze(-2)
        outs.append(ot)
    out = torch.stack(outs, dim=1)  # [B, T, H, V]
    return out.to(torch.float32 if out_fp32 else q.dtype)


def _delta_tile_sizes(K: int, V: int) -> tuple[int, int, int, int]:
    K_PAD = _next_pow2_min16(K)
    BK = min(64, K_PAD)
    if K_PAD <= 64:
        BV_rec = min(64, _next_pow2_min16(V))
    elif K_PAD <= 128:
        BV_rec = min(32, _next_pow2_min16(V))
    else:
        BV_rec = 16
    BV = min(64, _next_pow2_min16(V))
    return K_PAD, BK, BV, BV_rec


@torch.library.custom_op("hndl_triton::delta_scan_fwd", mutates_args=())
def _delta_scan_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    log_a: Optional[torch.Tensor],
    decay_mode: int,
    check_fp64: bool,
    out_fp32: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    B, H, T, K = q.shape
    V = v.shape[-1]
    BLOCK_C = _choose_block_c(T, 64)
    N_c = (T + BLOCK_C - 1) // BLOCK_C
    K_PAD, BK, BV, BV_rec = _delta_tile_sizes(K, V)
    dot_prec = "ieee" if q.dtype == torch.float32 else "tf32"
    out_dtype = torch.float32 if out_fp32 else q.dtype

    flags = torch.zeros((B * H,), device=q.device, dtype=torch.int32)
    la_arg = log_a if log_a is not None else beta
    sla_b = log_a.stride(0) if log_a is not None else 0
    sla_h = log_a.stride(1) if log_a is not None else 0
    sla_t = log_a.stride(2) if log_a is not None else 0
    sla_d = log_a.stride(3) if (log_a is not None and log_a.ndim == 4) else 0

    if check_fp64:
        _delta_check_fp64_kernel[(B * H,)](
            k,
            beta,
            la_arg,
            flags,
            H,
            T,
            K,
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            beta.stride(0),
            beta.stride(1),
            beta.stride(2),
            sla_b,
            sla_h,
            sla_t,
            sla_d,
            DECAY_MODE=decay_mode,
            BK=BK,
        )

    if decay_mode == 1:
        g_rel = torch.empty((B * H, N_c, BLOCK_C), device=q.device, dtype=torch.float32)
        g_full = torch.empty((B * H, N_c, BLOCK_C), device=q.device, dtype=torch.float32)
    elif decay_mode == 2:
        g_rel = torch.empty((B * H, N_c, BLOCK_C, K), device=q.device, dtype=torch.float32)
        g_full = torch.empty((B * H, N_c, BLOCK_C, K), device=q.device, dtype=torch.float32)
    else:
        g_rel = torch.empty((1,), device=q.device, dtype=torch.float32)
        g_full = torch.empty((1,), device=q.device, dtype=torch.float32)

    A_buf = torch.empty((B * H, N_c, BLOCK_C, BLOCK_C), device=q.device, dtype=torch.float32)
    T_mat = torch.zeros((B * H, N_c, BLOCK_C, BLOCK_C), device=q.device, dtype=torch.float32)

    _delta_chunk_g_A_fwd_kernel[(B * H, N_c)](
        k,
        beta,
        la_arg,
        flags,
        g_rel,
        g_full,
        A_buf,
        H,
        T,
        N_c,
        K,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        beta.stride(0),
        beta.stride(1),
        beta.stride(2),
        sla_b,
        sla_h,
        sla_t,
        sla_d,
        DECAY_MODE=decay_mode,
        CHECK_FP64=check_fp64,
        BLOCK_C=BLOCK_C,
        BK=min(32, K_PAD) if decay_mode == 2 else BK,
        DOT_PREC=dot_prec,
        num_stages=2,
    )

    total_chunks = B * H * N_c
    _delta_inv_16x16_blocks_kernel[(total_chunks, BLOCK_C // 16)](
        A_buf,
        T_mat,
        flags,
        N_c,
        CHECK_FP64=check_fp64,
        BLOCK_C=BLOCK_C,
    )
    if BLOCK_C > 16:
        _delta_merge_inv_kernel[(total_chunks,)](
            A_buf,
            T_mat,
            flags,
            N_c,
            CHECK_FP64=check_fp64,
            BLOCK_C=BLOCK_C,
            DOT_PREC=dot_prec,
        )
    del A_buf

    U_buf = torch.empty((B * H, N_c, BLOCK_C, V), device=q.device, dtype=torch.float32)
    W_init = torch.empty((B * H, N_c, BLOCK_C, K), device=q.device, dtype=torch.float32)
    _delta_chunk_uw_fwd_kernel[(B * H, N_c)](
        k,
        v,
        g_full,
        T_mat,
        flags,
        U_buf,
        W_init,
        H,
        T,
        N_c,
        K,
        V,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        DECAY_MODE=decay_mode,
        CHECK_FP64=check_fp64,
        BLOCK_C=BLOCK_C,
        BK=BK,
        BV=BV,
        DOT_PREC=dot_prec,
        num_stages=2,
    )

    S_before = torch.empty((B * H, N_c, K, V), device=q.device, dtype=torch.float32)
    E_buf = torch.empty((B * H, N_c, BLOCK_C, V), device=q.device, dtype=torch.float32)
    _delta_state_recurrence_fwd_kernel[(B * H, triton.cdiv(V, BV_rec))](
        k,
        beta,
        g_rel,
        g_full,
        U_buf,
        W_init,
        flags,
        S_before,
        E_buf,
        H,
        T,
        N_c,
        K,
        V,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        beta.stride(0),
        beta.stride(1),
        beta.stride(2),
        DECAY_MODE=decay_mode,
        CHECK_FP64=check_fp64,
        BLOCK_C=BLOCK_C,
        K_PAD=K_PAD,
        BV=BV_rec,
        DOT_PREC=dot_prec,
        num_stages=2,
    )
    del U_buf

    out = torch.empty((B, T, H, V), device=q.device, dtype=out_dtype)
    _delta_chunk_o_fwd_kernel[(B * H, N_c, triton.cdiv(V, BV))](
        q,
        k,
        beta,
        g_rel,
        g_full,
        S_before,
        E_buf,
        flags,
        out,
        H,
        T,
        N_c,
        K,
        V,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        beta.stride(0),
        beta.stride(1),
        beta.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        DECAY_MODE=decay_mode,
        CHECK_FP64=check_fp64,
        BLOCK_C=BLOCK_C,
        BK=min(32, K_PAD) if decay_mode == 2 else BK,
        BV=BV,
        DOT_PREC=dot_prec,
        num_stages=2,
    )

    if check_fp64:
        BV_64 = min(32, _next_pow2_min16(V))
        _delta_seq_fp64_fwd_kernel[(B * H, triton.cdiv(V, BV_64))](
            q,
            k,
            v,
            beta,
            la_arg,
            flags,
            out,
            H,
            T,
            K,
            V,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            beta.stride(0),
            beta.stride(1),
            beta.stride(2),
            sla_b,
            sla_h,
            sla_t,
            sla_d,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            DECAY_MODE=decay_mode,
            K_PAD=K_PAD,
            BV=BV_64,
        )

    return out, T_mat, W_init, S_before, E_buf, g_rel, g_full, flags


@_delta_scan_fwd_op.register_fake
def _delta_scan_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    log_a: Optional[torch.Tensor],
    decay_mode: int,
    check_fp64: bool,
    out_fp32: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    B, H, T, K = q.shape
    V = v.shape[-1]
    BLOCK_C = 16 if T <= 16 else (32 if T <= 32 else 64)
    N_c = (T + BLOCK_C - 1) // BLOCK_C
    out_dtype = torch.float32 if out_fp32 else q.dtype
    if decay_mode == 1:
        g_shape = (B * H, N_c, BLOCK_C)
    elif decay_mode == 2:
        g_shape = (B * H, N_c, BLOCK_C, K)
    else:
        g_shape = (1,)
    return (
        torch.empty((B, T, H, V), device=q.device, dtype=out_dtype),
        torch.empty((B * H, N_c, BLOCK_C, BLOCK_C), device=q.device, dtype=torch.float32),
        torch.empty((B * H, N_c, BLOCK_C, K), device=q.device, dtype=torch.float32),
        torch.empty((B * H, N_c, K, V), device=q.device, dtype=torch.float32),
        torch.empty((B * H, N_c, BLOCK_C, V), device=q.device, dtype=torch.float32),
        torch.empty(g_shape, device=q.device, dtype=torch.float32),
        torch.empty(g_shape, device=q.device, dtype=torch.float32),
        torch.empty((B * H,), device=q.device, dtype=torch.int32),
    )


@torch.library.custom_op("hndl_triton::delta_scan_bwd", mutates_args=())
def _delta_scan_bwd_op(
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    log_a: Optional[torch.Tensor],
    T_mat: torch.Tensor,
    W_init: torch.Tensor,
    S_before: torch.Tensor,
    E_buf: torch.Tensor,
    g_rel: torch.Tensor,
    g_full: torch.Tensor,
    flags: torch.Tensor,
    decay_mode: int,
    check_fp64: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, T, K = q.shape
    V = v.shape[-1]
    N_c = T_mat.shape[1]
    BLOCK_C = T_mat.shape[2]
    K_PAD, BK, BV, BV_rec = _delta_tile_sizes(K, V)
    dot_prec = "ieee" if q.dtype == torch.float32 else "tf32"

    dE_buf = torch.empty((B * H, N_c, BLOCK_C, V), device=q.device, dtype=torch.float32)
    _delta_bwd_de_out_kernel[(B * H, N_c, triton.cdiv(V, BV))](
        q,
        k,
        beta,
        g_rel,
        do,
        flags,
        dE_buf,
        H,
        T,
        N_c,
        K,
        V,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        beta.stride(0),
        beta.stride(1),
        beta.stride(2),
        do.stride(0),
        do.stride(1),
        do.stride(2),
        do.stride(3),
        DECAY_MODE=decay_mode,
        CHECK_FP64=check_fp64,
        BLOCK_C=BLOCK_C,
        BK=min(32, K_PAD) if decay_mode == 2 else BK,
        BV=BV,
        DOT_PREC=dot_prec,
        num_stages=2,
    )

    num_v_rec = triton.cdiv(V, BV_rec)
    dS_after = torch.empty((B * H, N_c, K, V), device=q.device, dtype=torch.float32)
    if decay_mode == 1:
        dg_decay_part = torch.empty((B * H, N_c, num_v_rec), device=q.device, dtype=torch.float32)
    elif decay_mode == 2:
        dg_decay_part = torch.empty((B * H, N_c, num_v_rec, K), device=q.device, dtype=torch.float32)
    else:
        dg_decay_part = torch.empty((1,), device=q.device, dtype=torch.float32)

    _delta_state_recurrence_bwd_kernel[(B * H, num_v_rec)](
        q,
        k,
        beta,
        g_rel,
        g_full,
        do,
        S_before,
        W_init,
        dE_buf,
        flags,
        dS_after,
        dg_decay_part,
        H,
        T,
        N_c,
        K,
        V,
        num_v_rec,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        beta.stride(0),
        beta.stride(1),
        beta.stride(2),
        do.stride(0),
        do.stride(1),
        do.stride(2),
        do.stride(3),
        DECAY_MODE=decay_mode,
        CHECK_FP64=check_fp64,
        BLOCK_C=BLOCK_C,
        K_PAD=K_PAD,
        BV=BV_rec,
        DOT_PREC=dot_prec,
        num_stages=2,
    )
    if decay_mode == 1:
        dg_decay = dg_decay_part.sum(dim=2).contiguous()
    elif decay_mode == 2:
        dg_decay = dg_decay_part.sum(dim=2).contiguous()
    else:
        dg_decay = dg_decay_part

    dq = torch.empty((B, H, T, K), device=q.device, dtype=q.dtype)
    dk = torch.empty((B, H, T, K), device=k.device, dtype=k.dtype)
    dv = torch.empty((B, H, T, V), device=v.device, dtype=v.dtype)
    dbeta = torch.empty((B, H, T), device=beta.device, dtype=beta.dtype)
    if log_a is not None:
        d_log_a = torch.empty_like(log_a)
    else:
        d_log_a = torch.empty((0,), device=q.device, dtype=torch.float32)

    _delta_bwd_dv_kernel[(B * H, N_c, triton.cdiv(V, BV))](
        T_mat,
        dE_buf,
        flags,
        dv,
        H,
        T,
        N_c,
        V,
        dv.stride(0),
        dv.stride(1),
        dv.stride(2),
        dv.stride(3),
        CHECK_FP64=check_fp64,
        BLOCK_C=BLOCK_C,
        BV=BV,
        DOT_PREC=dot_prec,
    )

    dla_arg = d_log_a if log_a is not None else dbeta
    sdla_b = d_log_a.stride(0) if log_a is not None else 0
    sdla_h = d_log_a.stride(1) if log_a is not None else 0
    sdla_t = d_log_a.stride(2) if log_a is not None else 0
    sdla_d = d_log_a.stride(3) if (log_a is not None and d_log_a.ndim == 4) else 0

    BK_bwd = min(32, K_PAD)
    BV_bwd = min(32, _next_pow2_min16(V))
    _delta_bwd_dq_dk_dbeta_dg_kernel[(B * H, N_c)](
        q,
        k,
        beta,
        g_rel,
        g_full,
        do,
        E_buf,
        dE_buf,
        S_before,
        dS_after,
        dg_decay,
        flags,
        dq,
        dk,
        dbeta,
        dla_arg,
        H,
        T,
        N_c,
        K,
        V,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        beta.stride(0),
        beta.stride(1),
        beta.stride(2),
        do.stride(0),
        do.stride(1),
        do.stride(2),
        do.stride(3),
        dq.stride(0),
        dq.stride(1),
        dq.stride(2),
        dq.stride(3),
        dk.stride(0),
        dk.stride(1),
        dk.stride(2),
        dk.stride(3),
        dbeta.stride(0),
        dbeta.stride(1),
        dbeta.stride(2),
        sdla_b,
        sdla_h,
        sdla_t,
        sdla_d,
        DECAY_MODE=decay_mode,
        CHECK_FP64=check_fp64,
        BLOCK_C=BLOCK_C,
        BK=BK_bwd,
        BV=BV_bwd,
        DOT_PREC=dot_prec,
        num_stages=2,
        num_warps=4,
    )

    if check_fp64:
        la_arg = log_a if log_a is not None else beta
        sla_b = log_a.stride(0) if log_a is not None else 0
        sla_h = log_a.stride(1) if log_a is not None else 0
        sla_t = log_a.stride(2) if log_a is not None else 0
        sla_d = log_a.stride(3) if (log_a is not None and log_a.ndim == 4) else 0
        V_PAD = _next_pow2_min16(V)
        _delta_seq_fp64_bwd_kernel[(B * H,)](
            q,
            k,
            v,
            beta,
            la_arg,
            do,
            flags,
            dq,
            dk,
            dv,
            dbeta,
            dla_arg,
            H,
            T,
            K,
            V,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            beta.stride(0),
            beta.stride(1),
            beta.stride(2),
            sla_b,
            sla_h,
            sla_t,
            sla_d,
            do.stride(0),
            do.stride(1),
            do.stride(2),
            do.stride(3),
            dq.stride(0),
            dq.stride(1),
            dq.stride(2),
            dq.stride(3),
            dk.stride(0),
            dk.stride(1),
            dk.stride(2),
            dk.stride(3),
            dv.stride(0),
            dv.stride(1),
            dv.stride(2),
            dv.stride(3),
            dbeta.stride(0),
            dbeta.stride(1),
            dbeta.stride(2),
            sdla_b,
            sdla_h,
            sdla_t,
            sdla_d,
            DECAY_MODE=decay_mode,
            K_PAD=K_PAD,
            V_PAD=V_PAD,
        )

    return dq, dk, dv, dbeta, d_log_a


@_delta_scan_bwd_op.register_fake
def _delta_scan_bwd_fake(
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    log_a: Optional[torch.Tensor],
    T_mat: torch.Tensor,
    W_init: torch.Tensor,
    S_before: torch.Tensor,
    E_buf: torch.Tensor,
    g_rel: torch.Tensor,
    g_full: torch.Tensor,
    flags: torch.Tensor,
    decay_mode: int,
    check_fp64: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, T, K = q.shape
    V = v.shape[-1]
    d_log_a = torch.empty_like(log_a) if log_a is not None else torch.empty((0,), device=q.device, dtype=torch.float32)
    return (
        torch.empty((B, H, T, K), device=q.device, dtype=q.dtype),
        torch.empty((B, H, T, K), device=k.device, dtype=k.dtype),
        torch.empty((B, H, T, V), device=v.device, dtype=v.dtype),
        torch.empty((B, H, T), device=beta.device, dtype=beta.dtype),
        d_log_a,
    )


def _delta_scan_setup_context(ctx, inputs, output):
    q, k, v, beta, log_a, decay_mode, check_fp64, out_fp32 = inputs
    _out, T_mat, W_init, S_before, E_buf, g_rel, g_full, flags = output
    ctx.decay_mode = decay_mode
    ctx.check_fp64 = check_fp64
    ctx.out_fp32 = out_fp32
    ctx.has_log_a = log_a is not None
    ctx.save_for_backward(q, k, v, beta, log_a, T_mat, W_init, S_before, E_buf, g_rel, g_full, flags)


def _delta_scan_backward(ctx, do, _dT, _dW, _dS, _dE, _dgr, _dgf, _df):
    q, k, v, beta, log_a, T_mat, W_init, S_before, E_buf, g_rel, g_full, flags = ctx.saved_tensors
    if not torch.compiler.is_compiling() and torch.is_grad_enabled():
        with torch.enable_grad():
            out_ref = _delta_scan_reference_pytorch(q, k, v, beta, log_a, ctx.out_fp32)
            req = [t for t in (q, k, v, beta, log_a) if t is not None and t.requires_grad]
            grads = torch.autograd.grad(out_ref, req, do, create_graph=True, allow_unused=True)
            it = iter(grads)
            t_grads = tuple(
                next(it) if (t is not None and t.requires_grad) else None
                for t in (q, k, v, beta, log_a)
            )
            return (*t_grads, None, None, None)
    dq, dk, dv, dbeta, d_log_a = _delta_scan_bwd_op(
        do,
        q,
        k,
        v,
        beta,
        log_a,
        T_mat,
        W_init,
        S_before,
        E_buf,
        g_rel,
        g_full,
        flags,
        ctx.decay_mode,
        ctx.check_fp64,
    )
    return (
        dq,
        dk,
        dv,
        dbeta,
        d_log_a if ctx.has_log_a else None,
        None,
        None,
        None,
    )


_delta_scan_fwd_op.register_autograd(_delta_scan_backward, setup_context=_delta_scan_setup_context)


def delta_triton_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    log_a: Optional[torch.Tensor],
    *,
    decay_kind: str = "none",
    check_fp64: bool = False,
    out_fp32: bool = False,
) -> torch.Tensor:
    """Run the fused Triton chunkwise WY delta scan (returns ``[B, T, H, V]``)."""
    decay_mode = 0 if decay_kind == "none" else (1 if decay_kind == "head" else 2)
    out, *_ = _delta_scan_fwd_op(q, k, v, beta, log_a, decay_mode, check_fp64, out_fp32)
    return out


def try_delta_scan(
    owner: Optional[torch.nn.Module],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    log_a: Optional[torch.Tensor],
    *,
    decay_kind: str,
    has_cache: bool,
    check_fp64: bool,
    out_fp32: bool,
) -> Optional[torch.Tensor]:
    B, _H, T, d_k = q.shape
    d_v = v.shape[-1]
    supported = d_k <= 256 and (not check_fp64 or d_v <= 256)
    if not should_use_triton_scan(
        owner,
        (q, k, v, beta, log_a),
        seq_len=T,
        batch_size=B,
        has_cache=has_cache,
        supported_dims=supported,
        unsupported_reason=f"head_dim={d_k} or v_head_dim={d_v} exceeds Triton scan register limit",
    ):
        return None
    eff_check_fp64 = (
        check_fp64
        and q.dtype == torch.float32
        and not torch.compiler.is_compiling()
        and d_k <= 64
        and d_v <= 64
    )
    return delta_triton_scan(
        q,
        k,
        v,
        beta,
        log_a,
        decay_kind=decay_kind,
        check_fp64=eff_check_fp64,
        out_fp32=out_fp32,
    )


# =============================================================================
# 3. Mamba-3 Exponential-Trapezoidal + 2x2 Rotational + Rank-R MIMO Scan
# =============================================================================

if _TRITON_AVAILABLE:

    @triton.jit
    def _mamba3_chunk_prep_fwd_kernel(
        log_a_ptr,
        gamma_ptr,
        b_prev_ptr,
        g_ptr,
        g_last_ptr,
        w_off_ptr,
        H,
        T,
        K,
        sla_b,
        sla_t,
        sla_h,
        sg_b,
        sg_t,
        sg_h,
        sbp_b,
        sbp_t,
        sbp_h,
        BLOCK_C: tl.constexpr,
    ):
        bh = tl.program_id(0)
        k = tl.program_id(1)
        b_idx = bh // H
        h_idx = bh % H

        offs_c = tl.arange(0, BLOCK_C)
        offs_t = k * BLOCK_C + offs_c
        mask_t = offs_t < T
        mask_next = (offs_t + 1) < T

        la = tl.load(
            log_a_ptr + b_idx * sla_b + offs_t * sla_t + h_idx * sla_h,
            mask=mask_t,
            other=0.0,
        ).to(tl.float32)
        g = tl.cumsum(la, axis=0)
        base = (bh * K + k) * BLOCK_C + offs_c
        tl.store(g_ptr + base, g)
        g_last = tl.sum(tl.where(offs_c == BLOCK_C - 1, g, 0.0), axis=0)
        tl.store(g_last_ptr + bh * K + k, g_last)

        gam = tl.load(
            gamma_ptr + b_idx * sg_b + offs_t * sg_t + h_idx * sg_h,
            mask=mask_t,
            other=0.0,
        ).to(tl.float32)
        bp_next = tl.load(
            b_prev_ptr + b_idx * sbp_b + (offs_t + 1) * sbp_t + h_idx * sbp_h,
            mask=mask_next,
            other=0.0,
        ).to(tl.float32)
        tl.store(w_off_ptr + base, tl.where(mask_t, gam + bp_next, 0.0))

    @triton.jit
    def _mamba3_chunk_state_fwd_kernel(
        x_ptr,
        b_ptr,
        phi_ptr,
        g_ptr,
        g_last_ptr,
        w_off_ptr,
        states_ptr,
        H,
        T,
        K,
        P,
        N,
        M_half,
        R,
        sx_b,
        sx_t,
        sx_h,
        sx_p,
        sx_r,
        sb_b,
        sb_t,
        sb_h,
        sb_n,
        sb_r,
        sphi_b,
        sphi_t,
        sphi_h,
        sphi_m,
        ROTARY: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BP: tl.constexpr,
        BN: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        k = tl.program_id(1)
        pid_pn = tl.program_id(2)
        dim_n = M_half if ROTARY else N
        num_n = tl.cdiv(dim_n, BN)
        pid_p = pid_pn // num_n
        pid_n = pid_pn % num_n

        b_idx = bh // H
        h_idx = bh % H

        offs_c = tl.arange(0, BLOCK_C)
        offs_t = k * BLOCK_C + offs_c
        mask_t = offs_t < T
        offs_p = pid_p * BP + tl.arange(0, BP)
        mask_p = offs_p < P

        g = tl.load(g_ptr + (bh * K + k) * BLOCK_C + offs_c)
        g_end = tl.load(g_last_ptr + bh * K + k)
        w_off = tl.load(w_off_ptr + (bh * K + k) * BLOCK_C + offs_c)
        last_valid = tl.minimum(BLOCK_C - 1, T - 1 - k * BLOCK_C)
        diff = tl.where(offs_c == last_valid, 0.0, tl.minimum(g_end - g, 0.0))
        scale = tl.where(mask_t, tl.exp(diff) * w_off, 0.0)

        st_base = (bh * K + k) * P * N

        if ROTARY:
            offs_m = pid_n * BN + tl.arange(0, BN)
            mask_m = offs_m < M_half
            phi = tl.load(
                phi_ptr + b_idx * sphi_b + offs_t[:, None] * sphi_t + h_idx * sphi_h + offs_m[None, :] * sphi_m,
                mask=mask_t[:, None] & mask_m[None, :],
                other=0.0,
            ).to(tl.float32)
            cs = tl.cos(phi)
            sn = tl.sin(phi)
            acc0 = tl.zeros([BP, BN], dtype=tl.float32)
            acc1 = tl.zeros([BP, BN], dtype=tl.float32)
            for r in range(R):
                xt = tl.load(
                    x_ptr + b_idx * sx_b + offs_t[:, None] * sx_t + h_idx * sx_h + offs_p[None, :] * sx_p + r * sx_r,
                    mask=mask_t[:, None] & mask_p[None, :],
                    other=0.0,
                ).to(tl.float32)
                xs = xt * scale[:, None]
                b0 = tl.load(
                    b_ptr
                    + b_idx * sb_b
                    + offs_t[:, None] * sb_t
                    + h_idx * sb_h
                    + (2 * offs_m[None, :]) * sb_n
                    + r * sb_r,
                    mask=mask_t[:, None] & mask_m[None, :],
                    other=0.0,
                ).to(tl.float32)
                b1 = tl.load(
                    b_ptr
                    + b_idx * sb_b
                    + offs_t[:, None] * sb_t
                    + h_idx * sb_h
                    + (2 * offs_m[None, :] + 1) * sb_n
                    + r * sb_r,
                    mask=mask_t[:, None] & mask_m[None, :],
                    other=0.0,
                ).to(tl.float32)
                br0 = b0 * cs + b1 * sn
                br1 = -b0 * sn + b1 * cs
                acc0 += tl.dot(tl.trans(xs), br0, input_precision=DOT_PREC)
                acc1 += tl.dot(tl.trans(xs), br1, input_precision=DOT_PREC)
            # Store even half at [p, 0..M-1], odd half at [p, M..2M-1]
            tl.store(
                states_ptr + st_base + offs_p[:, None] * N + offs_m[None, :],
                acc0,
                mask=mask_p[:, None] & mask_m[None, :],
            )
            tl.store(
                states_ptr + st_base + offs_p[:, None] * N + (M_half + offs_m[None, :]),
                acc1,
                mask=mask_p[:, None] & mask_m[None, :],
            )
        else:
            offs_n = pid_n * BN + tl.arange(0, BN)
            mask_n = offs_n < N
            acc = tl.zeros([BP, BN], dtype=tl.float32)
            for r in range(R):
                xt = tl.load(
                    x_ptr + b_idx * sx_b + offs_t[:, None] * sx_t + h_idx * sx_h + offs_p[None, :] * sx_p + r * sx_r,
                    mask=mask_t[:, None] & mask_p[None, :],
                    other=0.0,
                ).to(tl.float32)
                xs = xt * scale[:, None]
                bt = tl.load(
                    b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + offs_n[None, :] * sb_n + r * sb_r,
                    mask=mask_t[:, None] & mask_n[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc += tl.dot(tl.trans(xs), bt, input_precision=DOT_PREC)
            tl.store(
                states_ptr + st_base + offs_p[:, None] * N + offs_n[None, :],
                acc,
                mask=mask_p[:, None] & mask_n[None, :],
            )

    @triton.jit
    def _mamba3_chunk_scan_fwd_kernel(
        x_ptr,
        b_ptr,
        c_ptr,
        phi_ptr,
        g_ptr,
        gamma_ptr,
        w_off_ptr,
        states_ptr,
        D_ptr,
        mimo_ptr,
        y_ptr,
        H,
        T,
        K,
        P,
        N,
        M_half,
        R,
        sx_b,
        sx_t,
        sx_h,
        sx_p,
        sx_r,
        sb_b,
        sb_t,
        sb_h,
        sb_n,
        sb_r,
        sc_b,
        sc_t,
        sc_h,
        sc_n,
        sc_r,
        sphi_b,
        sphi_t,
        sphi_h,
        sphi_m,
        sg_b,
        sg_t,
        sg_h,
        sm_h,
        sm_p,
        sm_r,
        sy_b,
        sy_t,
        sy_h,
        sy_p,
        ROTARY: tl.constexpr,
        HAS_MIMO: tl.constexpr,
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
        w_off = tl.load(w_off_ptr + (bh * K + k) * BLOCK_C + offs_c)
        gam = tl.load(
            gamma_ptr + b_idx * sg_b + offs_t * sg_t + h_idx * sg_h,
            mask=mask_t,
            other=0.0,
        ).to(tl.float32)
        exp_g = tl.where(mask_t, tl.exp(tl.minimum(g, 0.0)), 0.0)

        ci = offs_c[:, None]
        cj = offs_c[None, :]
        gt = (ci > cj) & mask_t[:, None] & mask_t[None, :]
        eq = (ci == cj) & mask_t[:, None]
        diff = tl.where(gt, tl.minimum(g[:, None] - g[None, :], 0.0), 0.0)
        M_trap = tl.where(gt, tl.exp(diff) * w_off[None, :], tl.where(eq, gam[:, None], 0.0))

        d_val = tl.load(D_ptr + h_idx).to(tl.float32)
        st_base = (bh * K + k) * P * N
        y_acc = tl.zeros([BLOCK_C, BP], dtype=tl.float32)

        for r_c in range(R):
            # Inter-chunk contribution for rank r_c
            y_inter = tl.zeros([BLOCK_C, BP], dtype=tl.float32)
            if ROTARY:
                for m_start in range(0, M_half, BN):
                    offs_m = m_start + tl.arange(0, BN)
                    mask_m = offs_m < M_half
                    phi = tl.load(
                        phi_ptr + b_idx * sphi_b + offs_t[:, None] * sphi_t + h_idx * sphi_h + offs_m[None, :] * sphi_m,
                        mask=mask_t[:, None] & mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    cs = tl.cos(phi)
                    sn = tl.sin(phi)
                    c0 = tl.load(
                        c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + (2 * offs_m[None, :]) * sc_n + r_c * sc_r,
                        mask=mask_t[:, None] & mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    c1 = tl.load(
                        c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + (2 * offs_m[None, :] + 1) * sc_n + r_c * sc_r,
                        mask=mask_t[:, None] & mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    cr0 = c0 * cs + c1 * sn
                    cr1 = -c0 * sn + c1 * cs
                    h0 = tl.load(
                        states_ptr + st_base + offs_p[:, None] * N + offs_m[None, :],
                        mask=mask_p[:, None] & mask_m[None, :],
                        other=0.0,
                    )
                    h1 = tl.load(
                        states_ptr + st_base + offs_p[:, None] * N + (M_half + offs_m[None, :]),
                        mask=mask_p[:, None] & mask_m[None, :],
                        other=0.0,
                    )
                    y_inter += tl.dot(cr0, tl.trans(h0), input_precision=DOT_PREC) + tl.dot(
                        cr1, tl.trans(h1), input_precision=DOT_PREC
                    )
            else:
                for n_start in range(0, N, BN):
                    offs_n = n_start + tl.arange(0, BN)
                    mask_n = offs_n < N
                    ct = tl.load(
                        c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + offs_n[None, :] * sc_n + r_c * sc_r,
                        mask=mask_t[:, None] & mask_n[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    ht = tl.load(
                        states_ptr + st_base + offs_p[:, None] * N + offs_n[None, :],
                        mask=mask_p[:, None] & mask_n[None, :],
                        other=0.0,
                    )
                    y_inter += tl.dot(ct, tl.trans(ht), input_precision=DOT_PREC)

            x_rc = tl.load(
                x_ptr + b_idx * sx_b + offs_t[:, None] * sx_t + h_idx * sx_h + offs_p[None, :] * sx_p + r_c * sx_r,
                mask=mask_t[:, None] & mask_p[None, :],
                other=0.0,
            ).to(tl.float32)
            y_r = y_inter * exp_g[:, None] + x_rc * d_val

            # Intra-chunk contribution summed over r_b
            for r_b in range(R):
                cb = tl.zeros([BLOCK_C, BLOCK_C], dtype=tl.float32)
                if ROTARY:
                    for m_start in range(0, M_half, BN):
                        offs_m = m_start + tl.arange(0, BN)
                        mask_m = offs_m < M_half
                        phi = tl.load(
                            phi_ptr + b_idx * sphi_b + offs_t[:, None] * sphi_t + h_idx * sphi_h + offs_m[None, :] * sphi_m,
                            mask=mask_t[:, None] & mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        cs = tl.cos(phi)
                        sn = tl.sin(phi)
                        c0 = tl.load(
                            c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + (2 * offs_m[None, :]) * sc_n + r_c * sc_r,
                            mask=mask_t[:, None] & mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        c1 = tl.load(
                            c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + (2 * offs_m[None, :] + 1) * sc_n + r_c * sc_r,
                            mask=mask_t[:, None] & mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        b0 = tl.load(
                            b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + (2 * offs_m[None, :]) * sb_n + r_b * sb_r,
                            mask=mask_t[:, None] & mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        b1 = tl.load(
                            b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + (2 * offs_m[None, :] + 1) * sb_n + r_b * sb_r,
                            mask=mask_t[:, None] & mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        cr0 = c0 * cs + c1 * sn
                        cr1 = -c0 * sn + c1 * cs
                        br0 = b0 * cs + b1 * sn
                        br1 = -b0 * sn + b1 * cs
                        cb += tl.dot(cr0, tl.trans(br0), input_precision=DOT_PREC) + tl.dot(
                            cr1, tl.trans(br1), input_precision=DOT_PREC
                        )
                else:
                    for n_start in range(0, N, BN):
                        offs_n = n_start + tl.arange(0, BN)
                        mask_n = offs_n < N
                        ct = tl.load(
                            c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + offs_n[None, :] * sc_n + r_c * sc_r,
                            mask=mask_t[:, None] & mask_n[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        bt = tl.load(
                            b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + offs_n[None, :] * sb_n + r_b * sb_r,
                            mask=mask_t[:, None] & mask_n[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        cb += tl.dot(ct, tl.trans(bt), input_precision=DOT_PREC)

                x_rb = tl.load(
                    x_ptr + b_idx * sx_b + offs_t[:, None] * sx_t + h_idx * sx_h + offs_p[None, :] * sx_p + r_b * sx_r,
                    mask=mask_t[:, None] & mask_p[None, :],
                    other=0.0,
                ).to(tl.float32)
                y_r += tl.dot(cb * M_trap, x_rb, input_precision=DOT_PREC)

            if HAS_MIMO:
                m_w = tl.load(
                    mimo_ptr + h_idx * sm_h + offs_p * sm_p + r_c * sm_r,
                    mask=mask_p,
                    other=0.0,
                ).to(tl.float32)
                y_acc += y_r * m_w[None, :]
            else:
                y_acc += y_r

        tl.store(
            y_ptr + b_idx * sy_b + offs_t[:, None] * sy_t + h_idx * sy_h + offs_p[None, :] * sy_p,
            y_acc.to(y_ptr.dtype.element_ty),
            mask=mask_t[:, None] & mask_p[None, :],
        )

    @triton.jit
    def _mamba3_bwd_dh_out_kernel(
        dy_ptr,
        c_ptr,
        phi_ptr,
        g_ptr,
        mimo_ptr,
        dstates_ptr,
        H,
        T,
        K,
        P,
        N,
        M_half,
        R,
        sdy_b,
        sdy_t,
        sdy_h,
        sdy_p,
        sc_b,
        sc_t,
        sc_h,
        sc_n,
        sc_r,
        sphi_b,
        sphi_t,
        sphi_h,
        sphi_m,
        sm_h,
        sm_p,
        sm_r,
        ROTARY: tl.constexpr,
        HAS_MIMO: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BP: tl.constexpr,
        BN: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        bh = tl.program_id(0)
        k = tl.program_id(1)
        pid_pn = tl.program_id(2)
        dim_n = M_half if ROTARY else N
        num_n = tl.cdiv(dim_n, BN)
        pid_p = pid_pn // num_n
        pid_n = pid_pn % num_n

        b_idx = bh // H
        h_idx = bh % H

        offs_c = tl.arange(0, BLOCK_C)
        offs_t = k * BLOCK_C + offs_c
        mask_t = offs_t < T
        offs_p = pid_p * BP + tl.arange(0, BP)
        mask_p = offs_p < P

        g = tl.load(g_ptr + (bh * K + k) * BLOCK_C + offs_c)
        exp_g = tl.where(mask_t, tl.exp(tl.minimum(g, 0.0)), 0.0)
        dy_base = tl.load(
            dy_ptr + b_idx * sdy_b + offs_t[:, None] * sdy_t + h_idx * sdy_h + offs_p[None, :] * sdy_p,
            mask=mask_t[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)

        st_base = (bh * K + k) * P * N
        if ROTARY:
            offs_m = pid_n * BN + tl.arange(0, BN)
            mask_m = offs_m < M_half
            phi = tl.load(
                phi_ptr + b_idx * sphi_b + offs_t[:, None] * sphi_t + h_idx * sphi_h + offs_m[None, :] * sphi_m,
                mask=mask_t[:, None] & mask_m[None, :],
                other=0.0,
            ).to(tl.float32)
            cs = tl.cos(phi)
            sn = tl.sin(phi)
            acc0 = tl.zeros([BP, BN], dtype=tl.float32)
            acc1 = tl.zeros([BP, BN], dtype=tl.float32)
            for r_c in range(R):
                if HAS_MIMO:
                    mw = tl.load(mimo_ptr + h_idx * sm_h + offs_p * sm_p + r_c * sm_r, mask=mask_p, other=0.0).to(tl.float32)
                    dy_r = dy_base * mw[None, :]
                else:
                    dy_r = dy_base
                c0 = tl.load(
                    c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + (2 * offs_m[None, :]) * sc_n + r_c * sc_r,
                    mask=mask_t[:, None] & mask_m[None, :],
                    other=0.0,
                ).to(tl.float32)
                c1 = tl.load(
                    c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + (2 * offs_m[None, :] + 1) * sc_n + r_c * sc_r,
                    mask=mask_t[:, None] & mask_m[None, :],
                    other=0.0,
                ).to(tl.float32)
                cr0 = (c0 * cs + c1 * sn) * exp_g[:, None]
                cr1 = (-c0 * sn + c1 * cs) * exp_g[:, None]
                acc0 += tl.dot(tl.trans(dy_r), cr0, input_precision=DOT_PREC)
                acc1 += tl.dot(tl.trans(dy_r), cr1, input_precision=DOT_PREC)
            tl.store(
                dstates_ptr + st_base + offs_p[:, None] * N + offs_m[None, :],
                acc0,
                mask=mask_p[:, None] & mask_m[None, :],
            )
            tl.store(
                dstates_ptr + st_base + offs_p[:, None] * N + (M_half + offs_m[None, :]),
                acc1,
                mask=mask_p[:, None] & mask_m[None, :],
            )
        else:
            offs_n = pid_n * BN + tl.arange(0, BN)
            mask_n = offs_n < N
            acc = tl.zeros([BP, BN], dtype=tl.float32)
            for r_c in range(R):
                if HAS_MIMO:
                    mw = tl.load(mimo_ptr + h_idx * sm_h + offs_p * sm_p + r_c * sm_r, mask=mask_p, other=0.0).to(tl.float32)
                    dy_r = dy_base * mw[None, :]
                else:
                    dy_r = dy_base
                ct = tl.load(
                    c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + offs_n[None, :] * sc_n + r_c * sc_r,
                    mask=mask_t[:, None] & mask_n[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc += tl.dot(tl.trans(dy_r), ct * exp_g[:, None], input_precision=DOT_PREC)
            tl.store(
                dstates_ptr + st_base + offs_p[:, None] * N + offs_n[None, :],
                acc,
                mask=mask_p[:, None] & mask_n[None, :],
            )

    @triton.jit
    def _mamba3_bwd_dx_dd_dmimo_kernel(
        dy_ptr,
        x_ptr,
        b_ptr,
        c_ptr,
        phi_ptr,
        g_ptr,
        g_last_ptr,
        gamma_ptr,
        w_off_ptr,
        states_ptr,
        dstates_ptr,
        D_ptr,
        mimo_ptr,
        dx_ptr,
        dD_part_ptr,
        dmimo_part_ptr,
        H,
        T,
        K,
        P,
        N,
        M_half,
        R,
        num_p_blocks,
        sdy_b,
        sdy_t,
        sdy_h,
        sdy_p,
        sx_b,
        sx_t,
        sx_h,
        sx_p,
        sx_r,
        sb_b,
        sb_t,
        sb_h,
        sb_n,
        sb_r,
        sc_b,
        sc_t,
        sc_h,
        sc_n,
        sc_r,
        sphi_b,
        sphi_t,
        sphi_h,
        sphi_m,
        sg_b,
        sg_t,
        sg_h,
        sm_h,
        sm_p,
        sm_r,
        sdx_b,
        sdx_t,
        sdx_h,
        sdx_p,
        sdx_r,
        ROTARY: tl.constexpr,
        HAS_MIMO: tl.constexpr,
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
        w_off = tl.load(w_off_ptr + (bh * K + k) * BLOCK_C + offs_c)
        gam = tl.load(
            gamma_ptr + b_idx * sg_b + offs_t * sg_t + h_idx * sg_h,
            mask=mask_t,
            other=0.0,
        ).to(tl.float32)
        exp_g = tl.where(mask_t, tl.exp(tl.minimum(g, 0.0)), 0.0)
        last_valid = tl.minimum(BLOCK_C - 1, T - 1 - k * BLOCK_C)
        scale_state = tl.where(
            mask_t,
            tl.exp(tl.where(offs_c == last_valid, 0.0, tl.minimum(g_end - g, 0.0))) * w_off,
            0.0,
        )

        ci = offs_c[:, None]
        cj = offs_c[None, :]
        gt = (ci > cj) & mask_t[:, None] & mask_t[None, :]
        eq = (ci == cj) & mask_t[:, None]
        diff = tl.where(gt, tl.minimum(g[:, None] - g[None, :], 0.0), 0.0)
        M_trap = tl.where(gt, tl.exp(diff) * w_off[None, :], tl.where(eq, gam[:, None], 0.0))

        dy_base = tl.load(
            dy_ptr + b_idx * sdy_b + offs_t[:, None] * sdy_t + h_idx * sdy_h + offs_p[None, :] * sdy_p,
            mask=mask_t[:, None] & mask_p[None, :],
            other=0.0,
        ).to(tl.float32)
        d_val = tl.load(D_ptr + h_idx).to(tl.float32)
        st_base = (bh * K + k) * P * N

        dd_acc = 0.0
        for r_b in range(R):
            if HAS_MIMO:
                mw_b = tl.load(mimo_ptr + h_idx * sm_h + offs_p * sm_p + r_b * sm_r, mask=mask_p, other=0.0).to(tl.float32)
                dy_rb = dy_base * mw_b[None, :]
            else:
                dy_rb = dy_base

            x_rb = tl.load(
                x_ptr + b_idx * sx_b + offs_t[:, None] * sx_t + h_idx * sx_h + offs_p[None, :] * sx_p + r_b * sx_r,
                mask=mask_t[:, None] & mask_p[None, :],
                other=0.0,
            ).to(tl.float32)
            dd_acc += tl.sum(dy_rb * x_rb)

            # dx_state for rank r_b
            dx_state = tl.zeros([BLOCK_C, BP], dtype=tl.float32)
            if ROTARY:
                for m_start in range(0, M_half, BN):
                    offs_m = m_start + tl.arange(0, BN)
                    mask_m = offs_m < M_half
                    phi = tl.load(
                        phi_ptr + b_idx * sphi_b + offs_t[:, None] * sphi_t + h_idx * sphi_h + offs_m[None, :] * sphi_m,
                        mask=mask_t[:, None] & mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    cs = tl.cos(phi)
                    sn = tl.sin(phi)
                    b0 = tl.load(
                        b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + (2 * offs_m[None, :]) * sb_n + r_b * sb_r,
                        mask=mask_t[:, None] & mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    b1 = tl.load(
                        b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + (2 * offs_m[None, :] + 1) * sb_n + r_b * sb_r,
                        mask=mask_t[:, None] & mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    br0 = b0 * cs + b1 * sn
                    br1 = -b0 * sn + b1 * cs
                    dh0 = tl.load(
                        dstates_ptr + st_base + offs_p[:, None] * N + offs_m[None, :],
                        mask=mask_p[:, None] & mask_m[None, :],
                        other=0.0,
                    )
                    dh1 = tl.load(
                        dstates_ptr + st_base + offs_p[:, None] * N + (M_half + offs_m[None, :]),
                        mask=mask_p[:, None] & mask_m[None, :],
                        other=0.0,
                    )
                    dx_state += tl.dot(br0, tl.trans(dh0), input_precision=DOT_PREC) + tl.dot(
                        br1, tl.trans(dh1), input_precision=DOT_PREC
                    )
            else:
                for n_start in range(0, N, BN):
                    offs_n = n_start + tl.arange(0, BN)
                    mask_n = offs_n < N
                    bt = tl.load(
                        b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + offs_n[None, :] * sb_n + r_b * sb_r,
                        mask=mask_t[:, None] & mask_n[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    dht = tl.load(
                        dstates_ptr + st_base + offs_p[:, None] * N + offs_n[None, :],
                        mask=mask_p[:, None] & mask_n[None, :],
                        other=0.0,
                    )
                    dx_state += tl.dot(bt, tl.trans(dht), input_precision=DOT_PREC)

            dx_acc = dx_state * scale_state[:, None] + dy_rb * d_val

            for r_c in range(R):
                if HAS_MIMO:
                    mw_c = tl.load(mimo_ptr + h_idx * sm_h + offs_p * sm_p + r_c * sm_r, mask=mask_p, other=0.0).to(tl.float32)
                    dy_rc = dy_base * mw_c[None, :]
                else:
                    dy_rc = dy_base
                cb = tl.zeros([BLOCK_C, BLOCK_C], dtype=tl.float32)
                if ROTARY:
                    for m_start in range(0, M_half, BN):
                        offs_m = m_start + tl.arange(0, BN)
                        mask_m = offs_m < M_half
                        phi = tl.load(
                            phi_ptr + b_idx * sphi_b + offs_t[:, None] * sphi_t + h_idx * sphi_h + offs_m[None, :] * sphi_m,
                            mask=mask_t[:, None] & mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        cs = tl.cos(phi)
                        sn = tl.sin(phi)
                        c0 = tl.load(
                            c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + (2 * offs_m[None, :]) * sc_n + r_c * sc_r,
                            mask=mask_t[:, None] & mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        c1 = tl.load(
                            c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + (2 * offs_m[None, :] + 1) * sc_n + r_c * sc_r,
                            mask=mask_t[:, None] & mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        b0 = tl.load(
                            b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + (2 * offs_m[None, :]) * sb_n + r_b * sb_r,
                            mask=mask_t[:, None] & mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        b1 = tl.load(
                            b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + (2 * offs_m[None, :] + 1) * sb_n + r_b * sb_r,
                            mask=mask_t[:, None] & mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        cr0 = c0 * cs + c1 * sn
                        cr1 = -c0 * sn + c1 * cs
                        br0 = b0 * cs + b1 * sn
                        br1 = -b0 * sn + b1 * cs
                        cb += tl.dot(cr0, tl.trans(br0), input_precision=DOT_PREC) + tl.dot(
                            cr1, tl.trans(br1), input_precision=DOT_PREC
                        )
                else:
                    for n_start in range(0, N, BN):
                        offs_n = n_start + tl.arange(0, BN)
                        mask_n = offs_n < N
                        ct = tl.load(
                            c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + offs_n[None, :] * sc_n + r_c * sc_r,
                            mask=mask_t[:, None] & mask_n[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        bt = tl.load(
                            b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + offs_n[None, :] * sb_n + r_b * sb_r,
                            mask=mask_t[:, None] & mask_n[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        cb += tl.dot(ct, tl.trans(bt), input_precision=DOT_PREC)

                dx_acc += tl.dot(tl.trans(cb * M_trap), dy_rc, input_precision=DOT_PREC)

            tl.store(
                dx_ptr + b_idx * sdx_b + offs_t[:, None] * sdx_t + h_idx * sdx_h + offs_p[None, :] * sdx_p + r_b * sdx_r,
                dx_acc.to(dx_ptr.dtype.element_ty),
                mask=mask_t[:, None] & mask_p[None, :],
            )

        tl.store(dD_part_ptr + (bh * K + k) * num_p_blocks + pid_p, dd_acc)

        if HAS_MIMO:
            # Recompute y_r[r_c] cleanly to compute exact d_mimo_out without saving [B, T, H, P, R]
            for r_c in range(R):
                y_inter = tl.zeros([BLOCK_C, BP], dtype=tl.float32)
                if ROTARY:
                    for m_start in range(0, M_half, BN):
                        offs_m = m_start + tl.arange(0, BN)
                        mask_m = offs_m < M_half
                        phi = tl.load(
                            phi_ptr + b_idx * sphi_b + offs_t[:, None] * sphi_t + h_idx * sphi_h + offs_m[None, :] * sphi_m,
                            mask=mask_t[:, None] & mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        cs = tl.cos(phi)
                        sn = tl.sin(phi)
                        c0 = tl.load(
                            c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + (2 * offs_m[None, :]) * sc_n + r_c * sc_r,
                            mask=mask_t[:, None] & mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        c1 = tl.load(
                            c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + (2 * offs_m[None, :] + 1) * sc_n + r_c * sc_r,
                            mask=mask_t[:, None] & mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        cr0 = c0 * cs + c1 * sn
                        cr1 = -c0 * sn + c1 * cs
                        h0 = tl.load(
                            states_ptr + st_base + offs_p[:, None] * N + offs_m[None, :],
                            mask=mask_p[:, None] & mask_m[None, :],
                            other=0.0,
                        )
                        h1 = tl.load(
                            states_ptr + st_base + offs_p[:, None] * N + (M_half + offs_m[None, :]),
                            mask=mask_p[:, None] & mask_m[None, :],
                            other=0.0,
                        )
                        y_inter += tl.dot(cr0, tl.trans(h0), input_precision=DOT_PREC) + tl.dot(
                            cr1, tl.trans(h1), input_precision=DOT_PREC
                        )
                else:
                    for n_start in range(0, N, BN):
                        offs_n = n_start + tl.arange(0, BN)
                        mask_n = offs_n < N
                        ct = tl.load(
                            c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + offs_n[None, :] * sc_n + r_c * sc_r,
                            mask=mask_t[:, None] & mask_n[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        ht = tl.load(
                            states_ptr + st_base + offs_p[:, None] * N + offs_n[None, :],
                            mask=mask_p[:, None] & mask_n[None, :],
                            other=0.0,
                        )
                        y_inter += tl.dot(ct, tl.trans(ht), input_precision=DOT_PREC)

                x_rc = tl.load(
                    x_ptr + b_idx * sx_b + offs_t[:, None] * sx_t + h_idx * sx_h + offs_p[None, :] * sx_p + r_c * sx_r,
                    mask=mask_t[:, None] & mask_p[None, :],
                    other=0.0,
                ).to(tl.float32)
                y_r = y_inter * exp_g[:, None] + x_rc * d_val
                for r_b in range(R):
                    cb = tl.zeros([BLOCK_C, BLOCK_C], dtype=tl.float32)
                    if ROTARY:
                        for m_start in range(0, M_half, BN):
                            offs_m = m_start + tl.arange(0, BN)
                            mask_m = offs_m < M_half
                            phi = tl.load(
                                phi_ptr + b_idx * sphi_b + offs_t[:, None] * sphi_t + h_idx * sphi_h + offs_m[None, :] * sphi_m,
                                mask=mask_t[:, None] & mask_m[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            cs = tl.cos(phi)
                            sn = tl.sin(phi)
                            c0 = tl.load(
                                c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + (2 * offs_m[None, :]) * sc_n + r_c * sc_r,
                                mask=mask_t[:, None] & mask_m[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            c1 = tl.load(
                                c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + (2 * offs_m[None, :] + 1) * sc_n + r_c * sc_r,
                                mask=mask_t[:, None] & mask_m[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            b0 = tl.load(
                                b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + (2 * offs_m[None, :]) * sb_n + r_b * sb_r,
                                mask=mask_t[:, None] & mask_m[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            b1 = tl.load(
                                b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + (2 * offs_m[None, :] + 1) * sb_n + r_b * sb_r,
                                mask=mask_t[:, None] & mask_m[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            cr0 = c0 * cs + c1 * sn
                            cr1 = -c0 * sn + c1 * cs
                            br0 = b0 * cs + b1 * sn
                            br1 = -b0 * sn + b1 * cs
                            cb += tl.dot(cr0, tl.trans(br0), input_precision=DOT_PREC) + tl.dot(
                                cr1, tl.trans(br1), input_precision=DOT_PREC
                            )
                    else:
                        for n_start in range(0, N, BN):
                            offs_n = n_start + tl.arange(0, BN)
                            mask_n = offs_n < N
                            ct = tl.load(
                                c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + offs_n[None, :] * sc_n + r_c * sc_r,
                                mask=mask_t[:, None] & mask_n[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            bt = tl.load(
                                b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + offs_n[None, :] * sb_n + r_b * sb_r,
                                mask=mask_t[:, None] & mask_n[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            cb += tl.dot(ct, tl.trans(bt), input_precision=DOT_PREC)
                    x_rb = tl.load(
                        x_ptr + b_idx * sx_b + offs_t[:, None] * sx_t + h_idx * sx_h + offs_p[None, :] * sx_p + r_b * sx_r,
                        mask=mask_t[:, None] & mask_p[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    y_r += tl.dot(cb * M_trap, x_rb, input_precision=DOT_PREC)
                dm_p = tl.sum(dy_base * y_r, axis=0)
                tl.store(
                    dmimo_part_ptr + ((bh * K + k) * P + offs_p) * R + r_c,
                    dm_p,
                    mask=mask_p,
                )

    @triton.jit
    def _mamba3_bwd_db_dc_dg_dphi_kernel(
        dy_ptr,
        x_ptr,
        b_ptr,
        c_ptr,
        phi_ptr,
        g_ptr,
        g_last_ptr,
        gamma_ptr,
        w_off_ptr,
        states_ptr,
        dstates_ptr,
        dg_decay_ptr,
        mimo_ptr,
        db_ptr,
        dc_ptr,
        d_log_a_ptr,
        d_gamma_diag_ptr,
        d_w_off_ptr,
        dphi_local_ptr,
        H,
        T,
        K,
        P,
        N,
        M_half,
        R,
        sdy_b,
        sdy_t,
        sdy_h,
        sdy_p,
        sx_b,
        sx_t,
        sx_h,
        sx_p,
        sx_r,
        sb_b,
        sb_t,
        sb_h,
        sb_n,
        sb_r,
        sc_b,
        sc_t,
        sc_h,
        sc_n,
        sc_r,
        sphi_b,
        sphi_t,
        sphi_h,
        sphi_m,
        sg_b,
        sg_t,
        sg_h,
        sm_h,
        sm_p,
        sm_r,
        sdb_b,
        sdb_t,
        sdb_h,
        sdb_n,
        sdb_r,
        sdc_b,
        sdc_t,
        sdc_h,
        sdc_n,
        sdc_r,
        sdla_b,
        sdla_t,
        sdla_h,
        sdphi_b,
        sdphi_t,
        sdphi_h,
        sdphi_m,
        ROTARY: tl.constexpr,
        HAS_MIMO: tl.constexpr,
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
        w_off = tl.load(w_off_ptr + (bh * K + k) * BLOCK_C + offs_c)
        gam = tl.load(
            gamma_ptr + b_idx * sg_b + offs_t * sg_t + h_idx * sg_h,
            mask=mask_t,
            other=0.0,
        ).to(tl.float32)
        exp_g = tl.where(mask_t, tl.exp(tl.minimum(g, 0.0)), 0.0)
        last_valid = tl.minimum(BLOCK_C - 1, T - 1 - k * BLOCK_C)
        exp_to_end = tl.where(
            mask_t,
            tl.exp(tl.where(offs_c == last_valid, 0.0, tl.minimum(g_end - g, 0.0))),
            0.0,
        )

        ci = offs_c[:, None]
        cj = offs_c[None, :]
        gt = (ci > cj) & mask_t[:, None] & mask_t[None, :]
        eq = (ci == cj) & mask_t[:, None]
        diff = tl.where(gt, tl.minimum(g[:, None] - g[None, :], 0.0), 0.0)
        exp_diff_gt = tl.where(gt, tl.exp(diff), 0.0)
        M_trap = tl.where(gt, exp_diff_gt * w_off[None, :], tl.where(eq, gam[:, None], 0.0))

        st_base = (bh * K + k) * P * N
        Q_tot = tl.zeros([BLOCK_C, BLOCK_C], dtype=tl.float32)
        dg_inter = tl.zeros([BLOCK_C], dtype=tl.float32)
        s_proj = tl.zeros([BLOCK_C], dtype=tl.float32)

        # Zero-init dphi_local for this chunk if rotary
        if ROTARY:
            for m_start in range(0, M_half, BN):
                offs_m = m_start + tl.arange(0, BN)
                mask_m = offs_m < M_half
                tl.store(
                    dphi_local_ptr + b_idx * sdphi_b + offs_t[:, None] * sdphi_t + h_idx * sdphi_h + offs_m[None, :] * sdphi_m,
                    tl.zeros([BLOCK_C, BN], dtype=tl.float32),
                    mask=mask_t[:, None] & mask_m[None, :],
                )

        # Pass A: compute dc[..., r_c] and accumulate Q_tot + dg_inter + dphi_c
        for r_c in range(R):
            # Inter-chunk dc_rot_inter[r_c] and intra sum over r_b
            if ROTARY:
                for m_start in range(0, M_half, BN):
                    offs_m = m_start + tl.arange(0, BN)
                    mask_m = offs_m < M_half
                    phi = tl.load(
                        phi_ptr + b_idx * sphi_b + offs_t[:, None] * sphi_t + h_idx * sphi_h + offs_m[None, :] * sphi_m,
                        mask=mask_t[:, None] & mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    cs = tl.cos(phi)
                    sn = tl.sin(phi)
                    c0 = tl.load(
                        c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + (2 * offs_m[None, :]) * sc_n + r_c * sc_r,
                        mask=mask_t[:, None] & mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    c1 = tl.load(
                        c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + (2 * offs_m[None, :] + 1) * sc_n + r_c * sc_r,
                        mask=mask_t[:, None] & mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    cr0 = c0 * cs + c1 * sn
                    cr1 = -c0 * sn + c1 * cs

                    dcr0_inter = tl.zeros([BLOCK_C, BN], dtype=tl.float32)
                    dcr1_inter = tl.zeros([BLOCK_C, BN], dtype=tl.float32)
                    for p_start in range(0, P, BP):
                        offs_p = p_start + tl.arange(0, BP)
                        mask_p = offs_p < P
                        dy_t = tl.load(
                            dy_ptr + b_idx * sdy_b + offs_t[:, None] * sdy_t + h_idx * sdy_h + offs_p[None, :] * sdy_p,
                            mask=mask_t[:, None] & mask_p[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        if HAS_MIMO:
                            mw_c = tl.load(mimo_ptr + h_idx * sm_h + offs_p * sm_p + r_c * sm_r, mask=mask_p, other=0.0).to(tl.float32)
                            dy_t = dy_t * mw_c[None, :]
                        h0 = tl.load(
                            states_ptr + st_base + offs_p[:, None] * N + offs_m[None, :],
                            mask=mask_p[:, None] & mask_m[None, :],
                            other=0.0,
                        )
                        h1 = tl.load(
                            states_ptr + st_base + offs_p[:, None] * N + (M_half + offs_m[None, :]),
                            mask=mask_p[:, None] & mask_m[None, :],
                            other=0.0,
                        )
                        dcr0_inter += tl.dot(dy_t, h0, input_precision=DOT_PREC)
                        dcr1_inter += tl.dot(dy_t, h1, input_precision=DOT_PREC)

                    dcr0_inter = dcr0_inter * exp_g[:, None]
                    dcr1_inter = dcr1_inter * exp_g[:, None]
                    dg_inter += tl.sum(cr0 * dcr0_inter + cr1 * dcr1_inter, axis=1)

                    dcr0 = dcr0_inter
                    dcr1 = dcr1_inter
                    for r_b in range(R):
                        M_mat = tl.zeros([BLOCK_C, BLOCK_C], dtype=tl.float32)
                        for p_start in range(0, P, BP):
                            offs_p = p_start + tl.arange(0, BP)
                            mask_p = offs_p < P
                            dy_t = tl.load(
                                dy_ptr + b_idx * sdy_b + offs_t[:, None] * sdy_t + h_idx * sdy_h + offs_p[None, :] * sdy_p,
                                mask=mask_t[:, None] & mask_p[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            if HAS_MIMO:
                                mw_c = tl.load(mimo_ptr + h_idx * sm_h + offs_p * sm_p + r_c * sm_r, mask=mask_p, other=0.0).to(tl.float32)
                                dy_t = dy_t * mw_c[None, :]
                            x_t = tl.load(
                                x_ptr + b_idx * sx_b + offs_t[:, None] * sx_t + h_idx * sx_h + offs_p[None, :] * sx_p + r_b * sx_r,
                                mask=mask_t[:, None] & mask_p[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            M_mat += tl.dot(dy_t, tl.trans(x_t), input_precision=DOT_PREC)
                        dCB = M_mat * M_trap
                        b0 = tl.load(
                            b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + (2 * offs_m[None, :]) * sb_n + r_b * sb_r,
                            mask=mask_t[:, None] & mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        b1 = tl.load(
                            b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + (2 * offs_m[None, :] + 1) * sb_n + r_b * sb_r,
                            mask=mask_t[:, None] & mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        br0 = b0 * cs + b1 * sn
                        br1 = -b0 * sn + b1 * cs
                        dcr0 += tl.dot(dCB, br0, input_precision=DOT_PREC)
                        dcr1 += tl.dot(dCB, br1, input_precision=DOT_PREC)
                        cb_part = tl.dot(cr0, tl.trans(br0), input_precision=DOT_PREC) + tl.dot(
                            cr1, tl.trans(br1), input_precision=DOT_PREC
                        )
                        Q_tot += M_mat * cb_part

                    # Rotate back dc = R(+phi) dc_rot and accumulate dphi_local
                    dc0 = dcr0 * cs - dcr1 * sn
                    dc1 = dcr0 * sn + dcr1 * cs
                    tl.store(
                        dc_ptr + b_idx * sdc_b + offs_t[:, None] * sdc_t + h_idx * sdc_h + (2 * offs_m[None, :]) * sdc_n + r_c * sdc_r,
                        dc0.to(dc_ptr.dtype.element_ty),
                        mask=mask_t[:, None] & mask_m[None, :],
                    )
                    tl.store(
                        dc_ptr + b_idx * sdc_b + offs_t[:, None] * sdc_t + h_idx * sdc_h + (2 * offs_m[None, :] + 1) * sdc_n + r_c * sdc_r,
                        dc1.to(dc_ptr.dtype.element_ty),
                        mask=mask_t[:, None] & mask_m[None, :],
                    )
                    dp_ptr = dphi_local_ptr + b_idx * sdphi_b + offs_t[:, None] * sdphi_t + h_idx * sdphi_h + offs_m[None, :] * sdphi_m
                    dp_prev = tl.load(dp_ptr, mask=mask_t[:, None] & mask_m[None, :], other=0.0)
                    tl.store(dp_ptr, dp_prev + (dcr0 * cr1 - dcr1 * cr0), mask=mask_t[:, None] & mask_m[None, :])
            else:
                for n_start in range(0, N, BN):
                    offs_n = n_start + tl.arange(0, BN)
                    mask_n = offs_n < N
                    ct = tl.load(
                        c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + offs_n[None, :] * sc_n + r_c * sc_r,
                        mask=mask_t[:, None] & mask_n[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    dc_inter = tl.zeros([BLOCK_C, BN], dtype=tl.float32)
                    for p_start in range(0, P, BP):
                        offs_p = p_start + tl.arange(0, BP)
                        mask_p = offs_p < P
                        dy_t = tl.load(
                            dy_ptr + b_idx * sdy_b + offs_t[:, None] * sdy_t + h_idx * sdy_h + offs_p[None, :] * sdy_p,
                            mask=mask_t[:, None] & mask_p[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        if HAS_MIMO:
                            mw_c = tl.load(mimo_ptr + h_idx * sm_h + offs_p * sm_p + r_c * sm_r, mask=mask_p, other=0.0).to(tl.float32)
                            dy_t = dy_t * mw_c[None, :]
                        ht = tl.load(
                            states_ptr + st_base + offs_p[:, None] * N + offs_n[None, :],
                            mask=mask_p[:, None] & mask_n[None, :],
                            other=0.0,
                        )
                        dc_inter += tl.dot(dy_t, ht, input_precision=DOT_PREC)
                    dc_inter = dc_inter * exp_g[:, None]
                    dg_inter += tl.sum(ct * dc_inter, axis=1)
                    dc_acc = dc_inter
                    for r_b in range(R):
                        M_mat = tl.zeros([BLOCK_C, BLOCK_C], dtype=tl.float32)
                        for p_start in range(0, P, BP):
                            offs_p = p_start + tl.arange(0, BP)
                            mask_p = offs_p < P
                            dy_t = tl.load(
                                dy_ptr + b_idx * sdy_b + offs_t[:, None] * sdy_t + h_idx * sdy_h + offs_p[None, :] * sdy_p,
                                mask=mask_t[:, None] & mask_p[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            if HAS_MIMO:
                                mw_c = tl.load(mimo_ptr + h_idx * sm_h + offs_p * sm_p + r_c * sm_r, mask=mask_p, other=0.0).to(tl.float32)
                                dy_t = dy_t * mw_c[None, :]
                            x_t = tl.load(
                                x_ptr + b_idx * sx_b + offs_t[:, None] * sx_t + h_idx * sx_h + offs_p[None, :] * sx_p + r_b * sx_r,
                                mask=mask_t[:, None] & mask_p[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            M_mat += tl.dot(dy_t, tl.trans(x_t), input_precision=DOT_PREC)
                        dCB = M_mat * M_trap
                        bt = tl.load(
                            b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + offs_n[None, :] * sb_n + r_b * sb_r,
                            mask=mask_t[:, None] & mask_n[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        dc_acc += tl.dot(dCB, bt, input_precision=DOT_PREC)
                        Q_tot += M_mat * tl.dot(ct, tl.trans(bt), input_precision=DOT_PREC)
                    tl.store(
                        dc_ptr + b_idx * sdc_b + offs_t[:, None] * sdc_t + h_idx * sdc_h + offs_n[None, :] * sdc_n + r_c * sdc_r,
                        dc_acc.to(dc_ptr.dtype.element_ty),
                        mask=mask_t[:, None] & mask_n[None, :],
                    )

        # Pass B: compute db[..., r_b] and accumulate s_proj + dphi_b
        for r_b in range(R):
            if ROTARY:
                for m_start in range(0, M_half, BN):
                    offs_m = m_start + tl.arange(0, BN)
                    mask_m = offs_m < M_half
                    phi = tl.load(
                        phi_ptr + b_idx * sphi_b + offs_t[:, None] * sphi_t + h_idx * sphi_h + offs_m[None, :] * sphi_m,
                        mask=mask_t[:, None] & mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    cs = tl.cos(phi)
                    sn = tl.sin(phi)
                    b0 = tl.load(
                        b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + (2 * offs_m[None, :]) * sb_n + r_b * sb_r,
                        mask=mask_t[:, None] & mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    b1 = tl.load(
                        b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + (2 * offs_m[None, :] + 1) * sb_n + r_b * sb_r,
                        mask=mask_t[:, None] & mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    br0 = b0 * cs + b1 * sn
                    br1 = -b0 * sn + b1 * cs

                    u0 = tl.zeros([BLOCK_C, BN], dtype=tl.float32)
                    u1 = tl.zeros([BLOCK_C, BN], dtype=tl.float32)
                    for p_start in range(0, P, BP):
                        offs_p = p_start + tl.arange(0, BP)
                        mask_p = offs_p < P
                        x_t = tl.load(
                            x_ptr + b_idx * sx_b + offs_t[:, None] * sx_t + h_idx * sx_h + offs_p[None, :] * sx_p + r_b * sx_r,
                            mask=mask_t[:, None] & mask_p[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        dh0 = tl.load(
                            dstates_ptr + st_base + offs_p[:, None] * N + offs_m[None, :],
                            mask=mask_p[:, None] & mask_m[None, :],
                            other=0.0,
                        )
                        dh1 = tl.load(
                            dstates_ptr + st_base + offs_p[:, None] * N + (M_half + offs_m[None, :]),
                            mask=mask_p[:, None] & mask_m[None, :],
                            other=0.0,
                        )
                        u0 += tl.dot(x_t, dh0, input_precision=DOT_PREC)
                        u1 += tl.dot(x_t, dh1, input_precision=DOT_PREC)

                    u0_sc = u0 * exp_to_end[:, None]
                    u1_sc = u1 * exp_to_end[:, None]
                    s_proj += tl.sum(br0 * u0_sc + br1 * u1_sc, axis=1)
                    dbr0 = u0_sc * w_off[:, None]
                    dbr1 = u1_sc * w_off[:, None]

                    for r_c in range(R):
                        M_mat = tl.zeros([BLOCK_C, BLOCK_C], dtype=tl.float32)
                        for p_start in range(0, P, BP):
                            offs_p = p_start + tl.arange(0, BP)
                            mask_p = offs_p < P
                            dy_t = tl.load(
                                dy_ptr + b_idx * sdy_b + offs_t[:, None] * sdy_t + h_idx * sdy_h + offs_p[None, :] * sdy_p,
                                mask=mask_t[:, None] & mask_p[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            if HAS_MIMO:
                                mw_c = tl.load(mimo_ptr + h_idx * sm_h + offs_p * sm_p + r_c * sm_r, mask=mask_p, other=0.0).to(tl.float32)
                                dy_t = dy_t * mw_c[None, :]
                            x_t = tl.load(
                                x_ptr + b_idx * sx_b + offs_t[:, None] * sx_t + h_idx * sx_h + offs_p[None, :] * sx_p + r_b * sx_r,
                                mask=mask_t[:, None] & mask_p[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            M_mat += tl.dot(dy_t, tl.trans(x_t), input_precision=DOT_PREC)
                        dCB = M_mat * M_trap
                        c0 = tl.load(
                            c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + (2 * offs_m[None, :]) * sc_n + r_c * sc_r,
                            mask=mask_t[:, None] & mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        c1 = tl.load(
                            c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + (2 * offs_m[None, :] + 1) * sc_n + r_c * sc_r,
                            mask=mask_t[:, None] & mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        cr0 = c0 * cs + c1 * sn
                        cr1 = -c0 * sn + c1 * cs
                        dbr0 += tl.dot(tl.trans(dCB), cr0, input_precision=DOT_PREC)
                        dbr1 += tl.dot(tl.trans(dCB), cr1, input_precision=DOT_PREC)

                    db0 = dbr0 * cs - dbr1 * sn
                    db1 = dbr0 * sn + dbr1 * cs
                    tl.store(
                        db_ptr + b_idx * sdb_b + offs_t[:, None] * sdb_t + h_idx * sdb_h + (2 * offs_m[None, :]) * sdb_n + r_b * sdb_r,
                        db0.to(db_ptr.dtype.element_ty),
                        mask=mask_t[:, None] & mask_m[None, :],
                    )
                    tl.store(
                        db_ptr + b_idx * sdb_b + offs_t[:, None] * sdb_t + h_idx * sdb_h + (2 * offs_m[None, :] + 1) * sdb_n + r_b * sdb_r,
                        db1.to(db_ptr.dtype.element_ty),
                        mask=mask_t[:, None] & mask_m[None, :],
                    )
                    dp_ptr = dphi_local_ptr + b_idx * sdphi_b + offs_t[:, None] * sdphi_t + h_idx * sdphi_h + offs_m[None, :] * sdphi_m
                    dp_prev = tl.load(dp_ptr, mask=mask_t[:, None] & mask_m[None, :], other=0.0)
                    tl.store(dp_ptr, dp_prev + (dbr0 * br1 - dbr1 * br0), mask=mask_t[:, None] & mask_m[None, :])
            else:
                for n_start in range(0, N, BN):
                    offs_n = n_start + tl.arange(0, BN)
                    mask_n = offs_n < N
                    bt = tl.load(
                        b_ptr + b_idx * sb_b + offs_t[:, None] * sb_t + h_idx * sb_h + offs_n[None, :] * sb_n + r_b * sb_r,
                        mask=mask_t[:, None] & mask_n[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    u_st = tl.zeros([BLOCK_C, BN], dtype=tl.float32)
                    for p_start in range(0, P, BP):
                        offs_p = p_start + tl.arange(0, BP)
                        mask_p = offs_p < P
                        x_t = tl.load(
                            x_ptr + b_idx * sx_b + offs_t[:, None] * sx_t + h_idx * sx_h + offs_p[None, :] * sx_p + r_b * sx_r,
                            mask=mask_t[:, None] & mask_p[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        dht = tl.load(
                            dstates_ptr + st_base + offs_p[:, None] * N + offs_n[None, :],
                            mask=mask_p[:, None] & mask_n[None, :],
                            other=0.0,
                        )
                        u_st += tl.dot(x_t, dht, input_precision=DOT_PREC)
                    u_sc = u_st * exp_to_end[:, None]
                    s_proj += tl.sum(bt * u_sc, axis=1)
                    db_acc = u_sc * w_off[:, None]
                    for r_c in range(R):
                        M_mat = tl.zeros([BLOCK_C, BLOCK_C], dtype=tl.float32)
                        for p_start in range(0, P, BP):
                            offs_p = p_start + tl.arange(0, BP)
                            mask_p = offs_p < P
                            dy_t = tl.load(
                                dy_ptr + b_idx * sdy_b + offs_t[:, None] * sdy_t + h_idx * sdy_h + offs_p[None, :] * sdy_p,
                                mask=mask_t[:, None] & mask_p[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            if HAS_MIMO:
                                mw_c = tl.load(mimo_ptr + h_idx * sm_h + offs_p * sm_p + r_c * sm_r, mask=mask_p, other=0.0).to(tl.float32)
                                dy_t = dy_t * mw_c[None, :]
                            x_t = tl.load(
                                x_ptr + b_idx * sx_b + offs_t[:, None] * sx_t + h_idx * sx_h + offs_p[None, :] * sx_p + r_b * sx_r,
                                mask=mask_t[:, None] & mask_p[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            M_mat += tl.dot(dy_t, tl.trans(x_t), input_precision=DOT_PREC)
                        dCB = M_mat * M_trap
                        ct = tl.load(
                            c_ptr + b_idx * sc_b + offs_t[:, None] * sc_t + h_idx * sc_h + offs_n[None, :] * sc_n + r_c * sc_r,
                            mask=mask_t[:, None] & mask_n[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        db_acc += tl.dot(tl.trans(dCB), ct, input_precision=DOT_PREC)
                    tl.store(
                        db_ptr + b_idx * sdb_b + offs_t[:, None] * sdb_t + h_idx * sdb_h + offs_n[None, :] * sdb_n + r_b * sdb_r,
                        db_acc.to(db_ptr.dtype.element_ty),
                        mask=mask_t[:, None] & mask_n[None, :],
                    )

        # Finalize d_gamma_diag, d_w_off, d_log_a
        d_gam_diag = tl.sum(tl.where(eq, Q_tot, 0.0), axis=1)
        E_strict = exp_diff_gt * Q_tot
        dw_off = tl.sum(E_strict, axis=0) + s_proj
        P_strict = E_strict * w_off[None, :]
        dg_intra = tl.sum(P_strict, axis=1) - tl.sum(P_strict, axis=0)
        dg_state_neg = w_off * s_proj
        dg = dg_inter + dg_intra - dg_state_neg

        if k < K - 1:
            dg_dec = tl.load(dg_decay_ptr + bh * K + k)
            dg_end = dg_dec + tl.sum(dg_state_neg, axis=0)
            dg = tl.where(offs_c == BLOCK_C - 1, dg + dg_end, dg)

        dg = tl.where(mask_t, dg, 0.0)
        d_log_a = tl.cumsum(dg, axis=0, reverse=True)

        out_off = b_idx * sdla_b + offs_t * sdla_t + h_idx * sdla_h
        tl.store(d_log_a_ptr + out_off, d_log_a, mask=mask_t)
        tl.store(d_gamma_diag_ptr + out_off, tl.where(mask_t, d_gam_diag, 0.0), mask=mask_t)
        tl.store(d_w_off_ptr + out_off, tl.where(mask_t, dw_off, 0.0), mask=mask_t)


def _mamba3_scan_reference_pytorch(
    x: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    log_a: torch.Tensor,
    gamma: torch.Tensor,
    b_prev_scale: torch.Tensor,
    dphi: Optional[torch.Tensor],
    D: torch.Tensor,
    mimo_out: Optional[torch.Tensor],
) -> torch.Tensor:
    """Differentiable pure-PyTorch Mamba-3 scan (used for double-backward fallback)."""
    B, T, H, P, _R = x.shape
    N = b.shape[3]
    calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(calc_dtype)
    bf = b.to(calc_dtype)
    cf = c.to(calc_dtype)
    alpha = torch.exp(log_a.to(calc_dtype))
    gam = gamma.to(calc_dtype)
    beta = b_prev_scale.to(calc_dtype) * alpha
    Df = D.to(calc_dtype)
    mf = mimo_out.to(calc_dtype) if mimo_out is not None else None
    rotary = dphi is not None
    if rotary:
        cs_all = torch.cos(dphi.to(calc_dtype))
        sn_all = torch.sin(dphi.to(calc_dtype))

    def _rot(h_t, cs, sn):
        hp = h_t.unflatten(-1, (-1, 2))
        h0, h1 = hp[..., 0], hp[..., 1]
        c_ = cs.unsqueeze(-2)
        s_ = sn.unsqueeze(-2)
        return torch.stack((h0 * c_ - h1 * s_, h0 * s_ + h1 * c_), dim=-1).flatten(-2)

    h = torch.zeros(B, H, P, N, device=x.device, dtype=calc_dtype)
    u_prev = torch.zeros(B, H, P, N, device=x.device, dtype=calc_dtype)
    ys = []
    for step in range(T):
        xt = xf[:, step]
        bt = bf[:, step]
        ct = cf[:, step]
        ut = torch.matmul(xt, bt.transpose(-1, -2))
        a_t = alpha[:, step, :, None, None]
        b_t = beta[:, step, :, None, None]
        g_t = gam[:, step, :, None, None]
        if rotary:
            cs = cs_all[:, step]
            sn = sn_all[:, step]
            h = a_t * _rot(h, cs, sn) + b_t * _rot(u_prev, cs, sn) + g_t * ut
        else:
            h = a_t * h + b_t * u_prev + g_t * ut
        u_prev = ut
        y_r = torch.matmul(h, ct) + xt * Df[None, :, None, None]
        yt = (y_r * mf[None]).sum(dim=-1) if mf is not None else y_r.squeeze(-1)
        ys.append(yt.to(x.dtype))
    return torch.stack(ys, dim=1)


@torch.library.custom_op("hndl_triton::mamba3_scan_fwd", mutates_args=())
def _mamba3_scan_fwd_op(
    x: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    log_a: torch.Tensor,
    gamma: torch.Tensor,
    b_prev_scale: torch.Tensor,
    dphi: Optional[torch.Tensor],
    D: torch.Tensor,
    mimo_out: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, P, R = x.shape
    N = b.shape[3]
    rotary = dphi is not None
    M_half = N // 2 if rotary else 0
    BLOCK_C = _choose_block_c(T, 64)
    K = (T + BLOCK_C - 1) // BLOCK_C
    BP = min(32, _next_pow2_min16(P))
    BN = min(32, _next_pow2_min16(M_half if rotary else N))
    dot_prec = "ieee" if x.dtype == torch.float32 else "tf32"

    g = torch.empty((B * H, K, BLOCK_C), device=x.device, dtype=torch.float32)
    g_last = torch.empty((B * H, K), device=x.device, dtype=torch.float32)
    w_off = torch.empty((B * H, K, BLOCK_C), device=x.device, dtype=torch.float32)
    states = torch.empty((B * H, K, P, N), device=x.device, dtype=torch.float32)
    y = torch.empty((B, T, H, P), device=x.device, dtype=x.dtype)

    if rotary:
        phi = torch.cumsum(dphi.to(torch.float32), dim=1).contiguous()
        sphi_b, sphi_t, sphi_h, sphi_m = phi.stride(0), phi.stride(1), phi.stride(2), phi.stride(3)
    else:
        phi = torch.empty((1,), device=x.device, dtype=torch.float32)
        sphi_b = sphi_t = sphi_h = sphi_m = 0

    _mamba3_chunk_prep_fwd_kernel[(B * H, K)](
        log_a,
        gamma,
        b_prev_scale,
        g,
        g_last,
        w_off,
        H,
        T,
        K,
        log_a.stride(0),
        log_a.stride(1),
        log_a.stride(2),
        gamma.stride(0),
        gamma.stride(1),
        gamma.stride(2),
        b_prev_scale.stride(0),
        b_prev_scale.stride(1),
        b_prev_scale.stride(2),
        BLOCK_C=BLOCK_C,
    )

    num_p = triton.cdiv(P, BP)
    num_n = triton.cdiv(M_half if rotary else N, BN)
    _mamba3_chunk_state_fwd_kernel[(B * H, K, num_p * num_n)](
        x,
        b,
        phi,
        g,
        g_last,
        w_off,
        states,
        H,
        T,
        K,
        P,
        N,
        M_half,
        R,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        x.stride(4),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        b.stride(3),
        b.stride(4),
        sphi_b,
        sphi_t,
        sphi_h,
        sphi_m,
        ROTARY=rotary,
        BLOCK_C=BLOCK_C,
        BP=BP,
        BN=BN,
        DOT_PREC=dot_prec,
        num_stages=2,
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

    has_mimo = mimo_out is not None
    mimo_arg = mimo_out.contiguous() if has_mimo else g_last
    sm_h = mimo_arg.stride(0) if has_mimo else 0
    sm_p = mimo_arg.stride(1) if has_mimo else 0
    sm_r = mimo_arg.stride(2) if has_mimo else 0

    _mamba3_chunk_scan_fwd_kernel[(B * H, K, num_p)](
        x,
        b,
        c,
        phi,
        g,
        gamma,
        w_off,
        states,
        D.contiguous(),
        mimo_arg,
        y,
        H,
        T,
        K,
        P,
        N,
        M_half,
        R,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        x.stride(4),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        b.stride(3),
        b.stride(4),
        c.stride(0),
        c.stride(1),
        c.stride(2),
        c.stride(3),
        c.stride(4),
        sphi_b,
        sphi_t,
        sphi_h,
        sphi_m,
        gamma.stride(0),
        gamma.stride(1),
        gamma.stride(2),
        sm_h,
        sm_p,
        sm_r,
        y.stride(0),
        y.stride(1),
        y.stride(2),
        y.stride(3),
        ROTARY=rotary,
        HAS_MIMO=has_mimo,
        BLOCK_C=BLOCK_C,
        BP=BP,
        BN=BN,
        DOT_PREC=dot_prec,
        num_stages=2,
        num_warps=4,
    )
    return y, g, g_last, w_off, states, phi


@_mamba3_scan_fwd_op.register_fake
def _mamba3_scan_fwd_fake(
    x: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    log_a: torch.Tensor,
    gamma: torch.Tensor,
    b_prev_scale: torch.Tensor,
    dphi: Optional[torch.Tensor],
    D: torch.Tensor,
    mimo_out: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, P, _R = x.shape
    N = b.shape[3]
    BLOCK_C = 16 if T <= 16 else (32 if T <= 32 else 64)
    K = (T + BLOCK_C - 1) // BLOCK_C
    phi = (
        torch.empty_like(dphi, dtype=torch.float32)
        if dphi is not None
        else torch.empty((1,), device=x.device, dtype=torch.float32)
    )
    return (
        torch.empty((B, T, H, P), device=x.device, dtype=x.dtype),
        torch.empty((B * H, K, BLOCK_C), device=x.device, dtype=torch.float32),
        torch.empty((B * H, K), device=x.device, dtype=torch.float32),
        torch.empty((B * H, K, BLOCK_C), device=x.device, dtype=torch.float32),
        torch.empty((B * H, K, P, N), device=x.device, dtype=torch.float32),
        phi,
    )


@torch.library.custom_op("hndl_triton::mamba3_scan_bwd", mutates_args=())
def _mamba3_scan_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    gamma: torch.Tensor,
    D: torch.Tensor,
    mimo_out: Optional[torch.Tensor],
    g: torch.Tensor,
    g_last: torch.Tensor,
    w_off: torch.Tensor,
    states: torch.Tensor,
    phi: torch.Tensor,
    rotary: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    B, T, H, P, R = x.shape
    N = b.shape[3]
    M_half = N // 2 if rotary else 0
    K = g.shape[1]
    BLOCK_C = g.shape[2]
    BP = min(32, _next_pow2_min16(P))
    BN = min(32, _next_pow2_min16(M_half if rotary else N))
    dot_prec = "ieee" if x.dtype == torch.float32 else "tf32"

    has_mimo = mimo_out is not None
    mimo_arg = mimo_out.contiguous() if has_mimo else g_last
    sm_h = mimo_arg.stride(0) if has_mimo else 0
    sm_p = mimo_arg.stride(1) if has_mimo else 0
    sm_r = mimo_arg.stride(2) if has_mimo else 0

    sphi_b = phi.stride(0) if rotary else 0
    sphi_t = phi.stride(1) if rotary else 0
    sphi_h = phi.stride(2) if rotary else 0
    sphi_m = phi.stride(3) if rotary else 0

    dstates = torch.empty((B * H, K, P, N), device=x.device, dtype=torch.float32)
    num_p = triton.cdiv(P, BP)
    num_n = triton.cdiv(M_half if rotary else N, BN)

    _mamba3_bwd_dh_out_kernel[(B * H, K, num_p * num_n)](
        dy,
        c,
        phi,
        g,
        mimo_arg,
        dstates,
        H,
        T,
        K,
        P,
        N,
        M_half,
        R,
        dy.stride(0),
        dy.stride(1),
        dy.stride(2),
        dy.stride(3),
        c.stride(0),
        c.stride(1),
        c.stride(2),
        c.stride(3),
        c.stride(4),
        sphi_b,
        sphi_t,
        sphi_h,
        sphi_m,
        sm_h,
        sm_p,
        sm_r,
        ROTARY=rotary,
        HAS_MIMO=has_mimo,
        BLOCK_C=BLOCK_C,
        BP=BP,
        BN=BN,
        DOT_PREC=dot_prec,
        num_stages=2,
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

    dx = torch.empty((B, T, H, P, R), device=x.device, dtype=x.dtype)
    dD_part = torch.empty((B * H, K, num_p), device=x.device, dtype=torch.float32)
    dmimo_part = (
        torch.empty((B * H, K, P, R), device=x.device, dtype=torch.float32)
        if has_mimo
        else torch.empty((1,), device=x.device, dtype=torch.float32)
    )

    _mamba3_bwd_dx_dd_dmimo_kernel[(B * H, K, num_p)](
        dy,
        x,
        b,
        c,
        phi,
        g,
        g_last,
        gamma,
        w_off,
        states,
        dstates,
        D.contiguous(),
        mimo_arg,
        dx,
        dD_part,
        dmimo_part,
        H,
        T,
        K,
        P,
        N,
        M_half,
        R,
        num_p,
        dy.stride(0),
        dy.stride(1),
        dy.stride(2),
        dy.stride(3),
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        x.stride(4),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        b.stride(3),
        b.stride(4),
        c.stride(0),
        c.stride(1),
        c.stride(2),
        c.stride(3),
        c.stride(4),
        sphi_b,
        sphi_t,
        sphi_h,
        sphi_m,
        gamma.stride(0),
        gamma.stride(1),
        gamma.stride(2),
        sm_h,
        sm_p,
        sm_r,
        dx.stride(0),
        dx.stride(1),
        dx.stride(2),
        dx.stride(3),
        dx.stride(4),
        ROTARY=rotary,
        HAS_MIMO=has_mimo,
        BLOCK_C=BLOCK_C,
        BP=BP,
        BN=BN,
        DOT_PREC=dot_prec,
        num_stages=2,
        num_warps=4,
    )

    db = torch.empty((B, T, H, N, R), device=b.device, dtype=b.dtype)
    dc = torch.empty((B, T, H, N, R), device=c.device, dtype=c.dtype)
    d_log_a = torch.empty((B, T, H), device=x.device, dtype=torch.float32)
    d_gamma_diag = torch.empty((B, T, H), device=x.device, dtype=torch.float32)
    d_w_off = torch.empty((B, T, H), device=x.device, dtype=torch.float32)
    if rotary:
        dphi_local = torch.empty((B, T, H, M_half), device=x.device, dtype=torch.float32)
        sdphi_b, sdphi_t, sdphi_h, sdphi_m = (
            dphi_local.stride(0),
            dphi_local.stride(1),
            dphi_local.stride(2),
            dphi_local.stride(3),
        )
    else:
        dphi_local = torch.empty((1,), device=x.device, dtype=torch.float32)
        sdphi_b = sdphi_t = sdphi_h = sdphi_m = 0

    _mamba3_bwd_db_dc_dg_dphi_kernel[(B * H, K)](
        dy,
        x,
        b,
        c,
        phi,
        g,
        g_last,
        gamma,
        w_off,
        states,
        dstates,
        dg_decay,
        mimo_arg,
        db,
        dc,
        d_log_a,
        d_gamma_diag,
        d_w_off,
        dphi_local,
        H,
        T,
        K,
        P,
        N,
        M_half,
        R,
        dy.stride(0),
        dy.stride(1),
        dy.stride(2),
        dy.stride(3),
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        x.stride(4),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        b.stride(3),
        b.stride(4),
        c.stride(0),
        c.stride(1),
        c.stride(2),
        c.stride(3),
        c.stride(4),
        sphi_b,
        sphi_t,
        sphi_h,
        sphi_m,
        gamma.stride(0),
        gamma.stride(1),
        gamma.stride(2),
        sm_h,
        sm_p,
        sm_r,
        db.stride(0),
        db.stride(1),
        db.stride(2),
        db.stride(3),
        db.stride(4),
        dc.stride(0),
        dc.stride(1),
        dc.stride(2),
        dc.stride(3),
        dc.stride(4),
        d_log_a.stride(0),
        d_log_a.stride(1),
        d_log_a.stride(2),
        sdphi_b,
        sdphi_t,
        sdphi_h,
        sdphi_m,
        ROTARY=rotary,
        HAS_MIMO=has_mimo,
        BLOCK_C=BLOCK_C,
        BP=BP,
        BN=BN,
        DOT_PREC=dot_prec,
        num_stages=2,
        num_warps=4,
    )

    d_gamma = d_gamma_diag + d_w_off
    d_b_prev = torch.cat((torch.zeros_like(d_w_off[:, :1]), d_w_off[:, :-1]), dim=1)
    if rotary:
        d_dphi = torch.flip(torch.cumsum(torch.flip(dphi_local, dims=(1,)), dim=1), dims=(1,))
    else:
        d_dphi = torch.empty((0,), device=x.device, dtype=torch.float32)

    dD = dD_part.view(B, H, K, num_p).sum(dim=(0, 2, 3)).to(D.dtype)
    if has_mimo:
        d_mimo = dmimo_part.view(B, H, K, P, R).sum(dim=(0, 2)).to(mimo_out.dtype)
    else:
        d_mimo = torch.empty((0,), device=x.device, dtype=torch.float32)

    return dx, db, dc, d_log_a, d_gamma, d_b_prev, d_dphi, dD, d_mimo


@_mamba3_scan_bwd_op.register_fake
def _mamba3_scan_bwd_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    gamma: torch.Tensor,
    D: torch.Tensor,
    mimo_out: Optional[torch.Tensor],
    g: torch.Tensor,
    g_last: torch.Tensor,
    w_off: torch.Tensor,
    states: torch.Tensor,
    phi: torch.Tensor,
    rotary: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    B, T, H, P, R = x.shape
    N = b.shape[3]
    d_dphi = (
        torch.empty((B, T, H, N // 2), device=x.device, dtype=torch.float32)
        if rotary
        else torch.empty((0,), device=x.device, dtype=torch.float32)
    )
    d_mimo = (
        torch.empty_like(mimo_out)
        if mimo_out is not None
        else torch.empty((0,), device=x.device, dtype=torch.float32)
    )
    return (
        torch.empty((B, T, H, P, R), device=x.device, dtype=x.dtype),
        torch.empty((B, T, H, N, R), device=b.device, dtype=b.dtype),
        torch.empty((B, T, H, N, R), device=c.device, dtype=c.dtype),
        torch.empty((B, T, H), device=x.device, dtype=torch.float32),
        torch.empty((B, T, H), device=x.device, dtype=torch.float32),
        torch.empty((B, T, H), device=x.device, dtype=torch.float32),
        d_dphi,
        torch.empty_like(D),
        d_mimo,
    )


def _mamba3_scan_setup_context(ctx, inputs, output):
    x, b, c, log_a, gamma, b_prev_scale, dphi, D, mimo_out = inputs
    _y, g, g_last, w_off, states, phi = output
    ctx.rotary = dphi is not None
    ctx.has_mimo = mimo_out is not None
    ctx.log_a_dtype = log_a.dtype
    ctx.gamma_dtype = gamma.dtype
    ctx.b_prev_dtype = b_prev_scale.dtype
    ctx.dphi_dtype = dphi.dtype if dphi is not None else torch.float32
    ctx.save_for_backward(x, b, c, log_a, gamma, b_prev_scale, dphi, D, mimo_out, g, g_last, w_off, states, phi)


def _mamba3_scan_backward(ctx, dy, _dg, _dg_last, _dw_off, _dstates, _dphi_saved):
    (
        x,
        b,
        c,
        log_a,
        gamma,
        b_prev_scale,
        dphi,
        D,
        mimo_out,
        g,
        g_last,
        w_off,
        states,
        phi,
    ) = ctx.saved_tensors
    if not torch.compiler.is_compiling() and torch.is_grad_enabled():
        with torch.enable_grad():
            y_ref = _mamba3_scan_reference_pytorch(x, b, c, log_a, gamma, b_prev_scale, dphi, D, mimo_out)
            all_in = (x, b, c, log_a, gamma, b_prev_scale, dphi, D, mimo_out)
            req = [t for t in all_in if t is not None and t.requires_grad]
            grads = torch.autograd.grad(y_ref, req, dy, create_graph=True, allow_unused=True)
            it = iter(grads)
            return tuple(next(it) if (t is not None and t.requires_grad) else None for t in all_in)
    dx, db, dc, d_log_a, d_gamma, d_b_prev, d_dphi, dD, d_mimo = _mamba3_scan_bwd_op(
        dy,
        x,
        b,
        c,
        gamma,
        D,
        mimo_out,
        g,
        g_last,
        w_off,
        states,
        phi,
        ctx.rotary,
    )
    return (
        dx,
        db,
        dc,
        d_log_a.to(ctx.log_a_dtype),
        d_gamma.to(ctx.gamma_dtype),
        d_b_prev.to(ctx.b_prev_dtype),
        d_dphi.to(ctx.dphi_dtype) if ctx.rotary else None,
        dD,
        d_mimo if ctx.has_mimo else None,
    )


_mamba3_scan_fwd_op.register_autograd(_mamba3_scan_backward, setup_context=_mamba3_scan_setup_context)


def mamba3_triton_scan(
    x: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    log_a: torch.Tensor,
    gamma: torch.Tensor,
    b_prev_scale: torch.Tensor,
    dphi: Optional[torch.Tensor],
    D: torch.Tensor,
    mimo_out: Optional[torch.Tensor],
) -> torch.Tensor:
    """Run the fused Triton Mamba-3 trapezoidal rotational MIMO scan."""
    y, *_ = _mamba3_scan_fwd_op(x, b, c, log_a, gamma, b_prev_scale, dphi, D, mimo_out)
    return y


def try_mamba3_scan(
    owner: Optional[torch.nn.Module],
    x_h: torch.Tensor,
    b_h: torch.Tensor,
    c_h: torch.Tensor,
    log_a: torch.Tensor,
    gamma: torch.Tensor,
    b_prev_scale: torch.Tensor,
    dphi: Optional[torch.Tensor],
    D_calc: torch.Tensor,
    mimo_out: Optional[torch.Tensor],
    *,
    has_cache: bool,
) -> Optional[torch.Tensor]:
    B, T, _H, _P, R = x_h.shape
    supported = R <= 16
    if not should_use_triton_scan(
        owner,
        (x_h, b_h, c_h, log_a, gamma, b_prev_scale, dphi, D_calc, mimo_out),
        seq_len=T,
        batch_size=B,
        has_cache=has_cache,
        supported_dims=supported,
        unsupported_reason=f"mimo_rank={R} exceeds Triton scan limit",
    ):
        return None
    return mamba3_triton_scan(x_h, b_h, c_h, log_a, gamma, b_prev_scale, dphi, D_calc, mimo_out)


