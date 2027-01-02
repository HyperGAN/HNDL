"""Zero-sync fused Triton grouped MoE kernels with full training autograd.

Provides ``torch.library.custom_op`` + ``register_fake`` + ``register_autograd``
implementations for:

- ``hndl::moe_routing_meta``: GPU-resident expert offsets, inverse permutation,
  and int32 sort order in a single launch (zero host syncs).
- ``hndl::moe_permute``: Fused token gather + optional pre-FFN router weighting
  with contention-free, atomic-free inverse-map backward (and exact ``d_weights``).
- ``hndl::moe_unpermute``: Fused post-FFN router weighting + atomic-free scatter-add
  + ``routed_scaling_factor`` with fused single-pass ``(dy, d_weights)`` backward.
- ``hndl::moe_grouped_gemm``: Zero-sync persistent Triton grouped GEMM with fused
  bias epilogue and fused ``(dW, dBias)`` backward (plus native SM90+ ``_grouped_mm``
  fast path for eligible bias-free bf16 projections).
- ``hndl::moe_grouped_gate_up``: Dual-pointer persistent Triton grouped GEMM over
  separate ``(w_gate, w_up)`` weights without ``torch.cat`` copies, fused ``dX``
  accumulation across gate+up, and single-launch ``(dW_gate, dW_up, dB_gate, dB_up)``.
- ``hndl::moe_fused_swiglu``: Fused ``silu(gate) * up`` over ``[M, 2*H]`` with
  register-recomputed backward that avoids saving ``silu(gate)``.
"""

from __future__ import annotations

import sys
from typing import Optional

import torch
import torch.autograd.forward_ad as fwAD
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - optional when triton unavailable
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

_functorch_active = getattr(torch._C, "_are_functorch_transforms_active", lambda: False)
_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)

# Cache SM count and compute capability per CUDA device index to avoid repeated
# cudaGetDeviceProperties calls on hot paths.
_DEVICE_INFO_CACHE: dict[int, tuple[int, int, int]] = {}


def _device_info(device: torch.device) -> tuple[int, int, int]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    info = _DEVICE_INFO_CACHE.get(idx)
    if info is None:
        props = torch.cuda.get_device_properties(idx)
        info = (int(props.multi_processor_count), int(props.major), int(props.minor))
        _DEVICE_INFO_CACHE[idx] = info
    return info


def _dot_precision(dtype: torch.dtype) -> str:
    if dtype == torch.float32 and not torch.backends.cuda.matmul.allow_tf32:
        return "ieee"
    return "tf32" if dtype == torch.float32 else "ieee"


def _can_use_native_grouped_mm(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]) -> bool:
    """Native CUTLASS ``torch._grouped_mm`` is zero-sync on SM90+ for aligned bf16."""
    if bias is not None or x.dtype != torch.bfloat16 or not hasattr(torch, "_grouped_mm"):
        return False
    _, major, _ = _device_info(x.device)
    if major < 9:
        return False
    k = x.shape[1]
    n = weight.shape[1]
    return (k % 8 == 0) and (n % 8 == 0)


def can_use_triton_moe(device: torch.device, compute_dtype: torch.dtype) -> bool:
    """Return True when the zero-sync Triton MoE engine is eligible."""
    if not _TRITON_AVAILABLE or device.type != "cuda" or compute_dtype not in _SUPPORTED_DTYPES:
        return False
    if _functorch_active():
        return False
    if not torch.compiler.is_compiling():
        if getattr(fwAD, "_current_level", -1) >= 0:
            return False
        hndl_torch = sys.modules.get("hndl.torch")
        if hndl_torch is not None and getattr(hndl_torch, "_GRAD_MATH_SDPA_DEPTH", 0):
            if hndl_torch._is_grad_math_sdpa():
                return False
    return True


def _select_fwd_tiles(m_total: int, num_experts: int, n: int, k: int, dtype: torch.dtype) -> tuple[int, int, int, int, int, int]:
    """Select (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages, sm_mult)."""
    if n <= 32:
        block_n = 32
    elif n <= 64:
        block_n = 64
    else:
        block_n = 128
    block_m = 64
    block_k = 32
    num_warps = 4
    num_stages = 3
    sm_mult = 2
    if dtype in (torch.bfloat16, torch.float16) and k >= 512 and n >= 512 and m_total >= 2048:
        sm_mult = 2
    return block_m, block_n, block_k, num_warps, num_stages, sm_mult


def _select_dw_tiles(m_total: int, num_experts: int, n: int, k: int, dtype: torch.dtype) -> tuple[int, int, int, int, int]:
    """Select (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages) for dW GEMM."""
    avg_m = m_total // max(1, num_experts)
    block_n = 32 if n <= 32 else 64
    block_k = 32 if k <= 32 else 64
    block_m = 32 if (avg_m <= 32 or dtype == torch.float32) else 64
    return block_m, block_n, block_k, 4, 3


def _align_1d(t: torch.Tensor) -> torch.Tensor:
    return t if t.is_contiguous() else t.contiguous()


# ==============================================================================
# Triton Kernels
# ==============================================================================

if _TRITON_AVAILABLE:

    @triton.jit
    def _moe_routing_meta_kernel(
        sorted_ids_ptr,
        sort_order_ptr,
        offsets_ptr,
        inv_order_ptr,
        sort_order_i32_ptr,
        M,
        num_experts,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        base = pid * BLOCK

        # Build int32 sort_order and bijection inverse inv_order[sort_order[r]] = r.
        if base < M:
            offs_r = base + tl.arange(0, BLOCK)
            mask_r = offs_r < M
            ord_val = tl.load(sort_order_ptr + offs_r, mask=mask_r, other=0).to(tl.int32)
            tl.store(sort_order_i32_ptr + offs_r, ord_val, mask=mask_r)
            tl.store(inv_order_ptr + ord_val, offs_r.to(tl.int32), mask=mask_r)

        # Build cumulative end offsets[e] = upper_bound(sorted_ids, e) via exact
        # fixed-step vectorized binary search (floor(log2(M)) + 1 iterations).
        if base < num_experts:
            offs_e = base + tl.arange(0, BLOCK)
            mask_e = offs_e < num_experts
            lo = tl.zeros((BLOCK,), dtype=tl.int32)
            hi = tl.full((BLOCK,), M, dtype=tl.int32)
            rem = M
            while rem > 0:
                mid = (lo + hi) >> 1
                safe_mid = tl.minimum(mid, M - 1)
                val = tl.load(sorted_ids_ptr + safe_mid, mask=(mid < M) & mask_e, other=num_experts)
                active = lo < hi
                go_right = val <= offs_e
                lo = tl.where(active & go_right, mid + 1, lo)
                hi = tl.where(active & (~go_right), mid, hi)
                rem = rem >> 1
            tl.store(offsets_ptr + offs_e, lo, mask=mask_e)

    @triton.jit
    def _moe_permute_fwd_kernel(
        x_ptr,
        sort_order_ptr,
        w_ptr,
        y_ptr,
        D,
        stride_xn,
        stride_xd,
        stride_ym,
        stride_yd,
        top_k,
        HAS_WEIGHTS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        r = tl.program_id(0)
        d_blk = tl.program_id(1)
        m = tl.load(sort_order_ptr + r)
        tok = m // top_k
        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        val = tl.load(x_ptr + tok * stride_xn + offs_d * stride_xd, mask=mask_d, other=0.0)
        if HAS_WEIGHTS:
            w = tl.load(w_ptr + m).to(val.dtype)
            val = (val.to(tl.float32) * w.to(tl.float32)).to(y_ptr.dtype.element_ty)
        else:
            val = val.to(y_ptr.dtype.element_ty)
        tl.store(y_ptr + r * stride_ym + offs_d * stride_yd, val, mask=mask_d)

    @triton.jit
    def _moe_permute_bwd_dx_kernel(
        dy_ptr,
        inv_order_ptr,
        w_ptr,
        dx_ptr,
        D,
        stride_dym,
        stride_dyd,
        stride_dxn,
        stride_dxd,
        top_k,
        HAS_WEIGHTS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        tok = tl.program_id(0)
        d_blk = tl.program_id(1)
        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        base_m = tok * top_k
        for k in range(top_k):
            m = base_m + k
            r = tl.load(inv_order_ptr + m)
            dy = tl.load(dy_ptr + r * stride_dym + offs_d * stride_dyd, mask=mask_d, other=0.0).to(tl.float32)
            if HAS_WEIGHTS:
                w = tl.load(w_ptr + m).to(dy_ptr.dtype.element_ty).to(tl.float32)
                acc += dy * w
            else:
                acc += dy
        tl.store(dx_ptr + tok * stride_dxn + offs_d * stride_dxd, acc.to(dx_ptr.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _moe_permute_bwd_dw_kernel(
        dy_ptr,
        x_ptr,
        sort_order_ptr,
        dw_ptr,
        D,
        stride_dym,
        stride_dyd,
        stride_xn,
        stride_xd,
        top_k,
        BLOCK_D: tl.constexpr,
    ):
        r = tl.program_id(0)
        m = tl.load(sort_order_ptr + r)
        tok = m // top_k
        acc = 0.0
        for d_start in range(0, D, BLOCK_D):
            offs_d = d_start + tl.arange(0, BLOCK_D)
            mask_d = offs_d < D
            dy = tl.load(dy_ptr + r * stride_dym + offs_d * stride_dyd, mask=mask_d, other=0.0).to(tl.float32)
            xv = tl.load(x_ptr + tok * stride_xn + offs_d * stride_xd, mask=mask_d, other=0.0).to(tl.float32)
            acc += tl.sum(dy * xv, axis=0)
        tl.store(dw_ptr + m, acc.to(dw_ptr.dtype.element_ty))

    @triton.jit
    def _moe_unpermute_fwd_kernel(
        y_ptr,
        inv_order_ptr,
        w_ptr,
        out_ptr,
        D,
        stride_ym,
        stride_yd,
        stride_on,
        stride_od,
        top_k,
        scale_factor,
        HAS_WEIGHTS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        tok = tl.program_id(0)
        d_blk = tl.program_id(1)
        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        base_m = tok * top_k
        for k in range(top_k):
            m = base_m + k
            r = tl.load(inv_order_ptr + m)
            yv = tl.load(y_ptr + r * stride_ym + offs_d * stride_yd, mask=mask_d, other=0.0).to(tl.float32)
            if HAS_WEIGHTS:
                w = tl.load(w_ptr + m).to(y_ptr.dtype.element_ty).to(tl.float32)
                acc += yv * w
            else:
                acc += yv
        acc = acc * scale_factor
        tl.store(out_ptr + tok * stride_on + offs_d * stride_od, acc.to(out_ptr.dtype.element_ty), mask=mask_d)

    @triton.jit
    def _moe_unpermute_bwd_kernel(
        dout_ptr,
        y_ptr,
        sort_order_ptr,
        w_ptr,
        dy_ptr,
        dw_ptr,
        D,
        stride_don,
        stride_dod,
        stride_ym,
        stride_yd,
        stride_dym,
        stride_dyd,
        top_k,
        scale_factor,
        HAS_WEIGHTS: tl.constexpr,
        COMPUTE_DY: tl.constexpr,
        COMPUTE_DW: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        r = tl.program_id(0)
        m = tl.load(sort_order_ptr + r)
        tok = m // top_k
        if HAS_WEIGHTS:
            w_val = tl.load(w_ptr + m).to(y_ptr.dtype.element_ty).to(tl.float32)
            row_scale = w_val * scale_factor
        else:
            row_scale = scale_factor

        dw_acc = 0.0
        for d_start in range(0, D, BLOCK_D):
            offs_d = d_start + tl.arange(0, BLOCK_D)
            mask_d = offs_d < D
            go = tl.load(dout_ptr + tok * stride_don + offs_d * stride_dod, mask=mask_d, other=0.0).to(tl.float32)
            if COMPUTE_DY:
                tl.store(
                    dy_ptr + r * stride_dym + offs_d * stride_dyd,
                    (go * row_scale).to(dy_ptr.dtype.element_ty),
                    mask=mask_d,
                )
            if COMPUTE_DW:
                yv = tl.load(y_ptr + r * stride_ym + offs_d * stride_yd, mask=mask_d, other=0.0).to(tl.float32)
                dw_acc += tl.sum(go * yv, axis=0)
        if COMPUTE_DW:
            tl.store(dw_ptr + m, (dw_acc * scale_factor).to(dw_ptr.dtype.element_ty))

    @triton.jit
    def _moe_unpermute_bwd_dy_only_kernel(
        dout_ptr,
        sort_order_ptr,
        w_ptr,
        dy_ptr,
        D,
        stride_don,
        stride_dod,
        stride_dym,
        stride_dyd,
        top_k,
        scale_factor,
        HAS_WEIGHTS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        r = tl.program_id(0)
        d_blk = tl.program_id(1)
        m = tl.load(sort_order_ptr + r)
        tok = m // top_k
        if HAS_WEIGHTS:
            w_val = tl.load(w_ptr + m).to(dy_ptr.dtype.element_ty).to(tl.float32)
            row_scale = w_val * scale_factor
        else:
            row_scale = scale_factor
        offs_d = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        go = tl.load(dout_ptr + tok * stride_don + offs_d * stride_dod, mask=mask_d, other=0.0).to(tl.float32)
        tl.store(
            dy_ptr + r * stride_dym + offs_d * stride_dyd,
            (go * row_scale).to(dy_ptr.dtype.element_ty),
            mask=mask_d,
        )

    @triton.jit
    def _moe_fused_swiglu_fwd_kernel(
        gu_ptr,
        out_ptr,
        H,
        stride_gum,
        stride_guh,
        stride_om,
        stride_oh,
        BLOCK_H: tl.constexpr,
    ):
        r = tl.program_id(0)
        h_blk = tl.program_id(1)
        offs_h = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        row_ptr = gu_ptr + r * stride_gum
        gate = tl.load(row_ptr + offs_h * stride_guh, mask=mask_h, other=0.0).to(tl.float32)
        up = tl.load(row_ptr + (H + offs_h) * stride_guh, mask=mask_h, other=0.0).to(tl.float32)
        silu_g = gate * tl.sigmoid(gate)
        out = (silu_g * up).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + r * stride_om + offs_h * stride_oh, out, mask=mask_h)

    @triton.jit
    def _moe_fused_swiglu_bwd_kernel(
        dout_ptr,
        gu_ptr,
        dgu_ptr,
        H,
        stride_dom,
        stride_doh,
        stride_gum,
        stride_guh,
        stride_dgum,
        stride_dguh,
        BLOCK_H: tl.constexpr,
    ):
        r = tl.program_id(0)
        h_blk = tl.program_id(1)
        offs_h = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        row_gu = gu_ptr + r * stride_gum
        row_dgu = dgu_ptr + r * stride_dgum
        go = tl.load(dout_ptr + r * stride_dom + offs_h * stride_doh, mask=mask_h, other=0.0).to(tl.float32)
        gate = tl.load(row_gu + offs_h * stride_guh, mask=mask_h, other=0.0).to(tl.float32)
        up = tl.load(row_gu + (H + offs_h) * stride_guh, mask=mask_h, other=0.0).to(tl.float32)
        sig = tl.sigmoid(gate)
        silu_g = gate * sig
        d_up = go * silu_g
        d_gate = go * up * (sig * (1.0 + gate * (1.0 - sig)))
        tl.store(row_dgu + offs_h * stride_dguh, d_gate.to(dgu_ptr.dtype.element_ty), mask=mask_h)
        tl.store(row_dgu + (H + offs_h) * stride_dguh, d_up.to(dgu_ptr.dtype.element_ty), mask=mask_h)

    @triton.jit
    def _grouped_gemm_fwd_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        y_ptr,
        offs_ptr,
        num_experts,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_we,
        stride_wn,
        stride_wk,
        stride_be,
        stride_bn,
        stride_ym,
        stride_yn,
        HAS_BIAS: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        num_n_tiles = tl.cdiv(N, BLOCK_N)
        tile_idx = pid
        tile_offset = 0
        prev_end = 0

        for e in range(num_experts):
            end_m = tl.load(offs_ptr + e)
            m_e = end_m - prev_end
            num_m_tiles = tl.cdiv(m_e, BLOCK_M)
            num_e_tiles = num_m_tiles * num_n_tiles

            while tile_idx >= tile_offset and tile_idx < tile_offset + num_e_tiles:
                local_tile = tile_idx - tile_offset
                num_pid_in_group = GROUP_SIZE_M * num_n_tiles
                group_id = local_tile // num_pid_in_group
                first_pid_m = group_id * GROUP_SIZE_M
                group_size_m = tl.minimum(num_m_tiles - first_pid_m, GROUP_SIZE_M)
                pid_m = first_pid_m + ((local_tile % num_pid_in_group) % group_size_m)
                pid_n = (local_tile % num_pid_in_group) // group_size_m

                offs_m = prev_end + pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
                mask_m = offs_m < end_m
                mask_n = offs_n < N

                acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                for k in range(0, K, BLOCK_K):
                    offs_k = k + tl.arange(0, BLOCK_K)
                    mask_k = offs_k < K
                    a = tl.load(
                        x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                        mask=mask_m[:, None] & mask_k[None, :],
                        other=0.0,
                    )
                    b = tl.load(
                        w_ptr + e * stride_we + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk,
                        mask=mask_k[:, None] & mask_n[None, :],
                        other=0.0,
                    )
                    acc = tl.dot(a, b, acc, input_precision=INPUT_PRECISION)

                if HAS_BIAS:
                    bias = tl.load(b_ptr + e * stride_be + offs_n * stride_bn, mask=mask_n, other=0.0)
                    acc += bias[None, :].to(tl.float32)

                tl.store(
                    y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :] * stride_yn,
                    acc.to(y_ptr.dtype.element_ty),
                    mask=mask_m[:, None] & mask_n[None, :],
                )
                tile_idx += num_progs

            tile_offset += num_e_tiles
            prev_end = end_m

    @triton.jit
    def _grouped_gemm_dw_kernel(
        dy_ptr,
        x_ptr,
        dw_ptr,
        db_ptr,
        offs_ptr,
        N,
        K,
        stride_dym,
        stride_dyn,
        stride_xm,
        stride_xk,
        stride_dwe,
        stride_dwn,
        stride_dwk,
        stride_dbe,
        stride_dbn,
        COMPUTE_DB: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        e = tl.program_id(2)

        start_m = 0 if e == 0 else tl.load(offs_ptr + e - 1)
        end_m = tl.load(offs_ptr + e)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_n = offs_n < N
        mask_k = offs_k < K

        acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
        db_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        m = start_m
        while m < end_m:
            offs_m = m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < end_m
            dy = tl.load(
                dy_ptr + offs_m[None, :] * stride_dym + offs_n[:, None] * stride_dyn,
                mask=mask_n[:, None] & mask_m[None, :],
                other=0.0,
            )
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            acc = tl.dot(dy, x, acc, input_precision=INPUT_PRECISION)
            if COMPUTE_DB:
                if pid_k == 0:
                    db_acc += tl.sum(dy.to(tl.float32), axis=1)
            m += BLOCK_M

        tl.store(
            dw_ptr + e * stride_dwe + offs_n[:, None] * stride_dwn + offs_k[None, :] * stride_dwk,
            acc.to(dw_ptr.dtype.element_ty),
            mask=mask_n[:, None] & mask_k[None, :],
        )
        if COMPUTE_DB:
            if pid_k == 0:
                tl.store(
                    db_ptr + e * stride_dbe + offs_n * stride_dbn,
                    db_acc.to(db_ptr.dtype.element_ty),
                    mask=mask_n,
                )

    @triton.jit
    def _grouped_bias_grad_kernel(
        dy_ptr,
        db_ptr,
        offs_ptr,
        N,
        col_offset,
        stride_dym,
        stride_dyn,
        stride_dbe,
        stride_dbn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        e = tl.program_id(1)
        start_m = 0 if e == 0 else tl.load(offs_ptr + e - 1)
        end_m = tl.load(offs_ptr + e)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        m = start_m
        while m < end_m:
            offs_m = m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < end_m
            dy = tl.load(
                dy_ptr + offs_m[:, None] * stride_dym + (col_offset + offs_n[None, :]) * stride_dyn,
                mask=mask_m[:, None] & mask_n[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(dy, axis=0)
            m += BLOCK_M
        tl.store(db_ptr + e * stride_dbe + offs_n * stride_dbn, acc.to(db_ptr.dtype.element_ty), mask=mask_n)

    @triton.jit
    def _grouped_gate_up_fwd_kernel(
        x_ptr,
        wg_ptr,
        wu_ptr,
        bg_ptr,
        bu_ptr,
        gu_ptr,
        offs_ptr,
        num_experts,
        H,
        K,
        stride_xm,
        stride_xk,
        stride_wge,
        stride_wgn,
        stride_wgk,
        stride_wue,
        stride_wun,
        stride_wuk,
        stride_bge,
        stride_bgn,
        stride_bue,
        stride_bun,
        stride_gum,
        stride_gun,
        HAS_BIAS: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        num_n_half = tl.cdiv(H, BLOCK_N)
        num_n_tiles = 2 * num_n_half
        tile_idx = pid
        tile_offset = 0
        prev_end = 0

        for e in range(num_experts):
            end_m = tl.load(offs_ptr + e)
            m_e = end_m - prev_end
            num_m_tiles = tl.cdiv(m_e, BLOCK_M)
            num_e_tiles = num_m_tiles * num_n_tiles

            while tile_idx >= tile_offset and tile_idx < tile_offset + num_e_tiles:
                local_tile = tile_idx - tile_offset
                num_pid_in_group = GROUP_SIZE_M * num_n_tiles
                group_id = local_tile // num_pid_in_group
                first_pid_m = group_id * GROUP_SIZE_M
                group_size_m = tl.minimum(num_m_tiles - first_pid_m, GROUP_SIZE_M)
                pid_m = first_pid_m + ((local_tile % num_pid_in_group) % group_size_m)
                pid_n = (local_tile % num_pid_in_group) // group_size_m

                is_up = pid_n >= num_n_half
                n_tile = pid_n - num_n_half if is_up else pid_n
                out_col_off = H if is_up else 0

                offs_m = prev_end + pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                offs_n = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
                mask_m = offs_m < end_m
                mask_n = offs_n < H

                acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                if is_up:
                    w_base = wu_ptr + e * stride_wue
                    wsn = stride_wun
                    wsk = stride_wuk
                else:
                    w_base = wg_ptr + e * stride_wge
                    wsn = stride_wgn
                    wsk = stride_wgk

                for k in range(0, K, BLOCK_K):
                    offs_k = k + tl.arange(0, BLOCK_K)
                    mask_k = offs_k < K
                    a = tl.load(
                        x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                        mask=mask_m[:, None] & mask_k[None, :],
                        other=0.0,
                    )
                    b = tl.load(
                        w_base + offs_n[None, :] * wsn + offs_k[:, None] * wsk,
                        mask=mask_k[:, None] & mask_n[None, :],
                        other=0.0,
                    )
                    acc = tl.dot(a, b, acc, input_precision=INPUT_PRECISION)

                if HAS_BIAS:
                    if is_up:
                        bias = tl.load(bu_ptr + e * stride_bue + offs_n * stride_bun, mask=mask_n, other=0.0)
                    else:
                        bias = tl.load(bg_ptr + e * stride_bge + offs_n * stride_bgn, mask=mask_n, other=0.0)
                    acc += bias[None, :].to(tl.float32)

                tl.store(
                    gu_ptr + offs_m[:, None] * stride_gum + (out_col_off + offs_n[None, :]) * stride_gun,
                    acc.to(gu_ptr.dtype.element_ty),
                    mask=mask_m[:, None] & mask_n[None, :],
                )
                tile_idx += num_progs

            tile_offset += num_e_tiles
            prev_end = end_m

    @triton.jit
    def _grouped_gate_up_dx_kernel(
        dgu_ptr,
        wg_ptr,
        wu_ptr,
        dx_ptr,
        offs_ptr,
        num_experts,
        D,
        H,
        stride_dgum,
        stride_dguh,
        stride_wge,
        stride_wgh,
        stride_wgd,
        stride_wue,
        stride_wuh,
        stride_wud,
        stride_dxm,
        stride_dxd,
        INPUT_PRECISION: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
    ):
        """Fused ``dX = d_gate @ W_gate + d_up @ W_up`` in one persistent launch."""
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        num_n_tiles = tl.cdiv(D, BLOCK_N)
        tile_idx = pid
        tile_offset = 0
        prev_end = 0

        for e in range(num_experts):
            end_m = tl.load(offs_ptr + e)
            m_e = end_m - prev_end
            num_m_tiles = tl.cdiv(m_e, BLOCK_M)
            num_e_tiles = num_m_tiles * num_n_tiles

            while tile_idx >= tile_offset and tile_idx < tile_offset + num_e_tiles:
                local_tile = tile_idx - tile_offset
                num_pid_in_group = GROUP_SIZE_M * num_n_tiles
                group_id = local_tile // num_pid_in_group
                first_pid_m = group_id * GROUP_SIZE_M
                group_size_m = tl.minimum(num_m_tiles - first_pid_m, GROUP_SIZE_M)
                pid_m = first_pid_m + ((local_tile % num_pid_in_group) % group_size_m)
                pid_n = (local_tile % num_pid_in_group) // group_size_m

                offs_m = prev_end + pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                offs_d = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
                mask_m = offs_m < end_m
                mask_d = offs_d < D

                acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

                # Accumulate d_gate @ W_gate
                wg_e = wg_ptr + e * stride_wge
                for h in range(0, H, BLOCK_K):
                    offs_h = h + tl.arange(0, BLOCK_K)
                    mask_h = offs_h < H
                    dg = tl.load(
                        dgu_ptr + offs_m[:, None] * stride_dgum + offs_h[None, :] * stride_dguh,
                        mask=mask_m[:, None] & mask_h[None, :],
                        other=0.0,
                    )
                    wg = tl.load(
                        wg_e + offs_h[:, None] * stride_wgh + offs_d[None, :] * stride_wgd,
                        mask=mask_h[:, None] & mask_d[None, :],
                        other=0.0,
                    )
                    acc = tl.dot(dg, wg, acc, input_precision=INPUT_PRECISION)

                # Accumulate d_up @ W_up into the same fp32 accumulator
                wu_e = wu_ptr + e * stride_wue
                for h in range(0, H, BLOCK_K):
                    offs_h = h + tl.arange(0, BLOCK_K)
                    mask_h = offs_h < H
                    du = tl.load(
                        dgu_ptr + offs_m[:, None] * stride_dgum + (H + offs_h[None, :]) * stride_dguh,
                        mask=mask_m[:, None] & mask_h[None, :],
                        other=0.0,
                    )
                    wu = tl.load(
                        wu_e + offs_h[:, None] * stride_wuh + offs_d[None, :] * stride_wud,
                        mask=mask_h[:, None] & mask_d[None, :],
                        other=0.0,
                    )
                    acc = tl.dot(du, wu, acc, input_precision=INPUT_PRECISION)

                tl.store(
                    dx_ptr + offs_m[:, None] * stride_dxm + offs_d[None, :] * stride_dxd,
                    acc.to(dx_ptr.dtype.element_ty),
                    mask=mask_m[:, None] & mask_d[None, :],
                )
                tile_idx += num_progs

            tile_offset += num_e_tiles
            prev_end = end_m

    @triton.jit
    def _grouped_gate_up_dw_kernel(
        dgu_ptr,
        x_ptr,
        dwg_ptr,
        dwu_ptr,
        dbg_ptr,
        dbu_ptr,
        offs_ptr,
        H,
        D,
        stride_dgum,
        stride_dguh,
        stride_xm,
        stride_xd,
        stride_dwge,
        stride_dwgh,
        stride_dwgd,
        stride_dwue,
        stride_dwuh,
        stride_dwud,
        stride_dbge,
        stride_dbgh,
        stride_dbue,
        stride_dbuh,
        COMPUTE_DWG: tl.constexpr,
        COMPUTE_DWU: tl.constexpr,
        COMPUTE_DBG: tl.constexpr,
        COMPUTE_DBU: tl.constexpr,
        INPUT_PRECISION: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        e = tl.program_id(2)

        num_n_half = tl.cdiv(H, BLOCK_N)
        is_up = pid_n >= num_n_half
        if is_up:
            if not COMPUTE_DWU and not (COMPUTE_DBU and pid_k == 0):
                return
            n_tile = pid_n - num_n_half
            col_off = H
        else:
            if not COMPUTE_DWG and not (COMPUTE_DBG and pid_k == 0):
                return
            n_tile = pid_n
            col_off = 0

        start_m = 0 if e == 0 else tl.load(offs_ptr + e - 1)
        end_m = tl.load(offs_ptr + e)

        offs_n = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_n = offs_n < H
        mask_k = offs_k < D

        acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
        db_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        want_dw = COMPUTE_DWU if is_up else COMPUTE_DWG
        want_db = (COMPUTE_DBU if is_up else COMPUTE_DBG) and (pid_k == 0)

        m = start_m
        while m < end_m:
            offs_m = m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < end_m
            dy = tl.load(
                dgu_ptr + offs_m[None, :] * stride_dgum + (col_off + offs_n[:, None]) * stride_dguh,
                mask=mask_n[:, None] & mask_m[None, :],
                other=0.0,
            )
            if want_dw:
                x = tl.load(
                    x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xd,
                    mask=mask_m[:, None] & mask_k[None, :],
                    other=0.0,
                )
                acc = tl.dot(dy, x, acc, input_precision=INPUT_PRECISION)
            if want_db:
                db_acc += tl.sum(dy.to(tl.float32), axis=1)
            m += BLOCK_M

        if is_up:
            if COMPUTE_DWU:
                tl.store(
                    dwu_ptr + e * stride_dwue + offs_n[:, None] * stride_dwuh + offs_k[None, :] * stride_dwud,
                    acc.to(dwu_ptr.dtype.element_ty),
                    mask=mask_n[:, None] & mask_k[None, :],
                )
            if COMPUTE_DBU:
                if pid_k == 0:
                    tl.store(
                        dbu_ptr + e * stride_dbue + offs_n * stride_dbuh,
                        db_acc.to(dbu_ptr.dtype.element_ty),
                        mask=mask_n,
                    )
        else:
            if COMPUTE_DWG:
                tl.store(
                    dwg_ptr + e * stride_dwge + offs_n[:, None] * stride_dwgh + offs_k[None, :] * stride_dwgd,
                    acc.to(dwg_ptr.dtype.element_ty),
                    mask=mask_n[:, None] & mask_k[None, :],
                )
            if COMPUTE_DBG:
                if pid_k == 0:
                    tl.store(
                        dbg_ptr + e * stride_dbge + offs_n * stride_dbgh,
                        db_acc.to(dbg_ptr.dtype.element_ty),
                        mask=mask_n,
                    )


# ==============================================================================
# Custom Ops (torch.library.custom_op + register_fake + register_autograd)
# ==============================================================================

# --- 1. Routing Metadata ---

@torch.library.custom_op("hndl::moe_routing_meta", mutates_args=())
def moe_routing_meta(
    sorted_expert_ids: torch.Tensor,
    sort_order: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sorted_ids = _align_1d(sorted_expert_ids)
    order = _align_1d(sort_order)
    m = sorted_ids.shape[0]
    offsets = torch.empty((num_experts,), device=sorted_ids.device, dtype=torch.int32)
    inv_order = torch.empty((m,), device=sorted_ids.device, dtype=torch.int32)
    sort_order_i32 = torch.empty((m,), device=sorted_ids.device, dtype=torch.int32)
    if m == 0:
        offsets.zero_()
        return offsets, inv_order, sort_order_i32
    block = 256
    grid = (max(triton.cdiv(m, block), triton.cdiv(num_experts, block)),)
    _moe_routing_meta_kernel[grid](
        sorted_ids, order, offsets, inv_order, sort_order_i32,
        m, num_experts, BLOCK=block, num_warps=4,
    )
    return offsets, inv_order, sort_order_i32


@moe_routing_meta.register_fake
def _moe_routing_meta_fake(
    sorted_expert_ids: torch.Tensor,
    sort_order: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = sorted_expert_ids.shape[0]
    return (
        sorted_expert_ids.new_empty((num_experts,), dtype=torch.int32),
        sorted_expert_ids.new_empty((m,), dtype=torch.int32),
        sorted_expert_ids.new_empty((m,), dtype=torch.int32),
    )


# --- 2. Fused Token Permute ---

@torch.library.custom_op("hndl::moe_permute", mutates_args=())
def moe_permute(
    x: torch.Tensor,
    sort_order: torch.Tensor,
    inv_order: torch.Tensor,
    weights: Optional[torch.Tensor],
    top_k: int,
) -> torch.Tensor:
    m = sort_order.shape[0]
    d = x.shape[1]
    y = torch.empty((m, d), device=x.device, dtype=x.dtype)
    if m == 0 or d == 0:
        return y
    order = _align_1d(sort_order)
    w = _align_1d(weights) if weights is not None else x
    block_d = min(1024, triton.next_power_of_2(max(16, d)))
    grid = (m, triton.cdiv(d, block_d))
    _moe_permute_fwd_kernel[grid](
        x, order, w, y, d,
        x.stride(0), x.stride(1), y.stride(0), y.stride(1),
        top_k, HAS_WEIGHTS=(weights is not None), BLOCK_D=block_d,
        num_warps=4 if block_d >= 256 else 2,
    )
    return y


@moe_permute.register_fake
def _moe_permute_fake(
    x: torch.Tensor,
    sort_order: torch.Tensor,
    inv_order: torch.Tensor,
    weights: Optional[torch.Tensor],
    top_k: int,
) -> torch.Tensor:
    return x.new_empty((sort_order.shape[0], x.shape[1]))


@torch.library.custom_op("hndl::moe_permute_backward", mutates_args=())
def moe_permute_backward(
    dy: torch.Tensor,
    x: torch.Tensor,
    sort_order: torch.Tensor,
    inv_order: torch.Tensor,
    weights: Optional[torch.Tensor],
    top_k: int,
    needs_dx: bool,
    needs_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    n, d = x.shape
    m = sort_order.shape[0]
    has_w = weights is not None
    dx = torch.empty((n, d), device=x.device, dtype=x.dtype) if needs_dx else x.new_empty((0, 0))
    dw = (
        torch.empty((m,), device=weights.device, dtype=weights.dtype)
        if (needs_dw and has_w)
        else x.new_empty((0,))
    )
    if m == 0 or d == 0:
        if needs_dx:
            dx.zero_()
        if needs_dw and has_w:
            dw.zero_()
        return dx, dw

    if needs_dx:
        inv = _align_1d(inv_order)
        w = _align_1d(weights) if has_w else dy
        block_d = min(1024, triton.next_power_of_2(max(16, d)))
        _moe_permute_bwd_dx_kernel[(n, triton.cdiv(d, block_d))](
            dy, inv, w, dx, d,
            dy.stride(0), dy.stride(1), dx.stride(0), dx.stride(1),
            top_k, HAS_WEIGHTS=has_w, BLOCK_D=block_d,
            num_warps=4 if block_d >= 256 else 2,
        )
    if needs_dw and has_w:
        order = _align_1d(sort_order)
        block_d = min(1024, triton.next_power_of_2(max(16, d)))
        _moe_permute_bwd_dw_kernel[(m,)](
            dy, x, order, dw, d,
            dy.stride(0), dy.stride(1), x.stride(0), x.stride(1),
            top_k, BLOCK_D=block_d,
            num_warps=4 if block_d >= 256 else 2,
        )
    return dx, dw


@moe_permute_backward.register_fake
def _moe_permute_backward_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    sort_order: torch.Tensor,
    inv_order: torch.Tensor,
    weights: Optional[torch.Tensor],
    top_k: int,
    needs_dx: bool,
    needs_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    dx = x.new_empty(x.shape) if needs_dx else x.new_empty((0, 0))
    dw = (
        weights.new_empty((sort_order.shape[0],))
        if (needs_dw and weights is not None)
        else x.new_empty((0,))
    )
    return dx, dw


def _moe_permute_setup_context(ctx, inputs, output):
    x, sort_order, inv_order, weights, top_k = inputs
    ctx.save_for_backward(x if weights is not None else None, sort_order, inv_order, weights)
    ctx.top_k = top_k
    ctx.n_tokens = x.shape[0]
    ctx.x_dtype = x.dtype


def _moe_permute_autograd_bwd(ctx, dy):
    x, sort_order, inv_order, weights = ctx.saved_tensors
    needs_dx = ctx.needs_input_grad[0]
    needs_dw = (weights is not None) and ctx.needs_input_grad[3]
    if torch.is_grad_enabled():
        # Differentiable double-backward fallback
        order_l = sort_order.to(torch.int64)
        token_ids = torch.div(order_l, ctx.top_k, rounding_mode="floor")
        grad_x = None
        grad_w = None
        if weights is not None:
            w_sorted = weights.index_select(0, order_l)
            if needs_dx:
                contrib = dy * w_sorted.to(dy.dtype).unsqueeze(-1)
                grad_x = dy.new_zeros((ctx.n_tokens, dy.shape[1]), dtype=ctx.x_dtype).index_add(
                    0, token_ids, contrib.to(ctx.x_dtype)
                )
            if needs_dw:
                x_sel = x.index_select(0, token_ids)
                dw_sorted = (dy.float() * x_sel.float()).sum(dim=-1).to(weights.dtype)
                grad_w = weights.new_zeros(weights.shape).index_copy(0, order_l, dw_sorted)
        elif needs_dx:
            grad_x = dy.new_zeros((ctx.n_tokens, dy.shape[1]), dtype=ctx.x_dtype).index_add(
                0, token_ids, dy.to(ctx.x_dtype)
            )
        return grad_x, None, None, grad_w, None

    x_ref = x if x is not None else dy.new_empty((ctx.n_tokens, dy.shape[1]), dtype=ctx.x_dtype)
    dx, dw = torch.ops.hndl.moe_permute_backward(
        dy, x_ref, sort_order, inv_order, weights, ctx.top_k, needs_dx, needs_dw
    )
    return (dx if needs_dx else None), None, None, (dw if needs_dw else None), None


moe_permute.register_autograd(_moe_permute_autograd_bwd, setup_context=_moe_permute_setup_context)


# --- 3. Fused Weighted Unpermute & Scatter-Add ---

@torch.library.custom_op("hndl::moe_unpermute", mutates_args=())
def moe_unpermute(
    y: torch.Tensor,
    sort_order: torch.Tensor,
    inv_order: torch.Tensor,
    weights: Optional[torch.Tensor],
    top_k: int,
    routed_scaling_factor: float,
) -> torch.Tensor:
    m, d = y.shape
    n = m // top_k
    out = torch.empty((n, d), device=y.device, dtype=y.dtype)
    if n == 0 or d == 0:
        return out
    inv = _align_1d(inv_order)
    w = _align_1d(weights) if weights is not None else y
    block_d = min(1024, triton.next_power_of_2(max(16, d)))
    _moe_unpermute_fwd_kernel[(n, triton.cdiv(d, block_d))](
        y, inv, w, out, d,
        y.stride(0), y.stride(1), out.stride(0), out.stride(1),
        top_k, float(routed_scaling_factor),
        HAS_WEIGHTS=(weights is not None), BLOCK_D=block_d,
        num_warps=4 if block_d >= 256 else 2,
    )
    return out


@moe_unpermute.register_fake
def _moe_unpermute_fake(
    y: torch.Tensor,
    sort_order: torch.Tensor,
    inv_order: torch.Tensor,
    weights: Optional[torch.Tensor],
    top_k: int,
    routed_scaling_factor: float,
) -> torch.Tensor:
    return y.new_empty((y.shape[0] // top_k, y.shape[1]))


@torch.library.custom_op("hndl::moe_unpermute_backward", mutates_args=())
def moe_unpermute_backward(
    dout: torch.Tensor,
    y: torch.Tensor,
    sort_order: torch.Tensor,
    weights: Optional[torch.Tensor],
    top_k: int,
    routed_scaling_factor: float,
    needs_dy: bool,
    needs_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, d = y.shape
    has_w = weights is not None
    dy = torch.empty((m, d), device=y.device, dtype=y.dtype) if needs_dy else y.new_empty((0, 0))
    dw = (
        torch.empty((m,), device=weights.device, dtype=weights.dtype)
        if (needs_dw and has_w)
        else y.new_empty((0,))
    )
    if m == 0 or d == 0:
        if needs_dy:
            dy.zero_()
        if needs_dw and has_w:
            dw.zero_()
        return dy, dw

    order = _align_1d(sort_order)
    w = _align_1d(weights) if has_w else y
    block_d = min(1024, triton.next_power_of_2(max(16, d)))
    if needs_dw and has_w:
        _moe_unpermute_bwd_kernel[(m,)](
            dout, y, order, w, dy, dw, d,
            dout.stride(0), dout.stride(1),
            y.stride(0), y.stride(1),
            dy.stride(0) if needs_dy else 0, dy.stride(1) if needs_dy else 0,
            top_k, float(routed_scaling_factor),
            HAS_WEIGHTS=True, COMPUTE_DY=needs_dy, COMPUTE_DW=True,
            BLOCK_D=block_d,
            num_warps=4 if block_d >= 256 else 2,
        )
    elif needs_dy:
        _moe_unpermute_bwd_dy_only_kernel[(m, triton.cdiv(d, block_d))](
            dout, order, w, dy, d,
            dout.stride(0), dout.stride(1),
            dy.stride(0), dy.stride(1),
            top_k, float(routed_scaling_factor),
            HAS_WEIGHTS=has_w, BLOCK_D=block_d,
            num_warps=4 if block_d >= 256 else 2,
        )
    return dy, dw


@moe_unpermute_backward.register_fake
def _moe_unpermute_backward_fake(
    dout: torch.Tensor,
    y: torch.Tensor,
    sort_order: torch.Tensor,
    weights: Optional[torch.Tensor],
    top_k: int,
    routed_scaling_factor: float,
    needs_dy: bool,
    needs_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    dy = y.new_empty(y.shape) if needs_dy else y.new_empty((0, 0))
    dw = (
        weights.new_empty((y.shape[0],))
        if (needs_dw and weights is not None)
        else y.new_empty((0,))
    )
    return dy, dw


def _moe_unpermute_setup_context(ctx, inputs, output):
    y, sort_order, inv_order, weights, top_k, routed_scaling_factor = inputs
    ctx.save_for_backward(y if weights is not None else None, sort_order, weights)
    ctx.top_k = top_k
    ctx.routed_scaling_factor = routed_scaling_factor
    ctx.m_routes = y.shape[0]
    ctx.y_dtype = y.dtype


def _moe_unpermute_autograd_bwd(ctx, dout):
    y, sort_order, weights = ctx.saved_tensors
    needs_dy = ctx.needs_input_grad[0]
    needs_dw = (weights is not None) and ctx.needs_input_grad[3]
    if torch.is_grad_enabled():
        order_l = sort_order.to(torch.int64)
        token_ids = torch.div(order_l, ctx.top_k, rounding_mode="floor")
        dout_sel = dout.index_select(0, token_ids)
        if ctx.routed_scaling_factor != 1.0:
            dout_sel = dout_sel * ctx.routed_scaling_factor
        grad_y = None
        grad_w = None
        if weights is not None:
            w_sorted = weights.index_select(0, order_l)
            if needs_dy:
                grad_y = (dout_sel * w_sorted.to(dout_sel.dtype).unsqueeze(-1)).to(ctx.y_dtype)
            if needs_dw:
                dw_sorted = (dout_sel.float() * y.float()).sum(dim=-1).to(weights.dtype)
                grad_w = weights.new_zeros(weights.shape).index_copy(0, order_l, dw_sorted)
        elif needs_dy:
            grad_y = dout_sel.to(ctx.y_dtype)
        return grad_y, None, None, grad_w, None, None

    y_ref = y if y is not None else dout.new_empty((ctx.m_routes, dout.shape[1]), dtype=ctx.y_dtype)
    dy, dw = torch.ops.hndl.moe_unpermute_backward(
        dout, y_ref, sort_order, weights, ctx.top_k, ctx.routed_scaling_factor, needs_dy, needs_dw
    )
    return (dy if needs_dy else None), None, None, (dw if needs_dw else None), None, None


moe_unpermute.register_autograd(_moe_unpermute_autograd_bwd, setup_context=_moe_unpermute_setup_context)


# --- 4. Fused SwiGLU Activation on [M, 2*H] ---

@torch.library.custom_op("hndl::moe_fused_swiglu", mutates_args=())
def moe_fused_swiglu(gu: torch.Tensor) -> torch.Tensor:
    m, two_h = gu.shape
    h = two_h // 2
    out = torch.empty((m, h), device=gu.device, dtype=gu.dtype)
    if m == 0 or h == 0:
        return out
    block_h = min(1024, triton.next_power_of_2(max(16, h)))
    _moe_fused_swiglu_fwd_kernel[(m, triton.cdiv(h, block_h))](
        gu, out, h,
        gu.stride(0), gu.stride(1), out.stride(0), out.stride(1),
        BLOCK_H=block_h,
        num_warps=4 if block_h >= 256 else 2,
    )
    return out


@moe_fused_swiglu.register_fake
def _moe_fused_swiglu_fake(gu: torch.Tensor) -> torch.Tensor:
    return gu.new_empty((gu.shape[0], gu.shape[1] // 2))


@torch.library.custom_op("hndl::moe_fused_swiglu_backward", mutates_args=())
def moe_fused_swiglu_backward(dout: torch.Tensor, gu: torch.Tensor) -> torch.Tensor:
    m, two_h = gu.shape
    h = two_h // 2
    dgu = torch.empty((m, two_h), device=gu.device, dtype=gu.dtype)
    if m == 0 or h == 0:
        return dgu
    block_h = min(1024, triton.next_power_of_2(max(16, h)))
    _moe_fused_swiglu_bwd_kernel[(m, triton.cdiv(h, block_h))](
        dout, gu, dgu, h,
        dout.stride(0), dout.stride(1),
        gu.stride(0), gu.stride(1),
        dgu.stride(0), dgu.stride(1),
        BLOCK_H=block_h,
        num_warps=4 if block_h >= 256 else 2,
    )
    return dgu


@moe_fused_swiglu_backward.register_fake
def _moe_fused_swiglu_backward_fake(dout: torch.Tensor, gu: torch.Tensor) -> torch.Tensor:
    return gu.new_empty(gu.shape)


def _moe_fused_swiglu_setup_context(ctx, inputs, output):
    (gu,) = inputs
    ctx.save_for_backward(gu)


def _moe_fused_swiglu_autograd_bwd(ctx, dout):
    (gu,) = ctx.saved_tensors
    if not ctx.needs_input_grad[0]:
        return (None,)
    if torch.is_grad_enabled():
        gate, up = gu.chunk(2, dim=-1)
        sig = torch.sigmoid(gate.float())
        silu_g = gate.float() * sig
        d_up = (dout.float() * silu_g).to(gu.dtype)
        d_gate = (dout.float() * up.float() * (sig * (1.0 + gate.float() * (1.0 - sig)))).to(gu.dtype)
        return (torch.cat((d_gate, d_up), dim=-1),)
    return (torch.ops.hndl.moe_fused_swiglu_backward(dout, gu),)


moe_fused_swiglu.register_autograd(_moe_fused_swiglu_autograd_bwd, setup_context=_moe_fused_swiglu_setup_context)


# --- 5. Zero-Sync Grouped GEMM (Single Projection + Optional Bias) ---

@torch.library.custom_op("hndl::moe_grouped_gemm", mutates_args=())
def moe_grouped_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    offsets: torch.Tensor,
) -> torch.Tensor:
    m, k = x.shape
    num_experts, n, _ = weight.shape
    if m == 0 or n == 0:
        return torch.empty((m, n), device=x.device, dtype=x.dtype)
    offs = _align_1d(offsets)
    if _can_use_native_grouped_mm(x, weight, bias):
        return torch._grouped_mm(x, weight.transpose(1, 2), offs)
    y = torch.empty((m, n), device=x.device, dtype=x.dtype)
    num_sms, _, _ = _device_info(x.device)
    bm, bn, bk, warps, stages, sm_mult = _select_fwd_tiles(m, num_experts, n, k, x.dtype)
    b_arg = bias if bias is not None else x
    _grouped_gemm_fwd_kernel[(num_sms * sm_mult,)](
        x, weight, b_arg, y, offs,
        num_experts, n, k,
        x.stride(0), x.stride(1),
        weight.stride(0), weight.stride(1), weight.stride(2),
        bias.stride(0) if bias is not None else 0,
        bias.stride(1) if bias is not None else 0,
        y.stride(0), y.stride(1),
        HAS_BIAS=(bias is not None),
        INPUT_PRECISION=_dot_precision(x.dtype),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_SIZE_M=4,
        num_warps=warps, num_stages=stages,
    )
    return y


@moe_grouped_gemm.register_fake
def _moe_grouped_gemm_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    offsets: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[1]))


@torch.library.custom_op("hndl::moe_grouped_gemm_backward", mutates_args=())
def moe_grouped_gemm_backward(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.shape
    num_experts, n, _ = weight.shape
    dx = torch.empty((m, k), device=x.device, dtype=x.dtype) if needs_dx else x.new_empty((0, 0))
    dw = torch.empty((num_experts, n, k), device=weight.device, dtype=weight.dtype) if needs_dw else weight.new_empty((0, 0, 0))
    db = torch.empty((num_experts, n), device=weight.device, dtype=weight.dtype) if needs_db else weight.new_empty((0, 0))

    if m == 0 or n == 0 or k == 0:
        if needs_dx:
            dx.zero_()
        if needs_dw:
            dw.zero_()
        if needs_db:
            db.zero_()
        return dx, dw, db

    offs = _align_1d(offsets)
    prec = _dot_precision(x.dtype)
    num_sms, _, _ = _device_info(x.device)

    if needs_dx:
        if _can_use_native_grouped_mm(dy, weight.transpose(1, 2), None):
            dx.copy_(torch._grouped_mm(dy, weight, offs))
        else:
            bm, bn, bk, warps, stages, sm_mult = _select_fwd_tiles(m, num_experts, k, n, dy.dtype)
            # dX = dY @ W -> treat W[e, n, k] with transposed (wn, wk) = (stride(2), stride(1))
            _grouped_gemm_fwd_kernel[(num_sms * sm_mult,)](
                dy, weight, dy, dx, offs,
                num_experts, k, n,
                dy.stride(0), dy.stride(1),
                weight.stride(0), weight.stride(2), weight.stride(1),
                0, 0,
                dx.stride(0), dx.stride(1),
                HAS_BIAS=False,
                INPUT_PRECISION=prec,
                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_SIZE_M=4,
                num_warps=warps, num_stages=stages,
            )

    if needs_dw:
        if not needs_db and _can_use_native_grouped_mm(x, weight, None):
            dw.copy_(torch._grouped_mm(dy.transpose(0, 1), x, offs))
        else:
            bm, bn, bk, warps, stages = _select_dw_tiles(m, num_experts, n, k, x.dtype)
            db_arg = db if needs_db else dw
            _grouped_gemm_dw_kernel[(triton.cdiv(n, bn), triton.cdiv(k, bk), num_experts)](
                dy, x, dw, db_arg, offs, n, k,
                dy.stride(0), dy.stride(1),
                x.stride(0), x.stride(1),
                dw.stride(0), dw.stride(1), dw.stride(2),
                db.stride(0) if needs_db else 0,
                db.stride(1) if needs_db else 0,
                COMPUTE_DB=needs_db,
                INPUT_PRECISION=prec,
                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                num_warps=warps, num_stages=stages,
            )
    elif needs_db:
        bn = 64 if n > 32 else 32
        _grouped_bias_grad_kernel[(triton.cdiv(n, bn), num_experts)](
            dy, db, offs, n, 0,
            dy.stride(0), dy.stride(1), db.stride(0), db.stride(1),
            BLOCK_M=64, BLOCK_N=bn, num_warps=4,
        )

    return dx, dw, db


@moe_grouped_gemm_backward.register_fake
def _moe_grouped_gemm_backward_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dx = x.new_empty(x.shape) if needs_dx else x.new_empty((0, 0))
    dw = weight.new_empty(weight.shape) if needs_dw else weight.new_empty((0, 0, 0))
    db = weight.new_empty((weight.shape[0], weight.shape[1])) if needs_db else weight.new_empty((0, 0))
    return dx, dw, db


def _moe_grouped_gemm_setup_context(ctx, inputs, output):
    x, weight, bias, offsets = inputs
    ctx.save_for_backward(x, weight, offsets)
    ctx.has_bias = bias is not None


def _pytorch_grouped_mm_bwd_differentiable(dy, x, weight, offsets, needs_dx, needs_dw, needs_db):
    """Differentiable fallback for double-backward (``create_graph=True``)."""
    num_experts = weight.shape[0]
    offs_cpu = offsets.detach().cpu().tolist()
    starts = [0] + offs_cpu[:-1]
    dx_parts = [] if needs_dx else None
    dw_parts = [] if needs_dw else None
    db_parts = [] if needs_db else None
    for e in range(num_experts):
        s, t = starts[e], offs_cpu[e]
        if s == t:
            if needs_dw:
                dw_parts.append(weight.new_zeros((weight.shape[1], weight.shape[2])))
            if needs_db:
                db_parts.append(weight.new_zeros((weight.shape[1],)))
            continue
        dy_e = dy[s:t]
        x_e = x[s:t]
        if needs_dx:
            dx_parts.append(dy_e @ weight[e])
        if needs_dw:
            dw_parts.append(dy_e.transpose(0, 1) @ x_e)
        if needs_db:
            db_parts.append(dy_e.sum(dim=0))
    dx = (torch.cat(dx_parts, dim=0) if dx_parts else x.new_zeros(x.shape)) if needs_dx else None
    dw = torch.stack(dw_parts, dim=0) if needs_dw else None
    db = torch.stack(db_parts, dim=0) if needs_db else None
    return dx, dw, db


def _moe_grouped_gemm_autograd_bwd(ctx, dy):
    x, weight, offsets = ctx.saved_tensors
    needs_dx = ctx.needs_input_grad[0]
    needs_dw = ctx.needs_input_grad[1]
    needs_db = ctx.has_bias and ctx.needs_input_grad[2]
    if torch.is_grad_enabled():
        dx, dw, db = _pytorch_grouped_mm_bwd_differentiable(
            dy, x, weight, offsets, needs_dx, needs_dw, needs_db
        )
        return dx, dw, db, None
    dx, dw, db = torch.ops.hndl.moe_grouped_gemm_backward(
        dy, x, weight, offsets, needs_dx, needs_dw, needs_db
    )
    return (dx if needs_dx else None), (dw if needs_dw else None), (db if needs_db else None), None


moe_grouped_gemm.register_autograd(_moe_grouped_gemm_autograd_bwd, setup_context=_moe_grouped_gemm_setup_context)


# --- 6. Dual-Pointer Fused Gate+Up Grouped GEMM (Zero Weight Concat) ---

@torch.library.custom_op("hndl::moe_grouped_gate_up", mutates_args=())
def moe_grouped_gate_up(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    b_gate: Optional[torch.Tensor],
    b_up: Optional[torch.Tensor],
    offsets: torch.Tensor,
) -> torch.Tensor:
    m, k = x.shape
    num_experts, h, _ = w_gate.shape
    gu = torch.empty((m, 2 * h), device=x.device, dtype=x.dtype)
    if m == 0 or h == 0:
        return gu
    offs = _align_1d(offsets)
    has_bias = b_gate is not None and b_up is not None
    num_sms, _, _ = _device_info(x.device)
    bm, bn, bk, warps, stages, sm_mult = _select_fwd_tiles(m, num_experts, h, k, x.dtype)
    bg_arg = b_gate if has_bias else x
    bu_arg = b_up if has_bias else x
    _grouped_gate_up_fwd_kernel[(num_sms * sm_mult,)](
        x, w_gate, w_up, bg_arg, bu_arg, gu, offs,
        num_experts, h, k,
        x.stride(0), x.stride(1),
        w_gate.stride(0), w_gate.stride(1), w_gate.stride(2),
        w_up.stride(0), w_up.stride(1), w_up.stride(2),
        b_gate.stride(0) if has_bias else 0, b_gate.stride(1) if has_bias else 0,
        b_up.stride(0) if has_bias else 0, b_up.stride(1) if has_bias else 0,
        gu.stride(0), gu.stride(1),
        HAS_BIAS=has_bias,
        INPUT_PRECISION=_dot_precision(x.dtype),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_SIZE_M=4,
        num_warps=warps, num_stages=stages,
    )
    return gu


@moe_grouped_gate_up.register_fake
def _moe_grouped_gate_up_fake(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    b_gate: Optional[torch.Tensor],
    b_up: Optional[torch.Tensor],
    offsets: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], 2 * w_gate.shape[1]))


@torch.library.custom_op("hndl::moe_grouped_gate_up_backward", mutates_args=())
def moe_grouped_gate_up_backward(
    dgu: torch.Tensor,
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    offsets: torch.Tensor,
    needs_dx: bool,
    needs_dwg: bool,
    needs_dwu: bool,
    needs_dbg: bool,
    needs_dbu: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, d = x.shape
    num_experts, h, _ = w_gate.shape
    dx = torch.empty((m, d), device=x.device, dtype=x.dtype) if needs_dx else x.new_empty((0, 0))
    dwg = torch.empty((num_experts, h, d), device=w_gate.device, dtype=w_gate.dtype) if needs_dwg else w_gate.new_empty((0, 0, 0))
    dwu = torch.empty((num_experts, h, d), device=w_up.device, dtype=w_up.dtype) if needs_dwu else w_up.new_empty((0, 0, 0))
    dbg = torch.empty((num_experts, h), device=w_gate.device, dtype=w_gate.dtype) if needs_dbg else w_gate.new_empty((0, 0))
    dbu = torch.empty((num_experts, h), device=w_up.device, dtype=w_up.dtype) if needs_dbu else w_up.new_empty((0, 0))

    if m == 0 or h == 0 or d == 0:
        if needs_dx:
            dx.zero_()
        if needs_dwg:
            dwg.zero_()
        if needs_dwu:
            dwu.zero_()
        if needs_dbg:
            dbg.zero_()
        if needs_dbu:
            dbu.zero_()
        return dx, dwg, dwu, dbg, dbu

    offs = _align_1d(offsets)
    prec = _dot_precision(x.dtype)
    num_sms, _, _ = _device_info(x.device)

    if needs_dx:
        bm, bn, bk, warps, stages, sm_mult = _select_fwd_tiles(m, num_experts, d, h, dgu.dtype)
        _grouped_gate_up_dx_kernel[(num_sms * sm_mult,)](
            dgu, w_gate, w_up, dx, offs,
            num_experts, d, h,
            dgu.stride(0), dgu.stride(1),
            w_gate.stride(0), w_gate.stride(1), w_gate.stride(2),
            w_up.stride(0), w_up.stride(1), w_up.stride(2),
            dx.stride(0), dx.stride(1),
            INPUT_PRECISION=prec,
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_SIZE_M=4,
            num_warps=warps, num_stages=stages,
        )

    if needs_dwg or needs_dwu:
        bm, bn, bk, warps, stages = _select_dw_tiles(m, num_experts, h, d, x.dtype)
        dwg_arg = dwg if needs_dwg else w_gate
        dwu_arg = dwu if needs_dwu else w_up
        dbg_arg = dbg if needs_dbg else w_gate
        dbu_arg = dbu if needs_dbu else w_up
        _grouped_gate_up_dw_kernel[(2 * triton.cdiv(h, bn), triton.cdiv(d, bk), num_experts)](
            dgu, x, dwg_arg, dwu_arg, dbg_arg, dbu_arg, offs, h, d,
            dgu.stride(0), dgu.stride(1),
            x.stride(0), x.stride(1),
            dwg.stride(0) if needs_dwg else 0, dwg.stride(1) if needs_dwg else 0, dwg.stride(2) if needs_dwg else 0,
            dwu.stride(0) if needs_dwu else 0, dwu.stride(1) if needs_dwu else 0, dwu.stride(2) if needs_dwu else 0,
            dbg.stride(0) if needs_dbg else 0, dbg.stride(1) if needs_dbg else 0,
            dbu.stride(0) if needs_dbu else 0, dbu.stride(1) if needs_dbu else 0,
            COMPUTE_DWG=needs_dwg, COMPUTE_DWU=needs_dwu,
            COMPUTE_DBG=needs_dbg, COMPUTE_DBU=needs_dbu,
            INPUT_PRECISION=prec,
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
            num_warps=warps, num_stages=stages,
        )
    else:
        bn = 64 if h > 32 else 32
        if needs_dbg:
            _grouped_bias_grad_kernel[(triton.cdiv(h, bn), num_experts)](
                dgu, dbg, offs, h, 0,
                dgu.stride(0), dgu.stride(1), dbg.stride(0), dbg.stride(1),
                BLOCK_M=64, BLOCK_N=bn, num_warps=4,
            )
        if needs_dbu:
            _grouped_bias_grad_kernel[(triton.cdiv(h, bn), num_experts)](
                dgu, dbu, offs, h, h,
                dgu.stride(0), dgu.stride(1), dbu.stride(0), dbu.stride(1),
                BLOCK_M=64, BLOCK_N=bn, num_warps=4,
            )

    return dx, dwg, dwu, dbg, dbu


@moe_grouped_gate_up_backward.register_fake
def _moe_grouped_gate_up_backward_fake(
    dgu: torch.Tensor,
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    offsets: torch.Tensor,
    needs_dx: bool,
    needs_dwg: bool,
    needs_dwu: bool,
    needs_dbg: bool,
    needs_dbu: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dx = x.new_empty(x.shape) if needs_dx else x.new_empty((0, 0))
    dwg = w_gate.new_empty(w_gate.shape) if needs_dwg else w_gate.new_empty((0, 0, 0))
    dwu = w_up.new_empty(w_up.shape) if needs_dwu else w_up.new_empty((0, 0, 0))
    dbg = w_gate.new_empty((w_gate.shape[0], w_gate.shape[1])) if needs_dbg else w_gate.new_empty((0, 0))
    dbu = w_up.new_empty((w_up.shape[0], w_up.shape[1])) if needs_dbu else w_up.new_empty((0, 0))
    return dx, dwg, dwu, dbg, dbu


def _moe_grouped_gate_up_setup_context(ctx, inputs, output):
    x, w_gate, w_up, b_gate, b_up, offsets = inputs
    ctx.save_for_backward(x, w_gate, w_up, offsets)
    ctx.has_bias = (b_gate is not None) and (b_up is not None)


def _moe_grouped_gate_up_autograd_bwd(ctx, dgu):
    x, w_gate, w_up, offsets = ctx.saved_tensors
    needs_dx = ctx.needs_input_grad[0]
    needs_dwg = ctx.needs_input_grad[1]
    needs_dwu = ctx.needs_input_grad[2]
    needs_dbg = ctx.has_bias and ctx.needs_input_grad[3]
    needs_dbu = ctx.has_bias and ctx.needs_input_grad[4]
    if torch.is_grad_enabled():
        dg, du = dgu.chunk(2, dim=-1)
        dxg, dwg, dbg = _pytorch_grouped_mm_bwd_differentiable(
            dg, x, w_gate, offsets, needs_dx, needs_dwg, needs_dbg
        )
        dxu, dwu, dbu = _pytorch_grouped_mm_bwd_differentiable(
            du, x, w_up, offsets, needs_dx, needs_dwu, needs_dbu
        )
        dx = (dxg + dxu) if needs_dx else None
        return dx, dwg, dwu, dbg, dbu, None

    dx, dwg, dwu, dbg, dbu = torch.ops.hndl.moe_grouped_gate_up_backward(
        dgu, x, w_gate, w_up, offsets, needs_dx, needs_dwg, needs_dwu, needs_dbg, needs_dbu
    )
    return (
        dx if needs_dx else None,
        dwg if needs_dwg else None,
        dwu if needs_dwu else None,
        dbg if needs_dbg else None,
        dbu if needs_dbu else None,
        None,
    )


moe_grouped_gate_up.register_autograd(
    _moe_grouped_gate_up_autograd_bwd, setup_context=_moe_grouped_gate_up_setup_context
)


# ==============================================================================
# High-Level Coalesced End-to-End Fused MoE Custom Op (1 fwd + 1 bwd dispatch)
# ==============================================================================

_ACT_CODES = {
    "swiglu": 0,
    "gelu": 1,
    "gelu_tanh": 2,
    "relu": 3,
    "silu": 4,
}


def _apply_mlp_activation(up: torch.Tensor, act_code: int) -> torch.Tensor:
    if act_code == 1:
        return F.gelu(up)
    if act_code == 2:
        return F.gelu(up, approximate="tanh")
    if act_code == 3:
        return F.relu(up)
    if act_code == 4:
        return F.silu(up)
    raise ValueError(f"Unsupported MLP activation code: {act_code}")


def _apply_mlp_activation_bwd(d_hidden: torch.Tensor, up: torch.Tensor, act_code: int) -> torch.Tensor:
    if act_code == 1:
        return torch.ops.aten.gelu_backward(d_hidden, up, approximate="none")
    if act_code == 2:
        return torch.ops.aten.gelu_backward(d_hidden, up, approximate="tanh")
    if act_code == 3:
        return torch.ops.aten.threshold_backward(d_hidden, up, 0)
    if act_code == 4:
        return torch.ops.aten.silu_backward(d_hidden, up)
    raise ValueError(f"Unsupported MLP activation code: {act_code}")


def _launch_routing_meta(
    sorted_ids: torch.Tensor, sort_order: torch.Tensor, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = sorted_ids.shape[0]
    offsets = torch.empty((num_experts,), device=sorted_ids.device, dtype=torch.int32)
    inv_order = torch.empty((m,), device=sorted_ids.device, dtype=torch.int32)
    sort_order_i32 = torch.empty((m,), device=sorted_ids.device, dtype=torch.int32)
    if m == 0:
        offsets.zero_()
        return offsets, inv_order, sort_order_i32
    block = 256
    _moe_routing_meta_kernel[(max(triton.cdiv(m, block), triton.cdiv(num_experts, block)),)](
        sorted_ids, sort_order, offsets, inv_order, sort_order_i32,
        m, num_experts, BLOCK=block, num_warps=4,
    )
    return offsets, inv_order, sort_order_i32


def _launch_permute_fwd(
    x: torch.Tensor, sort_order: torch.Tensor, weights: Optional[torch.Tensor], top_k: int
) -> torch.Tensor:
    m = sort_order.shape[0]
    d = x.shape[1]
    y = torch.empty((m, d), device=x.device, dtype=x.dtype)
    if m == 0 or d == 0:
        return y
    w = _align_1d(weights) if weights is not None else x
    block_d = min(1024, triton.next_power_of_2(max(16, d)))
    _moe_permute_fwd_kernel[(m, triton.cdiv(d, block_d))](
        x, sort_order, w, y, d,
        x.stride(0), x.stride(1), y.stride(0), y.stride(1),
        top_k, HAS_WEIGHTS=(weights is not None), BLOCK_D=block_d,
        num_warps=4 if block_d >= 256 else 2,
    )
    return y


def _launch_unpermute_fwd(
    y: torch.Tensor, inv_order: torch.Tensor, weights: Optional[torch.Tensor], top_k: int, scale_factor: float
) -> torch.Tensor:
    m, d = y.shape
    n = m // top_k
    out = torch.empty((n, d), device=y.device, dtype=y.dtype)
    if n == 0 or d == 0:
        return out
    w = _align_1d(weights) if weights is not None else y
    block_d = min(1024, triton.next_power_of_2(max(16, d)))
    _moe_unpermute_fwd_kernel[(n, triton.cdiv(d, block_d))](
        y, inv_order, w, out, d,
        y.stride(0), y.stride(1), out.stride(0), out.stride(1),
        top_k, float(scale_factor),
        HAS_WEIGHTS=(weights is not None), BLOCK_D=block_d,
        num_warps=4 if block_d >= 256 else 2,
    )
    return out


def _launch_grouped_gemm_fwd(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], offsets: torch.Tensor
) -> torch.Tensor:
    m, k = x.shape
    num_experts, n, _ = weight.shape
    if m == 0 or n == 0:
        return torch.empty((m, n), device=x.device, dtype=x.dtype)
    if _can_use_native_grouped_mm(x, weight, bias):
        return torch._grouped_mm(x, weight.transpose(1, 2), offsets)
    y = torch.empty((m, n), device=x.device, dtype=x.dtype)
    num_sms, _, _ = _device_info(x.device)
    bm, bn, bk, warps, stages, sm_mult = _select_fwd_tiles(m, num_experts, n, k, x.dtype)
    b_arg = bias if bias is not None else x
    _grouped_gemm_fwd_kernel[(num_sms * sm_mult,)](
        x, weight, b_arg, y, offsets,
        num_experts, n, k,
        x.stride(0), x.stride(1),
        weight.stride(0), weight.stride(1), weight.stride(2),
        bias.stride(0) if bias is not None else 0,
        bias.stride(1) if bias is not None else 0,
        y.stride(0), y.stride(1),
        HAS_BIAS=(bias is not None),
        INPUT_PRECISION=_dot_precision(x.dtype),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_SIZE_M=4,
        num_warps=warps, num_stages=stages,
    )
    return y


def _launch_grouped_gate_up_fwd(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    b_gate: Optional[torch.Tensor],
    b_up: Optional[torch.Tensor],
    offsets: torch.Tensor,
) -> torch.Tensor:
    m, k = x.shape
    num_experts, h, _ = w_gate.shape
    gu = torch.empty((m, 2 * h), device=x.device, dtype=x.dtype)
    if m == 0 or h == 0:
        return gu
    has_bias = b_gate is not None and b_up is not None
    num_sms, _, _ = _device_info(x.device)
    bm, bn, bk, warps, stages, sm_mult = _select_fwd_tiles(m, num_experts, h, k, x.dtype)
    bg_arg = b_gate if has_bias else x
    bu_arg = b_up if has_bias else x
    _grouped_gate_up_fwd_kernel[(num_sms * sm_mult,)](
        x, w_gate, w_up, bg_arg, bu_arg, gu, offsets,
        num_experts, h, k,
        x.stride(0), x.stride(1),
        w_gate.stride(0), w_gate.stride(1), w_gate.stride(2),
        w_up.stride(0), w_up.stride(1), w_up.stride(2),
        b_gate.stride(0) if has_bias else 0, b_gate.stride(1) if has_bias else 0,
        b_up.stride(0) if has_bias else 0, b_up.stride(1) if has_bias else 0,
        gu.stride(0), gu.stride(1),
        HAS_BIAS=has_bias,
        INPUT_PRECISION=_dot_precision(x.dtype),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_SIZE_M=4,
        num_warps=warps, num_stages=stages,
    )
    return gu


@torch.library.custom_op("hndl::moe_stage1_up", mutates_args=())
def moe_stage1_up(
    x: torch.Tensor,
    indices: torch.Tensor,
    weights: Optional[torch.Tensor],
    up_w: torch.Tensor,
    up_b: Optional[torch.Tensor],
    gate_w: Optional[torch.Tensor],
    gate_b: Optional[torch.Tensor],
    num_experts: int,
    top_k: int,
    act_code: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    flat_ids = indices.reshape(-1).to(torch.int32)
    sorted_ids, sort_order_64 = torch.sort(flat_ids)
    offsets, inv_order, sort_order = _launch_routing_meta(sorted_ids, sort_order_64, int(num_experts))
    flat_w = weights.reshape(-1) if weights is not None else None
    routed_inputs = _launch_permute_fwd(x, sort_order, flat_w, int(top_k))

    if act_code == 0:
        pre_act = _launch_grouped_gate_up_fwd(routed_inputs, gate_w, up_w, gate_b, up_b, offsets)
        m, two_h = pre_act.shape
        h = two_h // 2
        hidden = torch.empty((m, h), device=pre_act.device, dtype=pre_act.dtype)
        if m > 0 and h > 0:
            block_h = min(1024, triton.next_power_of_2(max(16, h)))
            _moe_fused_swiglu_fwd_kernel[(m, triton.cdiv(h, block_h))](
                pre_act, hidden, h,
                pre_act.stride(0), pre_act.stride(1), hidden.stride(0), hidden.stride(1),
                BLOCK_H=block_h, num_warps=4 if block_h >= 256 else 2,
            )
    else:
        pre_act = _launch_grouped_gemm_fwd(routed_inputs, up_w, up_b, offsets)
        hidden = _apply_mlp_activation(pre_act, act_code)

    return hidden, offsets, inv_order, sort_order, routed_inputs, pre_act


@moe_stage1_up.register_fake
def _moe_stage1_up_fake(
    x: torch.Tensor,
    indices: torch.Tensor,
    weights: Optional[torch.Tensor],
    up_w: torch.Tensor,
    up_b: Optional[torch.Tensor],
    gate_w: Optional[torch.Tensor],
    gate_b: Optional[torch.Tensor],
    num_experts: int,
    top_k: int,
    act_code: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    n, d = x.shape
    m = n * top_k
    h = up_w.shape[1]
    pre_cols = 2 * h if act_code == 0 else h
    return (
        x.new_empty((m, h)),
        indices.new_empty((num_experts,), dtype=torch.int32),
        indices.new_empty((m,), dtype=torch.int32),
        indices.new_empty((m,), dtype=torch.int32),
        x.new_empty((m, d)),
        x.new_empty((m, pre_cols)),
    )


@torch.library.custom_op("hndl::moe_stage1_up_backward", mutates_args=())
def moe_stage1_up_backward(
    d_hidden: torch.Tensor,
    x: torch.Tensor,
    weights: Optional[torch.Tensor],
    up_w: torch.Tensor,
    gate_w: Optional[torch.Tensor],
    offsets: torch.Tensor,
    inv_order: torch.Tensor,
    sort_order: torch.Tensor,
    routed_inputs: torch.Tensor,
    pre_act: torch.Tensor,
    num_experts: int,
    top_k: int,
    act_code: int,
    needs_dx: bool,
    needs_dw_router: bool,
    needs_dupw: bool,
    needs_dupb: bool,
    needs_dgatew: bool,
    needs_dgateb: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    n, d = x.shape
    m = sort_order.shape[0]
    h = up_w.shape[1]
    is_swiglu = act_code == 0
    pre_weight = weights is not None

    if m == 0 or d == 0 or h == 0:
        dx = torch.zeros((n, d), device=x.device, dtype=x.dtype) if needs_dx else x.new_empty((0, 0))
        dw_r = (
            torch.zeros((m,), device=weights.device, dtype=weights.dtype)
            if (pre_weight and needs_dw_router)
            else x.new_empty((0,))
        )
        dupw = torch.zeros((num_experts, h, d), device=up_w.device, dtype=up_w.dtype) if needs_dupw else up_w.new_empty((0, 0, 0))
        dupb = torch.zeros((num_experts, h), device=up_w.device, dtype=up_w.dtype) if needs_dupb else up_w.new_empty((0, 0))
        dgatew = (
            torch.zeros((num_experts, h, d), device=up_w.device, dtype=up_w.dtype)
            if (is_swiglu and needs_dgatew)
            else up_w.new_empty((0, 0, 0))
        )
        dgateb = (
            torch.zeros((num_experts, h), device=up_w.device, dtype=up_w.dtype)
            if (is_swiglu and needs_dgateb)
            else up_w.new_empty((0, 0))
        )
        return dx, dw_r, dupw, dupb, dgatew, dgateb

    dx = x.new_empty((0, 0))
    dw_r = x.new_empty((0,))
    dupw = up_w.new_empty((0, 0, 0))
    dupb = up_w.new_empty((0, 0))
    dgatew = up_w.new_empty((0, 0, 0))
    dgateb = up_w.new_empty((0, 0))

    prec = _dot_precision(x.dtype)
    num_sms, _, _ = _device_info(x.device)
    need_d_routed = needs_dx or (pre_weight and needs_dw_router)

    if is_swiglu:
        dgu = torch.empty((m, 2 * h), device=pre_act.device, dtype=pre_act.dtype)
        block_h = min(1024, triton.next_power_of_2(max(16, h)))
        _moe_fused_swiglu_bwd_kernel[(m, triton.cdiv(h, block_h))](
            d_hidden, pre_act, dgu, h,
            d_hidden.stride(0), d_hidden.stride(1),
            pre_act.stride(0), pre_act.stride(1),
            dgu.stride(0), dgu.stride(1),
            BLOCK_H=block_h, num_warps=4 if block_h >= 256 else 2,
        )
        if need_d_routed:
            d_routed = torch.empty((m, d), device=x.device, dtype=x.dtype)
            bm, bn, bk, warps, stages, sm_mult = _select_fwd_tiles(m, num_experts, d, h, dgu.dtype)
            _grouped_gate_up_dx_kernel[(num_sms * sm_mult,)](
                dgu, gate_w, up_w, d_routed, offsets,
                num_experts, d, h,
                dgu.stride(0), dgu.stride(1),
                gate_w.stride(0), gate_w.stride(1), gate_w.stride(2),
                up_w.stride(0), up_w.stride(1), up_w.stride(2),
                d_routed.stride(0), d_routed.stride(1),
                INPUT_PRECISION=prec,
                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_SIZE_M=4,
                num_warps=warps, num_stages=stages,
            )
        if needs_dgatew or needs_dupw:
            if needs_dgatew:
                dgatew = torch.empty((num_experts, h, d), device=up_w.device, dtype=up_w.dtype)
            if needs_dupw:
                dupw = torch.empty((num_experts, h, d), device=up_w.device, dtype=up_w.dtype)
            if needs_dgateb:
                dgateb = torch.empty((num_experts, h), device=up_w.device, dtype=up_w.dtype)
            if needs_dupb:
                dupb = torch.empty((num_experts, h), device=up_w.device, dtype=up_w.dtype)
            bm, bn, bk, warps, stages = _select_dw_tiles(m, num_experts, h, d, routed_inputs.dtype)
            dwg_arg = dgatew if needs_dgatew else gate_w
            dwu_arg = dupw if needs_dupw else up_w
            dbg_arg = dgateb if needs_dgateb else gate_w
            dbu_arg = dupb if needs_dupb else up_w
            _grouped_gate_up_dw_kernel[(2 * triton.cdiv(h, bn), triton.cdiv(d, bk), num_experts)](
                dgu, routed_inputs, dwg_arg, dwu_arg, dbg_arg, dbu_arg, offsets, h, d,
                dgu.stride(0), dgu.stride(1),
                routed_inputs.stride(0), routed_inputs.stride(1),
                dgatew.stride(0) if needs_dgatew else 0,
                dgatew.stride(1) if needs_dgatew else 0,
                dgatew.stride(2) if needs_dgatew else 0,
                dupw.stride(0) if needs_dupw else 0,
                dupw.stride(1) if needs_dupw else 0,
                dupw.stride(2) if needs_dupw else 0,
                dgateb.stride(0) if needs_dgateb else 0,
                dgateb.stride(1) if needs_dgateb else 0,
                dupb.stride(0) if needs_dupb else 0,
                dupb.stride(1) if needs_dupb else 0,
                COMPUTE_DWG=needs_dgatew, COMPUTE_DWU=needs_dupw,
                COMPUTE_DBG=needs_dgateb, COMPUTE_DBU=needs_dupb,
                INPUT_PRECISION=prec,
                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                num_warps=warps, num_stages=stages,
            )
        else:
            bn = 64 if h > 32 else 32
            if needs_dgateb:
                dgateb = torch.empty((num_experts, h), device=up_w.device, dtype=up_w.dtype)
                _grouped_bias_grad_kernel[(triton.cdiv(h, bn), num_experts)](
                    dgu, dgateb, offsets, h, 0,
                    dgu.stride(0), dgu.stride(1), dgateb.stride(0), dgateb.stride(1),
                    BLOCK_M=64, BLOCK_N=bn, num_warps=4,
                )
            if needs_dupb:
                dupb = torch.empty((num_experts, h), device=up_w.device, dtype=up_w.dtype)
                _grouped_bias_grad_kernel[(triton.cdiv(h, bn), num_experts)](
                    dgu, dupb, offsets, h, h,
                    dgu.stride(0), dgu.stride(1), dupb.stride(0), dupb.stride(1),
                    BLOCK_M=64, BLOCK_N=bn, num_warps=4,
                )
        del dgu
    else:
        d_up = _apply_mlp_activation_bwd(d_hidden, pre_act, act_code)
        if need_d_routed:
            d_routed = torch.empty((m, d), device=x.device, dtype=x.dtype)
            if _can_use_native_grouped_mm(d_up, up_w.transpose(1, 2), None):
                d_routed.copy_(torch._grouped_mm(d_up, up_w, offsets))
            else:
                bm, bn, bk, warps, stages, sm_mult = _select_fwd_tiles(m, num_experts, d, h, d_up.dtype)
                _grouped_gemm_fwd_kernel[(num_sms * sm_mult,)](
                    d_up, up_w, d_up, d_routed, offsets,
                    num_experts, d, h,
                    d_up.stride(0), d_up.stride(1),
                    up_w.stride(0), up_w.stride(2), up_w.stride(1),
                    0, 0,
                    d_routed.stride(0), d_routed.stride(1),
                    HAS_BIAS=False, INPUT_PRECISION=prec,
                    BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_SIZE_M=4,
                    num_warps=warps, num_stages=stages,
                )
        if needs_dupw:
            dupw = torch.empty((num_experts, h, d), device=up_w.device, dtype=up_w.dtype)
            if needs_dupb:
                dupb = torch.empty((num_experts, h), device=up_w.device, dtype=up_w.dtype)
            if not needs_dupb and _can_use_native_grouped_mm(routed_inputs, up_w, None):
                dupw.copy_(torch._grouped_mm(d_up.transpose(0, 1), routed_inputs, offsets))
            else:
                bm, bn, bk, warps, stages = _select_dw_tiles(m, num_experts, h, d, routed_inputs.dtype)
                db_arg = dupb if needs_dupb else dupw
                _grouped_gemm_dw_kernel[(triton.cdiv(h, bn), triton.cdiv(d, bk), num_experts)](
                    d_up, routed_inputs, dupw, db_arg, offsets, h, d,
                    d_up.stride(0), d_up.stride(1),
                    routed_inputs.stride(0), routed_inputs.stride(1),
                    dupw.stride(0), dupw.stride(1), dupw.stride(2),
                    dupb.stride(0) if needs_dupb else 0,
                    dupb.stride(1) if needs_dupb else 0,
                    COMPUTE_DB=needs_dupb, INPUT_PRECISION=prec,
                    BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                    num_warps=warps, num_stages=stages,
                )
        elif needs_dupb:
            dupb = torch.empty((num_experts, h), device=up_w.device, dtype=up_w.dtype)
            bn = 64 if h > 32 else 32
            _grouped_bias_grad_kernel[(triton.cdiv(h, bn), num_experts)](
                d_up, dupb, offsets, h, 0,
                d_up.stride(0), d_up.stride(1), dupb.stride(0), dupb.stride(1),
                BLOCK_M=64, BLOCK_N=bn, num_warps=4,
            )
        del d_up

    if need_d_routed:
        block_d = min(1024, triton.next_power_of_2(max(16, d)))
        flat_w = _align_1d(weights.reshape(-1)) if pre_weight else d_routed
        if needs_dx:
            dx = torch.empty((n, d), device=x.device, dtype=x.dtype)
            _moe_permute_bwd_dx_kernel[(n, triton.cdiv(d, block_d))](
                d_routed, inv_order, flat_w, dx, d,
                d_routed.stride(0), d_routed.stride(1),
                dx.stride(0), dx.stride(1),
                int(top_k), HAS_WEIGHTS=pre_weight, BLOCK_D=block_d,
                num_warps=4 if block_d >= 256 else 2,
            )
        if pre_weight and needs_dw_router:
            dw_r = torch.empty((m,), device=weights.device, dtype=weights.dtype)
            _moe_permute_bwd_dw_kernel[(m,)](
                d_routed, x, sort_order, dw_r, d,
                d_routed.stride(0), d_routed.stride(1),
                x.stride(0), x.stride(1),
                int(top_k), BLOCK_D=block_d,
                num_warps=4 if block_d >= 256 else 2,
            )
        del d_routed

    return dx, dw_r, dupw, dupb, dgatew, dgateb


@moe_stage1_up_backward.register_fake
def _moe_stage1_up_backward_fake(
    d_hidden: torch.Tensor,
    x: torch.Tensor,
    weights: Optional[torch.Tensor],
    up_w: torch.Tensor,
    gate_w: Optional[torch.Tensor],
    offsets: torch.Tensor,
    inv_order: torch.Tensor,
    sort_order: torch.Tensor,
    routed_inputs: torch.Tensor,
    pre_act: torch.Tensor,
    num_experts: int,
    top_k: int,
    act_code: int,
    needs_dx: bool,
    needs_dw_router: bool,
    needs_dupw: bool,
    needs_dupb: bool,
    needs_dgatew: bool,
    needs_dgateb: bool,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    n, d = x.shape
    m = sort_order.shape[0]
    h = up_w.shape[1]
    is_swiglu = act_code == 0
    return (
        x.new_empty((n, d)) if needs_dx else x.new_empty((0, 0)),
        weights.new_empty((m,)) if (weights is not None and needs_dw_router) else x.new_empty((0,)),
        up_w.new_empty((num_experts, h, d)) if needs_dupw else up_w.new_empty((0, 0, 0)),
        up_w.new_empty((num_experts, h)) if needs_dupb else up_w.new_empty((0, 0)),
        up_w.new_empty((num_experts, h, d)) if (is_swiglu and needs_dgatew) else up_w.new_empty((0, 0, 0)),
        up_w.new_empty((num_experts, h)) if (is_swiglu and needs_dgateb) else up_w.new_empty((0, 0)),
    )


def _pytorch_stage1_bwd_differentiable(
    d_hidden: torch.Tensor,
    x: torch.Tensor,
    weights: Optional[torch.Tensor],
    up_w: torch.Tensor,
    up_b: Optional[torch.Tensor],
    gate_w: Optional[torch.Tensor],
    gate_b: Optional[torch.Tensor],
    offsets: torch.Tensor,
    sort_order: torch.Tensor,
    top_k: int,
    act_code: int,
    needs_dx: bool,
    needs_dw_router: bool,
    needs_dupw: bool,
    needs_dupb: bool,
    needs_dgatew: bool,
    needs_dgateb: bool,
):
    """Exact local differentiable Stage 1 VJP preserving all 2nd-order curvature."""
    order_l = sort_order.to(torch.int64)
    token_ids = torch.div(order_l, top_k, rounding_mode="floor")
    routed_x = x.index_select(0, token_ids)
    if weights is not None:
        flat_w = weights.reshape(-1)
        w_sorted = flat_w.index_select(0, order_l)
        routed = routed_x * w_sorted.to(routed_x.dtype).unsqueeze(-1)
    else:
        flat_w = w_sorted = None
        routed = routed_x

    num_experts = up_w.shape[0]
    offs_cpu = offsets.detach().cpu().tolist()
    need_dr = needs_dx or needs_dw_router
    d_routed_parts = [] if need_dr else None
    dupw_parts = [] if needs_dupw else None
    dupb_parts = [] if needs_dupb else None
    dgatew_parts = [] if needs_dgatew else None
    dgateb_parts = [] if needs_dgateb else None

    prev = 0
    for e in range(num_experts):
        end = offs_cpu[e]
        if end == prev:
            if needs_dupw:
                dupw_parts.append(up_w.new_zeros((up_w.shape[1], up_w.shape[2])))
            if needs_dupb:
                dupb_parts.append(up_b.new_zeros((up_b.shape[1],)))
            if needs_dgatew:
                dgatew_parts.append(gate_w.new_zeros((gate_w.shape[1], gate_w.shape[2])))
            if needs_dgateb:
                dgateb_parts.append(gate_b.new_zeros((gate_b.shape[1],)))
            continue
        x_e = routed[prev:end]
        dh_e = d_hidden[prev:end]
        u_e = F.linear(x_e, up_w[e], None if up_b is None else up_b[e])
        if act_code == 0:
            g_e = F.linear(x_e, gate_w[e], None if gate_b is None else gate_b[e])
            sig = torch.sigmoid(g_e.float())
            silu_g = g_e.float() * sig
            du_e = (dh_e.float() * silu_g).to(x_e.dtype)
            dg_e = (dh_e.float() * u_e.float() * (sig * (1.0 + g_e.float() * (1.0 - sig)))).to(x_e.dtype)
            if need_dr:
                d_routed_parts.append(dg_e @ gate_w[e] + du_e @ up_w[e])
            if needs_dgatew:
                dgatew_parts.append(dg_e.transpose(0, 1) @ x_e)
            if needs_dgateb:
                dgateb_parts.append(dg_e.sum(dim=0))
            if needs_dupw:
                dupw_parts.append(du_e.transpose(0, 1) @ x_e)
            if needs_dupb:
                dupb_parts.append(du_e.sum(dim=0))
        else:
            if act_code == 4:
                sig = torch.sigmoid(u_e.float())
                du_e = (dh_e.float() * (sig * (1.0 + u_e.float() * (1.0 - sig)))).to(x_e.dtype)
            else:
                du_e = _apply_mlp_activation_bwd(dh_e, u_e, act_code)
            if need_dr:
                d_routed_parts.append(du_e @ up_w[e])
            if needs_dupw:
                dupw_parts.append(du_e.transpose(0, 1) @ x_e)
            if needs_dupb:
                dupb_parts.append(du_e.sum(dim=0))
        prev = end

    dupw = torch.stack(dupw_parts, dim=0) if needs_dupw else None
    dupb = torch.stack(dupb_parts, dim=0) if needs_dupb else None
    dgatew = torch.stack(dgatew_parts, dim=0) if needs_dgatew else None
    dgateb = torch.stack(dgateb_parts, dim=0) if needs_dgateb else None

    grad_x = grad_w = None
    if need_dr:
        d_routed = (
            d_routed_parts[0]
            if len(d_routed_parts) == 1
            else (torch.cat(d_routed_parts, dim=0) if d_routed_parts else routed.new_zeros(routed.shape))
        )
        if weights is not None:
            if needs_dx:
                contrib = d_routed * w_sorted.to(d_routed.dtype).unsqueeze(-1)
                grad_x = d_routed.new_zeros(x.shape).index_add(0, token_ids, contrib.to(x.dtype))
            if needs_dw_router:
                dw_s = (d_routed.float() * routed_x.float()).sum(dim=-1).to(weights.dtype)
                grad_w = flat_w.new_zeros(flat_w.shape).index_copy(0, order_l, dw_s).reshape(weights.shape)
        elif needs_dx:
            grad_x = d_routed.new_zeros(x.shape).index_add(0, token_ids, d_routed.to(x.dtype))

    return grad_x, grad_w, dupw, dupb, dgatew, dgateb


def _pytorch_stage2_bwd_differentiable(
    dout: torch.Tensor,
    hidden: torch.Tensor,
    down_w: torch.Tensor,
    down_b: Optional[torch.Tensor],
    weights: Optional[torch.Tensor],
    offsets: torch.Tensor,
    sort_order: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
    needs_dhidden: bool,
    needs_ddownw: bool,
    needs_ddownb: bool,
    needs_dw_router: bool,
):
    """Exact local differentiable Stage 2 VJP preserving all 2nd-order curvature."""
    order_l = sort_order.to(torch.int64)
    token_ids = torch.div(order_l, top_k, rounding_mode="floor")
    dout_sel = dout.index_select(0, token_ids)
    if routed_scaling_factor != 1.0:
        dout_sel = dout_sel * routed_scaling_factor

    num_experts = down_w.shape[0]
    offs_cpu = offsets.detach().cpu().tolist()
    grad_w_router = None
    if weights is not None:
        flat_w = weights.reshape(-1)
        w_sorted = flat_w.index_select(0, order_l)
        d_expert_out = (dout_sel * w_sorted.to(dout_sel.dtype).unsqueeze(-1)).to(hidden.dtype)
        if needs_dw_router:
            # Recompute expert_out differentiably from (hidden, down_w, down_b)
            eo_parts = []
            prev = 0
            for e in range(num_experts):
                end = offs_cpu[e]
                if end > prev:
                    eo_parts.append(F.linear(hidden[prev:end], down_w[e], None if down_b is None else down_b[e]))
                prev = end
            expert_out_diff = (
                eo_parts[0]
                if len(eo_parts) == 1
                else (torch.cat(eo_parts, dim=0) if eo_parts else dout_sel.new_zeros(dout_sel.shape))
            )
            dw_s = (dout_sel.float() * expert_out_diff.float()).sum(dim=-1).to(weights.dtype)
            grad_w_router = flat_w.new_zeros(flat_w.shape).index_copy(0, order_l, dw_s).reshape(weights.shape)
    else:
        d_expert_out = dout_sel.to(hidden.dtype)

    d_hidden, ddownw, ddownb = _pytorch_grouped_mm_bwd_differentiable(
        d_expert_out, hidden, down_w, offsets, needs_dhidden, needs_ddownw, needs_ddownb
    )
    return d_hidden, ddownw, ddownb, grad_w_router


def _moe_stage1_setup_context(ctx, inputs, output):
    x, indices, weights, up_w, up_b, gate_w, gate_b, num_experts, top_k, act_code = inputs
    _, offsets, inv_order, sort_order, routed_inputs, pre_act = output
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(offsets, inv_order, sort_order, routed_inputs, pre_act)
    ctx.save_for_backward(
        x,
        weights,
        up_w,
        up_b,
        gate_w,
        gate_b,
        offsets,
        inv_order,
        sort_order,
        routed_inputs,
        pre_act,
    )
    ctx.num_experts = num_experts
    ctx.top_k = top_k
    ctx.act_code = act_code
    ctx.has_up_b = up_b is not None
    ctx.has_gate_b = gate_b is not None
    ctx.n_tokens = x.shape[0]
    ctx.d_model = x.shape[1]
    ctx.x_dtype = x.dtype
    ctx.weights_shape = weights.shape if weights is not None else None


def _moe_stage1_autograd_bwd(ctx, d_hidden, *_unused):
    x, weights, up_w, up_b, gate_w, gate_b, offsets, inv_order, sort_order, routed_inputs, pre_act = ctx.saved_tensors
    needs_dx = ctx.needs_input_grad[0]
    needs_dw_router = (weights is not None) and ctx.needs_input_grad[2]
    needs_dupw = ctx.needs_input_grad[3]
    needs_dupb = ctx.has_up_b and ctx.needs_input_grad[4]
    needs_dgatew = (ctx.act_code == 0) and ctx.needs_input_grad[5]
    needs_dgateb = (ctx.act_code == 0) and ctx.has_gate_b and ctx.needs_input_grad[6]

    if d_hidden is None:
        return (None,) * 10

    if torch.is_grad_enabled():
        grad_x, grad_w, dupw, dupb, dgatew, dgateb = _pytorch_stage1_bwd_differentiable(
            d_hidden, x, weights, up_w, up_b, gate_w, gate_b,
            offsets, sort_order, ctx.top_k, ctx.act_code,
            needs_dx, needs_dw_router, needs_dupw, needs_dupb, needs_dgatew, needs_dgateb,
        )
        return grad_x, None, grad_w, dupw, dupb, dgatew, dgateb, None, None, None

    dx, dw_r, dupw, dupb, dgatew, dgateb = torch.ops.hndl.moe_stage1_up_backward(
        d_hidden, x, weights, up_w, gate_w,
        offsets, inv_order, sort_order, routed_inputs, pre_act,
        ctx.num_experts, ctx.top_k, ctx.act_code,
        needs_dx, needs_dw_router, needs_dupw, needs_dupb, needs_dgatew, needs_dgateb,
    )
    return (
        dx if needs_dx else None,
        None,
        dw_r.reshape(ctx.weights_shape) if needs_dw_router else None,
        dupw if needs_dupw else None,
        dupb if needs_dupb else None,
        dgatew if needs_dgatew else None,
        dgateb if needs_dgateb else None,
        None, None, None,
    )


moe_stage1_up.register_autograd(_moe_stage1_autograd_bwd, setup_context=_moe_stage1_setup_context)


@torch.library.custom_op("hndl::moe_stage2_down", mutates_args=())
def moe_stage2_down(
    hidden: torch.Tensor,
    down_w: torch.Tensor,
    down_b: Optional[torch.Tensor],
    offsets: torch.Tensor,
    inv_order: torch.Tensor,
    sort_order: torch.Tensor,
    weights: Optional[torch.Tensor],
    top_k: int,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    expert_out = _launch_grouped_gemm_fwd(hidden, down_w, down_b, offsets)
    flat_w = weights.reshape(-1) if weights is not None else None
    out = _launch_unpermute_fwd(expert_out, inv_order, flat_w, int(top_k), float(routed_scaling_factor))
    return out, expert_out


@moe_stage2_down.register_fake
def _moe_stage2_down_fake(
    hidden: torch.Tensor,
    down_w: torch.Tensor,
    down_b: Optional[torch.Tensor],
    offsets: torch.Tensor,
    inv_order: torch.Tensor,
    sort_order: torch.Tensor,
    weights: Optional[torch.Tensor],
    top_k: int,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = hidden.shape[0]
    d = down_w.shape[1]
    return hidden.new_empty((m // top_k, d)), hidden.new_empty((m, d))


@torch.library.custom_op("hndl::moe_stage2_down_backward", mutates_args=())
def moe_stage2_down_backward(
    dout: torch.Tensor,
    hidden: torch.Tensor,
    down_w: torch.Tensor,
    offsets: torch.Tensor,
    sort_order: torch.Tensor,
    weights: Optional[torch.Tensor],
    expert_out: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
    needs_dhidden: bool,
    needs_ddownw: bool,
    needs_ddownb: bool,
    needs_dw_router: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, h = hidden.shape
    num_experts, d, _ = down_w.shape
    has_w = weights is not None

    if m == 0 or d == 0 or h == 0:
        d_hidden = torch.zeros((m, h), device=hidden.device, dtype=hidden.dtype) if needs_dhidden else hidden.new_empty((0, 0))
        ddownw = torch.zeros((num_experts, d, h), device=down_w.device, dtype=down_w.dtype) if needs_ddownw else down_w.new_empty((0, 0, 0))
        ddownb = torch.zeros((num_experts, d), device=down_w.device, dtype=down_w.dtype) if needs_ddownb else down_w.new_empty((0, 0))
        dw_r = (
            torch.zeros((m,), device=weights.device, dtype=weights.dtype)
            if (has_w and needs_dw_router)
            else hidden.new_empty((0,))
        )
        return d_hidden, ddownw, ddownb, dw_r

    d_hidden = hidden.new_empty((0, 0))
    ddownw = down_w.new_empty((0, 0, 0))
    ddownb = down_w.new_empty((0, 0))
    dw_r = hidden.new_empty((0,))

    prec = _dot_precision(hidden.dtype)
    num_sms, _, _ = _device_info(hidden.device)
    need_d_expert_out = needs_dhidden or needs_ddownw or needs_ddownb
    d_expert_out = torch.empty((m, d), device=hidden.device, dtype=hidden.dtype) if need_d_expert_out else hidden.new_empty((0, 0))

    block_d = min(1024, triton.next_power_of_2(max(16, d)))
    flat_w = _align_1d(weights.reshape(-1)) if has_w else dout
    if has_w and needs_dw_router:
        dw_r = torch.empty((m,), device=weights.device, dtype=weights.dtype)
        _moe_unpermute_bwd_kernel[(m,)](
            dout, expert_out, sort_order, flat_w, d_expert_out, dw_r, d,
            dout.stride(0), dout.stride(1),
            expert_out.stride(0), expert_out.stride(1),
            d_expert_out.stride(0) if need_d_expert_out else 0,
            d_expert_out.stride(1) if need_d_expert_out else 0,
            int(top_k), float(routed_scaling_factor),
            HAS_WEIGHTS=True, COMPUTE_DY=need_d_expert_out, COMPUTE_DW=True,
            BLOCK_D=block_d, num_warps=4 if block_d >= 256 else 2,
        )
    elif need_d_expert_out:
        _moe_unpermute_bwd_dy_only_kernel[(m, triton.cdiv(d, block_d))](
            dout, sort_order, flat_w, d_expert_out, d,
            dout.stride(0), dout.stride(1),
            d_expert_out.stride(0), d_expert_out.stride(1),
            int(top_k), float(routed_scaling_factor),
            HAS_WEIGHTS=has_w, BLOCK_D=block_d,
            num_warps=4 if block_d >= 256 else 2,
        )

    if needs_dhidden:
        d_hidden = torch.empty((m, h), device=hidden.device, dtype=hidden.dtype)
        if _can_use_native_grouped_mm(d_expert_out, down_w.transpose(1, 2), None):
            d_hidden.copy_(torch._grouped_mm(d_expert_out, down_w, offsets))
        else:
            bm, bn, bk, warps, stages, sm_mult = _select_fwd_tiles(m, num_experts, h, d, d_expert_out.dtype)
            _grouped_gemm_fwd_kernel[(num_sms * sm_mult,)](
                d_expert_out, down_w, d_expert_out, d_hidden, offsets,
                num_experts, h, d,
                d_expert_out.stride(0), d_expert_out.stride(1),
                down_w.stride(0), down_w.stride(2), down_w.stride(1),
                0, 0,
                d_hidden.stride(0), d_hidden.stride(1),
                HAS_BIAS=False, INPUT_PRECISION=prec,
                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_SIZE_M=4,
                num_warps=warps, num_stages=stages,
            )

    if needs_ddownw:
        ddownw = torch.empty((num_experts, d, h), device=down_w.device, dtype=down_w.dtype)
        if needs_ddownb:
            ddownb = torch.empty((num_experts, d), device=down_w.device, dtype=down_w.dtype)
        if not needs_ddownb and _can_use_native_grouped_mm(hidden, down_w, None):
            ddownw.copy_(torch._grouped_mm(d_expert_out.transpose(0, 1), hidden, offsets))
        else:
            bm, bn, bk, warps, stages = _select_dw_tiles(m, num_experts, d, h, hidden.dtype)
            db_arg = ddownb if needs_ddownb else ddownw
            _grouped_gemm_dw_kernel[(triton.cdiv(d, bn), triton.cdiv(h, bk), num_experts)](
                d_expert_out, hidden, ddownw, db_arg, offsets, d, h,
                d_expert_out.stride(0), d_expert_out.stride(1),
                hidden.stride(0), hidden.stride(1),
                ddownw.stride(0), ddownw.stride(1), ddownw.stride(2),
                ddownb.stride(0) if needs_ddownb else 0,
                ddownb.stride(1) if needs_ddownb else 0,
                COMPUTE_DB=needs_ddownb, INPUT_PRECISION=prec,
                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                num_warps=warps, num_stages=stages,
            )
    elif needs_ddownb:
        ddownb = torch.empty((num_experts, d), device=down_w.device, dtype=down_w.dtype)
        bn = 64 if d > 32 else 32
        _grouped_bias_grad_kernel[(triton.cdiv(d, bn), num_experts)](
            d_expert_out, ddownb, offsets, d, 0,
            d_expert_out.stride(0), d_expert_out.stride(1),
            ddownb.stride(0), ddownb.stride(1),
            BLOCK_M=64, BLOCK_N=bn, num_warps=4,
        )

    del d_expert_out
    return d_hidden, ddownw, ddownb, dw_r


@moe_stage2_down_backward.register_fake
def _moe_stage2_down_backward_fake(
    dout: torch.Tensor,
    hidden: torch.Tensor,
    down_w: torch.Tensor,
    offsets: torch.Tensor,
    sort_order: torch.Tensor,
    weights: Optional[torch.Tensor],
    expert_out: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
    needs_dhidden: bool,
    needs_ddownw: bool,
    needs_ddownb: bool,
    needs_dw_router: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, h = hidden.shape
    num_experts, d, _ = down_w.shape
    return (
        hidden.new_empty((m, h)) if needs_dhidden else hidden.new_empty((0, 0)),
        down_w.new_empty((num_experts, d, h)) if needs_ddownw else down_w.new_empty((0, 0, 0)),
        down_w.new_empty((num_experts, d)) if needs_ddownb else down_w.new_empty((0, 0)),
        weights.new_empty((m,)) if (weights is not None and needs_dw_router) else hidden.new_empty((0,)),
    )


def _moe_stage2_setup_context(ctx, inputs, output):
    hidden, down_w, down_b, offsets, inv_order, sort_order, weights, top_k, routed_scaling_factor = inputs
    _, expert_out = output
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(expert_out)
    ctx.save_for_backward(
        hidden,
        down_w,
        down_b,
        offsets,
        sort_order,
        weights,
        expert_out if weights is not None else None,
    )
    ctx.top_k = top_k
    ctx.routed_scaling_factor = routed_scaling_factor
    ctx.has_down_b = down_b is not None
    ctx.weights_shape = weights.shape if weights is not None else None


def _moe_stage2_autograd_bwd(ctx, dout, *_unused):
    hidden, down_w, down_b, offsets, sort_order, weights, expert_out = ctx.saved_tensors
    needs_dhidden = ctx.needs_input_grad[0]
    needs_ddownw = ctx.needs_input_grad[1]
    needs_ddownb = ctx.has_down_b and ctx.needs_input_grad[2]
    needs_dw_router = (weights is not None) and ctx.needs_input_grad[6]

    if dout is None:
        return (None,) * 9

    if torch.is_grad_enabled():
        d_hidden, ddownw, ddownb, grad_w_router = _pytorch_stage2_bwd_differentiable(
            dout, hidden, down_w, down_b, weights, offsets, sort_order,
            ctx.top_k, ctx.routed_scaling_factor,
            needs_dhidden, needs_ddownw, needs_ddownb, needs_dw_router,
        )
        return d_hidden, ddownw, ddownb, None, None, None, grad_w_router, None, None

    eo_ref = expert_out if expert_out is not None else dout.new_empty((hidden.shape[0], down_w.shape[1]), dtype=hidden.dtype)
    d_hidden, ddownw, ddownb, dw_r = torch.ops.hndl.moe_stage2_down_backward(
        dout, hidden, down_w, offsets, sort_order, weights, eo_ref,
        ctx.top_k, ctx.routed_scaling_factor,
        needs_dhidden, needs_ddownw, needs_ddownb, needs_dw_router,
    )
    return (
        d_hidden if needs_dhidden else None,
        ddownw if needs_ddownw else None,
        ddownb if needs_ddownb else None,
        None, None, None,
        dw_r.reshape(ctx.weights_shape) if needs_dw_router else None,
        None, None,
    )


moe_stage2_down.register_autograd(_moe_stage2_autograd_bwd, setup_context=_moe_stage2_setup_context)


def fused_moe_routing(indices: torch.Tensor, num_experts: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sort routed expert IDs and build zero-sync GPU routing metadata.

    Returns ``(offsets[E], inv_order[M], sort_order_i32[M])``.
    """
    flat_ids = indices.reshape(-1).to(torch.int32)
    sorted_ids, sort_order = torch.sort(flat_ids)
    return torch.ops.hndl.moe_routing_meta(sorted_ids, sort_order, int(num_experts))


def fused_grouped_moe_forward(
    flat: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    *,
    num_experts: int,
    top_k: int,
    expert_kind: str,
    activation_name: str,
    up_w: torch.Tensor,
    up_b: Optional[torch.Tensor],
    down_w: torch.Tensor,
    down_b: Optional[torch.Tensor],
    gate_w: Optional[torch.Tensor],
    gate_b: Optional[torch.Tensor],
    compute_dtype: torch.dtype,
    pre_weight: bool,
    routed_scaling_factor: float,
    guard_down=None,
) -> torch.Tensor:
    """Execute the full zero-sync fused grouped MoE forward pass in two memory-pipelined stages."""
    act_code = 0 if expert_kind == "swiglu" else _ACT_CODES[activation_name]
    x_in = flat if flat.dtype == compute_dtype else flat.to(compute_dtype)
    hidden, offsets, inv_order, sort_order, _, _ = torch.ops.hndl.moe_stage1_up(
        x_in,
        indices,
        weights if pre_weight else None,
        up_w,
        up_b,
        gate_w,
        gate_b,
        int(num_experts),
        int(top_k),
        int(act_code),
    )
    if guard_down is not None:
        hidden = guard_down(hidden)
    out, _ = torch.ops.hndl.moe_stage2_down(
        hidden,
        down_w,
        down_b,
        offsets,
        inv_order,
        sort_order,
        None if pre_weight else weights,
        int(top_k),
        float(routed_scaling_factor),
    )
    return out
