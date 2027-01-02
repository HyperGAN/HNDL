"""Optional Meta ``helion`` tile-kernel provider adapter + native Helion kernels.

Defines clean, training-complete (forward + backward) Helion tile kernels for:
- ``rms_norm`` (fp32 variance accumulation, exact ``dX`` and ``dW`` backward,
  supporting ``zero_centered=True`` and ``affine=False``)
- ``swiglu`` (fused ``silu(gate) * up`` forward + register-recomputed backward)

The Helion kernels are constructed lazily only when ``helion`` is installed so
importing this module never requires ``helion`` as a hard dependency.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch.autograd.function import once_differentiable

from ..registry import BaseKernelProvider, KernelContext, KernelFallbackError, ProviderTier
from ._common import import_optional, module_available


@dataclass(frozen=True)
class HelionKernelBundle:
    """Compiled Helion forward/backward tile kernels for one ``(helion, hl)`` pair."""

    rms_norm_fwd: Callable[..., Any]
    rms_norm_bwd_dx: Callable[..., Any]
    rms_norm_bwd_dw: Callable[..., Any]
    swiglu_fwd: Callable[..., Any]
    swiglu_bwd: Callable[..., Any]


_KERNEL_CACHE: dict[tuple[int, int], HelionKernelBundle] = {}


def build_helion_kernels(helion_mod: Any | None = None, hl_mod: Any | None = None) -> HelionKernelBundle:
    """Build (or fetch cached) Helion tile kernels for RMSNorm and SwiGLU.

    Uses ``@helion.kernel()`` with ``hl.tile(...)`` loops that compile down to
    Triton / CuTe-DSL / TileIR when ``helion`` is installed.
    """
    if helion_mod is None:
        helion_mod = import_optional("helion")
    if hl_mod is None:
        hl_mod = import_optional("helion.language")
        if hl_mod is None and helion_mod is not None:
            hl_mod = getattr(helion_mod, "language", None)
    if helion_mod is None or hl_mod is None:
        raise ImportError("optional package 'helion' (with 'helion.language') is not installed")

    key = (id(helion_mod), id(hl_mod))
    cached = _KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    @helion_mod.kernel()
    def rms_norm_fwd(
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, n = x.size()
        out = torch.empty_like(x)
        rstd = torch.empty([m], dtype=torch.float32, device=x.device)
        for tile_m in hl_mod.tile(m):
            x_tile = x[tile_m, :].to(torch.float32)
            mean_sq = torch.mean(x_tile * x_tile, dim=-1)
            inv_rms = torch.rsqrt(mean_sq + eps)
            rstd[tile_m] = inv_rms
            normed = (x_tile * inv_rms[:, None]).to(x.dtype)
            out[tile_m, :] = normed * weight[:]
        return out, rstd

    @helion_mod.kernel()
    def rms_norm_bwd_dx(
        dy: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        rstd: torch.Tensor,
    ) -> torch.Tensor:
        m, _ = x.size()
        dx = torch.empty_like(x)
        for tile_m in hl_mod.tile(m):
            x_tile = x[tile_m, :].to(torch.float32)
            dy_tile = dy[tile_m, :].to(torch.float32)
            inv_rms = rstd[tile_m][:, None]
            w_tile = weight[:].to(torch.float32)
            normed = x_tile * inv_rms
            dy_w = dy_tile * w_tile
            dot = torch.mean(dy_w * normed, dim=-1, keepdim=True)
            dx_tile = (dy_w - normed * dot) * inv_rms
            dx[tile_m, :] = dx_tile.to(x.dtype)
        return dx

    @helion_mod.kernel()
    def rms_norm_bwd_dw(
        dy: torch.Tensor,
        x: torch.Tensor,
        rstd: torch.Tensor,
        weight_dtype_ref: torch.Tensor,
    ) -> torch.Tensor:
        # Parallel CTA grid over hidden columns tile_n; each CTA runs a sequential
        # reduction over rows tile_m in registers (race-free under Helion grid semantics).
        m, n = x.size()
        dw = torch.empty([n], dtype=weight_dtype_ref.dtype, device=x.device)
        for tile_n in hl_mod.tile(n):
            acc = torch.zeros_like(weight_dtype_ref[tile_n], dtype=torch.float32)
            for tile_m in hl_mod.tile(m):
                x_tile = x[tile_m, tile_n].to(torch.float32)
                dy_tile = dy[tile_m, tile_n].to(torch.float32)
                inv_rms = rstd[tile_m][:, None]
                acc = acc + torch.sum(dy_tile * (x_tile * inv_rms), dim=0)
            dw[tile_n] = acc.to(weight_dtype_ref.dtype)
        return dw

    @helion_mod.kernel()
    def swiglu_fwd(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        m, n = gate.size()
        out = torch.empty_like(gate)
        for tile_m, tile_n in hl_mod.tile([m, n]):
            g = gate[tile_m, tile_n].to(torch.float32)
            u = up[tile_m, tile_n].to(torch.float32)
            sig = torch.sigmoid(g)
            out[tile_m, tile_n] = (g * sig * u).to(gate.dtype)
        return out

    @helion_mod.kernel()
    def swiglu_bwd(
        dy: torch.Tensor,
        gate: torch.Tensor,
        up: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, n = gate.size()
        dgate = torch.empty_like(gate)
        dup = torch.empty_like(up)
        for tile_m, tile_n in hl_mod.tile([m, n]):
            g = gate[tile_m, tile_n].to(torch.float32)
            u = up[tile_m, tile_n].to(torch.float32)
            dout = dy[tile_m, tile_n].to(torch.float32)
            sig = torch.sigmoid(g)
            silu_g = g * sig
            dup[tile_m, tile_n] = (dout * silu_g).to(up.dtype)
            dsilu = sig * (1.0 + g * (1.0 - sig))
            dgate[tile_m, tile_n] = (dout * u * dsilu).to(gate.dtype)
        return dgate, dup

    bundle = HelionKernelBundle(
        rms_norm_fwd=rms_norm_fwd,
        rms_norm_bwd_dx=rms_norm_bwd_dx,
        rms_norm_bwd_dw=rms_norm_bwd_dw,
        swiglu_fwd=swiglu_fwd,
        swiglu_bwd=swiglu_bwd,
    )
    _KERNEL_CACHE[key] = bundle
    return bundle


def reset_helion_kernel_cache() -> None:
    """Clear cached compiled Helion kernel bundles."""
    _KERNEL_CACHE.clear()


class _HelionRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        bundle: HelionKernelBundle,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        w_1d = weight.contiguous()
        out_2d, rstd = bundle.rms_norm_fwd(x_2d, w_1d, float(eps))
        ctx.save_for_backward(x_2d, w_1d, rstd)
        ctx.orig_shape = orig_shape
        ctx.bundle = bundle
        return out_2d.reshape(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        x_2d, w_1d, rstd = ctx.saved_tensors
        dy_2d = dy.reshape(-1, ctx.orig_shape[-1]).contiguous()
        dx = (
            ctx.bundle.rms_norm_bwd_dx(dy_2d, x_2d, w_1d, rstd).reshape(ctx.orig_shape)
            if ctx.needs_input_grad[0]
            else None
        )
        dw = ctx.bundle.rms_norm_bwd_dw(dy_2d, x_2d, rstd, w_1d) if ctx.needs_input_grad[1] else None
        return dx, dw, None, None


class _HelionSwiGLUActFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        gate: torch.Tensor,
        up: torch.Tensor,
        bundle: HelionKernelBundle,
    ) -> torch.Tensor:
        orig_shape = gate.shape
        gate_2d = gate.reshape(-1, orig_shape[-1]).contiguous()
        up_2d = up.reshape(-1, orig_shape[-1]).contiguous()
        out_2d = bundle.swiglu_fwd(gate_2d, up_2d)
        ctx.save_for_backward(gate_2d, up_2d)
        ctx.orig_shape = orig_shape
        ctx.bundle = bundle
        return out_2d.reshape(orig_shape)

    @staticmethod
    @once_differentiable
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        gate_2d, up_2d = ctx.saved_tensors
        dy_2d = dy.reshape(-1, ctx.orig_shape[-1]).contiguous()
        dgate_2d, dup_2d = ctx.bundle.swiglu_bwd(dy_2d, gate_2d, up_2d)
        dgate = dgate_2d.reshape(ctx.orig_shape) if ctx.needs_input_grad[0] else None
        dup = dup_2d.reshape(ctx.orig_shape) if ctx.needs_input_grad[1] else None
        return dgate, dup, None


class HelionProvider(BaseKernelProvider):
    """Pluggable provider backed by Meta ``helion`` tile kernels."""

    name = "helion"
    tier = int(ProviderTier.EXTERNAL_SOTA)
    priority = 210
    supported_ops = frozenset({"rms_norm", "swiglu"})
    min_sm = (8, 0)
    allowed_dtypes = (torch.float16, torch.bfloat16, torch.float32)

    def is_available(self) -> bool:
        return module_available("helion")

    def unavailable_reason(self) -> str:
        return "optional package 'helion' is not installed"

    def supports(self, op_name: str, ctx: KernelContext) -> tuple[bool, str | None]:
        ok, reason = self.check_common(op_name, ctx)
        if not ok:
            return False, reason

        if op_name == "rms_norm":
            if bool(ctx.arg("channel_first", False)):
                return False, "helion rms_norm does not support channel_first=True"
            if not ctx.tensors:
                return False, "helion rms_norm requires input tensor"
            x = ctx.tensors[0]
            if x.numel() == 0 or x.ndim < 2:
                return False, "helion rms_norm requires non-empty rank >= 2 input"
            if len(ctx.tensors) >= 2 and ctx.tensors[1].dtype != x.dtype:
                return (
                    False,
                    f"helion rms_norm requires matching input ({x.dtype}) and weight ({ctx.tensors[1].dtype}) dtypes",
                )
            if ctx.device is not None and torch.is_autocast_enabled(ctx.device.type) and x.dtype != torch.float32:
                return False, "autocast active promotes rms_norm output to float32"
            return True, None

        if op_name == "swiglu":
            if len(ctx.tensors) < 2:
                return False, "helion swiglu requires (gate, up)"
            gate, up = ctx.tensors[0], ctx.tensors[1]
            if gate.numel() == 0 or gate.ndim < 2 or gate.shape != up.shape or gate.dtype != up.dtype:
                return False, "helion swiglu requires non-empty matching rank >= 2 (gate, up)"
            return True, None

        return False, f"unsupported op {op_name!r}"

    def get_kernel(self, op_name: str, ctx: KernelContext) -> Callable[..., Any]:
        try:
            bundle = build_helion_kernels()
        except ImportError as exc:
            raise KernelFallbackError(str(exc)) from exc

        if op_name == "rms_norm":
            def _run_rms_norm(
                x: torch.Tensor,
                weight: torch.Tensor | None = None,
                *,
                eps: float = 1e-6,
                zero_centered: bool = False,
                **_: Any,
            ) -> torch.Tensor:
                if weight is None:
                    w_eff = torch.ones(x.shape[-1], device=x.device, dtype=x.dtype)
                elif zero_centered:
                    w_eff = 1.0 + weight
                else:
                    w_eff = weight
                return _HelionRMSNormFn.apply(x, w_eff, eps, bundle)

            return _run_rms_norm

        if op_name == "swiglu":
            def _run_swiglu(gate: torch.Tensor, up: torch.Tensor, **_: Any) -> torch.Tensor:
                return _HelionSwiGLUActFn.apply(gate, up, bundle)

            return _run_swiglu

        raise KernelFallbackError(f"helion does not implement {op_name!r}")
