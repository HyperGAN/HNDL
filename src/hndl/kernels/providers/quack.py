"""Optional ``quack`` (CuTe-DSL speed-of-light reductions) kernel provider adapter.

Supports:
- ``rms_norm`` via ``quack.rmsnorm``
- ``layer_norm`` via ``quack.layernorm``
- ``softmax`` via ``quack.softmax``
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from ..registry import BaseKernelProvider, KernelContext, KernelFallbackError, ProviderTier
from ._common import accepts_kwarg, module_available, resolve_attr

_MAX_QUACK_HIDDEN = 65536


def _find_quack_fn(candidates: tuple[tuple[str, str], ...]) -> Callable[..., Any] | None:
    for mod_path, attr in candidates:
        fn = resolve_attr(mod_path, attr)
        if callable(fn):
            return fn
    return None


class QuackProvider(BaseKernelProvider):
    """Pluggable provider backed by CuTe-DSL ``quack`` speed-of-light kernels."""

    name = "quack"
    tier = int(ProviderTier.EXTERNAL_SOTA)
    priority = 250
    supported_ops = frozenset({"rms_norm", "layer_norm", "softmax"})
    min_sm = (9, 0)
    allowed_dtypes = (torch.float16, torch.bfloat16, torch.float32)

    def is_available(self) -> bool:
        return module_available("quack")

    def unavailable_reason(self) -> str:
        return "optional package 'quack' (CuTe-DSL kernels) is not installed"

    def _rmsnorm_fn(self) -> Callable[..., Any] | None:
        return _find_quack_fn((
            ("quack.rmsnorm", "rmsnorm"),
            ("quack", "rmsnorm"),
        ))

    def _layernorm_fn(self) -> Callable[..., Any] | None:
        return _find_quack_fn((
            ("quack.layernorm", "layernorm"),
            ("quack", "layernorm"),
        ))

    def _softmax_fn(self) -> Callable[..., Any] | None:
        return _find_quack_fn((
            ("quack.softmax", "softmax"),
            ("quack", "softmax"),
        ))

    def supports(self, op_name: str, ctx: KernelContext) -> tuple[bool, str | None]:
        ok, reason = self.check_common(op_name, ctx)
        if not ok:
            return False, reason
        if not ctx.tensors:
            return False, f"quack {op_name} requires input tensor"
        x = ctx.tensors[0]
        if x.numel() == 0 or x.ndim < 2:
            return False, f"quack {op_name} requires non-empty rank >= 2 input"
        width = int(x.shape[-1])
        if width > _MAX_QUACK_HIDDEN:
            return False, f"quack {op_name} width {width} exceeds {_MAX_QUACK_HIDDEN}"
        if ctx.device is not None and torch.is_autocast_enabled(ctx.device.type) and x.dtype != torch.float32:
            return False, f"autocast active promotes {op_name} output to float32"

        if op_name == "rms_norm":
            if bool(ctx.arg("channel_first", False)):
                return False, "quack rms_norm does not support channel_first=True"
            if len(ctx.tensors) >= 2 and ctx.tensors[1].dtype != x.dtype:
                return (
                    False,
                    f"quack rms_norm requires matching input ({x.dtype}) and weight ({ctx.tensors[1].dtype}) dtypes",
                )
            if width % 8 != 0:
                return False, f"quack rms_norm requires hidden dim divisible by 8, got {width}"
            if self._rmsnorm_fn() is None:
                return False, "quack.rmsnorm symbol not found"
            return True, None

        if op_name == "layer_norm":
            if len(ctx.tensors) < 2:
                return False, "quack layer_norm requires affine weight tensor"
            if any(t.dtype != x.dtype for t in ctx.tensors[1:]):
                return False, f"quack layer_norm requires matching input ({x.dtype}) and parameter dtypes"
            if width % 8 != 0:
                return False, f"quack layer_norm requires hidden dim divisible by 8, got {width}"
            if self._layernorm_fn() is None:
                return False, "quack.layernorm symbol not found"
            return True, None

        if op_name == "softmax":
            dim = int(ctx.arg("dim", -1))
            axis = dim + x.ndim if dim < 0 else dim
            if axis != x.ndim - 1:
                return False, f"quack softmax requires last-axis reduction (got dim={dim} on rank-{x.ndim})"
            if self._softmax_fn() is None:
                return False, "quack.softmax symbol not found"
            return True, None

        return False, f"unsupported op {op_name!r}"

    def get_kernel(self, op_name: str, ctx: KernelContext) -> Callable[..., Any]:
        if op_name == "rms_norm":
            fn = self._rmsnorm_fn()
            if fn is None:
                raise KernelFallbackError("quack.rmsnorm unavailable")
            return lambda x, weight=None, *, eps=1e-6, zero_centered=False, **_: self._run_rmsnorm(
                fn, x, weight, eps=eps, zero_centered=zero_centered
            )

        if op_name == "layer_norm":
            fn = self._layernorm_fn()
            if fn is None:
                raise KernelFallbackError("quack.layernorm unavailable")
            return lambda x, weight, bias=None, *, eps=1e-5, **_: self._run_layernorm(
                fn, x, weight, bias, eps=eps
            )

        if op_name == "softmax":
            fn = self._softmax_fn()
            if fn is None:
                raise KernelFallbackError("quack.softmax unavailable")
            return lambda x, **_: self._run_softmax(fn, x)

        raise KernelFallbackError(f"quack does not implement {op_name!r}")

    @staticmethod
    def _run_rmsnorm(
        fn: Callable[..., Any],
        x: torch.Tensor,
        weight: torch.Tensor | None,
        *,
        eps: float,
        zero_centered: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        w_in = None if weight is None else ((1.0 + weight) if zero_centered else weight)
        if w_in is None:
            w_in = torch.ones(orig_shape[-1], device=x.device, dtype=x.dtype)
        out = fn(x_2d, w_in, eps=eps) if accepts_kwarg(fn, "eps") else fn(x_2d, w_in, eps)
        return out.reshape(orig_shape)

    @staticmethod
    def _run_layernorm(
        fn: Callable[..., Any],
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        *,
        eps: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        if accepts_kwarg(fn, "bias"):
            out = fn(x_2d, weight, bias=bias, eps=eps)
        elif bias is not None:
            out = fn(x_2d, weight, bias, eps=eps) if accepts_kwarg(fn, "eps") else fn(x_2d, weight, bias, eps)
        else:
            out = fn(x_2d, weight, eps=eps) if accepts_kwarg(fn, "eps") else fn(x_2d, weight, eps)
        return out.reshape(orig_shape)

    @staticmethod
    def _run_softmax(fn: Callable[..., Any], x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        out = fn(x_2d)
        return out.reshape(orig_shape)
