"""Built-in Triton 3.9 zero-sync fused grouped MoE provider for ``hndl.kernels``.

Registers :class:`TritonMoEProvider` at :attr:`ProviderTier.BUILTIN_TRITON`
covering ``moe`` (``MixtureOfExperts`` and ``MoEBlockModule`` routing/permute).

Importing this module never imports ``triton``; ``hndl.kernels._triton_moe`` is
loaded lazily on first CUDA dispatch or via :meth:`TritonMoEProvider.ensure_loaded`
before ``torch.compile``.
"""

from __future__ import annotations

from collections.abc import Callable
import sys
from typing import Any

import torch

from ..registry import BaseKernelProvider, KernelContext, KernelFallbackError, ProviderTier
from ._common import import_optional, module_available

_MOE_MODULE_NAME = "hndl.kernels._triton_moe"


def _align_dtype(tensor: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor | None:
    return tensor if tensor is None or tensor.dtype == dtype else tensor.to(dtype)


class TritonMoEProvider(BaseKernelProvider):
    """Built-in Triton 3.9 fused grouped MoE provider (``ProviderTier.BUILTIN_TRITON``)."""

    name = "triton_moe"
    tier = int(ProviderTier.BUILTIN_TRITON)
    priority = 100
    supported_ops = frozenset({"moe"})
    supports_compile = True
    min_sm = (7, 0)
    allowed_dtypes = (torch.float16, torch.bfloat16, torch.float32)

    def __init__(self) -> None:
        self._mod: Any = None

    def unavailable_reason(self) -> str:
        return "built-in Triton fused MoE kernels require the 'triton' package"

    def is_available(self) -> bool:
        return module_available("triton")

    def _loaded_module(self) -> Any:
        if self._mod is not None:
            return self._mod
        mod = sys.modules.get(_MOE_MODULE_NAME)
        if mod is not None:
            self._mod = mod
        return mod

    def ensure_loaded(self) -> Any:
        mod = self._loaded_module()
        if mod is not None:
            return mod
        if not self.is_available():
            return None
        mod = import_optional(_MOE_MODULE_NAME)
        if mod is not None and getattr(mod, "_TRITON_AVAILABLE", False):
            self._mod = mod
            return mod
        return None

    def supports(self, op_name: str, ctx: KernelContext) -> tuple[bool, str | None]:
        ok, reason = self.check_common(op_name, ctx)
        if not ok:
            return False, reason
        if ctx.is_compiling and self._loaded_module() is None:
            return False, "Triton MoE kernels must be preloaded before torch.compile"
        dispatch = str(ctx.arg("dispatch", "auto"))
        if dispatch not in ("auto", "sparse"):
            return False, f"moe dispatch mode {dispatch!r} bypasses Triton fused MoE"
        compute_dtype = ctx.arg("compute_dtype", ctx.dtype)
        if compute_dtype is not None and compute_dtype not in self.allowed_dtypes:
            return False, f"unsupported compute dtype {compute_dtype}"
        if not ctx.tensors:
            return False, "moe requires input tensor"
        flat = ctx.tensors[0]
        if flat.ndim != 2:
            return False, f"moe expects 2D flattened input, got {flat.ndim}D"
        if not isinstance(flat.shape[0], torch.SymInt) and flat.shape[0] <= 0:
            return False, "empty token batch"
        return True, None

    def get_kernel(self, op_name: str, ctx: KernelContext) -> Callable[..., Any]:
        mod = self._loaded_module() if ctx.is_compiling else self.ensure_loaded()
        if mod is None:
            raise KernelFallbackError("Triton fused MoE kernels unavailable")

        if op_name == "moe":
            fwd_fn = mod.fused_grouped_moe_forward

            def _run_moe(
                flat_in: torch.Tensor,
                indices: torch.Tensor,
                weights: torch.Tensor,
                up_w: torch.Tensor,
                up_b: torch.Tensor | None,
                down_w: torch.Tensor,
                down_b: torch.Tensor | None,
                gate_w: torch.Tensor | None = None,
                gate_b: torch.Tensor | None = None,
                *,
                num_experts: int,
                top_k: int,
                expert_kind: str,
                activation: str,
                compute_dtype: torch.dtype,
                pre_weight: bool = False,
                routed_scaling_factor: float = 1.0,
                guard_down: Callable[[torch.Tensor], torch.Tensor] | None = None,
                **_: Any,
            ) -> torch.Tensor:
                up_w_c = _align_dtype(up_w, compute_dtype)
                up_b_c = _align_dtype(up_b, compute_dtype)
                down_w_c = _align_dtype(down_w, compute_dtype)
                down_b_c = _align_dtype(down_b, compute_dtype)
                gate_w_c = _align_dtype(gate_w, compute_dtype)
                gate_b_c = _align_dtype(gate_b, compute_dtype)
                return fwd_fn(
                    flat_in,
                    indices,
                    weights,
                    num_experts=num_experts,
                    top_k=top_k,
                    expert_kind=expert_kind,
                    activation_name=activation,
                    up_w=up_w_c,
                    up_b=up_b_c,
                    down_w=down_w_c,
                    down_b=down_b_c,
                    gate_w=gate_w_c,
                    gate_b=gate_b_c,
                    compute_dtype=compute_dtype,
                    pre_weight=pre_weight,
                    routed_scaling_factor=routed_scaling_factor,
                    guard_down=guard_down,
                )

            return _run_moe

        raise KernelFallbackError(f"triton_moe does not implement {op_name!r}")
