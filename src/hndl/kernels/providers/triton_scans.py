"""Built-in Triton 3.9 fused chunked scan provider for ``hndl.kernels``.

Registers :class:`TritonScansProvider` at :attr:`ProviderTier.BUILTIN_TRITON`
(priority below external SOTA providers such as ``fla`` and above the pure
PyTorch reference fallback) covering:

- ``mamba2`` (SSD chunkwise fused scan)
- ``mamba3`` (exponential-trapezoidal + 2x2 rotational + rank-R MIMO scan)
- ``delta_scan`` (GDN / KDA / un-decayed chunkwise WY scan)
- ``gated_delta_attention`` (GDN / KDA chunkwise WY scan for ``rule="delta"``)

Importing this module never imports ``triton``; the backing custom-op module
``hndl.kernels._triton_scans`` is loaded lazily on first CUDA dispatch or via
:meth:`TritonScansProvider.ensure_loaded` before ``torch.compile``.
"""

from __future__ import annotations

from collections.abc import Callable
import sys
from typing import Any

import torch

from ..registry import BaseKernelProvider, KernelContext, KernelFallbackError, ProviderTier
from ._common import import_optional, module_available

_SCANS_MODULE_NAME = "hndl.kernels._triton_scans"


class TritonScansProvider(BaseKernelProvider):
    """Built-in Triton 3.9 fused chunked scan provider (``ProviderTier.BUILTIN_TRITON``)."""

    name = "triton_scans"
    tier = int(ProviderTier.BUILTIN_TRITON)
    priority = 100
    supported_ops = frozenset({
        "mamba2",
        "mamba3",
        "delta_scan",
        "gated_delta_attention",
    })
    supports_compile = True
    min_sm = (7, 0)
    allowed_dtypes = (torch.float16, torch.bfloat16, torch.float32)

    def __init__(self) -> None:
        self._mod: Any = None

    def unavailable_reason(self) -> str:
        return "built-in Triton fused scan kernels require the 'triton' package"

    def is_available(self) -> bool:
        return module_available("triton")

    def _loaded_module(self) -> Any:
        if self._mod is not None:
            return self._mod
        mod = sys.modules.get(_SCANS_MODULE_NAME)
        if mod is not None:
            self._mod = mod
        return mod

    def ensure_loaded(self) -> Any:
        mod = self._loaded_module()
        if mod is not None:
            return mod
        if not self.is_available():
            return None
        mod = import_optional(_SCANS_MODULE_NAME)
        if mod is not None and getattr(mod, "_TRITON_AVAILABLE", False):
            self._mod = mod
            return mod
        return None

    def supports(self, op_name: str, ctx: KernelContext) -> tuple[bool, str | None]:
        ok, reason = self.check_common(op_name, ctx)
        if not ok:
            return False, reason
        if ctx.is_compiling and self._loaded_module() is None:
            return False, "Triton scan kernels must be preloaded before torch.compile"
        if ctx.arg("cache") is not None:
            return False, "incremental InferenceCache streaming active"

        if op_name == "mamba2":
            if len(ctx.tensors) < 4:
                return False, "mamba2 requires (x_h, b_h, c_h, log_a)"
            x_h = ctx.tensors[0]
            if x_h.ndim != 4:
                return False, f"mamba2 expects 4D x_h, got {x_h.ndim}D"
            if not isinstance(x_h.shape[0], torch.SymInt) and x_h.shape[0] <= 0:
                return False, "batch_size == 0"
            if not isinstance(x_h.shape[1], torch.SymInt) and x_h.shape[1] <= 1:
                return False, "seq_len <= 1"
            return True, None

        if op_name == "mamba3":
            if len(ctx.tensors) < 6:
                return False, "mamba3 requires (x_h, b_h, c_h, log_a, gamma, b_prev_scale)"
            x_h = ctx.tensors[0]
            if x_h.ndim != 5:
                return False, f"mamba3 expects 5D x_h, got {x_h.ndim}D"
            if not isinstance(x_h.shape[0], torch.SymInt) and x_h.shape[0] <= 0:
                return False, "batch_size == 0"
            if not isinstance(x_h.shape[1], torch.SymInt) and x_h.shape[1] <= 1:
                return False, "seq_len <= 1"
            mimo_rank = int(x_h.shape[4])
            if mimo_rank > 16:
                return False, f"mimo_rank={mimo_rank} exceeds Triton scan limit (16)"
            return True, None

        if op_name == "delta_scan":
            if len(ctx.tensors) < 4:
                return False, "delta_scan requires (q, k, v, beta)"
            q = ctx.tensors[0]
            if q.ndim != 3:
                return False, f"delta_scan expects 3D q, got {q.ndim}D"
            if not isinstance(q.shape[0], torch.SymInt) and q.shape[0] <= 0:
                return False, "batch_size == 0"
            if not isinstance(q.shape[1], torch.SymInt) and q.shape[1] <= 1:
                return False, "seq_len <= 1"
            head_dim = int(ctx.arg("head_dim", 0))
            v_head_dim = int(ctx.arg("v_head_dim", head_dim))
            if head_dim <= 0 or head_dim > 256 or v_head_dim <= 0 or v_head_dim > 256:
                return False, f"head_dim={head_dim} or v_head_dim={v_head_dim} exceeds Triton scan limit (256)"
            return True, None

        if op_name == "gated_delta_attention":
            if str(ctx.arg("rule", "delta")) != "delta":
                return False, "Triton scan supports rule='delta' only (not 'dplr')"
            if len(ctx.tensors) < 5:
                return False, "gated_delta_attention requires (q, k, v, beta, log_alpha)"
            q = ctx.tensors[0]
            if q.ndim != 4:
                return False, f"gated_delta_attention expects 4D q, got {q.ndim}D"
            if not isinstance(q.shape[0], torch.SymInt) and q.shape[0] <= 0:
                return False, "batch_size == 0"
            if not isinstance(q.shape[2], torch.SymInt) and q.shape[2] <= 1:
                return False, "seq_len <= 1"
            head_dim = int(ctx.arg("head_dim", q.shape[-1]))
            if head_dim <= 0 or head_dim > 256:
                return False, f"head_dim={head_dim} exceeds Triton scan limit (256)"
            return True, None

        return False, f"unsupported op {op_name!r}"

    def get_kernel(self, op_name: str, ctx: KernelContext) -> Callable[..., Any]:
        mod = self._loaded_module() if ctx.is_compiling else self.ensure_loaded()
        if mod is None:
            raise KernelFallbackError("Triton fused scan kernels unavailable")

        if op_name == "mamba2":
            scan_fn = mod.mamba2_triton_scan

            def _run_mamba2(
                x_h: torch.Tensor,
                b_h: torch.Tensor,
                c_h: torch.Tensor,
                log_a: torch.Tensor,
                d_skip: torch.Tensor | None = None,
                **_: Any,
            ) -> torch.Tensor:
                b, t, heads, head_dim = x_h.shape
                return scan_fn(x_h, b_h, c_h, log_a, d_skip).reshape(b, t, heads * head_dim)

            return _run_mamba2

        if op_name == "mamba3":
            scan_fn = mod.mamba3_triton_scan

            def _run_mamba3(
                x_h: torch.Tensor,
                b_h: torch.Tensor,
                c_h: torch.Tensor,
                log_a: torch.Tensor,
                gamma: torch.Tensor,
                b_prev_scale: torch.Tensor,
                dphi: torch.Tensor | None,
                d_calc: torch.Tensor,
                mimo_out: torch.Tensor | None = None,
                **_: Any,
            ) -> torch.Tensor:
                b, t, heads, head_dim, _ = x_h.shape
                return scan_fn(
                    x_h, b_h, c_h, log_a, gamma, b_prev_scale, dphi, d_calc, mimo_out
                ).reshape(b, t, heads * head_dim)

            return _run_mamba3

        if op_name == "delta_scan":
            scan_fn = mod.delta_triton_scan

            def _run_delta_scan(
                q: torch.Tensor,
                k: torch.Tensor,
                v: torch.Tensor,
                beta: torch.Tensor,
                log_decay: torch.Tensor | None = None,
                *,
                heads: int,
                head_dim: int,
                v_head_dim: int,
                decay_kind: str = "none",
                **_: Any,
            ) -> torch.Tensor:
                b, t, _ = q.shape
                qh_t = q.view(b, t, heads, head_dim).transpose(1, 2)
                kh_t = k.view(b, t, heads, head_dim).transpose(1, 2)
                vh_t = v.view(b, t, heads, v_head_dim).transpose(1, 2)
                beta_t = beta.transpose(1, 2)
                if decay_kind == "head":
                    assert log_decay is not None
                    log_a_t = log_decay.transpose(1, 2).unsqueeze(-1)
                elif decay_kind == "channel":
                    assert log_decay is not None
                    log_a_t = log_decay.view(b, t, heads, head_dim).transpose(1, 2)
                else:
                    log_a_t = None
                eff_check_fp64 = (
                    q.dtype == torch.float32
                    and not torch.compiler.is_compiling()
                    and head_dim <= 64
                    and v_head_dim <= 64
                )
                out_t = scan_fn(
                    qh_t,
                    kh_t,
                    vh_t,
                    beta_t,
                    log_a_t,
                    decay_kind=decay_kind,
                    check_fp64=eff_check_fp64,
                    out_fp32=False,
                )
                return out_t.reshape(b, t, heads * v_head_dim)

            return _run_delta_scan

        if op_name == "gated_delta_attention":
            scan_fn = mod.delta_triton_scan

            def _run_gda(
                q: torch.Tensor,
                k: torch.Tensor,
                v: torch.Tensor,
                beta: torch.Tensor,
                log_alpha: torch.Tensor,
                *,
                decay_kind: str = "head",
                **_: Any,
            ) -> torch.Tensor:
                out_t = scan_fn(
                    q,
                    k,
                    v,
                    beta,
                    log_alpha,
                    decay_kind=decay_kind,
                    check_fp64=False,
                    out_fp32=True,
                )
                return out_t.transpose(1, 2)

            return _run_gda

        raise KernelFallbackError(f"triton_scans does not implement {op_name!r}")
