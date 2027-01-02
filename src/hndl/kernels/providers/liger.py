"""Optional ``liger_kernel`` provider adapter.

Supports:
- ``rms_norm`` via ``liger_rms_norm`` / ``LigerRMSNormFunction``
- ``layer_norm`` via ``liger_layer_norm`` / ``LigerLayerNormFunction``
- ``swiglu`` via ``liger_swiglu`` / ``LigerSiLUMulFunction``
- ``rope`` via ``liger_rotary_pos_emb`` / ``LigerRopeFunction``
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from ..registry import BaseKernelProvider, KernelContext, KernelFallbackError, ProviderTier
from ._common import accepts_kwarg, module_available, resolve_attr


def _find_liger_callable(
    func_candidates: tuple[tuple[str, str], ...],
    autograd_candidates: tuple[tuple[str, str], ...],
) -> tuple[str, Any] | None:
    for mod_path, attr in func_candidates:
        fn = resolve_attr(mod_path, attr)
        if callable(fn):
            return ("func", fn)
    for mod_path, attr in autograd_candidates:
        cls = resolve_attr(mod_path, attr)
        if cls is not None and callable(getattr(cls, "apply", None)):
            return ("apply", cls.apply)
    return None


class LigerProvider(BaseKernelProvider):
    """Pluggable provider backed by LinkedIn ``liger_kernel``."""

    name = "liger"
    tier = int(ProviderTier.EXTERNAL_SOTA)
    priority = 225
    supported_ops = frozenset({"rms_norm", "layer_norm", "swiglu", "rope"})
    min_sm = (7, 0)
    allowed_dtypes = (torch.float16, torch.bfloat16, torch.float32)

    def priority_for(self, op_name: str, ctx: KernelContext) -> int:
        if op_name in ("swiglu", "rope"):
            return 235
        return 220

    def is_available(self) -> bool:
        return module_available("liger_kernel")

    def unavailable_reason(self) -> str:
        return "optional package 'liger_kernel' is not installed"

    def _rms_norm_target(self) -> tuple[str, Any] | None:
        return _find_liger_callable(
            (
                ("liger_kernel.transformers.functional", "liger_rms_norm"),
                ("liger_kernel.ops.rms_norm", "liger_rms_norm"),
            ),
            (
                ("liger_kernel.ops.rms_norm", "LigerRMSNormFunction"),
                ("liger_kernel.transformers.rms_norm", "LigerRMSNormFunction"),
            ),
        )

    def _layer_norm_target(self) -> tuple[str, Any] | None:
        return _find_liger_callable(
            (
                ("liger_kernel.transformers.functional", "liger_layer_norm"),
                ("liger_kernel.ops.layer_norm", "liger_layer_norm"),
            ),
            (
                ("liger_kernel.ops.layer_norm", "LigerLayerNormFunction"),
                ("liger_kernel.transformers.layer_norm", "LigerLayerNormFunction"),
            ),
        )

    def _swiglu_target(self) -> tuple[str, Any] | None:
        return _find_liger_callable(
            (
                ("liger_kernel.transformers.functional", "liger_swiglu"),
                ("liger_kernel.ops.swiglu", "liger_swiglu"),
            ),
            (
                ("liger_kernel.ops.swiglu", "LigerSiLUMulFunction"),
                ("liger_kernel.transformers.swiglu", "LigerSiLUMulFunction"),
            ),
        )

    def _rope_target(self) -> tuple[str, Any] | None:
        return _find_liger_callable(
            (
                ("liger_kernel.transformers.functional", "liger_rotary_pos_emb"),
                ("liger_kernel.transformers.rope", "liger_rotary_pos_emb"),
            ),
            (
                ("liger_kernel.ops.rope", "LigerRopeFunction"),
                ("liger_kernel.transformers.rope", "LigerRopeFunction"),
            ),
        )

    def supports(self, op_name: str, ctx: KernelContext) -> tuple[bool, str | None]:
        ok, reason = self.check_common(op_name, ctx)
        if not ok:
            return False, reason

        if op_name == "rms_norm":
            if bool(ctx.arg("channel_first", False)):
                return False, "liger rms_norm does not support channel_first=True"
            if len(ctx.tensors) < 2:
                return False, "liger rms_norm requires affine weight tensor"
            x, weight = ctx.tensors[0], ctx.tensors[1]
            if x.numel() == 0:
                return False, "empty input tensor"
            if weight.dtype != x.dtype:
                return False, f"liger rms_norm requires matching input ({x.dtype}) and weight ({weight.dtype}) dtypes"
            if ctx.device is not None and torch.is_autocast_enabled(ctx.device.type) and x.dtype != torch.float32:
                return False, "autocast active promotes rms_norm output to float32"
            if self._rms_norm_target() is None:
                return False, "liger_kernel RMSNorm kernel symbol not found"
            return True, None

        if op_name == "layer_norm":
            if len(ctx.tensors) < 3:
                return False, "liger layer_norm requires affine weight and bias tensors"
            x, weight, bias = ctx.tensors[0], ctx.tensors[1], ctx.tensors[2]
            if x.numel() == 0:
                return False, "empty input tensor"
            if weight.dtype != x.dtype or bias.dtype != x.dtype:
                return (
                    False,
                    f"liger layer_norm requires matching input ({x.dtype}), weight ({weight.dtype}), and bias ({bias.dtype}) dtypes",
                )
            if ctx.device is not None and torch.is_autocast_enabled(ctx.device.type) and x.dtype != torch.float32:
                return False, "autocast active promotes layer_norm output to float32"
            if self._layer_norm_target() is None:
                return False, "liger_kernel LayerNorm kernel symbol not found"
            return True, None

        if op_name == "swiglu":
            if len(ctx.tensors) < 2:
                return False, "liger swiglu requires (gate, up)"
            gate, up = ctx.tensors[0], ctx.tensors[1]
            if gate.numel() == 0 or gate.shape != up.shape or gate.dtype != up.dtype:
                return False, "swiglu requires non-empty matching (gate, up) tensors"
            if self._swiglu_target() is None:
                return False, "liger_kernel SwiGLU kernel symbol not found"
            return True, None

        if op_name == "rope":
            if str(ctx.arg("mode", "axial")) != "axial":
                return False, "liger rope supports axial mode only"
            if ctx.arg("coords") is not None:
                return False, "liger rope does not support dynamic coords"
            if ctx.arg("cache") is not None:
                return False, "incremental RoPE cache uses reference schedule"
            if float(ctx.arg("partial_rotary_factor", 1.0)) != 1.0:
                return False, "liger rope requires partial_rotary_factor=1.0"
            if int(ctx.arg("skip_prefix", 0)) != 0:
                return False, "liger rope requires skip_prefix=0"
            if len(ctx.tensors) < 3:
                return False, "liger rope requires (x, cos, sin)"
            x = ctx.tensors[0]
            if x.ndim not in (3, 4) or x.numel() == 0:
                return False, "liger rope requires non-empty rank-3 or rank-4 input"
            heads = int(ctx.arg("heads", 1))
            head_dim = x.shape[-1] if x.ndim == 4 else (x.shape[-1] // max(heads, 1))
            if head_dim <= 0 or head_dim % 2 != 0:
                return False, f"liger rope requires even head_dim, got {head_dim}"
            if self._rope_target() is None:
                return False, "liger_kernel RoPE kernel symbol not found"
            return True, None

        return False, f"unsupported op {op_name!r}"

    def get_kernel(self, op_name: str, ctx: KernelContext) -> Callable[..., Any]:
        if op_name == "rms_norm":
            target = self._rms_norm_target()
            if target is None:
                raise KernelFallbackError("liger_kernel RMSNorm unavailable")
            kind, fn = target
            return lambda x, weight, *, eps=1e-6, zero_centered=False, **_: self._run_rms_norm(
                kind, fn, x, weight, eps=eps, zero_centered=zero_centered
            )

        if op_name == "layer_norm":
            target = self._layer_norm_target()
            if target is None:
                raise KernelFallbackError("liger_kernel LayerNorm unavailable")
            kind, fn = target
            return lambda x, weight, bias, *, eps=1e-5, **_: self._run_layer_norm(
                kind, fn, x, weight, bias, eps=eps
            )

        if op_name == "swiglu":
            target = self._swiglu_target()
            if target is None:
                raise KernelFallbackError("liger_kernel SwiGLU unavailable")
            _, fn = target
            return lambda gate, up, **_: fn(gate.contiguous(), up.contiguous())

        if op_name == "rope":
            target = self._rope_target()
            if target is None:
                raise KernelFallbackError("liger_kernel RoPE unavailable")
            kind, fn = target
            return lambda x, cos, sin, *, heads=1, **_: self._run_rope(kind, fn, x, cos, sin, heads=heads)

        raise KernelFallbackError(f"liger does not implement {op_name!r}")

    @staticmethod
    def _run_rms_norm(
        kind: str,
        fn: Callable[..., Any],
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        eps: float,
        zero_centered: bool,
    ) -> torch.Tensor:
        if kind == "func":
            kwargs: dict[str, Any] = {"eps": eps}
            if accepts_kwarg(fn, "offset"):
                kwargs["offset"] = 1.0 if zero_centered else 0.0
                w_in = weight
            else:
                w_in = (1.0 + weight) if zero_centered else weight
            if accepts_kwarg(fn, "casting_mode"):
                kwargs["casting_mode"] = "llama"
            if accepts_kwarg(fn, "in_place"):
                kwargs["in_place"] = False
            return fn(x, w_in, **kwargs)
        # LigerRMSNormFunction.apply(X, W, eps, offset, casting_mode, in_place)
        offset = 1.0 if zero_centered else 0.0
        return fn(x, weight, eps, offset, "llama", False)

    @staticmethod
    def _run_layer_norm(
        kind: str,
        fn: Callable[..., Any],
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        *,
        eps: float,
    ) -> torch.Tensor:
        if kind == "func":
            return fn(x, weight, bias, eps=eps)
        return fn(x, weight, bias, eps)

    @staticmethod
    def _run_rope(
        kind: str,
        fn: Callable[..., Any],
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        heads: int,
    ) -> torch.Tensor:
        # Clone to guard against in-place mutation in older LigerRopeFunction releases.
        is_3d = x.ndim == 3
        if is_3d:
            bsz, seq_len, width = x.shape
            head_dim = width // heads
            q_4d = x.view(bsz, seq_len, heads, head_dim).transpose(1, 2).contiguous().clone()
        else:
            bsz, _, seq_len, head_dim = x.shape
            q_4d = x.contiguous().clone()

        cos_3d = cos.reshape(-1, seq_len, head_dim).contiguous()
        sin_3d = sin.reshape(-1, seq_len, head_dim).contiguous()
        dummy_k = q_4d.new_zeros((bsz, 1, seq_len, head_dim))

        if kind == "func":
            q_out, _ = fn(q_4d, dummy_k, cos_3d, sin_3d)
        else:
            q_out, _ = fn(q_4d, dummy_k, cos_3d, sin_3d)

        if is_3d:
            return q_out.transpose(1, 2).contiguous().view(bsz, seq_len, heads * head_dim)
        return q_out
