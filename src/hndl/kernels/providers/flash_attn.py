"""Optional ``flash_attn`` (FA2 / FA3 / FA4 CuTe-DSL) attention kernel provider.

Supports ``attention`` and ``sdpa`` with GQA, causal masking, 1D sliding window,
logit softcapping, custom softmax scale, and optional dropout.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from ..registry import BaseKernelProvider, KernelContext, KernelFallbackError, ProviderTier
from ._common import accepts_kwarg, module_available, resolve_attr


def _detect_flash_attn_entry(
    sm_capability: tuple[int, int] | None = None,
) -> tuple[str, Callable[..., Any]] | None:
    """Probe installed FlashAttention variants in descending generation order (FA4 -> FA3 -> FA2)."""
    sm_major = 99 if sm_capability is None else sm_capability[0]

    # FA4 (CuTe-DSL, Hopper/Blackwell SM90+)
    if sm_major >= 9 and module_available("flash_attn"):
        fa4 = resolve_attr("flash_attn.cute.interface", "flash_attn_func")
        if callable(fa4):
            return ("fa4", fa4)

    # FA3 (flash_attn_interface, Hopper SM90+)
    if sm_major >= 9 and module_available("flash_attn_interface"):
        fa3 = resolve_attr("flash_attn_interface", "flash_attn_func")
        if callable(fa3):
            return ("fa3", fa3)

    # FA2 (flash_attn, Ampere SM80+)
    if sm_major >= 8 and module_available("flash_attn"):
        fa2 = resolve_attr("flash_attn", "flash_attn_func")
        if callable(fa2):
            return ("fa2", fa2)

    return None


class FlashAttnProvider(BaseKernelProvider):
    """Pluggable attention provider backed by ``flash_attn`` (FA2 / FA3 / FA4)."""

    name = "flash_attn"
    tier = int(ProviderTier.EXTERNAL_SOTA)
    priority = 250
    supported_ops = frozenset({"attention", "sdpa"})
    min_sm = (8, 0)
    allowed_dtypes = (torch.float16, torch.bfloat16)

    def priority_for(self, op_name: str, ctx: KernelContext) -> int:
        # Prefer FlashInfer for single-token inference decode when both are available;
        # prefer FlashAttention for prefill and training (T_q > 1 or requires_grad).
        if ctx.tensors and ctx.tensors[0].ndim == 4 and ctx.tensors[0].shape[2] == 1 and not ctx.requires_grad:
            return 230
        return 250

    def is_available(self) -> bool:
        return module_available("flash_attn") or module_available("flash_attn_interface")

    def unavailable_reason(self) -> str:
        return "optional package 'flash_attn' / 'flash_attn_interface' is not installed"

    def detected_variant(self, sm_capability: tuple[int, int] | None = None) -> str | None:
        entry = _detect_flash_attn_entry(sm_capability)
        return None if entry is None else entry[0]

    def supports(self, op_name: str, ctx: KernelContext) -> tuple[bool, str | None]:
        ok, reason = self.check_common(op_name, ctx)
        if not ok:
            return False, reason
        if len(ctx.tensors) < 3:
            return False, f"{op_name} requires (q, k, v)"
        q, k, v = ctx.tensors[0], ctx.tensors[1], ctx.tensors[2]
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            return False, "flash_attn requires rank-4 [B, H, T, D] q/k/v tensors"
        b, h_q, t_q, d_q = q.shape
        b_k, h_kv, t_kv, d_k = k.shape
        _, _, _, d_v = v.shape
        if b == 0 or t_q == 0 or t_kv == 0 or b != b_k:
            return False, "empty sequence or mismatched batch dimension"
        if d_q != d_k or d_q != d_v:
            return False, f"flash_attn requires uniform head_dim, got q={d_q}, k={d_k}, v={d_v}"
        if d_q <= 0 or d_q > 256 or d_q % 8 != 0:
            return False, f"flash_attn requires head_dim in (0, 256] divisible by 8, got {d_q}"
        if h_kv <= 0 or h_q % h_kv != 0:
            return False, f"GQA requires h_q ({h_q}) divisible by h_kv ({h_kv})"
        if ctx.arg("mask") is not None:
            return False, "dense attention mask/bias not supported by flash_attn"
        if bool(ctx.arg("attention_sinks", False)):
            return False, "attention_sinks not supported by flash_attn"
        if int(ctx.arg("chunk_size", 0)) > 0:
            return False, "chunk_size attention not supported by flash_attn"
        if bool(ctx.arg("has_log_decay", False)):
            return False, "log_decay attention bias not supported by flash_attn"
        if bool(ctx.arg("has_path", False)):
            return False, "PaTH Householder attention not supported by flash_attn"
        if str(ctx.arg("window_mode", "1d")) == "2d" and int(ctx.arg("window_size", 0)) > 0:
            return False, "2D spatial window attention not supported by flash_attn"

        causal = bool(ctx.arg("causal", False))
        window_size = int(ctx.arg("window_size", 0))
        query_offset = int(ctx.arg("query_offset", 0))
        if (causal or window_size > 0) and query_offset != (t_kv - t_q):
            return False, f"non-bottom-right query_offset={query_offset} (expected {t_kv - t_q})"

        entry = _detect_flash_attn_entry(ctx.sm_capability)
        if entry is None:
            return False, f"no compatible flash_attn binary for SM{ctx.sm_capability}"
        variant, fn = entry

        if causal and not accepts_kwarg(fn, "causal"):
            return False, f"installed flash_attn ({variant}) does not support causal masking"
        qk_scale = float(ctx.arg("qk_scale", 0.0))
        if qk_scale > 0.0 and not accepts_kwarg(fn, "softmax_scale"):
            return False, f"installed flash_attn ({variant}) does not support custom softmax_scale"
        softcap = float(ctx.arg("softcap", 0.0))
        if softcap > 0.0 and not accepts_kwarg(fn, "softcap"):
            return False, f"installed flash_attn ({variant}) does not support logit softcap"
        dropout_p = float(ctx.arg("dropout_p", 0.0))
        if dropout_p > 0.0 and not accepts_kwarg(fn, "dropout_p"):
            return False, f"installed flash_attn ({variant}) does not support dropout_p={dropout_p}"
        if window_size > 0 and not accepts_kwarg(fn, "window_size"):
            return False, f"installed flash_attn ({variant}) does not support sliding window"
        return True, None

    def get_kernel(self, op_name: str, ctx: KernelContext) -> Callable[..., Any]:
        entry = _detect_flash_attn_entry(ctx.sm_capability)
        if entry is None:
            raise KernelFallbackError("flash_attn_func unavailable")
        _, fn = entry

        def _run_flash_attn(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            *,
            causal: bool = False,
            window_size: int = 0,
            softcap: float = 0.0,
            dropout_p: float = 0.0,
            qk_scale: float = 0.0,
            **_: Any,
        ) -> torch.Tensor:
            # HNDL uses [B, H, T, D]; FlashAttention expects [B, T, H, D].
            q_bthd = q.transpose(1, 2).contiguous()
            k_bthd = k.transpose(1, 2).contiguous()
            v_bthd = v.transpose(1, 2).contiguous()

            call_kwargs: dict[str, Any] = {"causal": bool(causal)}
            if accepts_kwarg(fn, "dropout_p"):
                call_kwargs["dropout_p"] = float(dropout_p)
            if qk_scale > 0.0 and accepts_kwarg(fn, "softmax_scale"):
                call_kwargs["softmax_scale"] = float(qk_scale)
            if window_size > 0 and accepts_kwarg(fn, "window_size"):
                # HNDL allows 0 <= q - k < W (causal) or |q - k| < W (non-causal).
                left = int(window_size) - 1
                right = 0 if causal else left
                call_kwargs["window_size"] = (left, right)
            elif accepts_kwarg(fn, "window_size"):
                call_kwargs["window_size"] = (-1, -1)
            if softcap > 0.0 and accepts_kwarg(fn, "softcap"):
                call_kwargs["softcap"] = float(softcap)

            out = fn(q_bthd, k_bthd, v_bthd, **call_kwargs)
            if isinstance(out, tuple):
                out = out[0]
            return out.transpose(1, 2)

        return _run_flash_attn
