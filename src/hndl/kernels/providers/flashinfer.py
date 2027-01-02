"""Optional ``flashinfer`` attention kernel provider adapter.

Supports ``attention`` and ``sdpa`` for inference prefill and single-token
decode with GQA, causal masking, 1D causal sliding window, logit softcapping,
and custom softmax scale.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from ..registry import BaseKernelProvider, KernelContext, KernelFallbackError, ProviderTier
from ._common import accepts_kwarg, import_optional, module_available, resolve_attr

_SUPPORTED_HEAD_DIMS = frozenset({64, 128, 256})


class FlashInferProvider(BaseKernelProvider):
    """Pluggable attention provider backed by ``flashinfer``."""

    name = "flashinfer"
    tier = int(ProviderTier.EXTERNAL_SOTA)
    priority = 240
    supported_ops = frozenset({"attention", "sdpa"})
    min_sm = (8, 0)
    allowed_dtypes = (torch.float16, torch.bfloat16)

    def priority_for(self, op_name: str, ctx: KernelContext) -> int:
        # Prefer FlashInfer over FlashAttention for inference single-token decode.
        if ctx.tensors and ctx.tensors[0].ndim == 4 and ctx.tensors[0].shape[2] == 1 and not ctx.requires_grad:
            return 260
        return 240

    def is_available(self) -> bool:
        return module_available("flashinfer")

    def unavailable_reason(self) -> str:
        return "optional package 'flashinfer' is not installed"

    def _prefill_fn(self) -> Callable[..., Any] | None:
        return resolve_attr("flashinfer", "single_prefill_with_kv_cache") or resolve_attr(
            "flashinfer.prefill", "single_prefill_with_kv_cache"
        )

    def _decode_fn(self) -> Callable[..., Any] | None:
        return resolve_attr("flashinfer", "single_decode_with_kv_cache") or resolve_attr(
            "flashinfer.decode", "single_decode_with_kv_cache"
        )

    def _supports_autograd(self) -> bool:
        mod = import_optional("flashinfer")
        return bool(getattr(mod, "__hndl_supports_autograd__", False))

    def supports(self, op_name: str, ctx: KernelContext) -> tuple[bool, str | None]:
        ok, reason = self.check_common(op_name, ctx)
        if not ok:
            return False, reason
        if ctx.requires_grad and not self._supports_autograd():
            return False, "flashinfer kernels do not support autograd backward"
        if len(ctx.tensors) < 3:
            return False, f"{op_name} requires (q, k, v)"
        q, k, v = ctx.tensors[0], ctx.tensors[1], ctx.tensors[2]
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            return False, "flashinfer requires rank-4 [B, H, T, D] q/k/v tensors"
        b, h_q, t_q, d_q = q.shape
        b_k, h_kv, t_kv, d_k = k.shape
        _, _, _, d_v = v.shape
        if b == 0 or t_q == 0 or t_kv == 0 or b != b_k:
            return False, "empty sequence or mismatched batch dimension"
        if d_q != d_k or d_q != d_v:
            return False, f"flashinfer requires uniform head_dim, got q={d_q}, k={d_k}, v={d_v}"
        if d_q not in _SUPPORTED_HEAD_DIMS:
            return False, f"flashinfer requires head_dim in {sorted(_SUPPORTED_HEAD_DIMS)}, got {d_q}"
        if h_kv <= 0 or h_q % h_kv != 0:
            return False, f"GQA requires h_q ({h_q}) divisible by h_kv ({h_kv})"
        if float(ctx.arg("dropout_p", 0.0)) != 0.0:
            return False, "flashinfer does not support attention dropout"
        if ctx.arg("mask") is not None:
            return False, "dense attention mask/bias not supported by flashinfer"
        if bool(ctx.arg("attention_sinks", False)):
            return False, "attention_sinks not supported by flashinfer"
        if int(ctx.arg("chunk_size", 0)) > 0:
            return False, "chunk_size attention not supported by flashinfer"
        if bool(ctx.arg("has_log_decay", False)):
            return False, "log_decay attention bias not supported by flashinfer"
        if bool(ctx.arg("has_path", False)):
            return False, "PaTH Householder attention not supported by flashinfer"
        if str(ctx.arg("window_mode", "1d")) == "2d" and int(ctx.arg("window_size", 0)) > 0:
            return False, "2D spatial window attention not supported by flashinfer"

        causal = bool(ctx.arg("causal", False))
        window_size = int(ctx.arg("window_size", 0))
        if window_size > 0 and not causal and t_q > 1:
            return False, "flashinfer sliding window requires causal=True"
        query_offset = int(ctx.arg("query_offset", 0))
        if (causal or window_size > 0) and t_q > 1 and query_offset != (t_kv - t_q):
            return False, f"non-bottom-right query_offset={query_offset} (expected {t_kv - t_q})"

        prefill_fn = self._prefill_fn()
        decode_fn = self._decode_fn()
        if t_q == 1:
            target_fn = decode_fn if decode_fn is not None else prefill_fn
            if target_fn is None:
                return False, "flashinfer decode/prefill functions not found"
        else:
            target_fn = prefill_fn
            if target_fn is None:
                return False, "flashinfer.single_prefill_with_kv_cache not found"

        softcap = float(ctx.arg("softcap", 0.0))
        if softcap > 0.0 and not accepts_kwarg(target_fn, "logits_soft_cap"):
            return False, "installed flashinfer function does not support logits_soft_cap"
        if window_size > 0 and not accepts_kwarg(target_fn, "window_left"):
            return False, "installed flashinfer function does not support window_left"
        qk_scale = float(ctx.arg("qk_scale", 0.0))
        if qk_scale > 0.0 and not accepts_kwarg(target_fn, "sm_scale"):
            return False, "installed flashinfer function does not support custom sm_scale"
        if causal and t_q > 1 and not accepts_kwarg(target_fn, "causal"):
            return False, "installed flashinfer prefill function does not support causal masking"
        return True, None

    def get_kernel(self, op_name: str, ctx: KernelContext) -> Callable[..., Any]:
        prefill_fn = self._prefill_fn()
        decode_fn = self._decode_fn()
        if prefill_fn is None and decode_fn is None:
            raise KernelFallbackError("flashinfer attention functions unavailable")

        def _run_flashinfer(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            *,
            causal: bool = False,
            window_size: int = 0,
            softcap: float = 0.0,
            qk_scale: float = 0.0,
            **_: Any,
        ) -> torch.Tensor:
            b, h_q, t_q, d_q = q.shape
            # HNDL layout is [B, H, T, D]; FlashInfer NHD layout is [T, H, D] (or [H, D] for decode).
            q_bthd = q.transpose(1, 2).contiguous()
            k_bthd = k.transpose(1, 2).contiguous()
            v_bthd = v.transpose(1, 2).contiguous()
            window_left = (int(window_size) - 1) if window_size > 0 else -1

            outputs = []
            if t_q == 1 and decode_fn is not None:
                call_kwargs: dict[str, Any] = {}
                if accepts_kwarg(decode_fn, "kv_layout"):
                    call_kwargs["kv_layout"] = "NHD"
                if accepts_kwarg(decode_fn, "pos_encoding_mode"):
                    call_kwargs["pos_encoding_mode"] = "NONE"
                if softcap > 0.0 and accepts_kwarg(decode_fn, "logits_soft_cap"):
                    call_kwargs["logits_soft_cap"] = float(softcap)
                if qk_scale > 0.0 and accepts_kwarg(decode_fn, "sm_scale"):
                    call_kwargs["sm_scale"] = float(qk_scale)
                if window_left >= 0 and accepts_kwarg(decode_fn, "window_left"):
                    call_kwargs["window_left"] = window_left
                for idx in range(b):
                    o_b = decode_fn(q_bthd[idx, 0], k_bthd[idx], v_bthd[idx], **call_kwargs)
                    if isinstance(o_b, tuple):
                        o_b = o_b[0]
                    outputs.append(o_b.unsqueeze(0))  # [1, H_q, D]
            else:
                if prefill_fn is None:
                    raise KernelFallbackError("flashinfer.single_prefill_with_kv_cache unavailable")
                call_kwargs = {"causal": bool(causal)}
                if accepts_kwarg(prefill_fn, "kv_layout"):
                    call_kwargs["kv_layout"] = "NHD"
                if accepts_kwarg(prefill_fn, "pos_encoding_mode"):
                    call_kwargs["pos_encoding_mode"] = "NONE"
                if softcap > 0.0 and accepts_kwarg(prefill_fn, "logits_soft_cap"):
                    call_kwargs["logits_soft_cap"] = float(softcap)
                if qk_scale > 0.0 and accepts_kwarg(prefill_fn, "sm_scale"):
                    call_kwargs["sm_scale"] = float(qk_scale)
                if window_left >= 0 and accepts_kwarg(prefill_fn, "window_left"):
                    call_kwargs["window_left"] = window_left
                for idx in range(b):
                    o_b = prefill_fn(q_bthd[idx], k_bthd[idx], v_bthd[idx], **call_kwargs)
                    if isinstance(o_b, tuple):
                        o_b = o_b[0]
                    outputs.append(o_b)  # [T_q, H_q, D]

            stacked = torch.stack(outputs, dim=0)  # [B, T_q, H_q, D]
            return stacked.transpose(1, 2)  # [B, H_q, T_q, D]

        return _run_flashinfer
