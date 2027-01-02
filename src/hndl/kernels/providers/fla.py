"""Optional ``fla`` (flash-linear-attention) kernel provider adapter.

Supports:
- ``delta_scan`` via ``chunk_delta_rule`` / ``chunk_gated_delta_rule`` / ``chunk_kda``
- ``gated_delta_attention`` via ``chunk_gated_delta_rule`` / ``chunk_kda``
- ``linear_attention`` via ``chunk_linear_attn`` / ``chunk_gla`` + exact cumulative denominator
- ``mamba2`` via ``chunk_simple_gla`` / ``chunk_gla`` (exact HNDL Mamba-2 SSD recurrence)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from ..registry import BaseKernelProvider, KernelContext, KernelFallbackError, ProviderTier
from ._common import accepts_kwarg, module_available, resolve_attr


def _find_fla_fn(candidates: tuple[tuple[str, str], ...]) -> Callable[..., Any] | None:
    for mod_path, attr in candidates:
        fn = resolve_attr(mod_path, attr)
        if callable(fn):
            return fn
    return None


def _safe_denom(den: torch.Tensor, eps: float, feature_map: str) -> torch.Tensor:
    if feature_map == "silu":
        return den.abs().clamp_min(1.0) + eps
    return den + eps


def _call_fla_chunk(fn: Callable[..., Any], *args: Any, **candidate_kwargs: Any) -> torch.Tensor:
    filtered = {k: v for k, v in candidate_kwargs.items() if accepts_kwarg(fn, k)}
    out = fn(*args, **filtered)
    if isinstance(out, tuple):
        return out[0]
    return out


class FLAProvider(BaseKernelProvider):
    """Pluggable provider backed by ``flash-linear-attention`` (``fla``)."""

    name = "fla"
    tier = int(ProviderTier.EXTERNAL_SOTA)
    priority = 250
    supported_ops = frozenset({
        "delta_scan",
        "gated_delta_attention",
        "linear_attention",
        "mamba2",
    })
    min_sm = (8, 0)
    allowed_dtypes = (torch.float16, torch.bfloat16, torch.float32)

    def is_available(self) -> bool:
        return module_available("fla")

    def unavailable_reason(self) -> str:
        return "optional package 'fla' (flash-linear-attention) is not installed"

    def _delta_rule_fn(self, decay_kind: str) -> Callable[..., Any] | None:
        if decay_kind == "none":
            return _find_fla_fn((
                ("fla.ops.delta_rule", "chunk_delta_rule"),
                ("fla.ops", "chunk_delta_rule"),
                ("fla", "chunk_delta_rule"),
            ))
        if decay_kind == "head":
            return _find_fla_fn((
                ("fla.ops.gated_delta_rule", "chunk_gated_delta_rule"),
                ("fla.ops", "chunk_gated_delta_rule"),
                ("fla", "chunk_gated_delta_rule"),
            ))
        if decay_kind == "channel":
            return _find_fla_fn((
                ("fla.ops.kda", "chunk_kda"),
                ("fla.ops.gated_delta_rule", "chunk_kda"),
                ("fla.ops", "chunk_kda"),
            ))
        return None

    def _linear_attn_fn(self) -> tuple[str, Callable[..., Any]] | None:
        fn = _find_fla_fn((
            ("fla.ops.linear_attn", "chunk_linear_attn"),
            ("fla.ops", "chunk_linear_attn"),
        ))
        if fn is not None and accepts_kwarg(fn, "normalize") and accepts_kwarg(fn, "scale"):
            return ("linear_attn", fn)
        fn = _find_fla_fn((
            ("fla.ops.gla", "chunk_gla"),
            ("fla.ops", "chunk_gla"),
        ))
        if fn is not None and accepts_kwarg(fn, "scale"):
            return ("gla", fn)
        return None

    def _mamba2_fn(self) -> tuple[str, Callable[..., Any]] | None:
        fn = _find_fla_fn((
            ("fla.ops.simple_gla", "chunk_simple_gla"),
            ("fla.ops", "chunk_simple_gla"),
        ))
        if fn is not None and accepts_kwarg(fn, "scale"):
            return ("simple_gla", fn)
        fn = _find_fla_fn((
            ("fla.ops.gla", "chunk_gla"),
            ("fla.ops", "chunk_gla"),
        ))
        if fn is not None and accepts_kwarg(fn, "scale"):
            return ("gla", fn)
        return None

    def supports(self, op_name: str, ctx: KernelContext) -> tuple[bool, str | None]:
        ok, reason = self.check_common(op_name, ctx)
        if not ok:
            return False, reason
        if ctx.arg("cache") is not None:
            return False, "incremental InferenceCache streaming uses reference state path"

        if op_name == "delta_scan":
            if len(ctx.tensors) < 4:
                return False, "delta_scan requires (q, k, v, beta)"
            q = ctx.tensors[0]
            if q.ndim != 3 or q.shape[0] == 0 or q.shape[1] <= 1:
                return False, "delta_scan FLA requires non-empty sequence with T > 1"
            head_dim = int(ctx.arg("head_dim", 0))
            v_head_dim = int(ctx.arg("v_head_dim", head_dim))
            if head_dim <= 0 or head_dim > 256 or v_head_dim <= 0 or v_head_dim > 256:
                return False, f"unsupported delta_scan head_dim={head_dim}, v_head_dim={v_head_dim}"
            decay_kind = str(ctx.arg("decay_kind", "none"))
            fn = self._delta_rule_fn(decay_kind)
            if fn is None:
                return False, f"fla kernel unavailable for delta_scan decay_kind={decay_kind!r}"
            if not accepts_kwarg(fn, "scale"):
                return False, f"fla delta_scan kernel for decay_kind={decay_kind!r} does not accept scale=1.0"
            return True, None

        if op_name == "gated_delta_attention":
            if str(ctx.arg("rule", "delta")) != "delta":
                return False, "fla gated_delta_attention supports rule='delta' only (not 'dplr')"
            if len(ctx.tensors) < 5:
                return False, "gated_delta_attention requires (q, k, v, beta, log_alpha)"
            q = ctx.tensors[0]
            if q.ndim != 4 or q.shape[0] == 0 or q.shape[2] <= 1:
                return False, "gated_delta_attention FLA requires non-empty sequence with T > 1"
            head_dim = int(ctx.arg("head_dim", q.shape[-1]))
            if head_dim <= 0 or head_dim > 256:
                return False, f"unsupported gated_delta_attention head_dim={head_dim}"
            decay_kind = str(ctx.arg("decay_kind", "head"))
            fn = self._delta_rule_fn(decay_kind)
            if fn is None:
                return False, f"fla kernel unavailable for gated_delta_attention decay_kind={decay_kind!r}"
            if not accepts_kwarg(fn, "scale"):
                return False, f"fla gated_delta_attention kernel for decay_kind={decay_kind!r} does not accept scale=1.0"
            return True, None

        if op_name == "linear_attention":
            if not bool(ctx.arg("causal", False)):
                return False, "non-causal linear_attention already uses single cuBLAS GEMM"
            if len(ctx.tensors) < 3:
                return False, "linear_attention requires (q, k, v)"
            q = ctx.tensors[0]
            if q.ndim != 4 or q.shape[0] == 0 or q.shape[2] <= 1:
                return False, "linear_attention FLA requires non-empty sequence with T > 1"
            head_dim = int(ctx.arg("head_dim", q.shape[-1]))
            if head_dim <= 0 or head_dim > 256:
                return False, f"unsupported linear_attention head_dim={head_dim}"
            if self._linear_attn_fn() is None:
                return False, "fla chunk_linear_attn (with scale & normalize=False) / chunk_gla (with scale) unavailable"
            return True, None

        if op_name == "mamba2":
            if len(ctx.tensors) < 4:
                return False, "mamba2 requires (x_h, b_h, c_h, log_a)"
            x_h, b_h = ctx.tensors[0], ctx.tensors[1]
            if x_h.ndim != 4 or x_h.shape[0] == 0 or x_h.shape[1] <= 1:
                return False, "mamba2 FLA requires non-empty sequence with T > 1"
            head_dim = int(x_h.shape[-1])
            d_state = int(b_h.shape[-1])
            if head_dim <= 0 or head_dim > 256 or d_state <= 0 or d_state > 256:
                return False, f"unsupported mamba2 head_dim={head_dim}, d_state={d_state}"
            if self._mamba2_fn() is None:
                return False, "fla chunk_simple_gla / chunk_gla (with scale=1.0) unavailable for mamba2 SSD"
            return True, None

        return False, f"unsupported op {op_name!r}"

    def get_kernel(self, op_name: str, ctx: KernelContext) -> Callable[..., Any]:
        if op_name == "delta_scan":
            decay_kind = str(ctx.arg("decay_kind", "none"))
            fn = self._delta_rule_fn(decay_kind)
            if fn is None:
                raise KernelFallbackError(f"fla kernel missing for delta_scan decay_kind={decay_kind!r}")
            return lambda q, k, v, beta, log_decay=None, **kw: self._run_delta_scan(
                fn, q, k, v, beta, log_decay, **kw
            )

        if op_name == "gated_delta_attention":
            decay_kind = str(ctx.arg("decay_kind", "head"))
            fn = self._delta_rule_fn(decay_kind)
            if fn is None:
                raise KernelFallbackError(f"fla kernel missing for gated_delta_attention decay_kind={decay_kind!r}")
            return lambda q, k, v, beta, log_alpha, **kw: self._run_gated_delta_attention(
                fn, q, k, v, beta, log_alpha, **kw
            )

        if op_name == "linear_attention":
            resolved = self._linear_attn_fn()
            if resolved is None:
                raise KernelFallbackError("fla chunk_linear_attn / chunk_gla not available")
            kind, fn = resolved
            return lambda q_f, k_f, v_f, **kw: self._run_linear_attention(kind, fn, q_f, k_f, v_f, **kw)

        if op_name == "mamba2":
            resolved = self._mamba2_fn()
            if resolved is None:
                raise KernelFallbackError("fla chunk_simple_gla / chunk_gla not available")
            kind, fn = resolved
            return lambda x_h, b_h, c_h, log_a, d_skip=None, **kw: self._run_mamba2(
                kind, fn, x_h, b_h, c_h, log_a, d_skip, **kw
            )

        raise KernelFallbackError(f"fla does not implement {op_name!r}")

    @staticmethod
    def _run_delta_scan(
        fn: Callable[..., Any],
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
        q_4d = q.view(b, t, heads, head_dim).contiguous()
        k_4d = k.view(b, t, heads, head_dim).contiguous()
        v_4d = v.view(b, t, heads, v_head_dim).contiguous()
        beta_3d = beta.contiguous()
        if decay_kind == "none":
            out = _call_fla_chunk(
                fn,
                q_4d,
                k_4d,
                v_4d,
                beta_3d,
                scale=1.0,
                output_final_state=False,
                head_first=False,
            )
        else:
            assert log_decay is not None
            g = (
                log_decay.contiguous()
                if decay_kind == "head"
                else log_decay.view(b, t, heads, head_dim).contiguous()
            )
            out = _call_fla_chunk(
                fn,
                q_4d,
                k_4d,
                v_4d,
                g,
                beta_3d,
                scale=1.0,
                output_final_state=False,
                head_first=False,
            )
        return out.reshape(b, t, heads * v_head_dim).to(q.dtype)

    @staticmethod
    def _run_gated_delta_attention(
        fn: Callable[..., Any],
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        log_alpha: torch.Tensor,
        *,
        decay_kind: str = "head",
        calc_dtype: torch.dtype = torch.float32,
        **_: Any,
    ) -> torch.Tensor:
        # HNDL tensors are [B, V_H, T, D_h]; FLA expects [B, T, V_H, D_h].
        q_t = q.transpose(1, 2).contiguous()
        k_t = k.transpose(1, 2).contiguous()
        v_t = v.transpose(1, 2).contiguous()
        beta_t = beta.transpose(1, 2).contiguous()
        if decay_kind == "head":
            g_t = log_alpha.squeeze(-1).transpose(1, 2).contiguous()
        else:
            g_t = log_alpha.transpose(1, 2).contiguous()
        out = _call_fla_chunk(
            fn,
            q_t,
            k_t,
            v_t,
            g_t,
            beta_t,
            scale=1.0,
            output_final_state=False,
            head_first=False,
        )
        return out.transpose(1, 2).to(calc_dtype)

    @staticmethod
    def _run_linear_attention(
        kind: str,
        fn: Callable[..., Any],
        q_f: torch.Tensor,
        k_f: torch.Tensor,
        v_f: torch.Tensor,
        *,
        feature_map: str = "relu",
        eps: float = 1e-6,
        heads: int = 1,
        kv_heads: int = 1,
        **_: Any,
    ) -> torch.Tensor:
        # HNDL inputs are [B, H, T, D_h] (already feature-mapped).
        repeats = heads // kv_heads
        if repeats > 1:
            k_exp = k_f.repeat_interleave(repeats, dim=1)
            v_exp = v_f.repeat_interleave(repeats, dim=1)
        else:
            k_exp = k_f
            v_exp = v_f

        q_t = q_f.transpose(1, 2).contiguous()
        k_t = k_exp.transpose(1, 2).contiguous()
        v_t = v_exp.transpose(1, 2).contiguous()

        if kind == "linear_attn":
            num_t = _call_fla_chunk(
                fn,
                q_t,
                k_t,
                v_t,
                scale=1.0,
                normalize=False,
                output_final_state=False,
                head_first=False,
            )
        else:
            g_zero = torch.zeros_like(k_t)
            num_t = _call_fla_chunk(
                fn,
                q_t,
                k_t,
                v_t,
                g_zero,
                scale=1.0,
                output_final_state=False,
                head_first=False,
            )

        num = num_t.transpose(1, 2).to(q_f.dtype)
        # Exact O(T*D) causal denominator matching HNDL's LinearAttention formula.
        k_cumsum = torch.cumsum(k_exp, dim=-2)
        den = (q_f * k_cumsum).sum(dim=-1, keepdim=True)
        return num / _safe_denom(den, eps, feature_map)

    @staticmethod
    def _run_mamba2(
        kind: str,
        fn: Callable[..., Any],
        x_h: torch.Tensor,
        b_h: torch.Tensor,
        c_h: torch.Tensor,
        log_a: torch.Tensor,
        d_skip: torch.Tensor | None = None,
        *,
        calc_dtype: torch.dtype = torch.float32,
        out_dtype: torch.dtype | None = None,
        **_: Any,
    ) -> torch.Tensor:
        # Exact HNDL Mamba-2 SSD recurrence:
        #   H_t = exp(log_a_t) * H_{t-1} + x_t @ b_t^T
        #   y_t = H_t @ c_t + D * x_t
        # Maps identically onto FLA simple_gla / gla with q=c_h, k=b_h, v=x_h, g=log_a, scale=1.0.
        bsz, seq_len, heads, head_dim = x_h.shape
        q_t = c_h.contiguous()
        k_t = b_h.contiguous()
        v_t = x_h.contiguous()
        if kind == "simple_gla":
            g_t = log_a.contiguous()
        else:
            g_t = log_a.unsqueeze(-1).expand(-1, -1, -1, b_h.shape[-1]).contiguous()
        y_h = _call_fla_chunk(
            fn,
            q_t,
            k_t,
            v_t,
            g_t,
            scale=1.0,
            output_final_state=False,
            head_first=False,
        )
        y_h = y_h.to(calc_dtype)
        if d_skip is not None:
            y_h = y_h + x_h.to(calc_dtype) * d_skip.to(calc_dtype)[None, None, :, None]
        target_dtype = x_h.dtype if out_dtype is None else out_dtype
        return y_h.reshape(bsz, seq_len, heads * head_dim).to(target_dtype)
