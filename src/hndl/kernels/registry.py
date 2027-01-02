"""Unified pluggable SOTA kernel provider registry and dispatch engine.

This module generalizes ``hndl.operators._attention_backend`` across HNDL
operators so optional external SOTA libraries (``fla``, ``liger``, ``quack``,
``helion``, ``flash_attn``, ``flashinfer``) and future built-in Triton
providers share one deterministic resolution chain, strict capability checks,
and uniform per-module diagnostics.

Priority order for automatic selection (``backend="auto"``):
    1. Explicit provider request (``backend="<provider>"``)
    2. External SOTA providers (``ProviderTier.EXTERNAL_SOTA``)
    3. Built-in Triton providers (``ProviderTier.BUILTIN_TRITON``)
    4. PyTorch reference implementation (``ProviderTier.REFERENCE``)
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import IntEnum
import sys
import threading
from typing import Any, Protocol, runtime_checkable

import torch
from torch import nn
from torch.nn.modules import module as _torch_module

__all__ = [
    "SUPPORTED_OPS",
    "ProviderTier",
    "KernelContext",
    "KernelResolution",
    "KernelProvider",
    "KernelFallbackError",
    "BaseKernelProvider",
    "build_kernel_context",
    "higher_order_grad_context",
    "register_provider",
    "unregister_provider",
    "get_provider",
    "temporary_provider",
    "available_providers",
    "list_providers",
    "resolve_kernel",
    "configure_kernels",
    "clear_kernel_diagnostics",
    "kernel_diagnostics",
    "has_kernel_dispatch",
    "dispatch_kernel",
    "prepare_kernels_for_compile",
]

SUPPORTED_OPS: frozenset[str] = frozenset({
    "rms_norm",
    "layer_norm",
    "swiglu",
    "rope",
    "softmax",
    "attention",
    "sdpa",
    "mamba2",
    "mamba3",
    "delta_scan",
    "gated_delta_attention",
    "linear_attention",
    "moe",
})

_RESERVED_BACKEND_NAMES: frozenset[str] = frozenset({"auto", "reference", "triton"})

_functorch_active = getattr(torch._C, "_are_functorch_transforms_active", lambda: False)

_HIGHER_ORDER_GRAD_DEPTH = 0
_HIGHER_ORDER_GRAD_COUNTS: dict[int, int] = {}


class ProviderTier(IntEnum):
    """Priority tiers for automatic kernel provider selection (higher runs first)."""

    REFERENCE = 0
    BUILTIN_TRITON = 100
    EXTERNAL_SOTA = 200


class KernelFallbackError(RuntimeError):
    """Raised by a kernel adapter when execution must fall back to reference."""


@contextmanager
def higher_order_grad_context():
    """Mark a dynamic scope as requiring higher-order differentiation (``create_graph=True``)."""
    global _HIGHER_ORDER_GRAD_DEPTH
    tid = threading.get_ident()
    _HIGHER_ORDER_GRAD_COUNTS[tid] = _HIGHER_ORDER_GRAD_COUNTS.get(tid, 0) + 1
    _HIGHER_ORDER_GRAD_DEPTH += 1
    try:
        yield
    finally:
        _HIGHER_ORDER_GRAD_DEPTH -= 1
        rem = _HIGHER_ORDER_GRAD_COUNTS.get(tid, 1) - 1
        if rem > 0:
            _HIGHER_ORDER_GRAD_COUNTS[tid] = rem
        else:
            _HIGHER_ORDER_GRAD_COUNTS.pop(tid, None)


def _is_higher_order_grad_active() -> bool:
    if _HIGHER_ORDER_GRAD_DEPTH and _HIGHER_ORDER_GRAD_COUNTS.get(threading.get_ident(), 0) > 0:
        return True
    runtime = sys.modules.get("hndl.torch")
    if runtime is not None:
        checker = getattr(runtime, "_is_grad_math_sdpa", None)
        if checker is not None and checker():
            return True
    return False


def _is_jvp_scope_active() -> bool:
    runtime = sys.modules.get("hndl.torch")
    if runtime is not None:
        checker = getattr(runtime, "_is_jvp_active", None)
        if checker is not None and checker():
            return True
    return False


def _has_module_hooks(module: nn.Module | None) -> bool:
    if module is None:
        return False
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
    )


def _has_global_hooks() -> bool:
    return bool(
        _torch_module._global_forward_hooks
        or _torch_module._global_forward_pre_hooks
        or _torch_module._global_backward_hooks
        or _torch_module._global_backward_pre_hooks
    )


def _detect_hooks(owner: nn.Module | None, extra_modules: Sequence[nn.Module] = ()) -> bool:
    if _has_global_hooks():
        return True
    if _has_module_hooks(owner):
        return True
    for mod in extra_modules:
        if _has_module_hooks(mod):
            return True
    return False


def _detect_forward_ad(tensors: Sequence[torch.Tensor]) -> bool:
    if _is_jvp_scope_active():
        return True
    if not torch.compiler.is_compiling():
        if getattr(torch.autograd.forward_ad, "_current_level", -1) >= 0:
            return True
    for tensor in tensors:
        if torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None:
            return True
    return False


@dataclass(frozen=True)
class KernelContext:
    """Normalized execution context evaluated by kernel providers."""

    op_name: str
    tensors: tuple[torch.Tensor, ...] = ()
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    owner: nn.Module | None = None
    device: torch.device | None = None
    dtype: torch.dtype | None = None
    sm_capability: tuple[int, int] | None = None
    grad_enabled: bool = False
    requires_grad: bool = False
    is_compiling: bool = False
    has_hooks: bool = False
    forward_ad_active: bool = False
    higher_order_grad: bool = False
    functorch_active: bool = False

    def arg(self, key: str, default: Any = None) -> Any:
        return self.kwargs.get(key, default)


def build_kernel_context(
    op_name: str,
    *,
    tensors: Sequence[torch.Tensor | None] = (),
    kwargs: Mapping[str, Any] | None = None,
    owner: nn.Module | None = None,
    extra_modules: Sequence[nn.Module] = (),
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
    sm_capability: tuple[int, int] | None = None,
    grad_enabled: bool | None = None,
    requires_grad: bool | None = None,
    is_compiling: bool | None = None,
    has_hooks: bool | None = None,
    forward_ad_active: bool | None = None,
    higher_order_grad: bool | None = None,
    functorch_active: bool | None = None,
) -> KernelContext:
    """Construct a :class:`KernelContext` from live tensors/module or explicit overrides."""
    live_tensors = tuple(t for t in tensors if isinstance(t, torch.Tensor))
    kw: Mapping[str, Any] = {} if kwargs is None else dict(kwargs)

    if device is None:
        resolved_device = live_tensors[0].device if live_tensors else None
    elif isinstance(device, str):
        resolved_device = torch.device(device)
    else:
        resolved_device = device

    if dtype is None:
        resolved_dtype = None
        for t in live_tensors:
            if t.is_floating_point():
                resolved_dtype = t.dtype
                break
        if resolved_dtype is None and live_tensors:
            resolved_dtype = live_tensors[0].dtype
    else:
        resolved_dtype = dtype

    if sm_capability is None:
        if resolved_device is not None and resolved_device.type == "cuda" and torch.cuda.is_available():
            resolved_sm: tuple[int, int] | None = tuple(torch.cuda.get_device_capability(resolved_device))
        else:
            resolved_sm = None
    else:
        resolved_sm = (int(sm_capability[0]), int(sm_capability[1]))

    resolved_grad = torch.is_grad_enabled() if grad_enabled is None else bool(grad_enabled)
    if requires_grad is None:
        resolved_req_grad = resolved_grad and any(t.requires_grad for t in live_tensors)
    else:
        resolved_req_grad = bool(requires_grad)

    resolved_compiling = torch.compiler.is_compiling() if is_compiling is None else bool(is_compiling)
    resolved_hooks = _detect_hooks(owner, extra_modules) if has_hooks is None else bool(has_hooks)
    resolved_fwad = _detect_forward_ad(live_tensors) if forward_ad_active is None else bool(forward_ad_active)
    resolved_hog = _is_higher_order_grad_active() if higher_order_grad is None else bool(higher_order_grad)
    resolved_ft = bool(_functorch_active()) if functorch_active is None else bool(functorch_active)

    return KernelContext(
        op_name=op_name,
        tensors=live_tensors,
        kwargs=kw,
        owner=owner,
        device=resolved_device,
        dtype=resolved_dtype,
        sm_capability=resolved_sm,
        grad_enabled=resolved_grad,
        requires_grad=resolved_req_grad,
        is_compiling=resolved_compiling,
        has_hooks=resolved_hooks,
        forward_ad_active=resolved_fwad,
        higher_order_grad=resolved_hog,
        functorch_active=resolved_ft,
    )


@runtime_checkable
class KernelProvider(Protocol):
    """Protocol implemented by pluggable HNDL kernel providers."""

    name: str
    tier: int
    priority: int
    supported_ops: frozenset[str]

    def is_available(self) -> bool:
        """Return True if this provider's runtime dependencies are installed."""
        ...

    def supports(self, op_name: str, ctx: KernelContext) -> tuple[bool, str | None]:
        """Return ``(True, None)`` if this provider supports ``op_name`` for ``ctx``,
        else ``(False, reason)`` explaining the fallback."""
        ...

    def get_kernel(self, op_name: str, ctx: KernelContext) -> Callable[..., Any]:
        """Return a callable executing ``op_name`` for ``ctx``."""
        ...


class BaseKernelProvider:
    """Reusable base implementation for kernel providers with standard safety checks."""

    name: str = ""
    tier: int = int(ProviderTier.EXTERNAL_SOTA)
    priority: int = 200
    supported_ops: frozenset[str] = frozenset()
    supports_compile: bool = False
    supports_forward_ad: bool = False
    supports_higher_order_grad: bool = False
    supports_functorch: bool = False
    supports_hooks: bool = False
    min_sm: tuple[int, int] = (8, 0)
    allowed_dtypes: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16, torch.float32)

    def unavailable_reason(self) -> str:
        return f"provider '{self.name}' is not installed or unavailable"

    def priority_for(self, op_name: str, ctx: KernelContext) -> int:
        return int(self.priority)

    def is_available(self) -> bool:
        return False

    def ensure_loaded(self) -> Any:
        """Optional hook to preload lazy kernel modules before ``torch.compile``."""
        return None

    def check_common(
        self,
        op_name: str,
        ctx: KernelContext,
        *,
        require_cuda: bool = True,
        min_sm: tuple[int, int] | None = None,
        allowed_dtypes: tuple[torch.dtype, ...] | None = None,
    ) -> tuple[bool, str | None]:
        """Standard device, SM capability, dtype, hook, AD, and compile checks."""
        if op_name not in self.supported_ops:
            return False, f"provider '{self.name}' does not support op '{op_name}'"
        if ctx.is_compiling and not self.supports_compile:
            return False, "torch.compile active"
        if ctx.has_hooks and not self.supports_hooks:
            return False, "active module or global hooks"
        if ctx.forward_ad_active and not self.supports_forward_ad:
            return False, "forward-mode AD (fwAD/jvp) active"
        if ctx.higher_order_grad and not self.supports_higher_order_grad:
            return False, "higher-order autograd (create_graph/grad_block) active"
        if ctx.functorch_active and not self.supports_functorch:
            return False, "functorch transform active"
        if require_cuda:
            if ctx.device is None or ctx.device.type != "cuda":
                dev = "none" if ctx.device is None else ctx.device.type
                return False, f"requires CUDA device, got '{dev}'"
            req_sm = self.min_sm if min_sm is None else min_sm
            if ctx.sm_capability is None:
                return False, f"CUDA SM capability unknown (requires SM{req_sm[0]}{req_sm[1]}+)"
            if ctx.sm_capability < req_sm:
                return (
                    False,
                    f"CUDA SM{ctx.sm_capability[0]}{ctx.sm_capability[1]} below required SM{req_sm[0]}{req_sm[1]}",
                )
        dtypes = self.allowed_dtypes if allowed_dtypes is None else allowed_dtypes
        if dtypes and ctx.dtype is not None and ctx.dtype not in dtypes:
            return False, f"unsupported dtype {ctx.dtype}"
        return True, None

    def supports(self, op_name: str, ctx: KernelContext) -> tuple[bool, str | None]:
        return self.check_common(op_name, ctx)

    def get_kernel(self, op_name: str, ctx: KernelContext) -> Callable[..., Any]:
        raise NotImplementedError(f"{self.name} does not implement get_kernel for {op_name!r}")


@dataclass(frozen=True)
class KernelResolution:
    """Result of resolving a kernel provider for an operator call."""

    op_name: str
    provider_name: str
    kernel: Callable[..., Any] | None
    provider: KernelProvider | None = None
    tier: int = int(ProviderTier.REFERENCE)
    fallback_reason: str | None = None
    attempted: tuple[tuple[str, str], ...] = ()

    @property
    def is_reference(self) -> bool:
        return self.kernel is None or self.provider_name == "reference"


class _ProviderRegistry:
    """Thread-safe global registry of pluggable kernel providers."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._providers: dict[str, KernelProvider] = {}
        self._providers_snapshot: dict[str, KernelProvider] = {}
        self._order: dict[str, int] = {}
        self._order_snapshot: dict[str, int] = {}
        self._next_order: int = 0
        self._by_op: dict[str, tuple[KernelProvider, ...]] = {}
        self._compile_safe_ops: frozenset[str] = frozenset()

    def _rebuild_indices_locked(self) -> None:
        by_op: dict[str, list[KernelProvider]] = {}
        compile_ops: set[str] = set()
        for provider in self._providers.values():
            supports_compile = bool(getattr(provider, "supports_compile", False))
            for op in provider.supported_ops:
                by_op.setdefault(op, []).append(provider)
                if supports_compile:
                    compile_ops.add(op)
        self._providers_snapshot = dict(self._providers)
        self._order_snapshot = dict(self._order)
        self._by_op = {op: tuple(items) for op, items in by_op.items()}
        self._compile_safe_ops = frozenset(compile_ops)

    def register(self, provider: KernelProvider, *, replace: bool = False) -> KernelProvider:
        if not isinstance(provider, KernelProvider):
            raise TypeError(
                f"provider must satisfy the KernelProvider protocol, got {type(provider).__name__}"
            )
        name = str(provider.name).strip()
        if not name or name in _RESERVED_BACKEND_NAMES:
            raise ValueError(f"Invalid kernel provider name {name!r}")
        with self._lock:
            if name in self._providers and not replace:
                raise ValueError(f"Kernel provider {name!r} is already registered (pass replace=True to override)")
            self._providers[name] = provider
            if name not in self._order:
                self._order[name] = self._next_order
                self._next_order += 1
            self._rebuild_indices_locked()
        return provider

    def unregister(self, name: str) -> KernelProvider | None:
        with self._lock:
            removed = self._providers.pop(name, None)
            self._order.pop(name, None)
            if removed is not None:
                self._rebuild_indices_locked()
            return removed

    def get(self, name: str) -> KernelProvider | None:
        return self._providers_snapshot.get(name)

    def names(self) -> tuple[str, ...]:
        return tuple(self._providers_snapshot.keys())

    def candidates_for_op(self, op_name: str, ctx: KernelContext | None = None) -> tuple[KernelProvider, ...]:
        items = self._by_op.get(op_name, ())
        if len(items) <= 1:
            return items
        order = self._order_snapshot

        def _sort_key(provider: KernelProvider) -> tuple[int, int, int]:
            tier = int(getattr(provider, "tier", ProviderTier.EXTERNAL_SOTA))
            prio_fn = getattr(provider, "priority_for", None)
            if callable(prio_fn) and ctx is not None:
                prio = int(prio_fn(op_name, ctx))
            else:
                prio = int(getattr(provider, "priority", 0))
            return (tier, prio, -order.get(provider.name, 0))

        return tuple(sorted(items, key=_sort_key, reverse=True))

    def has_available_for_op(self, op_name: str) -> bool:
        items = self._by_op.get(op_name)
        if not items:
            return False
        for provider in items:
            if provider.is_available():
                return True
        return False

    def available(self, *, op_name: str | None = None, include_unavailable: bool = False) -> tuple[str, ...]:
        with self._lock:
            providers = list(self._by_op.get(op_name, ()) if op_name is not None else self._providers.values())
            order = dict(self._order)

        providers.sort(
            key=lambda p: (
                int(getattr(p, "tier", ProviderTier.EXTERNAL_SOTA)),
                int(getattr(p, "priority", 0)),
                -order.get(p.name, 0),
            ),
            reverse=True,
        )
        out: list[str] = []
        for provider in providers:
            if include_unavailable or provider.is_available():
                out.append(provider.name)
        return tuple(out)

    def info(self) -> list[dict[str, Any]]:
        with self._lock:
            providers = list(self._providers.values())
            order = dict(self._order)
        providers.sort(
            key=lambda p: (
                int(getattr(p, "tier", ProviderTier.EXTERNAL_SOTA)),
                int(getattr(p, "priority", 0)),
                -order.get(p.name, 0),
            ),
            reverse=True,
        )
        rows = []
        for provider in providers:
            avail = bool(provider.is_available())
            unavail_fn = getattr(provider, "unavailable_reason", None)
            reason = None if avail else (unavail_fn() if callable(unavail_fn) else "not available")
            rows.append({
                "name": provider.name,
                "tier": int(getattr(provider, "tier", ProviderTier.EXTERNAL_SOTA)),
                "priority": int(getattr(provider, "priority", 0)),
                "available": avail,
                "supported_ops": tuple(sorted(provider.supported_ops)),
                "supports_compile": bool(getattr(provider, "supports_compile", False)),
                "unavailable_reason": reason,
            })
        return rows


_REGISTRY = _ProviderRegistry()


def register_provider(provider: KernelProvider, *, replace: bool = False) -> KernelProvider:
    """Register a pluggable :class:`KernelProvider`."""
    return _REGISTRY.register(provider, replace=replace)


def unregister_provider(name: str) -> KernelProvider | None:
    """Unregister a kernel provider by name, returning it if present."""
    return _REGISTRY.unregister(name)


def get_provider(name: str) -> KernelProvider | None:
    """Look up a registered kernel provider by name."""
    return _REGISTRY.get(name)


@contextmanager
def temporary_provider(provider: KernelProvider, *, replace: bool = True):
    """Context manager registering ``provider`` temporarily and restoring prior state on exit."""
    previous = _REGISTRY.get(provider.name)
    _REGISTRY.register(provider, replace=replace)
    try:
        yield provider
    finally:
        if previous is not None:
            _REGISTRY.register(previous, replace=True)
        else:
            _REGISTRY.unregister(provider.name)


def available_providers(*, op_name: str | None = None, include_unavailable: bool = False) -> tuple[str, ...]:
    """Return available kernel provider names in resolution priority order."""
    return _REGISTRY.available(op_name=op_name, include_unavailable=include_unavailable)


def list_providers() -> list[dict[str, Any]]:
    """Return metadata for every registered kernel provider."""
    return _REGISTRY.info()


def _provider_unavailable_reason(provider: KernelProvider) -> str:
    fn = getattr(provider, "unavailable_reason", None)
    if callable(fn):
        return str(fn())
    return f"provider '{provider.name}' is not available"


def resolve_kernel(
    op_name: str,
    *,
    backend: str = "auto",
    tensors: Sequence[torch.Tensor | None] = (),
    kwargs: Mapping[str, Any] | None = None,
    owner: nn.Module | None = None,
    extra_modules: Sequence[nn.Module] = (),
    ctx: KernelContext | None = None,
    strict: bool = False,
) -> KernelResolution:
    """Resolve the best eligible kernel provider for ``op_name`` under ``backend``."""
    if backend == "reference":
        return KernelResolution(
            op_name=op_name,
            provider_name="reference",
            kernel=None,
            provider=None,
            tier=int(ProviderTier.REFERENCE),
            fallback_reason=None,
        )

    if ctx is None:
        ctx = build_kernel_context(
            op_name,
            tensors=tensors,
            kwargs=kwargs,
            owner=owner,
            extra_modules=extra_modules,
        )

    if backend == "triton":
        candidates = tuple(
            p
            for p in _REGISTRY.candidates_for_op(op_name, ctx)
            if int(getattr(p, "tier", 0)) == int(ProviderTier.BUILTIN_TRITON)
        )
        attempted: list[tuple[str, str]] = []
        available_reasons: list[tuple[str, str]] = []
        for provider in candidates:
            if not provider.is_available():
                attempted.append((provider.name, _provider_unavailable_reason(provider)))
                continue
            ok, reason = provider.supports(op_name, ctx)
            if not ok:
                reason_text = reason or "unsupported context"
                attempted.append((provider.name, reason_text))
                available_reasons.append((provider.name, reason_text))
                continue
            kernel = provider.get_kernel(op_name, ctx)
            return KernelResolution(
                op_name=op_name,
                provider_name=provider.name,
                kernel=kernel,
                provider=provider,
                tier=int(getattr(provider, "tier", ProviderTier.BUILTIN_TRITON)),
                fallback_reason=None,
                attempted=tuple(attempted),
            )
        if available_reasons:
            summary = "; ".join(f"{name}: {reason}" for name, reason in available_reasons)
        elif candidates:
            summary = f"no available built-in Triton provider for op '{op_name}'"
        else:
            summary = f"no built-in Triton provider for op '{op_name}'"
        if strict:
            raise RuntimeError(f"Kernel provider 'triton' unavailable for {op_name!r}: {summary}")
        return KernelResolution(
            op_name=op_name,
            provider_name="reference",
            kernel=None,
            provider=None,
            tier=int(ProviderTier.REFERENCE),
            fallback_reason=summary,
            attempted=tuple(attempted),
        )

    if backend != "auto":
        provider = _REGISTRY.get(backend)
        if provider is None:
            known = ", ".join(sorted(_REGISTRY.names())) or "<none>"
            raise ValueError(f"Unknown kernel provider {backend!r}; registered providers: {known}")
        if op_name not in provider.supported_ops:
            reason = f"provider '{backend}' does not support op '{op_name}'"
            if strict:
                raise RuntimeError(f"Kernel provider {backend!r} unavailable for {op_name!r}: {reason}")
            return KernelResolution(
                op_name=op_name,
                provider_name="reference",
                kernel=None,
                fallback_reason=reason,
                attempted=((backend, reason),),
            )
        if not provider.is_available():
            reason = _provider_unavailable_reason(provider)
            if strict:
                raise RuntimeError(f"Kernel provider {backend!r} unavailable for {op_name!r}: {reason}")
            return KernelResolution(
                op_name=op_name,
                provider_name="reference",
                kernel=None,
                fallback_reason=reason,
                attempted=((backend, reason),),
            )
        ok, reason = provider.supports(op_name, ctx)
        if not ok:
            reason_text = reason or f"provider '{backend}' rejected context for '{op_name}'"
            if strict:
                raise RuntimeError(f"Kernel provider {backend!r} unavailable for {op_name!r}: {reason_text}")
            return KernelResolution(
                op_name=op_name,
                provider_name="reference",
                kernel=None,
                fallback_reason=reason_text,
                attempted=((backend, reason_text),),
            )
        kernel = provider.get_kernel(op_name, ctx)
        return KernelResolution(
            op_name=op_name,
            provider_name=provider.name,
            kernel=kernel,
            provider=provider,
            tier=int(getattr(provider, "tier", ProviderTier.EXTERNAL_SOTA)),
            fallback_reason=None,
            attempted=(),
        )

    # Automatic selection: EXTERNAL_SOTA -> BUILTIN_TRITON -> reference
    candidates = _REGISTRY.candidates_for_op(op_name, ctx)
    attempted: list[tuple[str, str]] = []
    available_reasons: list[tuple[str, str]] = []
    for provider in candidates:
        if not provider.is_available():
            attempted.append((provider.name, _provider_unavailable_reason(provider)))
            continue
        ok, reason = provider.supports(op_name, ctx)
        if not ok:
            reason_text = reason or "unsupported context"
            attempted.append((provider.name, reason_text))
            available_reasons.append((provider.name, reason_text))
            continue
        kernel = provider.get_kernel(op_name, ctx)
        return KernelResolution(
            op_name=op_name,
            provider_name=provider.name,
            kernel=kernel,
            provider=provider,
            tier=int(getattr(provider, "tier", ProviderTier.EXTERNAL_SOTA)),
            fallback_reason=None,
            attempted=tuple(attempted),
        )

    if available_reasons:
        summary = "; ".join(f"{name}: {reason}" for name, reason in available_reasons)
    elif candidates:
        summary = f"no available provider for op '{op_name}'"
    else:
        summary = f"no registered provider for op '{op_name}'"
    return KernelResolution(
        op_name=op_name,
        provider_name="reference",
        kernel=None,
        provider=None,
        tier=int(ProviderTier.REFERENCE),
        fallback_reason=summary,
        attempted=tuple(attempted),
    )


def _validate_backend_name(backend: str) -> None:
    if not isinstance(backend, str):
        raise ValueError(f"Kernel backend must be a string or mapping, got {type(backend).__name__}")
    if backend in _RESERVED_BACKEND_NAMES:
        return
    if _REGISTRY.get(backend) is None:
        known = ", ".join(sorted(("auto", "reference", "triton", *_REGISTRY.names())))
        raise ValueError(f"Unknown kernel backend {backend!r}; expected one of: {known}")


_MODULE_CLASS_TO_OP: dict[str, str] = {
    "Mamba2": "mamba2",
    "Mamba3": "mamba3",
    "DeltaScan": "delta_scan",
    "GatedDeltaAttention": "gated_delta_attention",
    "MixtureOfExperts": "moe",
    "MoEBlockModule": "moe",
}


def prepare_kernels_for_compile(model: nn.Module) -> None:
    """Preload lazy compile-safe built-in kernel modules for ops present in ``model``.

    Safe to call on CPU or ``reference``-configured models: never imports Triton
    unless CUDA is available, the model has a matching op whose requested kernel
    backend is not ``"reference"``, and the provider is available.
    """
    if not torch.cuda.is_available():
        return
    needed_ops: set[str] = set()
    has_cuda_tensor = False
    for p in model.parameters():
        if p.device.type == "cuda":
            has_cuda_tensor = True
            break
    if not has_cuda_tensor:
        for b in model.buffers():
            if b.device.type == "cuda":
                has_cuda_tensor = True
                break
    for child in model.modules():
        op_name = _MODULE_CLASS_TO_OP.get(type(child).__name__)
        if op_name is None:
            continue
        req, _ = _requested_backend(child, op_name)
        if req == "reference":
            continue
        # Only preload for modules already on CUDA, or parameterless ops (e.g. DeltaScan)
        # when explicitly targeting triton or when any tensor in the model is on CUDA.
        if has_cuda_tensor or req == "triton" or (op_name == "delta_scan" and next(child.parameters(), None) is None):
            needed_ops.add(op_name)
    if not needed_ops:
        return
    for op_name in needed_ops:
        for provider in _REGISTRY.candidates_for_op(op_name):
            if getattr(provider, "supports_compile", False) and provider.is_available():
                ensure = getattr(provider, "ensure_loaded", None)
                if callable(ensure):
                    ensure()


def configure_kernels(
    model: nn.Module,
    backend: str | Mapping[str, str] = "auto",
    *,
    ops: Iterable[str] | None = None,
) -> nn.Module:
    """Configure kernel provider selection across all submodules of ``model``.

    Args:
        model: Root ``nn.Module`` (such as an HNDL ``GraphModule`` or operator).
        backend: ``"auto"``, ``"reference"``, a registered provider name
            (e.g. ``"fla"``, ``"liger"``, ``"quack"``, ``"helion"``,
            ``"flash_attn"``, ``"flashinfer"``, ``"triton"``), or a mapping
            ``{op_name: backend_name}``.
        ops: Optional subset of operator names when ``backend`` is a string.
    """
    if isinstance(backend, Mapping):
        if ops is not None:
            raise ValueError("Cannot pass both a backend mapping and ops=...")
        validated_map: dict[str, str] = {}
        for op_name, backend_name in backend.items():
            _validate_backend_name(backend_name)
            validated_map[str(op_name)] = backend_name
        for child in model.modules():
            child._hndl_kernel_requested = "auto"
            child._hndl_kernel_ops = dict(validated_map)
            child._hndl_kernel_provider = "reference"
            child._hndl_kernel_fallback_reason = None
        if any(v != "reference" for v in validated_map.values()):
            prepare_kernels_for_compile(model)
        return model

    _validate_backend_name(backend)
    op_list = None if ops is None else tuple(str(op) for op in ops)
    for child in model.modules():
        if op_list is not None:
            existing = dict(getattr(child, "_hndl_kernel_ops", None) or {})
            for op_name in op_list:
                existing[op_name] = backend
            child._hndl_kernel_ops = existing
            if not hasattr(child, "_hndl_kernel_requested"):
                child._hndl_kernel_requested = "auto"
        else:
            child._hndl_kernel_requested = backend
            child.__dict__.pop("_hndl_kernel_ops", None)
        child._hndl_kernel_provider = "reference"
        child._hndl_kernel_fallback_reason = None
    if backend != "reference":
        prepare_kernels_for_compile(model)
    return model


def clear_kernel_diagnostics(model: nn.Module) -> None:
    """Clear per-module kernel provider diagnostic attributes on ``model``."""
    for child in model.modules():
        child.__dict__.pop("_hndl_kernel_provider", None)
        child.__dict__.pop("_hndl_kernel_fallback_reason", None)


def kernel_diagnostics(model: nn.Module) -> dict[str, dict[str, str | None]]:
    """Collect ``_hndl_kernel_provider`` and ``_hndl_kernel_fallback_reason`` across ``model``."""
    report: dict[str, dict[str, str | None]] = {}
    for name, child in model.named_modules():
        provider = getattr(child, "_hndl_kernel_provider", None)
        reason = getattr(child, "_hndl_kernel_fallback_reason", None)
        requested = getattr(child, "_hndl_kernel_requested", None)
        if provider is not None or reason is not None or requested is not None:
            report[name or "<root>"] = {
                "requested": requested,
                "provider": provider,
                "fallback_reason": reason,
            }
    return report


def _set_diagnostics(owner: nn.Module | None, provider: str, reason: str | None) -> None:
    if owner is None or torch.compiler.is_compiling():
        return
    owner._hndl_kernel_provider = provider
    owner._hndl_kernel_fallback_reason = reason


def _requested_backend(owner: nn.Module | None, op_name: str) -> tuple[str, bool]:
    if owner is None:
        return "auto", False
    op_map = getattr(owner, "_hndl_kernel_ops", None)
    if op_map is not None and op_name in op_map:
        return op_map[op_name], True
    requested = getattr(owner, "_hndl_kernel_requested", None)
    if requested is not None:
        return requested, False
    return "auto", False


def has_kernel_dispatch(op_name: str, owner: nn.Module | None) -> bool:
    """Fast O(1) guard checking whether ``dispatch_kernel`` has active work."""
    if owner is not None:
        op_map = getattr(owner, "_hndl_kernel_ops", None)
        if op_map is not None and op_name in op_map:
            req = op_map[op_name]
            if req == "reference":
                return False
            if torch.compiler.is_compiling():
                return req != "auto" or op_name in _REGISTRY._compile_safe_ops
            return True
        req = getattr(owner, "_hndl_kernel_requested", None)
        if req is not None:
            if req == "reference":
                return False
            if torch.compiler.is_compiling():
                return req != "auto" or op_name in _REGISTRY._compile_safe_ops
            return True
    if torch.compiler.is_compiling():
        return op_name in _REGISTRY._compile_safe_ops
    return _REGISTRY.has_available_for_op(op_name)


def dispatch_kernel(
    op_name: str,
    owner: nn.Module | None,
    *,
    tensors: Sequence[torch.Tensor | None],
    kwargs: Mapping[str, Any] | None = None,
    extra_modules: Sequence[nn.Module] = (),
    invoke: Callable[[Callable[..., Any]], Any] | None = None,
) -> tuple[bool, Any]:
    """Attempt to dispatch ``op_name`` to a registered kernel provider.

    Returns ``(True, output)`` when an accelerated provider handled the call,
    or ``(False, None)`` when the caller should execute its reference path.
    Records ``_hndl_kernel_provider`` and ``_hndl_kernel_fallback_reason`` on
    ``owner`` when not inside ``torch.compile``.
    """
    requested, explicit_for_op = _requested_backend(owner, op_name)

    if requested == "reference":
        _set_diagnostics(owner, "reference", None)
        return False, None

    if torch.compiler.is_compiling():
        if requested == "auto" and op_name not in _REGISTRY._compile_safe_ops:
            return False, None

    if requested == "auto":
        if not _REGISTRY.has_available_for_op(op_name):
            if owner is not None and hasattr(owner, "_hndl_kernel_requested"):
                _set_diagnostics(owner, "reference", f"no available provider for op '{op_name}'")
            return False, None
        strict = False
    elif requested == "triton":
        has_triton_op = any(
            int(getattr(p, "tier", 0)) == int(ProviderTier.BUILTIN_TRITON)
            for p in _REGISTRY._by_op.get(op_name, ())
        )
        if not has_triton_op:
            reason = f"no built-in Triton provider for op '{op_name}'"
            _set_diagnostics(owner, "reference", reason)
            if explicit_for_op:
                raise RuntimeError(f"Kernel provider 'triton' unavailable for {op_name!r}: {reason}")
            return False, None
        strict = True
    else:
        provider = _REGISTRY.get(requested)
        if provider is None:
            raise RuntimeError(f"Configured kernel provider {requested!r} is not registered")
        if op_name not in provider.supported_ops:
            reason = f"provider '{requested}' does not support op '{op_name}'"
            _set_diagnostics(owner, "reference", reason)
            if explicit_for_op:
                raise RuntimeError(f"Kernel provider {requested!r} unavailable for {op_name!r}: {reason}")
            return False, None
        strict = True

    try:
        resolution = resolve_kernel(
            op_name,
            backend=requested,
            tensors=tensors,
            kwargs=kwargs,
            owner=owner,
            extra_modules=extra_modules,
            strict=strict,
        )
    except RuntimeError as exc:
        _set_diagnostics(owner, "reference", str(exc)[:512])
        raise

    if resolution.is_reference:
        _set_diagnostics(owner, "reference", resolution.fallback_reason)
        return False, None

    try:
        if invoke is not None:
            result = invoke(resolution.kernel)
        else:
            result = resolution.kernel(*tensors, **(kwargs or {}))
    except (KernelFallbackError, NotImplementedError, ImportError) as exc:
        reason = str(exc)[:512]
        _set_diagnostics(owner, "reference", reason)
        if strict:
            raise RuntimeError(f"Kernel provider {requested!r} failed for {op_name!r}: {reason}") from exc
        return False, None

    _set_diagnostics(owner, resolution.provider_name, None)
    return True, result
