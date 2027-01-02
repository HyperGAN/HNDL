"""Unified pluggable kernel provider registry for HNDL.

Public API:
- :class:`KernelProvider` protocol and :class:`BaseKernelProvider` helper
- :class:`ProviderTier` priority tiers (``EXTERNAL_SOTA`` -> ``BUILTIN_TRITON`` -> ``REFERENCE``)
- :class:`KernelContext`, :class:`KernelResolution`, :func:`build_kernel_context`
- :func:`register_provider`, :func:`unregister_provider`, :func:`get_provider`, :func:`temporary_provider`
- :func:`available_providers`, :func:`list_providers`
- :func:`resolve_kernel`, :func:`configure_kernels`, :func:`dispatch_kernel`
- :func:`kernel_diagnostics`, :func:`clear_kernel_diagnostics`
- :func:`prepare_kernels_for_compile`
"""

from __future__ import annotations

from .providers import (
    FLAProvider,
    FlashAttnProvider,
    FlashInferProvider,
    HelionProvider,
    LigerProvider,
    QuackProvider,
    TritonMoEProvider,
    TritonScansProvider,
    build_helion_kernels,
    register_builtin_providers,
    reset_helion_kernel_cache,
    reset_probe_cache,
)
from .registry import (
    SUPPORTED_OPS,
    BaseKernelProvider,
    KernelContext,
    KernelFallbackError,
    KernelProvider,
    KernelResolution,
    ProviderTier,
    available_providers,
    build_kernel_context,
    clear_kernel_diagnostics,
    configure_kernels,
    dispatch_kernel,
    get_provider,
    has_kernel_dispatch,
    higher_order_grad_context,
    kernel_diagnostics,
    list_providers,
    prepare_kernels_for_compile,
    register_provider,
    resolve_kernel,
    temporary_provider,
    unregister_provider,
)

# Register all built-in Triton and optional external SOTA providers lazily.
# Neither external packages nor Triton are imported on package import.
register_builtin_providers(replace=False)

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
    "FLAProvider",
    "LigerProvider",
    "QuackProvider",
    "HelionProvider",
    "FlashAttnProvider",
    "FlashInferProvider",
    "TritonScansProvider",
    "TritonMoEProvider",
    "build_helion_kernels",
    "reset_helion_kernel_cache",
    "reset_probe_cache",
    "register_builtin_providers",
]
