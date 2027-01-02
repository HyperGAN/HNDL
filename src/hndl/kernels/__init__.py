"""Unified pluggable SOTA kernel provider registry for HNDL.

Public API:
- :class:`KernelProvider` protocol and :class:`BaseKernelProvider` helper
- :class:`ProviderTier` priority tiers (``EXTERNAL_SOTA`` -> ``BUILTIN_TRITON`` -> ``REFERENCE``)
- :class:`KernelContext`, :class:`KernelResolution`, :func:`build_kernel_context`
- :func:`register_provider`, :func:`unregister_provider`, :func:`get_provider`, :func:`temporary_provider`
- :func:`available_providers`, :func:`list_providers`
- :func:`resolve_kernel`, :func:`configure_kernels`, :func:`dispatch_kernel`
- :func:`kernel_diagnostics`, :func:`clear_kernel_diagnostics`
"""

from __future__ import annotations

import importlib

from .providers import (
    FLAProvider,
    FlashAttnProvider,
    FlashInferProvider,
    HelionProvider,
    LigerProvider,
    QuackProvider,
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
    register_provider,
    resolve_kernel,
    temporary_provider,
    unregister_provider,
)

# Register all optional auto-detecting SOTA providers on package import.
# Each provider stays dormant with zero imports until its library is present.
register_builtin_providers(replace=False)

_TRITON_SCANS = None
_TRITON_SCANS_CHECKED = False


def _load_triton_scans():
    global _TRITON_SCANS, _TRITON_SCANS_CHECKED
    if not _TRITON_SCANS_CHECKED:
        _TRITON_SCANS_CHECKED = True
        try:
            _TRITON_SCANS = importlib.import_module("hndl.kernels._triton_scans")
        except Exception:
            _TRITON_SCANS = None
    return _TRITON_SCANS


def configure_scan_backend(backend: str = "auto") -> str:
    mod = _load_triton_scans()
    if mod is None:
        if backend == "triton":
            raise RuntimeError("Triton fused scan kernels are unavailable")
        return "reference"
    return mod.configure_scan_backend(backend)


def get_scan_backend() -> str:
    mod = _load_triton_scans()
    return "reference" if mod is None else mod.get_scan_backend()


def prepare_fused_scans(module, *, backend: str = "auto"):
    mod = _load_triton_scans()
    if mod is None:
        if backend == "triton":
            raise RuntimeError("Triton fused scan kernels are unavailable")
        return module
    return mod.prepare_fused_scans(module, backend=backend)


def try_mamba2_scan(owner, x_h, b_h, c_h, log_a, D_calc, *, has_cache: bool):
    mod = _TRITON_SCANS if _TRITON_SCANS_CHECKED else _load_triton_scans()
    if mod is None:
        return None
    return mod.try_mamba2_scan(owner, x_h, b_h, c_h, log_a, D_calc, has_cache=has_cache)


def try_delta_scan(
    owner,
    q,
    k,
    v,
    beta,
    log_a,
    *,
    decay_kind: str,
    has_cache: bool,
    check_fp64: bool,
    out_fp32: bool,
):
    mod = _TRITON_SCANS if _TRITON_SCANS_CHECKED else _load_triton_scans()
    if mod is None:
        return None
    return mod.try_delta_scan(
        owner,
        q,
        k,
        v,
        beta,
        log_a,
        decay_kind=decay_kind,
        has_cache=has_cache,
        check_fp64=check_fp64,
        out_fp32=out_fp32,
    )


def try_mamba3_scan(
    owner,
    x_h,
    b_h,
    c_h,
    log_a,
    gamma,
    b_prev_scale,
    dphi,
    D_calc,
    mimo_out,
    *,
    has_cache: bool,
):
    mod = _TRITON_SCANS if _TRITON_SCANS_CHECKED else _load_triton_scans()
    if mod is None:
        return None
    return mod.try_mamba3_scan(
        owner,
        x_h,
        b_h,
        c_h,
        log_a,
        gamma,
        b_prev_scale,
        dphi,
        D_calc,
        mimo_out,
        has_cache=has_cache,
    )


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
    "FLAProvider",
    "LigerProvider",
    "QuackProvider",
    "HelionProvider",
    "FlashAttnProvider",
    "FlashInferProvider",
    "build_helion_kernels",
    "reset_helion_kernel_cache",
    "reset_probe_cache",
    "register_builtin_providers",
    "configure_scan_backend",
    "get_scan_backend",
    "prepare_fused_scans",
    "try_delta_scan",
    "try_mamba2_scan",
    "try_mamba3_scan",
]
