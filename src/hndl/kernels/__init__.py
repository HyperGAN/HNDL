"""Built-in fused GPU kernels for HNDL sequence operators.

Standalone PyTorch exports (``plan.to_python_source()``) bundle only the pure
stdlib/PyTorch lazy dispatch shims below so exported files remain free of hard
Triton/HNDL dependencies while still accelerating runtime calls when available.
"""

from __future__ import annotations

import importlib

import torch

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
    """Set the global default scan backend (``'auto'``, ``'triton'``, or ``'reference'``)."""
    mod = _load_triton_scans()
    if mod is None:
        if backend == "triton":
            raise RuntimeError("Triton fused scan kernels are unavailable")
        return "reference"
    return mod.configure_scan_backend(backend)


def get_scan_backend() -> str:
    """Return the global default scan backend."""
    mod = _load_triton_scans()
    return "reference" if mod is None else mod.get_scan_backend()


def prepare_fused_scans(module: torch.nn.Module, *, backend: str = "auto") -> torch.nn.Module:
    """Configure the scan backend on all supported sequence scan modules in ``module``."""
    mod = _load_triton_scans()
    if mod is None:
        if backend == "triton":
            raise RuntimeError("Triton fused scan kernels are unavailable")
        return module
    return mod.prepare_fused_scans(module, backend=backend)


def try_mamba2_scan(owner, x_h, b_h, c_h, log_a, D_calc, *, has_cache: bool):
    """Attempt fused Triton Mamba-2 SSD scan; return ``None`` to use reference PyTorch."""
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
    """Attempt fused Triton chunkwise WY delta scan; return ``None`` to use reference PyTorch."""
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
    """Attempt fused Triton Mamba-3 scan; return ``None`` to use reference PyTorch."""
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


# Eagerly resolve when running inside HNDL so torch.compile sees a constant cached module.
_load_triton_scans()

__all__ = [
    "configure_scan_backend",
    "get_scan_backend",
    "prepare_fused_scans",
    "try_delta_scan",
    "try_mamba2_scan",
    "try_mamba3_scan",
]
