"""Optional SOTA kernel provider adapters for ``hndl.kernels``.

All providers are auto-detecting and remain completely inactive when their
backing third-party library is not installed (zero hard dependencies).
"""

from __future__ import annotations

from ..registry import register_provider
from ._common import reset_probe_cache
from .fla import FLAProvider
from .flash_attn import FlashAttnProvider
from .flashinfer import FlashInferProvider
from .helion import HelionProvider, build_helion_kernels, reset_helion_kernel_cache
from .liger import LigerProvider
from .quack import QuackProvider

__all__ = [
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
]


def register_builtin_providers(*, replace: bool = False) -> tuple[str, ...]:
    """Register all built-in optional SOTA kernel providers."""
    providers = (
        FLAProvider(),
        QuackProvider(),
        LigerProvider(),
        HelionProvider(),
        FlashAttnProvider(),
        FlashInferProvider(),
    )
    registered: list[str] = []
    for provider in providers:
        try:
            register_provider(provider, replace=replace)
            registered.append(provider.name)
        except ValueError:
            if replace:
                raise
    return tuple(registered)
