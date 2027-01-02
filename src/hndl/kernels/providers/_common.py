"""Shared optional-package probing and validation helpers for SOTA providers."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import sys
from typing import Any

_SPEC_CACHE: dict[str, bool] = {}


def reset_probe_cache() -> None:
    """Clear cached missing-package probe results."""
    _SPEC_CACHE.clear()


def module_available(module_name: str) -> bool:
    """Return True if ``module_name`` is loaded or discoverable without importing it.

    Checks ``sys.modules`` first so live test monkeypatches and already-imported
    packages are detected immediately in O(1) time.
    """
    if module_name in sys.modules:
        return sys.modules[module_name] is not None
    cached = _SPEC_CACHE.get(module_name)
    if cached is not None:
        return cached
    try:
        spec = importlib.util.find_spec(module_name)
    except (ImportError, ModuleNotFoundError, ValueError):
        spec = None
    found = spec is not None
    _SPEC_CACHE[module_name] = found
    return found


def import_optional(module_name: str) -> Any | None:
    """Lazily import ``module_name``, returning ``None`` if unavailable."""
    if module_name in sys.modules:
        return sys.modules[module_name]
    if not module_available(module_name):
        return None
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


def resolve_attr(module_path: str, attr_name: str) -> Any | None:
    """Import ``module_path`` and return ``getattr(mod, attr_name, None)``."""
    mod = import_optional(module_path)
    if mod is None:
        return None
    return getattr(mod, attr_name, None)


def accepts_kwarg(fn: Any, name: str) -> bool:
    """Return True if callable ``fn`` accepts keyword argument ``name`` or ``**kwargs``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == name:
            return True
    return False
