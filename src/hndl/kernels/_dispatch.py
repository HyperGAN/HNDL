"""Lightweight standalone-codegen-safe bridge to ``hndl.kernels.registry``."""

import sys


def has_kernel_dispatch(op_name, owner):
    """Return True when ``dispatch_kernel`` should evaluate providers for ``op_name``."""
    reg = sys.modules.get("hndl.kernels.registry")
    if reg is None:
        return False
    return reg.has_kernel_dispatch(op_name, owner)


def dispatch_kernel(op_name, owner, *, tensors, kwargs=None, extra_modules=(), invoke=None):
    """Dispatch ``op_name`` through ``hndl.kernels.registry`` when loaded."""
    reg = sys.modules.get("hndl.kernels.registry")
    if reg is None:
        return False, None
    return reg.dispatch_kernel(
        op_name,
        owner,
        tensors=tensors,
        kwargs=kwargs,
        extra_modules=extra_modules,
        invoke=invoke,
    )
