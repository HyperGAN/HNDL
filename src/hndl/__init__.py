from typing import Any

from ._version import __version__
from .capture import Symbol, ops, resolve_callable
from .config import resolve, resolve_file
from .errors import HNDLError
from .initializers import (icnr, kaiming_normal, kaiming_uniform, normal, orthogonal,
                           truncated_normal, uniform, xavier_normal, xavier_uniform)
from .matching import NodeMatch, PlanAlignment, align_plans
from .operator import Arg, Example, NodeView, Policy, operator
from .profile import PlanProfile
from .registry import Registry
from .types import PlanDiff, ResolvedPlan

__all__ = [
    "Arg",
    "ArkBudgetController",
    "Example",
    "FusionRecord",
    "HNDLError",
    "NodeMatch",
    "NodeView",
    "OptimizationPass",
    "OptimizationReport",
    "OptimizedNetwork",
    "PassManager",
    "PassStats",
    "PlanAlignment",
    "PlanDiff",
    "PlanProfile",
    "Policy",
    "Registry",
    "ResolvedPlan",
    "Symbol",
    "__version__",
    "align_plans",
    "analyze_plan",
    "ark_router_supervision",
    "compile",
    "icnr",
    "invert_flow",
    "kaiming_normal",
    "kaiming_uniform",
    "kernels",
    "normal",
    "operator",
    "ops",
    "optimize",
    "orthogonal",
    "parameter_roles",
    "prepare_for_export",
    "resolve",
    "resolve_callable",
    "resolve_file",
    "torch",
    "truncated_normal",
    "uniform",
    "xavier_normal",
    "xavier_uniform",
]


def __getattr__(name: str) -> Any:
    if name == "parameter_roles":
        from .torch import parameter_roles
        return parameter_roles
    if name == "invert_flow":
        from .torch import invert_flow
        return invert_flow
    if name == "prepare_for_export":
        from .export import prepare_for_export
        return prepare_for_export
    if name in (
        "FusionRecord",
        "OptimizationPass",
        "OptimizationReport",
        "OptimizedNetwork",
        "PassManager",
        "PassStats",
        "analyze_plan",
        "optimize",
    ):
        import importlib

        _opt = importlib.import_module(".optimize", __name__)
        return _opt.optimize if name == "optimize" else getattr(_opt, name)
    if name == "compile":
        import hndl.compile as compile_module

        return compile_module
    if name in ("ArkBudgetController", "ark_router_supervision"):
        from . import ark
        return getattr(ark, name)
    if name == "kernels":
        import hndl.kernels as kernels_module

        return kernels_module
    if name == "torch":
        import hndl.torch as torch_module

        return torch_module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
