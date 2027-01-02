"""Training-safe ``ResolvedPlan`` IR Optimizer & Cross-Node Fusion Pass Manager.

Analyzes HNDL's immutable static SSA IR (:class:`~hndl.types.ResolvedPlan`) —
its static shapes, dtypes, ``parameter_ties``, and consumer counts — and lowers
a built :class:`~hndl.torch.GraphModule` into an :class:`OptimizedNetwork` that
executes a fused, re-vectorized, table-hoisted straight-line schedule while
preserving exact original :class:`torch.nn.Parameter` objects, ``state_dict``
keys, weight ties, full autograd (first-order, second-order, and forward-AD),
PyTorch hooks, and ``torch.compile(fullgraph=True)`` composability.

Core passes:
1. ``algebraic_simplification`` — eliminate ``identity`` nodes, lossless
   redundant/adjacent ``cast`` ops, no-op/inverse adjacent ``transpose`` ops,
   and no-op ``chunk -> concat`` roundtrips.
2. ``vectorize_chunks`` — detect ``chunk -> N x tied_op -> concat`` pipelines
   (e.g. per-head tied ``rms_norm`` / ``layer_norm`` + partial ``rope`` +
   ``split``/``concat`` in ``qwen3_next_tiny.hndl``) and collapse them into
   batched ``[B, ..., N, D_h]`` execution with identical gradients on the tied
   parameters.
3. ``horizontal_linear`` — fuse sibling ``linear`` nodes sharing the same input
   ref (and compatible ``linear + swiglu`` siblings, sibling ``adaln_zero``
   conditioning projections, and intra-node ``SwiGLU`` / ``Attention`` QKV
   projections) into single GEMMs + zero-copy splits without ``_PackedParameters``
   backward overhead.
4. ``cross_node_fusion`` — fuse ``add(h, branch) -> rms_norm / layer_norm``
   (``FusedResidualRMSNorm`` / ``FusedResidualLayerNorm``) and
   ``broadcast_mul/mul + add`` (including ``adaln_zero + broadcast_mul + add``)
   into ``torch.addcmul`` gated residual steps.
5. ``hoist_tables`` — hoist identical RoPE ``cos/sin`` tables and causal/window/
   chunk attention masks across all nodes in the graph (allocated outside
   ``inference_mode`` so training autograd never breaks).
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from collections.abc import Mapping, Sequence
import copy
from dataclasses import dataclass, field
from functools import lru_cache
import threading
from types import MappingProxyType
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules import module as _torch_module
from torch.nn.utils import parametrize

from .errors import HNDLError
from .inference import _get_kv_reuse
from .operators.adaln_zero import AdaLNZero
from .operators.attention import (
    Attention,
    _apply_rope,
    _causal_bias as _attn_causal_bias,
    _chunk_bias as _attn_chunk_bias,
    _split_heads,
    _window_bias as _attn_window_bias,
)
from .operators.block_sparse_attention import BlockSparseAttention
from .operators.latent_attention import LatentAttention
from .operators.layer_norm import LayerNorm
from .operators.linear import Linear
from .operators.mesa_scan import MesaScan
from .operators.rms_norm import RMSNorm
from .operators.rope import (
    RoPE,
    _apply_rotary_partial,
    _resolve_rotary_dim,
    compute_rope_tables,
)
from .operators.sdpa import SDPA
from .operators.sinusoidal_embed import SinusoidalEmbed
from .operators.swiglu import SwiGLU
from .types import (
    FLOW_BLOCK_OP,
    GRAD_BLOCK_OP,
    JVP_BLOCK_OP,
    LOOP_OP,
    MOE_BLOCK_OP,
    ROUTE_BLOCK_OP,
    STRUCTURED_OPS,
    TTT_BLOCK_OP,
    ResolvedNode,
    ResolvedPlan,
)

__all__ = [
    "AlgebraicSimplificationPass",
    "ChunkVectorizationPass",
    "CrossNodeFusionPass",
    "DerivedTableHoistingPass",
    "FusionRecord",
    "HorizontalLinearFusionPass",
    "OptimizationPass",
    "OptimizationReport",
    "OptimizedNetwork",
    "PassManager",
    "PassStats",
    "analyze_plan",
    "build_optimized_executor",
    "optimize",
]

_Tensor = torch.Tensor
_get_tracing_state = torch._C._get_tracing_state
_functorch_active = getattr(torch._C, "_are_functorch_transforms_active", lambda: False)

_BUILTIN_TENSOR_MODULES = frozenset({
    nn.Linear, nn.ReLU, nn.GELU, nn.SiLU, nn.Sigmoid, nn.Tanh, nn.ELU,
    nn.LeakyReLU, nn.Hardswish, nn.Mish, nn.Softplus, nn.Identity,
    nn.Dropout, nn.LayerNorm, nn.RMSNorm, nn.BatchNorm1d, nn.BatchNorm2d,
    nn.GroupNorm, nn.Embedding, nn.Conv1d, nn.Conv2d, nn.ConvTranspose1d,
    nn.ConvTranspose2d, nn.Flatten, nn.Softmax,
})

_VECTORIZABLE_ELEMENTWISE_OPS = frozenset({
    "silu", "gelu", "relu", "sigmoid", "tanh", "quick_gelu",
    "mish", "elu", "leaky_relu", "hardswish", "softplus", "scale",
})

# Strictly lossless cast widenings: source_dtype -> set of wider lossless dtypes.
_LOSSLESS_WIDEN: dict[str, frozenset[str]] = {
    "bool": frozenset({"bool", "int32", "int64", "float16", "bfloat16", "float32", "float64"}),
    "int32": frozenset({"int32", "int64", "float64"}),
    "int64": frozenset({"int64"}),
    "float16": frozenset({"float16", "float32", "float64"}),
    "bfloat16": frozenset({"bfloat16", "float32", "float64"}),
    "float32": frozenset({"float32", "float64"}),
    "float64": frozenset({"float64"}),
}


def _global_hook_dicts() -> tuple[dict, ...]:
    return (
        _torch_module._global_forward_hooks,
        _torch_module._global_forward_pre_hooks,
        _torch_module._global_backward_hooks,
        _torch_module._global_backward_pre_hooks,
    )


def _module_hook_dicts(module: nn.Module) -> tuple[dict, ...]:
    return (
        module._forward_hooks,
        module._forward_pre_hooks,
        module._backward_hooks,
        module._backward_pre_hooks,
    )


def _collect_hook_dicts(modules: Sequence[nn.Module], *, recurse: bool = False) -> tuple[dict, ...]:
    dicts: list[dict] = list(_global_hook_dicts())
    seen: set[int] = set()
    for mod in modules:
        targets = mod.modules() if recurse else (mod,)
        for item in targets:
            if id(item) in seen:
                continue
            seen.add(id(item))
            dicts.extend(_module_hook_dicts(item))
    return tuple(dicts)


def _module_is_plain_callable(module: nn.Module) -> bool:
    return (
        type(module).__call__ is nn.Module.__call__
        and "__call__" not in module.__dict__
        and "forward" not in module.__dict__
        and getattr(module, "_compiled_call_impl", None) is None
    )


def _is_forward_ad_active(*tensors: torch.Tensor | None) -> bool:
    if torch.compiler.is_compiling():
        return False
    for tensor in tensors:
        if tensor is not None and torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None:
            return True
    return False


def _is_plain_linear_module(layer: nn.Module) -> bool:
    return (
        isinstance(layer, (Linear, nn.Linear))
        and not parametrize.is_parametrized(layer)
        and getattr(layer, "weight_norm", "none") == "none"
        and getattr(layer, "weight_quant", "none") == "none"
        and _module_is_plain_callable(layer)
    )


# ---------------------------------------------------------------------------
# Report dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FusionRecord:
    """One concrete IR optimization applied by a pass."""

    pass_name: str
    kind: str
    node_ids: tuple[str, ...]
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_ids", tuple(self.node_ids))
        object.__setattr__(self, "details", MappingProxyType(dict(self.details)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "pass_name": self.pass_name,
            "kind": self.kind,
            "node_ids": list(self.node_ids),
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class PassStats:
    """Per-pass telemetry collected during optimization."""

    name: str
    enabled: bool
    applied: bool
    matches: int
    nodes_before: int
    nodes_after: int
    nodes_eliminated: int
    tables_hoisted: int = 0
    records: tuple[FusionRecord, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "enabled": self.enabled,
            "applied": self.applied,
            "matches": self.matches,
            "nodes_before": self.nodes_before,
            "nodes_after": self.nodes_after,
            "nodes_eliminated": self.nodes_eliminated,
            "tables_hoisted": self.tables_hoisted,
            "records": [r.to_dict() for r in self.records],
        }


@dataclass(frozen=True)
class OptimizationReport:
    """Inspectable summary of IR passes applied to a ``ResolvedPlan`` or model."""

    original_node_count: int
    optimized_node_count: int
    nodes_eliminated: int
    node_reduction_pct: float
    passes_applied: tuple[str, ...]
    pass_stats: tuple[PassStats, ...]
    fusions: tuple[FusionRecord, ...]
    hoisted_tables: int
    table_reuses: int
    plan_semantic_digest: str
    subgraphs: Mapping[str, OptimizationReport] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "subgraphs", MappingProxyType(dict(self.subgraphs)))

    def summary(self) -> str:
        lines = [
            f"OptimizationReport: {self.original_node_count} -> {self.optimized_node_count} steps "
            f"({self.nodes_eliminated} eliminated, {self.node_reduction_pct:.1f}% reduction)",
            f"  passes_applied: {', '.join(self.passes_applied) if self.passes_applied else 'none'}",
            f"  fusions: {len(self.fusions)}, hoisted_tables: {self.hoisted_tables} (reuses: {self.table_reuses})",
        ]
        for stat in self.pass_stats:
            if not stat.enabled:
                continue
            lines.append(
                f"  - {stat.name}: matches={stat.matches}, "
                f"nodes {stat.nodes_before}->{stat.nodes_after} (delta={stat.nodes_after - stat.nodes_before:+d})"
                + (f", tables_hoisted={stat.tables_hoisted}" if stat.tables_hoisted else "")
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_node_count": self.original_node_count,
            "optimized_node_count": self.optimized_node_count,
            "nodes_eliminated": self.nodes_eliminated,
            "node_reduction_pct": self.node_reduction_pct,
            "passes_applied": list(self.passes_applied),
            "pass_stats": [s.to_dict() for s in self.pass_stats],
            "fusions": [f.to_dict() for f in self.fusions],
            "hoisted_tables": self.hoisted_tables,
            "table_reuses": self.table_reuses,
            "plan_semantic_digest": self.plan_semantic_digest,
            "subgraphs": {k: v.to_dict() for k, v in self.subgraphs.items()},
        }

    def __repr__(self) -> str:
        return self.summary()


# ---------------------------------------------------------------------------
# Internal mutable IR graph for passes
# ---------------------------------------------------------------------------


@dataclass
class _HoistedTableSpec:
    table_id: str
    kind: str  # "rope", "causal_bias", "window_bias", "chunk_bias"
    key: tuple[Any, ...]
    consumer_step_ids: list[str] = field(default_factory=list)
    first_dtype_ref: str | None = None


@dataclass
class _OptStep:
    step_id: str
    kind: str  # "node", "horizontal_linear", "horizontal_linear_swiglu", "horizontal_adaln_mod",
               # "adaln_apply", "vectorized_chunk", "fused_residual_norm", "fused_gated_residual",
               # "fused_swiglu", "fused_attention"
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    source_node_ids: tuple[str, ...]
    op: str = ""
    node: ResolvedNode | None = None
    spec: dict[str, Any] = field(default_factory=dict)
    table_deps: tuple[str, ...] = ()
    callable_obj: Any = None


class _OptGraph:
    """Mutable SSA execution graph built from a ``ResolvedPlan``."""

    def __init__(
        self,
        plan: ResolvedPlan,
        model: Any | None = None,
        *,
        checkpoint_nodes: frozenset[str] = frozenset(),
    ):
        self.plan = plan
        self.model = model
        self.checkpoint_nodes = checkpoint_nodes
        self.input_names = tuple(plan.inputs)
        self.output_names = tuple(plan.outputs)
        self.output_refs: dict[str, str] = {name: entry["ref"] for name, entry in plan.outputs.items()}
        self.nodes_by_id: dict[str, ResolvedNode] = {n.id: n for n in plan.nodes}
        self.op_aliases: dict[str, str] = {n.id: plan._operation_name(n.op) for n in plan.nodes}
        self.tie_roots = _resolve_plan_tie_roots(plan)
        self.ref_dtypes, self.ref_is_compute = _compute_ref_dtypes(plan)
        self.ref_shapes: dict[str, tuple[int | str, ...]] = {
            f"input:{name}": tuple(entry["shape"]) for name, entry in plan.inputs.items()
        }
        for node in plan.nodes:
            for port, shape in node.output_shapes.items():
                self.ref_shapes[f"node:{node.id}/{port}"] = tuple(shape)

        self.steps: list[_OptStep] = []
        for node in plan.nodes:
            if model is not None:
                port_order = model._port_orders[node.id]
            else:
                port_order = _static_port_order(plan, node)
            in_refs = tuple(node.inputs[p] for p in port_order)
            out_refs = tuple(f"node:{node.id}/{p}" for p in node.outputs)
            self.steps.append(
                _OptStep(
                    step_id=f"n_{node.id}",
                    kind="node",
                    inputs=in_refs,
                    outputs=out_refs,
                    source_node_ids=(node.id,),
                    op=self.op_aliases[node.id],
                    node=node,
                )
            )
        self.eliminated_node_ids: list[str] = []
        self.hoisted_tables: list[_HoistedTableSpec] = []
        self.table_reuses: int = 0
        self._opt_counter = 0

    def fresh_id(self, prefix: str) -> str:
        self._opt_counter += 1
        return f"opt_{prefix}_{self._opt_counter}"

    def layer(self, node_id: str) -> nn.Module | None:
        if self.model is None:
            return None
        return self.model.nodes._modules.get(f"n_{node_id}")

    def graph_output_ref_set(self) -> set[str]:
        return set(self.output_refs.values())

    def consumer_counts(self) -> Counter[str]:
        counts: Counter[str] = Counter()
        for step in self.steps:
            for ref in step.inputs:
                counts[ref] += 1
        for ref in self.output_refs.values():
            counts[ref] += 1
        return counts

    def step_consumer_map(self) -> dict[str, list[_OptStep]]:
        cmap: dict[str, list[_OptStep]] = {}
        for step in self.steps:
            for ref in step.inputs:
                cmap.setdefault(ref, []).append(step)
        return cmap

    def producer_map(self) -> dict[str, _OptStep]:
        pmap: dict[str, _OptStep] = {}
        for step in self.steps:
            for ref in step.outputs:
                pmap[ref] = step
        return pmap

    def replace_ref(self, old_ref: str, new_ref: str) -> None:
        for step in self.steps:
            if old_ref in step.inputs:
                step.inputs = tuple(new_ref if r == old_ref else r for r in step.inputs)
        for name, ref in list(self.output_refs.items()):
            if ref == old_ref:
                self.output_refs[name] = new_ref

    def prune_dead_steps(self) -> list[_OptStep]:
        """Remove steps whose outputs are unused and have no side effects (only pure steps)."""
        live_refs = set(self.output_refs.values())
        removed: list[_OptStep] = []
        kept: list[_OptStep] = []
        for step in reversed(self.steps):
            if any(out in live_refs for out in step.outputs):
                kept.append(step)
                live_refs.update(step.inputs)
            else:
                removed.append(step)
        kept.reverse()
        self.steps = kept
        return removed


def _static_port_order(plan: ResolvedPlan, node: ResolvedNode) -> tuple[str, ...]:
    if node.op in STRUCTURED_OPS:
        return tuple(node.inputs)
    if plan.registry is not None:
        try:
            spec = plan.registry.by_identity(node.op)
            if spec.variadic:
                return tuple(node.inputs)
            return tuple(p.name for p in spec.inputs if p.name in node.inputs)
        except HNDLError:
            pass
    return tuple(node.inputs)


def _resolve_plan_tie_roots(plan: ResolvedPlan) -> dict[tuple[str, str], tuple[str, str]]:
    """Map ``(node_id, param_name)`` to its canonical tie root ``(root_node_id, root_param)``."""
    direct: dict[tuple[str, str], tuple[str, str]] = {}
    wildcards: dict[str, list[tuple[str, str, str]]] = {}
    for node in plan.nodes:
        for target_p, source_ref in node.parameter_ties.items():
            if "." not in source_ref:
                continue
            src_node, src_p = source_ref.split(".", 1)
            if target_p == "*" or target_p.endswith(".*"):
                t_pref = "" if target_p == "*" else target_p[:-1]
                s_pref = "" if src_p == "*" else src_p[:-1]
                wildcards.setdefault(node.id, []).append((t_pref, src_node, s_pref))
            else:
                direct[(node.id, target_p)] = (src_node, src_p)

    def resolve(node_id: str, param: str) -> tuple[str, str]:
        cur = (node_id, param)
        seen: set[tuple[str, str]] = set()
        while cur not in seen:
            seen.add(cur)
            if cur in direct:
                cur = direct[cur]
                continue
            nid, pname = cur
            matched = False
            for t_pref, src_node, s_pref in wildcards.get(nid, ()):
                if pname.startswith(t_pref):
                    cur = (src_node, s_pref + pname[len(t_pref):])
                    matched = True
                    break
            if not matched:
                break
        return cur

    # Pre-resolve for common parameter names and any explicitly tied params.
    roots: dict[tuple[str, str], tuple[str, str]] = {}
    for node in plan.nodes:
        for pname in ("weight", "bias"):
            roots[(node.id, pname)] = resolve(node.id, pname)
        for target_p in node.parameter_ties:
            if not target_p.endswith("*"):
                roots[(node.id, target_p)] = resolve(node.id, target_p)
    return roots


def _compute_ref_dtypes(plan: ResolvedPlan) -> tuple[dict[str, str], dict[str, bool]]:
    """Infer static dtype name and whether each SSA ref follows symbolic compute dtype."""
    from .operator import COMPUTE_DTYPES

    produced: dict[str, str] = {f"input:{name}": entry["dtype"] for name, entry in plan.inputs.items()}
    is_compute: dict[str, bool] = {
        f"input:{name}": entry["dtype"] in COMPUTE_DTYPES for name, entry in plan.inputs.items()
    }
    for node in plan.nodes:
        if node.op == LOOP_OP:
            for port in node.outputs:
                ref = f"node:{node.id}/{port}"
                in_ref = node.inputs[port]
                produced[ref] = produced.get(in_ref, plan.dtype)
                is_compute[ref] = is_compute.get(in_ref, False)
            continue
        if node.op in (MOE_BLOCK_OP, TTT_BLOCK_OP, FLOW_BLOCK_OP, GRAD_BLOCK_OP, JVP_BLOCK_OP):
            for port in node.outputs:
                ref = f"node:{node.id}/{port}"
                produced[ref] = plan.dtype
                is_compute[ref] = True
            continue
        if node.op == ROUTE_BLOCK_OP:
            b0 = node.branches[0] if node.branches else None
            b0_dt, b0_comp = _compute_ref_dtypes(b0) if b0 is not None else ({}, {})
            b0_outs = list(b0.outputs.values()) if b0 is not None else []
            for idx, port in enumerate(node.outputs):
                ref = f"node:{node.id}/{port}"
                if idx < len(b0_outs):
                    bref = b0_outs[idx]["ref"]
                    produced[ref] = b0_dt.get(bref, plan.dtype)
                    is_compute[ref] = b0_comp.get(bref, True)
                else:
                    produced[ref] = plan.dtype
                    is_compute[ref] = True
            continue
        spec = None
        if plan.registry is not None:
            try:
                spec = plan.registry.by_identity(node.op)
            except HNDLError:
                spec = None
        if spec is None:
            for port in node.outputs:
                ref = f"node:{node.id}/{port}"
                produced[ref] = plan.dtype
                is_compute[ref] = True
            continue
        for port in node.outputs:
            ref = f"node:{node.id}/{port}"
            if spec.identity == "cast":
                target = node.args.get("dtype", "compute")
                produced[ref] = plan.dtype if target == "compute" else target
                is_compute[ref] = target == "compute"
            else:
                if spec._variadic_member(spec.variadic_output, port):
                    raw_d = spec.outputs[0].dtype
                else:
                    raw_d = spec._port_dtypes.get(port, "compute")
                if raw_d == "any" and node.inputs:
                    first_in = next(iter(node.inputs.values()))
                    produced[ref] = produced.get(first_in, plan.dtype)
                    is_compute[ref] = is_compute.get(first_in, False)
                else:
                    produced[ref] = spec.port_dtype(port, plan.dtype)
                    is_compute[ref] = raw_d == "compute"
    return produced, is_compute


# ---------------------------------------------------------------------------
# Runtime execution helpers for fused / vectorized / hoisted steps
# ---------------------------------------------------------------------------


class _SharedTablePool:
    """Graph-wide derived-table cache allocated outside ``inference_mode``."""

    def __init__(self) -> None:
        self._rope: dict[Any, tuple[torch.Tensor, torch.Tensor]] = {}
        self._causal: dict[Any, torch.Tensor] = {}
        self._mask: dict[Any, torch.Tensor] = {}

    def clear(self) -> None:
        self._rope.clear()
        self._causal.clear()
        self._mask.clear()

    def get_rope(
        self,
        positions: int,
        rotary_dim: int,
        device: torch.device,
        dtype: torch.dtype,
        theta: float,
        rope_scaling: str,
        rope_scale: float,
        spatial_shape: tuple[int, int],
        grid_shape: tuple[int, ...],
        axes_dims: tuple[int, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if torch.compiler.is_compiling():
            return compute_rope_tables(
                positions,
                rotary_dim,
                device,
                dtype,
                theta=theta,
                rope_scaling=rope_scaling,
                rope_scale=rope_scale,
                spatial_shape=spatial_shape,
                grid_shape=grid_shape,
                axes_dims=axes_dims,
            )
        key = (
            rotary_dim,
            device,
            dtype,
            theta,
            rope_scaling,
            rope_scale,
            spatial_shape,
            grid_shape,
            axes_dims,
        )
        tables = self._rope.get(key)
        length = tables[0].shape[-2] if tables is not None else -1
        if length < positions or (rope_scaling == "yarn" and length != positions) or (grid_shape and length != positions):
            with torch.inference_mode(False), torch.no_grad():
                tables = compute_rope_tables(
                    positions,
                    rotary_dim,
                    device,
                    dtype,
                    theta=theta,
                    rope_scaling=rope_scaling,
                    rope_scale=rope_scale,
                    spatial_shape=spatial_shape,
                    grid_shape=grid_shape,
                    axes_dims=axes_dims,
                )
            self._rope[key] = tables
            return tables
        if length == positions:
            return tables
        cos, sin = tables
        return cos[..., :positions, :], sin[..., :positions, :]

    def get_causal_bias(self, positions: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if torch.compiler.is_compiling():
            return _attn_causal_bias(positions, device, dtype)
        key = (str(device), dtype)
        cached = self._causal.get(key)
        if cached is None or cached.shape[0] < positions:
            with torch.inference_mode(False), torch.no_grad():
                cached = _attn_causal_bias(positions, device, dtype)
            self._causal[key] = cached
            return cached
        return cached if cached.shape[0] == positions else cached[:positions, :positions]

    def get_window_bias(
        self, positions: int, device: torch.device, dtype: torch.dtype, window_size: int, causal: bool
    ) -> torch.Tensor:
        if torch.compiler.is_compiling():
            return _attn_window_bias(positions, device, dtype, window_size, causal)
        key = (window_size, causal, str(device), dtype)
        cached = self._mask.get(key)
        if cached is None or cached.shape[0] < positions:
            with torch.inference_mode(False), torch.no_grad():
                cached = _attn_window_bias(positions, device, dtype, window_size, causal)
            self._mask[key] = cached
            return cached
        return cached if cached.shape[0] == positions else cached[:positions, :positions]

    def get_chunk_bias(
        self, positions: int, device: torch.device, dtype: torch.dtype, chunk_size: int, causal: bool
    ) -> torch.Tensor:
        if torch.compiler.is_compiling():
            return _attn_chunk_bias(positions, device, dtype, chunk_size, causal)
        key = ("chunk", chunk_size, causal, str(device), dtype)
        cached = self._mask.get(key)
        if cached is None or cached.shape[0] < positions:
            with torch.inference_mode(False), torch.no_grad():
                cached = _attn_chunk_bias(positions, device, dtype, chunk_size, causal)
            self._mask[key] = cached
            return cached
        return cached if cached.shape[0] == positions else cached[:positions, :positions]


class _RopeTableHoister:
    """Callable invoked once per forward to materialize a shared RoPE (cos, sin) table."""

    def __init__(
        self,
        pool: _SharedTablePool,
        *,
        rotary_dim: int,
        theta: float,
        rope_scaling: str,
        rope_scale: float,
        spatial_shape: tuple[int, int],
        grid_shape: tuple[int, ...],
        axes_dims: tuple[int, ...],
        positions: int,
    ) -> None:
        self.pool = pool
        self.rotary_dim = rotary_dim
        self.theta = theta
        self.rope_scaling = rope_scaling
        self.rope_scale = rope_scale
        self.spatial_shape = spatial_shape
        self.grid_shape = grid_shape
        self.axes_dims = axes_dims
        self.positions = positions

    def __call__(self, ref_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.pool.get_rope(
            self.positions,
            self.rotary_dim,
            ref_tensor.device,
            ref_tensor.dtype,
            self.theta,
            self.rope_scaling,
            self.rope_scale,
            self.spatial_shape,
            self.grid_shape,
            self.axes_dims,
        )


def _eval_packed_linear_params(
    cache_holder: dict[str, Any],
    modules: tuple[nn.Module, ...],
    *,
    has_bias: bool,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return cached concatenated ``(weight, bias)`` for eval/no_grad execution."""
    weights = tuple(m.weight for m in modules)
    biases = tuple(m.bias for m in modules) if has_bias else ()
    key = tuple(
        (id(p), p.data_ptr(), p._version, p.shape, p.dtype, p.device)
        for p in (*weights, *biases)
    )
    if cache_holder.get("key") == key:
        return cache_holder["weight"], cache_holder["bias"]
    with torch.inference_mode(False), torch.no_grad():
        w = torch.cat(weights, dim=0)
        if scale != 1.0:
            w = w * scale
        b = torch.cat(biases, dim=0) if has_bias else None
    cache_holder["key"] = key
    cache_holder["weight"] = w
    cache_holder["bias"] = b
    return w, b


class _HorizontalLinearStep:
    """Fused horizontal sibling ``linear`` projections sharing one input tensor.

    Uses pure ``torch.cat`` + ``F.linear`` + zero-copy ``.split()`` under autograd
    and ``torch.compile`` (zero ``_PackedParameters`` / ``_VersionGuard`` overhead,
    full 1st/2nd-order AD & fwAD, exact tied-weight and mixed-``requires_grad``
    semantics), and a version-validated packed cache in eval/``no_grad`` mode.
    """

    def __init__(self, modules: tuple[nn.Module, ...], *, has_bias: bool, equalized: bool) -> None:
        self.modules = modules
        self.sizes = tuple(int(m.out_features) for m in modules)
        self.has_bias = has_bias
        self.equalized = equalized
        self.scale = (float(modules[0].in_features) ** -0.5) if equalized else 1.0
        self._hook_dicts = _collect_hook_dicts(modules)
        self._eval_cache: dict[str, Any] = {}

    def clear_cache(self) -> None:
        self._eval_cache.clear()

    def _fast(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if (
            not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not _functorch_active()
        ):
            w, b = _eval_packed_linear_params(
                self._eval_cache, self.modules, has_bias=self.has_bias, scale=self.scale
            )
            return F.linear(x, w, b).split(self.sizes, dim=-1)
        w = torch.cat(tuple(m.weight for m in self.modules), dim=0)
        if self.equalized:
            w = w * self.scale
        b = torch.cat(tuple(m.bias for m in self.modules), dim=0) if self.has_bias else None
        return F.linear(x, w, b).split(self.sizes, dim=-1)

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if any(self._hook_dicts):
            return tuple(m(x) for m in self.modules)
        return self._fast(x)


class _HorizontalLinearSwiGLUStep:
    """Fused horizontal sibling ``linear`` + ``swiglu`` sharing one input tensor.

    Fuses the standalone linear(s) together with ``swiglu.gate`` and ``swiglu.up``
    into one GEMM + zero-copy split, then runs ``swiglu.down(silu(g) * u)``.
    """

    def __init__(
        self,
        linear_modules: tuple[nn.Module, ...],
        swiglu_modules: tuple[SwiGLU, ...],
        *,
        has_bias: bool,
    ) -> None:
        self.linear_modules = linear_modules
        self.swiglu_modules = swiglu_modules
        self.has_bias = has_bias
        all_projs: list[nn.Module] = list(linear_modules)
        sizes: list[int] = [int(m.out_features) for m in linear_modules]
        for swi in swiglu_modules:
            all_projs.append(swi.gate)
            all_projs.append(swi.up)
            h = int(swi.gate.out_features)
            sizes.append(h)
            sizes.append(h)
        self._all_projs = tuple(all_projs)
        self._sizes = tuple(sizes)
        self._n_lin = len(linear_modules)
        self._hook_dicts = _collect_hook_dicts((*linear_modules, *swiglu_modules), recurse=True)
        self._eval_cache: dict[str, Any] = {}

    def clear_cache(self) -> None:
        self._eval_cache.clear()

    def _fast(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if (
            not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not _functorch_active()
        ):
            w, b = _eval_packed_linear_params(
                self._eval_cache, self._all_projs, has_bias=self.has_bias, scale=1.0
            )
            pieces = F.linear(x, w, b).split(self._sizes, dim=-1)
        else:
            w = torch.cat(tuple(m.weight for m in self._all_projs), dim=0)
            b = torch.cat(tuple(m.bias for m in self._all_projs), dim=0) if self.has_bias else None
            pieces = F.linear(x, w, b).split(self._sizes, dim=-1)
        n_lin = self._n_lin
        out_lin = pieces[:n_lin]
        out_swi = []
        idx = n_lin
        for swi in self.swiglu_modules:
            g = pieces[idx]
            u = pieces[idx + 1]
            idx += 2
            out_swi.append(F.linear(F.silu(g) * u, swi.down.weight, swi.down.bias))
        return (*out_lin, *out_swi)

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if any(self._hook_dicts):
            return (*(m(x) for m in self.linear_modules), *(s(x) for s in self.swiglu_modules))
        return self._fast(x)


class _FusedSwiGLUStep:
    """Single-node ``SwiGLU`` executing ``gate`` + ``up`` as one fused GEMM."""

    def __init__(self, module: SwiGLU) -> None:
        self.module = module
        self.has_bias = module.gate.bias is not None
        self._projs = (module.gate, module.up)
        self._hook_dicts = _collect_hook_dicts((module,), recurse=True)
        self._eval_cache: dict[str, Any] = {}

    def clear_cache(self) -> None:
        self._eval_cache.clear()

    def _fast(self, x: torch.Tensor) -> torch.Tensor:
        if (
            not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not _functorch_active()
        ):
            w, b = _eval_packed_linear_params(
                self._eval_cache, self._projs, has_bias=self.has_bias, scale=1.0
            )
            g, u = F.linear(x, w, b).chunk(2, dim=-1)
        else:
            w = torch.cat((self.module.gate.weight, self.module.up.weight), dim=0)
            b = torch.cat((self.module.gate.bias, self.module.up.bias), dim=0) if self.has_bias else None
            g, u = F.linear(x, w, b).chunk(2, dim=-1)
        return F.linear(F.silu(g) * u, self.module.down.weight, self.module.down.bias)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if any(self._hook_dicts):
            return self.module(x)
        return self._fast(x)


class _FusedAttentionStep:
    """Standard ``Attention`` executing QKV (+ optional aligned output gate) as one fused GEMM + hoisted RoPE."""

    def __init__(self, module: Attention, *, uses_hoisted_rope: bool = False) -> None:
        self.module = module
        self.uses_hoisted_rope = uses_hoisted_rope
        q_dim = int(module.q_proj.out_features)
        kv_dim = int(module.k_proj.out_features)
        projs: list[nn.Module] = [module.q_proj, module.k_proj, module.v_proj]
        sizes = [q_dim, kv_dim, kv_dim]
        self.has_gate_proj = module.output_gate != "none"
        self._fuse_gate_proj = False
        if self.has_gate_proj:
            gate_dim = int(module.gate_proj.out_features)
            # Only fuse gate_proj into QKV if doing so preserves 8-element (16-byte fp16/bf16)
            # alignment of Q/K/V strides for FlashAttention / MemEfficient SDPA.
            if q_dim % 8 == 0 and kv_dim % 8 == 0 and gate_dim % 8 == 0:
                projs.append(module.gate_proj)
                sizes.append(gate_dim)
                self._fuse_gate_proj = True
        self._projs = tuple(projs)
        self._sizes = tuple(sizes)
        total_dim = sum(sizes)
        # FlashAttention / MemEfficient SDPA require 16-byte aligned token strides & slice offsets
        # (8 elements in fp16/bf16). If total_dim or any Q/K/V slice offset is not 8-aligned,
        # materialize contiguous Q/K/V before SDPA.
        self._needs_contiguous_qkv = (
            total_dim % 8 != 0 or q_dim % 8 != 0 or kv_dim % 8 != 0
        )
        self.has_bias = module.q_proj.bias is not None
        self._hook_dicts = _collect_hook_dicts((module,), recurse=True)
        self._eval_cache: dict[str, Any] = {}

    def clear_cache(self) -> None:
        self._eval_cache.clear()

    def _fast(self, x: torch.Tensor, rope_tables: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        m = self.module
        if _get_kv_reuse() is not None or _is_forward_ad_active(x):
            return m(x)
        batch, positions, _ = x.shape
        if (
            not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not _functorch_active()
        ):
            w, b = _eval_packed_linear_params(
                self._eval_cache, self._projs, has_bias=self.has_bias, scale=1.0
            )
            pieces = F.linear(x, w, b).split(self._sizes, dim=-1)
        else:
            w = torch.cat(tuple(p.weight for p in self._projs), dim=0)
            b = torch.cat(tuple(p.bias for p in self._projs), dim=0) if self.has_bias else None
            pieces = F.linear(x, w, b).split(self._sizes, dim=-1)

        q = _split_heads(pieces[0], m.heads, m.head_dim)
        k = _split_heads(pieces[1], m.kv_heads, m.head_dim)
        v = _split_heads(pieces[2], m.kv_heads, m.head_dim)

        if m.qk_norm == "rms_norm":
            qn = m.q_norm
            kn = m.k_norm
            qw = (1.0 + qn.weight) if qn.zero_centered else qn.weight
            kw = (1.0 + kn.weight) if kn.zero_centered else kn.weight
            q = F.rms_norm(q, qn.normalized_shape, qw, qn.eps)
            k = F.rms_norm(k, kn.normalized_shape, kw, kn.eps)
        elif m.qk_norm == "l2_norm":
            q = F.normalize(q, p=2, dim=-1, eps=m.eps)
            k = F.normalize(k, p=2, dim=-1, eps=m.eps)

        if m.rope:
            if rope_tables is not None:
                cos, sin = rope_tables
                if cos.dtype != q.dtype:
                    cos, sin = cos.to(q.dtype), sin.to(q.dtype)
            else:
                cos, sin = m._get_rope_tables(positions, x.device, q.dtype)
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

        if self._needs_contiguous_qkv:
            q = q.contiguous()
            k = k.contiguous()
            v = v.contiguous()

        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=m.dropout if m.training else 0.0,
            is_causal=m.causal,
            enable_gqa=(m.kv_heads != m.heads),
        )
        out = attended.transpose(1, 2)
        if self.has_gate_proj:
            gate_logits = (
                pieces[3]
                if self._fuse_gate_proj
                else F.linear(x, m.gate_proj.weight, m.gate_proj.bias)
            )
            if m.output_gate == "head":
                out = out * torch.sigmoid(gate_logits).unsqueeze(-1)
            merged = out.reshape(batch, positions, m.heads * m.head_dim)
            if m.output_gate == "elementwise":
                merged = merged * torch.sigmoid(gate_logits)
        else:
            merged = out.reshape(batch, positions, m.heads * m.head_dim)
        return F.linear(merged, m.o_proj.weight, m.o_proj.bias)

    def __call__(self, x: torch.Tensor, rope_tables: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        if any(self._hook_dicts):
            return self.module(x)
        return self._fast(x, rope_tables)


class _HorizontalAdaLNModStep:
    """Fused horizontal ``silu(cond) -> linear`` across sibling ``adaln_zero`` nodes sharing ``cond``."""

    def __init__(self, adaln_modules: tuple[AdaLNZero, ...]) -> None:
        self.adaln_modules = adaln_modules
        self._projs = tuple(m.modulation for m in adaln_modules)
        self._sizes = tuple(int(m.modulation.out_features) for m in adaln_modules)
        self._hook_dicts = _collect_hook_dicts(adaln_modules, recurse=True)
        self._eval_cache: dict[str, Any] = {}

    def clear_cache(self) -> None:
        self._eval_cache.clear()

    def _fast(self, cond: torch.Tensor) -> tuple[torch.Tensor, ...]:
        s = F.silu(cond)
        if (
            not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not _functorch_active()
        ):
            w, b = _eval_packed_linear_params(self._eval_cache, self._projs, has_bias=True, scale=1.0)
            return F.linear(s, w, b).split(self._sizes, dim=-1)
        w = torch.cat(tuple(p.weight for p in self._projs), dim=0)
        b = torch.cat(tuple(p.bias for p in self._projs), dim=0)
        return F.linear(s, w, b).split(self._sizes, dim=-1)

    def __call__(self, cond: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if any(self._hook_dicts):
            # Return a sentinel tuple of Nones so each _AdaLNApplyStep falls back to calling original module(x, cond).
            return (None,) * len(self.adaln_modules)
        return self._fast(cond)


class _AdaLNApplyStep:
    """Applies precomputed ``adaln_zero`` modulation parameters to ``x``."""

    def __init__(self, module: AdaLNZero, *, expand_gate: bool = True) -> None:
        self.module = module
        self.D = int(module.D)
        self.eps = float(module.eps)
        self.gate = bool(module.gate)
        self.expand_gate = bool(expand_gate)
        self._hook_dicts = _collect_hook_dicts((module,), recurse=True)

    def _fast(self, x: torch.Tensor, cond: torch.Tensor, params: torch.Tensor | None):
        if params is None:
            return self.module(x, cond)
        per_token = params.ndim == 3
        normed = F.layer_norm(x, (self.D,), eps=self.eps)
        if self.gate:
            shift, scale, gate = params.chunk(3, dim=-1)
            if not per_token:
                shift = shift.unsqueeze(1)
                scale = scale.unsqueeze(1)
                gate = gate.unsqueeze(1).expand_as(x) if self.expand_gate else gate.unsqueeze(1)
            out = torch.addcmul(shift, normed, 1.0 + scale)
            return out, gate
        shift, scale = params.chunk(2, dim=-1)
        if not per_token:
            shift = shift.unsqueeze(1)
            scale = scale.unsqueeze(1)
        return torch.addcmul(shift, normed, 1.0 + scale)

    def __call__(self, x: torch.Tensor, cond: torch.Tensor, params: torch.Tensor | None):
        if params is None or any(self._hook_dicts):
            return self.module(x, cond)
        return self._fast(x, cond, params)


class _VectorizedChunkStep:
    """Executes a collapsed ``chunk -> N x tied_op pipeline -> concat`` on ``[B, ..., N, D_h]``."""

    def __init__(
        self,
        *,
        num_chunks: int,
        in_chunk_dim: int,
        stages: tuple[dict[str, Any], ...],
        chunk_module: nn.Module,
        concat_module: nn.Module,
        all_original_modules: tuple[nn.Module, ...],
        table_pool: _SharedTablePool | None = None,
    ) -> None:
        self.num_chunks = num_chunks
        self.in_chunk_dim = in_chunk_dim
        self.stages = stages
        self.chunk_module = chunk_module
        self.concat_module = concat_module
        self._hook_dicts = _collect_hook_dicts(all_original_modules, recurse=True)
        self._table_pool = table_pool

    def _run_fallback(self, x: torch.Tensor) -> torch.Tensor:
        branches = list(self.chunk_module(x))
        for stage in self.stages:
            kind = stage["kind"]
            if kind == "partial_rope":
                side = stage["side"]
                split_mods = stage["split_modules"]
                rope_mods = stage["rope_modules"]
                cat_mods = stage["concat_modules"]
                next_branches = []
                for i, b in enumerate(branches):
                    first, rest = split_mods[i](b)
                    if side == "first":
                        next_branches.append(cat_mods[i](rope_mods[i](first), rest))
                    else:
                        next_branches.append(cat_mods[i](first, rope_mods[i](rest)))
                branches = next_branches
            else:
                mods = stage["modules"]
                branches = [mods[i](b) for i, b in enumerate(branches)]
        return self.concat_module(*branches)

    def _apply_rope_on_batched(
        self,
        xh: torch.Tensor,
        rope_mod: RoPE,
        hoisted: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        # xh shape: [B, T, N, D_sub]
        b, t, n, d_sub = xh.shape
        skip_prefix = rope_mod.skip_prefix
        if skip_prefix > 0:
            x_prefix = xh.narrow(1, 0, skip_prefix)
            x_body = xh.narrow(1, skip_prefix, t - skip_prefix)
            rot_body = self._apply_rope_on_batched_body(x_body, rope_mod, hoisted)
            return torch.cat((x_prefix, rot_body), dim=1)
        return self._apply_rope_on_batched_body(xh, rope_mod, hoisted)

    def _apply_rope_on_batched_body(
        self,
        xh: torch.Tensor,
        rope_mod: RoPE,
        hoisted: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        b, t, n, d_sub = xh.shape
        sub_heads = rope_mod.heads
        sub_dh = d_sub // sub_heads
        rdim = _resolve_rotary_dim(sub_dh, rope_mod.partial_rotary_factor)
        if hoisted is not None:
            cos4, sin4 = hoisted
            if cos4.dtype != xh.dtype:
                cos4, sin4 = cos4.to(xh.dtype), sin4.to(xh.dtype)
            cos = cos4.transpose(1, 2)
            sin = sin4.transpose(1, 2)
        elif self._table_pool is not None:
            cos4, sin4 = self._table_pool.get_rope(
                t,
                rdim,
                xh.device,
                xh.dtype,
                rope_mod.theta,
                rope_mod.rope_scaling,
                rope_mod.rope_scale,
                rope_mod.spatial_shape,
                rope_mod.grid_shape,
                rope_mod.axes_dims,
            )
            cos = cos4.transpose(1, 2)
            sin = sin4.transpose(1, 2)
        else:
            cos, sin = rope_mod._tables(t, rdim, xh.device, xh.dtype)

        if sub_heads == 1:
            return _apply_rotary_partial(xh, cos, sin, rdim)
        x_multi = xh.reshape(b, t, n * sub_heads, sub_dh)
        return _apply_rotary_partial(x_multi, cos, sin, rdim).reshape(b, t, n, d_sub)

    def _fast(self, x: torch.Tensor, *hoisted_tables: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        xh = x.unflatten(-1, (self.num_chunks, self.in_chunk_dim))
        for stage in self.stages:
            kind = stage["kind"]
            if kind == "rms_norm":
                mod: RMSNorm = stage["rep_module"]
                w = (1.0 + mod.weight) if mod.zero_centered else mod.weight
                xh = F.rms_norm(xh, mod.normalized_shape, w, mod.eps)
            elif kind == "layer_norm":
                mod_ln: LayerNorm = stage["rep_module"]
                xh = F.layer_norm(xh, mod_ln.normalized_shape, mod_ln.weight, mod_ln.bias, mod_ln.eps)
            elif kind == "rope":
                rope_mod: RoPE = stage["rep_module"]
                t_idx = stage.get("hoisted_table_index")
                hoisted = hoisted_tables[t_idx] if t_idx is not None else None
                xh = self._apply_rope_on_batched(xh, rope_mod, hoisted)
            elif kind == "partial_rope":
                rope_mod = stage["rep_rope_module"]
                t_idx = stage.get("hoisted_table_index")
                hoisted = hoisted_tables[t_idx] if t_idx is not None else None
                split_size = stage["split_size"]
                rem_size = xh.shape[-1] - split_size
                first, rest = xh.split((split_size, rem_size), dim=-1)
                if stage["side"] == "first":
                    rot = self._apply_rope_on_batched(first, rope_mod, hoisted)
                    xh = torch.cat((rot, rest), dim=-1)
                else:
                    rot = self._apply_rope_on_batched(rest, rope_mod, hoisted)
                    xh = torch.cat((first, rot), dim=-1)
            elif kind == "linear":
                lin_mod: Linear = stage["rep_module"]
                w = lin_mod.weight * lin_mod._scale if getattr(lin_mod, "equalized", False) else lin_mod.weight
                xh = F.linear(xh, w, lin_mod.bias)
            elif kind == "elementwise":
                xh = stage["rep_module"](xh)
        return xh.flatten(-2)

    def __call__(self, x: torch.Tensor, *hoisted_tables: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        if any(self._hook_dicts):
            return self._run_fallback(x)
        return self._fast(x, *hoisted_tables)


class _FusedResidualNormStep:
    """Fused ``add(a, b) -> rms_norm / layer_norm`` preserving both outputs when needed."""

    def __init__(
        self,
        add_module: nn.Module,
        norm_module: nn.Module,
        *,
        norm_kind: str,
        return_residual: bool,
    ) -> None:
        self.add_module = add_module
        self.norm_module = norm_module
        self.norm_kind = norm_kind  # "rms_norm" or "layer_norm"
        self.return_residual = return_residual
        self._hook_dicts = _collect_hook_dicts((add_module, norm_module))

    def _fast(self, a: torch.Tensor, b: torch.Tensor):
        res = a + b
        nm = self.norm_module
        if self.norm_kind == "rms_norm":
            w = (1.0 + nm.weight) if nm.zero_centered else nm.weight
            normed = F.rms_norm(res, nm.normalized_shape, w, nm.eps)
        else:
            normed = F.layer_norm(res, nm.normalized_shape, nm.weight, nm.bias, nm.eps)
        if self.return_residual:
            return res, normed
        return normed

    def __call__(self, a: torch.Tensor, b: torch.Tensor):
        if any(self._hook_dicts):
            res = self.add_module(a, b)
            normed = self.norm_module(res)
            return (res, normed) if self.return_residual else normed
        return self._fast(a, b)


class _FusedGatedResidualStep:
    """Fused ``add(res, broadcast_mul(x, gate))`` executed via ``torch.addcmul``."""

    def __init__(
        self,
        mul_module: nn.Module,
        add_module: nn.Module,
        *,
        res_first_in_add: bool,
        unexpanded_gate_operand: int | None = None,
    ) -> None:
        self.mul_module = mul_module
        self.add_module = add_module
        self.res_first_in_add = res_first_in_add
        self.unexpanded_gate_operand = unexpanded_gate_operand
        self._hook_dicts = _collect_hook_dicts((mul_module, add_module))

    def _fast(self, res: torch.Tensor, mul_a: torch.Tensor, mul_b: torch.Tensor) -> torch.Tensor:
        return torch.addcmul(res, mul_a, mul_b)

    def __call__(self, res: torch.Tensor, mul_a: torch.Tensor, mul_b: torch.Tensor) -> torch.Tensor:
        if any(self._hook_dicts):
            if self.unexpanded_gate_operand == 0 and mul_a.shape != res.shape:
                mul_a = mul_a.expand_as(res)
            elif self.unexpanded_gate_operand == 1 and mul_b.shape != res.shape:
                mul_b = mul_b.expand_as(res)
            scaled = self.mul_module(mul_a, mul_b)
            return self.add_module(res, scaled) if self.res_first_in_add else self.add_module(scaled, res)
        return self._fast(res, mul_a, mul_b)


class _FusedGatedResidualAdaLNStep:
    """Fused ``add(res, mul(branch, gate)) -> adaln_zero`` step for DiT blocks."""

    def __init__(
        self,
        mul_module: nn.Module,
        add_module: nn.Module,
        adaln_module: AdaLNZero,
        *,
        res_first_in_add: bool,
        return_residual: bool,
        precomputed_params: bool,
        expand_gate: bool,
        unexpanded_gate_operand: int | None = None,
    ) -> None:
        self.mul_module = mul_module
        self.add_module = add_module
        self.adaln_module = adaln_module
        self.D = int(adaln_module.D)
        self.eps = float(adaln_module.eps)
        self.has_next_gate = bool(adaln_module.gate)
        self.res_first_in_add = res_first_in_add
        self.return_residual = return_residual
        self.precomputed_params = precomputed_params
        self.expand_gate = expand_gate
        self.unexpanded_gate_operand = unexpanded_gate_operand
        self._hook_dicts = _collect_hook_dicts((mul_module, add_module, adaln_module), recurse=True)

    def _pack_outputs(self, res: torch.Tensor, adaln_out: Any):
        if self.has_next_gate:
            out, next_gate = adaln_out
            return (res, out, next_gate) if self.return_residual else (out, next_gate)
        return (res, adaln_out) if self.return_residual else adaln_out

    def _fast(self, res_in: torch.Tensor, mul_a: torch.Tensor, mul_b: torch.Tensor, cond: torch.Tensor, params: torch.Tensor | None = None):
        res = torch.addcmul(res_in, mul_a, mul_b)
        if self.precomputed_params:
            if params is None:
                return self._pack_outputs(res, self.adaln_module(res, cond))
            mod_params = params
        else:
            mod_params = self.adaln_module.modulation(F.silu(cond))
        per_token = mod_params.ndim == 3
        normed = F.layer_norm(res, (self.D,), eps=self.eps)
        if self.has_next_gate:
            shift, scale, next_gate = mod_params.chunk(3, dim=-1)
            if not per_token:
                shift = shift.unsqueeze(1)
                scale = scale.unsqueeze(1)
                next_gate = next_gate.unsqueeze(1).expand_as(res) if self.expand_gate else next_gate.unsqueeze(1)
            out = torch.addcmul(shift, normed, 1.0 + scale)
            return (res, out, next_gate) if self.return_residual else (out, next_gate)
        shift, scale = mod_params.chunk(2, dim=-1)
        if not per_token:
            shift = shift.unsqueeze(1)
            scale = scale.unsqueeze(1)
        out = torch.addcmul(shift, normed, 1.0 + scale)
        return (res, out) if self.return_residual else out

    def __call__(self, res_in: torch.Tensor, mul_a: torch.Tensor, mul_b: torch.Tensor, cond: torch.Tensor, params: torch.Tensor | None = None):
        if any(self._hook_dicts) or (self.precomputed_params and params is None):
            if self.unexpanded_gate_operand == 0 and mul_a.shape != res_in.shape:
                mul_a = mul_a.expand_as(res_in)
            elif self.unexpanded_gate_operand == 1 and mul_b.shape != res_in.shape:
                mul_b = mul_b.expand_as(res_in)
            scaled = self.mul_module(mul_a, mul_b)
            res = self.add_module(res_in, scaled) if self.res_first_in_add else self.add_module(scaled, res_in)
            return self._pack_outputs(res, self.adaln_module(res, cond))
        return self._fast(res_in, mul_a, mul_b, cond, params)


# ---------------------------------------------------------------------------
# Optimization Passes
# ---------------------------------------------------------------------------


class OptimizationPass:
    """Base class for composable HNDL IR optimization passes."""

    name: str = "pass"

    def run(self, graph: _OptGraph) -> tuple[list[FusionRecord], int]:
        """Mutate ``graph`` in place and return ``(records, tables_hoisted)``."""
        raise NotImplementedError


class AlgebraicSimplificationPass(OptimizationPass):
    """Pass 4a: identity elimination, lossless cast folding, redundant transpose & chunk->concat folding."""

    name = "algebraic_simplification"

    def run(self, graph: _OptGraph) -> tuple[list[FusionRecord], int]:
        records: list[FusionRecord] = []
        changed = True
        while changed:
            changed = False
            pmap = graph.producer_map()
            to_remove: set[str] = set()

            for step in list(graph.steps):
                if step.kind != "node" or step.node is None:
                    continue
                node = step.node
                if node.id in graph.checkpoint_nodes:
                    continue
                op = step.op

                # 1. identity elimination
                if op == "identity":
                    in_ref = step.inputs[0]
                    out_ref = step.outputs[0]
                    graph.replace_ref(out_ref, in_ref)
                    to_remove.add(step.step_id)
                    graph.eliminated_node_ids.append(node.id)
                    records.append(FusionRecord(self.name, "eliminate_identity", (node.id,)))
                    changed = True
                    continue

                # 2. transpose(dim, dim) no-op and transpose(d0, d1) -> transpose(d0, d1) inverse cancel
                if op == "transpose":
                    d0 = int(node.args["dim0"])
                    d1 = int(node.args["dim1"])
                    in_ref = step.inputs[0]
                    out_ref = step.outputs[0]
                    if d0 == d1:
                        graph.replace_ref(out_ref, in_ref)
                        to_remove.add(step.step_id)
                        graph.eliminated_node_ids.append(node.id)
                        records.append(FusionRecord(self.name, "eliminate_noop_transpose", (node.id,)))
                        changed = True
                        continue
                    prod = pmap.get(in_ref)
                    if (
                        prod is not None
                        and prod.kind == "node"
                        and prod.op == "transpose"
                        and prod.node is not None
                        and prod.node.id not in graph.checkpoint_nodes
                        and prod.step_id not in to_remove
                    ):
                        pd0 = int(prod.node.args["dim0"])
                        pd1 = int(prod.node.args["dim1"])
                        if {d0, d1} == {pd0, pd1}:
                            orig_ref = prod.inputs[0]
                            graph.replace_ref(out_ref, orig_ref)
                            to_remove.add(step.step_id)
                            graph.eliminated_node_ids.append(node.id)
                            records.append(
                                FusionRecord(
                                    self.name,
                                    "fold_inverse_transpose",
                                    (prod.node.id, node.id),
                                    {"dims": (d0, d1)},
                                )
                            )
                            changed = True
                            continue

                # 3. lossless redundant / adjacent cast folding
                if op == "cast":
                    target = str(node.args.get("dtype", "compute"))
                    in_ref = step.inputs[0]
                    out_ref = step.outputs[0]
                    in_dt = graph.ref_dtypes.get(in_ref)
                    in_comp = graph.ref_is_compute.get(in_ref, False)

                    # Case 3a: static no-op cast (exact match including compute-dtype covariance)
                    if (target == "compute" and in_comp) or (
                        target != "compute" and not in_comp and in_dt == target
                    ):
                        graph.replace_ref(out_ref, in_ref)
                        to_remove.add(step.step_id)
                        graph.eliminated_node_ids.append(node.id)
                        records.append(
                            FusionRecord(self.name, "eliminate_noop_cast", (node.id,), {"dtype": target})
                        )
                        changed = True
                        continue

                    # Case 3b: adjacent cast(D1) -> cast(D2) when D1 is strictly lossless
                    prod = pmap.get(in_ref)
                    if (
                        prod is not None
                        and prod.kind == "node"
                        and prod.op == "cast"
                        and prod.node is not None
                        and prod.node.id not in graph.checkpoint_nodes
                        and prod.step_id not in to_remove
                    ):
                        d1 = str(prod.node.args.get("dtype", "compute"))
                        orig_ref = prod.inputs[0]
                        orig_dt = graph.ref_dtypes.get(orig_ref)
                        orig_comp = graph.ref_is_compute.get(orig_ref, False)

                        # Idempotent cast(D) -> cast(D)
                        if d1 == target:
                            graph.replace_ref(out_ref, in_ref)
                            to_remove.add(step.step_id)
                            graph.eliminated_node_ids.append(node.id)
                            records.append(
                                FusionRecord(
                                    self.name,
                                    "fold_duplicate_cast",
                                    (prod.node.id, node.id),
                                    {"dtype": target},
                                )
                            )
                            changed = True
                            continue

                        # Lossless widening followed by narrowing back to exact original non-compute dtype
                        if (
                            not orig_comp
                            and orig_dt is not None
                            and target == orig_dt
                            and d1 in _LOSSLESS_WIDEN.get(orig_dt, frozenset())
                        ):
                            graph.replace_ref(out_ref, orig_ref)
                            to_remove.add(step.step_id)
                            graph.eliminated_node_ids.append(node.id)
                            records.append(
                                FusionRecord(
                                    self.name,
                                    "fold_lossless_roundtrip_cast",
                                    (prod.node.id, node.id),
                                    {"from": orig_dt, "via": d1},
                                )
                            )
                            changed = True
                            continue

                # 4. No-op chunk(x, N, dim) -> concat(out0..out_{N-1}, axis=dim)
                if op == "concat":
                    axis = int(node.args["axis"])
                    if len(step.inputs) >= 2:
                        first_prod = pmap.get(step.inputs[0])
                        if (
                            first_prod is not None
                            and first_prod.kind == "node"
                            and first_prod.op == "chunk"
                            and first_prod.node is not None
                            and first_prod.node.id not in graph.checkpoint_nodes
                            and int(first_prod.node.args["dim"]) == axis
                            and first_prod.outputs == step.inputs
                        ):
                            graph.replace_ref(step.outputs[0], first_prod.inputs[0])
                            to_remove.add(step.step_id)
                            graph.eliminated_node_ids.append(node.id)
                            records.append(
                                FusionRecord(
                                    self.name,
                                    "eliminate_chunk_concat_noop",
                                    (first_prod.node.id, node.id),
                                )
                            )
                            changed = True
                            continue

            if to_remove:
                graph.steps = [s for s in graph.steps if s.step_id not in to_remove]
                dead = graph.prune_dead_steps()
                for dstep in dead:
                    graph.eliminated_node_ids.extend(dstep.source_node_ids)

        return records, 0


class ChunkVectorizationPass(OptimizationPass):
    """Pass 2: collapse ``chunk -> N x tied_op pipeline -> concat`` into batched ``[B, ..., N, D_h]``."""

    name = "vectorize_chunks"

    def _params_tied(
        self,
        graph: _OptGraph,
        nodes: tuple[ResolvedNode, ...],
        param_names: tuple[str, ...],
    ) -> bool:
        for pname in param_names:
            roots = {graph.tie_roots.get((n.id, pname), (n.id, pname)) for n in nodes}
            if len(roots) != 1:
                return False
            if graph.model is not None:
                ref_p = getattr(graph.layer(nodes[0].id), pname, None)
                if not all(getattr(graph.layer(n.id), pname, None) is ref_p for n in nodes[1:]):
                    return False
        return True

    def _rope_signature(self, node: ResolvedNode) -> tuple[Any, ...] | None:
        if "coords" in node.inputs:
            return None
        if str(node.args.get("mode", "axial")) != "axial":
            return None
        sp = node.args.get("spatial_shape", (0, 0))
        if isinstance(sp, int):
            sp = (sp, sp)
        return (
            int(node.args.get("heads", 1)),
            float(node.args.get("theta", 10000.0)),
            str(node.args.get("rope_scaling", "none")),
            float(node.args.get("rope_scale", 1.0)),
            (int(sp[0]), int(sp[1])),
            tuple(int(g) for g in node.args.get("grid_shape", ())),
            tuple(int(a) for a in node.args.get("axes_dims", ())),
            float(node.args.get("partial_rotary_factor", 1.0)),
            int(node.args.get("skip_prefix", 0)),
        )

    def _match_stage(
        self,
        graph: _OptGraph,
        cur_refs: tuple[str, ...],
        dim: int,
        rank: int,
        counts: Counter[str],
        cmap: dict[str, list[_OptStep]],
        visited_steps: set[str],
        graph_outputs: set[str],
    ) -> tuple[dict[str, Any], tuple[str, ...], list[_OptStep]] | None:
        # Every branch ref must have consumer count 1 and not be a graph output.
        if any(counts[r] != 1 or r in graph_outputs for r in cur_refs):
            return None
        consumers: list[_OptStep] = []
        for r in cur_refs:
            cs = cmap.get(r, ())
            if len(cs) != 1:
                return None
            st = cs[0]
            if st.kind != "node" or st.node is None or st.step_id in visited_steps:
                return None
            if st.node.id in graph.checkpoint_nodes:
                return None
            consumers.append(st)
        # All N branch consumers must be distinct nodes of the same op.
        if len({st.step_id for st in consumers}) != len(consumers):
            return None
        op = consumers[0].op
        if not all(st.op == op for st in consumers):
            return None
        nodes = tuple(st.node for st in consumers)  # type: ignore[misc]

        # Stage A: rms_norm (tied or parameterless, channel_first=False)
        if op == "rms_norm":
            if any(bool(n.args.get("channel_first", False)) for n in nodes):
                return None
            sig0 = (
                float(nodes[0].args.get("eps", 1e-6)),
                bool(nodes[0].args.get("affine", True)),
                bool(nodes[0].args.get("zero_centered", False)),
            )
            if not all(
                (
                    float(n.args.get("eps", 1e-6)),
                    bool(n.args.get("affine", True)),
                    bool(n.args.get("zero_centered", False)),
                )
                == sig0
                for n in nodes[1:]
            ):
                return None
            if sig0[1] and not self._params_tied(graph, nodes, ("weight",)):
                return None
            stage = {"kind": "rms_norm", "node_ids": tuple(n.id for n in nodes)}
            next_refs = tuple(st.outputs[0] for st in consumers)
            return stage, next_refs, consumers

        # Stage B: layer_norm (tied or parameterless)
        if op == "layer_norm":
            sig0 = (
                float(nodes[0].args.get("eps", 1e-5)),
                bool(nodes[0].args.get("affine", True)),
                bool(nodes[0].args.get("bias", True)),
            )
            if not all(
                (
                    float(n.args.get("eps", 1e-5)),
                    bool(n.args.get("affine", True)),
                    bool(n.args.get("bias", True)),
                )
                == sig0
                for n in nodes[1:]
            ):
                return None
            if sig0[1]:
                pnames = ("weight", "bias") if sig0[2] else ("weight",)
                if not self._params_tied(graph, nodes, pnames):
                    return None
            stage = {"kind": "layer_norm", "node_ids": tuple(n.id for n in nodes)}
            next_refs = tuple(st.outputs[0] for st in consumers)
            return stage, next_refs, consumers

        # Stage C: full axial rope (rank-3 sequences)
        if op == "rope" and rank == 3:
            rsig0 = self._rope_signature(nodes[0])
            if rsig0 is None or not all(self._rope_signature(n) == rsig0 for n in nodes[1:]):
                return None
            stage = {"kind": "rope", "node_ids": tuple(n.id for n in nodes), "rope_sig": rsig0}
            next_refs = tuple(st.outputs[0] for st in consumers)
            return stage, next_refs, consumers

        # Stage D: split(dim=last) -> (rope(first), pass(rest)) -> concat(axis=last) (or vice versa)
        if op == "split" and rank == 3:
            sdim = int(nodes[0].args.get("dim", 1))
            ssize = int(nodes[0].args["size"])
            if sdim != dim or not all(int(n.args.get("dim", 1)) == dim and int(n.args["size"]) == ssize for n in nodes[1:]):
                return None
            rope_steps: list[_OptStep] = []
            cat_steps: list[_OptStep] = []
            side: str | None = None
            for sp_step in consumers:
                first_ref, rest_ref = sp_step.outputs
                if counts[first_ref] != 1 or counts[rest_ref] != 1:
                    return None
                if first_ref in graph_outputs or rest_ref in graph_outputs:
                    return None
                c_first = cmap.get(first_ref, ())
                c_rest = cmap.get(rest_ref, ())
                if len(c_first) != 1 or len(c_rest) != 1:
                    return None
                sf, sr = c_first[0], c_rest[0]
                if sf.kind == "node" and sf.op == "rope" and sr.kind == "node" and sr.op == "concat":
                    cur_side = "first"
                    r_step, c_step = sf, sr
                    expected_cat_inputs = (r_step.outputs[0], rest_ref)
                elif sr.kind == "node" and sr.op == "rope" and sf.kind == "node" and sf.op == "concat":
                    cur_side = "rest"
                    r_step, c_step = sr, sf
                    expected_cat_inputs = (first_ref, r_step.outputs[0])
                else:
                    return None
                if side is None:
                    side = cur_side
                elif side != cur_side:
                    return None
                if r_step.node is None or c_step.node is None:
                    return None
                if r_step.node.id in graph.checkpoint_nodes or c_step.node.id in graph.checkpoint_nodes:
                    return None
                if r_step.step_id in visited_steps or c_step.step_id in visited_steps:
                    return None
                if counts[r_step.outputs[0]] != 1 or r_step.outputs[0] in graph_outputs:
                    return None
                if int(c_step.node.args["axis"]) != dim or c_step.inputs != expected_cat_inputs:
                    return None
                rope_steps.append(r_step)
                cat_steps.append(c_step)
            if side is None:
                return None
            if len({s.step_id for s in rope_steps}) != len(consumers) or len({s.step_id for s in cat_steps}) != len(consumers):
                return None
            rope_nodes = tuple(s.node for s in rope_steps)  # type: ignore[misc]
            rsig0 = self._rope_signature(rope_nodes[0])
            if rsig0 is None or not all(self._rope_signature(n) == rsig0 for n in rope_nodes[1:]):
                return None
            stage = {
                "kind": "partial_rope",
                "side": side,
                "split_size": ssize,
                "split_node_ids": tuple(n.id for n in nodes),
                "rope_node_ids": tuple(n.id for n in rope_nodes),
                "concat_node_ids": tuple(s.node.id for s in cat_steps),  # type: ignore[union-attr]
                "rope_sig": rsig0,
            }
            next_refs = tuple(s.outputs[0] for s in cat_steps)
            return stage, next_refs, [*consumers, *rope_steps, *cat_steps]

        # Stage E: tied linear
        if op == "linear":
            for n in nodes:
                if (
                    n.args.get("spectral_norm", False)
                    or n.args.get("weight_norm", "none") != "none"
                    or n.args.get("weight_quant", "none") != "none"
                ):
                    return None
                if graph.model is not None:
                    layer = graph.layer(n.id)
                    if layer is None or not _is_plain_linear_module(layer):
                        return None
            sig0 = (
                int(nodes[0].args["out_features"]),
                bool(nodes[0].args.get("bias", True)),
                bool(nodes[0].args.get("equalized", False)),
            )
            if not all(
                (
                    int(n.args["out_features"]),
                    bool(n.args.get("bias", True)),
                    bool(n.args.get("equalized", False)),
                )
                == sig0
                for n in nodes[1:]
            ):
                return None
            pnames = ("weight", "bias") if sig0[1] else ("weight",)
            if not self._params_tied(graph, nodes, pnames):
                return None
            stage = {"kind": "linear", "node_ids": tuple(n.id for n in nodes)}
            next_refs = tuple(st.outputs[0] for st in consumers)
            return stage, next_refs, consumers

        # Stage F: stateless elementwise ops with identical args
        if op in _VECTORIZABLE_ELEMENTWISE_OPS:
            args0 = nodes[0].args
            if not all(n.args == args0 for n in nodes[1:]):
                return None
            stage = {"kind": "elementwise", "op": op, "node_ids": tuple(n.id for n in nodes)}
            next_refs = tuple(st.outputs[0] for st in consumers)
            return stage, next_refs, consumers

        return None

    def run(self, graph: _OptGraph) -> tuple[list[FusionRecord], int]:
        records: list[FusionRecord] = []
        counts = graph.consumer_counts()
        cmap = graph.step_consumer_map()
        graph_outputs = graph.graph_output_ref_set()

        consumed_step_ids: set[str] = set()
        replacements: dict[str, _OptStep] = {}

        for step in graph.steps:
            if step.step_id in consumed_step_ids or step.kind != "node" or step.op != "chunk" or step.node is None:
                continue
            chunk_node = step.node
            if chunk_node.id in graph.checkpoint_nodes:
                continue
            num_chunks = int(chunk_node.args["chunks"])
            dim = int(chunk_node.args["dim"])
            in_ref = step.inputs[0]
            in_shape = graph.ref_shapes.get(in_ref)
            if in_shape is None or num_chunks < 2:
                continue
            rank = len(in_shape)
            # Only vectorize last-axis chunking (non-batch, e.g., [B, T, H*D_h] dim=2 or [B, H*D_h] dim=1).
            if dim <= 0 or dim != rank - 1:
                continue
            in_extent = in_shape[dim]
            if not isinstance(in_extent, int) or in_extent % num_chunks != 0:
                continue
            in_chunk_dim = in_extent // num_chunks

            cur_refs = step.outputs
            stages: list[dict[str, Any]] = []
            local_steps: list[_OptStep] = [step]
            local_visited: set[str] = {step.step_id}
            merge_step: _OptStep | None = None

            while True:
                # Check if all current branch refs feed one single concat(axis=dim) in exact order.
                if stages and all(counts[r] == 1 and r not in graph_outputs for r in cur_refs):
                    first_cs = cmap.get(cur_refs[0], ())
                    if len(first_cs) == 1:
                        cand = first_cs[0]
                        if (
                            cand.kind == "node"
                            and cand.op == "concat"
                            and cand.node is not None
                            and cand.node.id not in graph.checkpoint_nodes
                            and cand.step_id not in consumed_step_ids
                            and cand.step_id not in local_visited
                            and int(cand.node.args["axis"]) == dim
                            and cand.inputs == cur_refs
                        ):
                            merge_step = cand
                            break

                matched = self._match_stage(
                    graph, cur_refs, dim, rank, counts, cmap, local_visited | consumed_step_ids, graph_outputs
                )
                if matched is None:
                    break
                stage_spec, cur_refs, stage_steps = matched
                stages.append(stage_spec)
                local_steps.extend(stage_steps)
                local_visited.update(s.step_id for s in stage_steps)

            if merge_step is None or not stages:
                continue

            local_steps.append(merge_step)
            all_ids = tuple(nid for s in local_steps for nid in s.source_node_ids)
            vec_step = _OptStep(
                step_id=graph.fresh_id("vec_chunk"),
                kind="vectorized_chunk",
                inputs=(in_ref,),
                outputs=merge_step.outputs,
                source_node_ids=all_ids,
                op="vectorized_chunk",
                spec={
                    "num_chunks": num_chunks,
                    "dim": dim,
                    "rank": rank,
                    "in_chunk_dim": in_chunk_dim,
                    "chunk_node_id": chunk_node.id,
                    "concat_node_id": merge_step.node.id,  # type: ignore[union-attr]
                    "stages": tuple(stages),
                },
            )
            replacements[step.step_id] = vec_step
            for s in local_steps[1:]:
                consumed_step_ids.add(s.step_id)
            consumed_step_ids.add(step.step_id)
            records.append(
                FusionRecord(
                    self.name,
                    "vectorize_chunk_pipeline",
                    all_ids,
                    {
                        "chunks": num_chunks,
                        "stages": [st["kind"] for st in stages],
                        "collapsed_nodes": len(all_ids),
                    },
                )
            )

        if replacements:
            new_steps: list[_OptStep] = []
            for step in graph.steps:
                if step.step_id in replacements:
                    new_steps.append(replacements[step.step_id])
                elif step.step_id not in consumed_step_ids:
                    new_steps.append(step)
            graph.steps = new_steps

        return records, 0


class HorizontalLinearFusionPass(OptimizationPass):
    """Pass 1: cross-node sibling ``linear`` fusion, ``linear + swiglu`` fusion,
    horizontal sibling ``adaln_zero`` modulation fusion, and intra-node
    ``SwiGLU`` / ``Attention`` QKV fusion.
    """

    name = "horizontal_linear"

    def __init__(
        self,
        *,
        fuse_adaln_conditioning: bool = True,
        fuse_intra_projections: bool = True,
    ) -> None:
        self.fuse_adaln_conditioning = fuse_adaln_conditioning
        self.fuse_intra_projections = fuse_intra_projections

    def _linear_compat_key(self, graph: _OptGraph, step: _OptStep) -> tuple[Any, ...] | None:
        if step.kind != "node" or step.op != "linear" or step.node is None:
            return None
        node = step.node
        if node.id in graph.checkpoint_nodes:
            return None
        if (
            node.args.get("spectral_norm", False)
            or node.args.get("weight_norm", "none") != "none"
            or node.args.get("weight_quant", "none") != "none"
        ):
            return None
        if graph.model is not None:
            layer = graph.layer(node.id)
            if layer is None or not _is_plain_linear_module(layer):
                return None
        return (step.inputs[0], bool(node.args.get("bias", True)), bool(node.args.get("equalized", False)))

    def _swiglu_compat_key(self, graph: _OptGraph, step: _OptStep) -> tuple[Any, ...] | None:
        if step.kind != "node" or step.op != "swiglu" or step.node is None:
            return None
        node = step.node
        if node.id in graph.checkpoint_nodes:
            return None
        if graph.model is not None:
            layer = graph.layer(node.id)
            if (
                not isinstance(layer, SwiGLU)
                or not _module_is_plain_callable(layer)
                or not _is_plain_linear_module(layer.gate)
                or not _is_plain_linear_module(layer.up)
                or not _is_plain_linear_module(layer.down)
            ):
                return None
        return (step.inputs[0], bool(node.args.get("bias", False)), False)

    def _attention_fusable(self, graph: _OptGraph, step: _OptStep) -> bool:
        if step.kind != "node" or step.op != "attention" or step.node is None:
            return False
        node = step.node
        if node.id in graph.checkpoint_nodes:
            return False
        args = node.args
        if (
            args.get("equalized", False)
            or args.get("relative_position_bias", False)
            or int(args.get("window_size", 0)) > 0
            or int(args.get("chunk_size", 0)) > 0
            or float(args.get("logit_softcap", 0.0)) > 0.0
            or args.get("attention_sinks", False)
        ):
            return False
        if graph.model is not None:
            layer = graph.layer(node.id)
            if not isinstance(layer, Attention) or not _module_is_plain_callable(layer):
                return False
            if getattr(layer, "_hndl_flex_attention", False) or getattr(layer, "_hndl_packing", False):
                return False
            projs = [layer.q_proj, layer.k_proj, layer.v_proj]
            if layer.output_gate != "none":
                projs.append(layer.gate_proj)
            if not all(_is_plain_linear_module(p) for p in projs) or not _is_plain_linear_module(layer.o_proj):
                return False
            biases = [p.bias is not None for p in projs]
            if len(set(biases)) != 1:
                return False
            if layer.qk_norm == "rms_norm" and (
                not _module_is_plain_callable(layer.q_norm) or not _module_is_plain_callable(layer.k_norm)
            ):
                return False
        return True

    def run(self, graph: _OptGraph) -> tuple[list[FusionRecord], int]:
        records: list[FusionRecord] = []

        # 1. Group sibling `linear` and `swiglu` nodes by (input_ref, has_bias, equalized).
        lin_groups: dict[tuple[Any, ...], list[_OptStep]] = {}
        swi_groups: dict[tuple[Any, ...], list[_OptStep]] = {}
        for step in graph.steps:
            lk = self._linear_compat_key(graph, step)
            if lk is not None:
                lin_groups.setdefault(lk, []).append(step)
                continue
            sk = self._swiglu_compat_key(graph, step)
            if sk is not None:
                swi_groups.setdefault(sk, []).append(step)

        consumed: set[str] = set()
        replacements: dict[str, _OptStep] = {}

        # 1a. Cross-node sibling linear + swiglu sharing the same input (when alignment-safe).
        for key, l_steps in list(lin_groups.items()):
            s_steps = swi_groups.get(key)
            if s_steps and not key[2]:  # equalized=False
                swi_aligned = all((2 * int(s.node.args["hidden"])) % 8 == 0 for s in s_steps)  # type: ignore[union-attr]
                lin_total = sum(int(s.node.args["out_features"]) for s in l_steps)  # type: ignore[union-attr]
                # Avoid breaking TensorCore 8-element alignment on aligned SwiGLU projections
                # (e.g., fusing a width-1 scalar gate into a width-128 SwiGLU creating N=129).
                if swi_aligned and (lin_total % 8 != 0):
                    continue
                all_steps = [*l_steps, *s_steps]
                # Place fused step at the earliest step in topological order.
                step_order = {s.step_id: idx for idx, s in enumerate(graph.steps)}
                earliest = min(all_steps, key=lambda s: step_order[s.step_id])
                lin_ids = tuple(s.node.id for s in l_steps)  # type: ignore[union-attr]
                swi_ids = tuple(s.node.id for s in s_steps)  # type: ignore[union-attr]
                out_refs = (*(s.outputs[0] for s in l_steps), *(s.outputs[0] for s in s_steps))
                fused = _OptStep(
                    step_id=graph.fresh_id("horiz_lin_swi"),
                    kind="horizontal_linear_swiglu",
                    inputs=(key[0],),
                    outputs=out_refs,
                    source_node_ids=(*lin_ids, *swi_ids),
                    op="horizontal_linear_swiglu",
                    spec={
                        "linear_node_ids": lin_ids,
                        "swiglu_node_ids": swi_ids,
                        "has_bias": key[1],
                    },
                )
                replacements[earliest.step_id] = fused
                for s in all_steps:
                    consumed.add(s.step_id)
                records.append(
                    FusionRecord(
                        self.name,
                        "horizontal_linear_swiglu",
                        (*lin_ids, *swi_ids),
                        {"input_ref": key[0], "projections_fused": len(lin_ids) + 2 * len(swi_ids)},
                    )
                )
                del lin_groups[key]
                del swi_groups[key]

        # 1b. Cross-node sibling linear fusion (>= 2 linear nodes sharing one input).
        for key, l_steps in lin_groups.items():
            if len(l_steps) < 2:
                continue
            in_ref, has_bias, equalized = key
            node_ids = tuple(s.node.id for s in l_steps)  # type: ignore[union-attr]
            out_refs = tuple(s.outputs[0] for s in l_steps)
            fused = _OptStep(
                step_id=graph.fresh_id("horiz_lin"),
                kind="horizontal_linear",
                inputs=(in_ref,),
                outputs=out_refs,
                source_node_ids=node_ids,
                op="horizontal_linear",
                spec={
                    "node_ids": node_ids,
                    "has_bias": has_bias,
                    "equalized": equalized,
                    "out_features": tuple(int(s.node.args["out_features"]) for s in l_steps),  # type: ignore[union-attr]
                },
            )
            replacements[l_steps[0].step_id] = fused
            for s in l_steps:
                consumed.add(s.step_id)
            records.append(
                FusionRecord(
                    self.name,
                    "horizontal_linear",
                    node_ids,
                    {
                        "input_ref": in_ref,
                        "has_bias": has_bias,
                        "equalized": equalized,
                        "out_features": fused.spec["out_features"],
                    },
                )
            )

        # 1c. Intra-node SwiGLU (gate+up) & Attention (QKV[+gate]) projection fusion.
        if self.fuse_intra_projections:
            for key, s_steps in swi_groups.items():
                for s in s_steps:
                    if s.step_id in consumed:
                        continue
                    node = s.node
                    assert node is not None
                    fused = _OptStep(
                        step_id=graph.fresh_id("fused_swiglu"),
                        kind="fused_swiglu",
                        inputs=s.inputs,
                        outputs=s.outputs,
                        source_node_ids=(node.id,),
                        op="fused_swiglu",
                        node=node,
                        spec={"node_id": node.id},
                    )
                    replacements[s.step_id] = fused
                    consumed.add(s.step_id)
                    records.append(FusionRecord(self.name, "intra_swiglu_gate_up", (node.id,)))

            for step in graph.steps:
                if step.step_id in consumed:
                    continue
                if self._attention_fusable(graph, step):
                    node = step.node
                    assert node is not None
                    fused = _OptStep(
                        step_id=graph.fresh_id("fused_attn"),
                        kind="fused_attention",
                        inputs=step.inputs,
                        outputs=step.outputs,
                        source_node_ids=(node.id,),
                        op="fused_attention",
                        node=node,
                        spec={"node_id": node.id},
                    )
                    replacements[step.step_id] = fused
                    consumed.add(step.step_id)
                    records.append(FusionRecord(self.name, "intra_attention_qkv", (node.id,)))

        if replacements:
            new_steps: list[_OptStep] = []
            for step in graph.steps:
                if step.step_id in replacements:
                    new_steps.append(replacements[step.step_id])
                elif step.step_id not in consumed:
                    new_steps.append(step)
            graph.steps = new_steps

        # 2. Horizontal sibling `adaln_zero` conditioning projection fusion (sharing the exact same `cond` ref).
        if self.fuse_adaln_conditioning:
            adaln_groups: dict[str, list[_OptStep]] = {}
            for step in graph.steps:
                if step.kind != "node" or step.op != "adaln_zero" or step.node is None:
                    continue
                if step.node.id in graph.checkpoint_nodes:
                    continue
                if graph.model is not None:
                    layer = graph.layer(step.node.id)
                    if (
                        not isinstance(layer, AdaLNZero)
                        or not _module_is_plain_callable(layer)
                        or not _is_plain_linear_module(layer.modulation)
                    ):
                        continue
                cond_ref = step.inputs[1]
                adaln_groups.setdefault(cond_ref, []).append(step)

            mod_insert_before: dict[str, _OptStep] = {}
            apply_replace: dict[str, _OptStep] = {}
            for cond_ref, steps in adaln_groups.items():
                if len(steps) < 2:
                    continue
                node_ids = tuple(s.node.id for s in steps)  # type: ignore[union-attr]
                mod_step_id = graph.fresh_id("adaln_mod")
                param_refs = tuple(f"opt:{mod_step_id}/p{i}" for i in range(len(steps)))
                mod_step = _OptStep(
                    step_id=mod_step_id,
                    kind="horizontal_adaln_mod",
                    inputs=(cond_ref,),
                    outputs=param_refs,
                    source_node_ids=node_ids,
                    op="horizontal_adaln_mod",
                    spec={"node_ids": node_ids, "cond_ref": cond_ref},
                )
                mod_insert_before[steps[0].step_id] = mod_step
                for idx, st in enumerate(steps):
                    assert st.node is not None
                    apply_replace[st.step_id] = _OptStep(
                        step_id=graph.fresh_id("adaln_apply"),
                        kind="adaln_apply",
                        inputs=(st.inputs[0], cond_ref, param_refs[idx]),
                        outputs=st.outputs,
                        source_node_ids=(st.node.id,),
                        op="adaln_apply",
                        node=st.node,
                        spec={"node_id": st.node.id, "expand_gate": True},
                    )
                records.append(
                    FusionRecord(
                        self.name,
                        "horizontal_adaln_modulation",
                        node_ids,
                        {"cond_ref": cond_ref, "count": len(node_ids)},
                    )
                )

            if mod_insert_before:
                rebuilt: list[_OptStep] = []
                for step in graph.steps:
                    if step.step_id in mod_insert_before:
                        rebuilt.append(mod_insert_before[step.step_id])
                    if step.step_id in apply_replace:
                        rebuilt.append(apply_replace[step.step_id])
                    else:
                        rebuilt.append(step)
                graph.steps = rebuilt

        return records, 0


class CrossNodeFusionPass(OptimizationPass):
    """Pass 4b: ``add(h, branch) -> rms_norm / layer_norm`` and ``broadcast_mul/mul + add`` fusion."""

    name = "cross_node_fusion"

    def __init__(
        self,
        *,
        fuse_residual_norm: bool = True,
        fuse_adaln_residual: bool = True,
    ) -> None:
        self.fuse_residual_norm = fuse_residual_norm
        self.fuse_adaln_residual = fuse_adaln_residual

    def run(self, graph: _OptGraph) -> tuple[list[FusionRecord], int]:
        records: list[FusionRecord] = []

        # 1. Fuse broadcast_mul/mul -> add into FusedGatedResidual (torch.addcmul).
        if self.fuse_adaln_residual:
            counts = graph.consumer_counts()
            pmap = graph.producer_map()
            graph_outputs = graph.graph_output_ref_set()
            consumed: set[str] = set()
            replacements: dict[str, _OptStep] = {}

            for step in graph.steps:
                if step.step_id in consumed or step.kind != "node" or step.op != "add" or step.node is None:
                    continue
                if step.node.id in graph.checkpoint_nodes:
                    continue
                a_ref, b_ref = step.inputs
                cand_mul: _OptStep | None = None
                res_ref: str | None = None
                res_first = True

                for is_res_first, maybe_mul_ref, other_ref in ((True, b_ref, a_ref), (False, a_ref, b_ref)):
                    prod = pmap.get(maybe_mul_ref)
                    if (
                        prod is not None
                        and prod.step_id not in consumed
                        and prod.kind == "node"
                        and prod.op in ("broadcast_mul", "mul")
                        and prod.node is not None
                        and prod.node.id not in graph.checkpoint_nodes
                        and counts[maybe_mul_ref] == 1
                        and maybe_mul_ref not in graph_outputs
                    ):
                        cand_mul = prod
                        res_ref = other_ref
                        res_first = is_res_first
                        break

                if cand_mul is None or res_ref is None or cand_mul.node is None:
                    continue

                # Check if either mul operand comes from an adaln_zero gate port.
                from_adaln = False
                unexpanded_gate_operand: int | None = None
                for op_idx, m_in in enumerate(cand_mul.inputs):
                    m_prod = pmap.get(m_in)
                    if m_prod is not None and m_prod.op in ("adaln_zero", "adaln_apply") and m_in.endswith("/gate"):
                        from_adaln = True
                        # If gate is ONLY consumed by this broadcast_mul (not graph output), avoid unnecessary expand_as.
                        if (
                            m_prod.kind == "adaln_apply"
                            and cand_mul.op == "broadcast_mul"
                            and counts[m_in] == 1
                            and m_in not in graph_outputs
                        ):
                            m_prod.spec["expand_gate"] = False
                            unexpanded_gate_operand = op_idx

                fused = _OptStep(
                    step_id=graph.fresh_id("gated_res"),
                    kind="fused_gated_residual",
                    inputs=(res_ref, cand_mul.inputs[0], cand_mul.inputs[1]),
                    outputs=step.outputs,
                    source_node_ids=(cand_mul.node.id, step.node.id),
                    op="fused_gated_residual",
                    spec={
                        "mul_node_id": cand_mul.node.id,
                        "add_node_id": step.node.id,
                        "res_first_in_add": res_first,
                        "adaln_gated": from_adaln,
                        "unexpanded_gate_operand": unexpanded_gate_operand,
                    },
                )
                replacements[step.step_id] = fused
                consumed.add(cand_mul.step_id)
                consumed.add(step.step_id)
                records.append(
                    FusionRecord(
                        self.name,
                        "adaln_gated_residual" if from_adaln else "gated_residual",
                        (cand_mul.node.id, step.node.id),
                        {"mul_op": cand_mul.op, "adaln_gated": from_adaln},
                    )
                )

            if replacements:
                new_steps: list[_OptStep] = []
                for step in graph.steps:
                    if step.step_id in replacements:
                        new_steps.append(replacements[step.step_id])
                    elif step.step_id not in consumed:
                        new_steps.append(step)
                graph.steps = new_steps

            # 1b. Fuse FusedGatedResidual -> AdaLNApply / adaln_zero into FusedGatedResidualAdaLNStep.
            counts = graph.consumer_counts()
            cmap = graph.step_consumer_map()
            graph_outputs = graph.graph_output_ref_set()
            ref_def_index: dict[str, int] = {f"input:{n}": -1 for n in graph.input_names}
            step_pos: dict[str, int] = {}
            for s_idx, s in enumerate(graph.steps):
                step_pos[s.step_id] = s_idx
                for out_r in s.outputs:
                    ref_def_index[out_r] = s_idx
            consumed_ga: set[str] = set()
            replacements_ga: dict[str, _OptStep] = {}

            for step in graph.steps:
                if step.step_id in consumed_ga or step.kind != "fused_gated_residual":
                    continue
                cur_pos = step_pos[step.step_id]
                out_ref = step.outputs[0]
                consumers = cmap.get(out_ref, ())
                adaln_step: _OptStep | None = None
                for cand in consumers:
                    if cand.step_id in consumed_ga:
                        continue
                    extra_refs = cand.inputs[1:]
                    if any(ref_def_index.get(r, cur_pos) >= cur_pos for r in extra_refs):
                        continue
                    if cand.kind == "adaln_apply" and cand.inputs[0] == out_ref:
                        adaln_step = cand
                        break
                    if (
                        cand.kind == "node"
                        and cand.op == "adaln_zero"
                        and cand.node is not None
                        and cand.node.id not in graph.checkpoint_nodes
                        and cand.inputs[0] == out_ref
                    ):
                        if graph.model is not None:
                            am = graph.layer(cand.node.id)
                            if not isinstance(am, AdaLNZero) or not _module_is_plain_callable(am):
                                continue
                        adaln_step = cand
                        break
                if adaln_step is None:
                    continue

                precomp = adaln_step.kind == "adaln_apply"
                adaln_node_id = adaln_step.spec["node_id"] if precomp else adaln_step.node.id  # type: ignore[union-attr]
                expand_gate = bool(adaln_step.spec.get("expand_gate", True)) if precomp else True
                return_residual = counts[out_ref] > 1 or out_ref in graph_outputs
                in_refs = (
                    (*step.inputs, adaln_step.inputs[1], adaln_step.inputs[2])
                    if precomp
                    else (*step.inputs, adaln_step.inputs[1])
                )
                out_refs = (out_ref, *adaln_step.outputs) if return_residual else adaln_step.outputs
                fused_ga = _OptStep(
                    step_id=graph.fresh_id("gated_res_adaln"),
                    kind="fused_gated_residual_adaln",
                    inputs=in_refs,
                    outputs=out_refs,
                    source_node_ids=(*step.source_node_ids, adaln_node_id),
                    op="fused_gated_residual_adaln",
                    spec={
                        "mul_node_id": step.spec["mul_node_id"],
                        "add_node_id": step.spec["add_node_id"],
                        "adaln_node_id": adaln_node_id,
                        "res_first_in_add": step.spec["res_first_in_add"],
                        "return_residual": return_residual,
                        "precomputed_params": precomp,
                        "expand_gate": expand_gate,
                        "unexpanded_gate_operand": step.spec.get("unexpanded_gate_operand"),
                    },
                )
                replacements_ga[step.step_id] = fused_ga
                consumed_ga.add(step.step_id)
                consumed_ga.add(adaln_step.step_id)
                records.append(
                    FusionRecord(
                        self.name,
                        "gated_residual_adaln",
                        (*step.source_node_ids, adaln_node_id),
                        {"return_residual": return_residual, "precomputed_params": precomp},
                    )
                )

            if replacements_ga:
                new_steps = []
                for step in graph.steps:
                    if step.step_id in replacements_ga:
                        new_steps.append(replacements_ga[step.step_id])
                    elif step.step_id not in consumed_ga:
                        new_steps.append(step)
                graph.steps = new_steps

        # 2. Fuse add(a, b) -> rms_norm / layer_norm into FusedResidualNormStep.
        if self.fuse_residual_norm:
            counts = graph.consumer_counts()
            cmap = graph.step_consumer_map()
            graph_outputs = graph.graph_output_ref_set()
            consumed = set()
            replacements = {}

            for step in graph.steps:
                if step.step_id in consumed or step.kind != "node" or step.op != "add" or step.node is None:
                    continue
                if step.node.id in graph.checkpoint_nodes:
                    continue
                out_ref = step.outputs[0]
                consumers = cmap.get(out_ref, ())
                norm_step: _OptStep | None = None
                for cand in consumers:
                    if (
                        cand.step_id not in consumed
                        and cand.kind == "node"
                        and cand.op in ("rms_norm", "layer_norm")
                        and cand.node is not None
                        and cand.node.id not in graph.checkpoint_nodes
                    ):
                        if cand.op == "rms_norm" and bool(cand.node.args.get("channel_first", False)):
                            continue
                        if graph.model is not None:
                            nm = graph.layer(cand.node.id)
                            if nm is None or not _module_is_plain_callable(nm):
                                continue
                        norm_step = cand
                        break
                if norm_step is None or norm_step.node is None:
                    continue

                return_residual = counts[out_ref] > 1 or out_ref in graph_outputs
                outputs = (out_ref, norm_step.outputs[0]) if return_residual else norm_step.outputs
                fused = _OptStep(
                    step_id=graph.fresh_id("res_norm"),
                    kind="fused_residual_norm",
                    inputs=step.inputs,
                    outputs=outputs,
                    source_node_ids=(step.node.id, norm_step.node.id),
                    op=f"fused_residual_{norm_step.op}",
                    spec={
                        "add_node_id": step.node.id,
                        "norm_node_id": norm_step.node.id,
                        "norm_kind": norm_step.op,
                        "return_residual": return_residual,
                    },
                )
                replacements[step.step_id] = fused
                consumed.add(step.step_id)
                consumed.add(norm_step.step_id)
                records.append(
                    FusionRecord(
                        self.name,
                        f"residual_{norm_step.op}",
                        (step.node.id, norm_step.node.id),
                        {"return_residual": return_residual},
                    )
                )

            if replacements:
                new_steps = []
                for step in graph.steps:
                    if step.step_id in replacements:
                        new_steps.append(replacements[step.step_id])
                    elif step.step_id not in consumed:
                        new_steps.append(step)
                graph.steps = new_steps

        return records, 0


class DerivedTableHoistingPass(OptimizationPass):
    """Pass 3: Graph-wide derived-table CSE hoisting for RoPE ``cos/sin`` and causal/window/chunk masks.

    1. Hoists shared RoPE ``cos/sin`` tables across fused ``Attention`` steps and
       ``VectorizedChunkStep`` stages so the table is retrieved/computed ONCE per
       unique ``(rotary_dim, theta, scaling, scale, spatial_shape, grid_shape, axes_dims, T)``
       even under ``torch.compile(fullgraph=True)``.
    2. Shares derived table cache dicts (``_rope_cache``/``_cache``, ``_causal_cache``,
       ``_mask_cache``, ``_win2d_cache``, ``_freq_cache``, ``_strict_tril_cache``)
       across all matching leaf modules in the graph (including nested subgraphs)
       allocated strictly outside ``inference_mode``.
    """

    name = "hoist_tables"

    def run(self, graph: _OptGraph) -> tuple[list[FusionRecord], int]:
        records: list[FusionRecord] = []
        rope_groups: dict[tuple[Any, ...], list[tuple[_OptStep, dict[str, Any] | None, str]]] = {}
        mask_groups: dict[tuple[Any, ...], list[str]] = {}

        # Scan all steps for RoPE and mask table requirements.
        for step in graph.steps:
            # Fused attention steps with rope=True
            if step.kind == "fused_attention" and step.node is not None and bool(step.node.args.get("rope", False)):
                node = step.node
                in_shape = graph.ref_shapes.get(step.inputs[0])
                if in_shape is not None and len(in_shape) == 3 and isinstance(in_shape[1], int) and isinstance(in_shape[2], int):
                    t_len = int(in_shape[1])
                    heads = int(node.args["heads"])
                    hd = int(node.args.get("head_dim", 0)) or (int(in_shape[2]) // heads)
                    sp = node.args.get("spatial_shape", (0, 0))
                    if isinstance(sp, int):
                        sp = (sp, sp)
                    spatial_shape = (0, 0) if node.args.get("relative_position_bias", False) else (int(sp[0]), int(sp[1]))
                    key = (
                        hd,
                        float(node.args.get("rope_theta", 10000.0)),
                        str(node.args.get("rope_scaling", "none")),
                        float(node.args.get("rope_scale", 1.0)),
                        spatial_shape,
                        (),
                        (),
                        t_len,
                    )
                    rope_groups.setdefault(key, []).append((step, None, node.id))
                continue

            # Vectorized chunk steps containing rope / partial_rope stages
            if step.kind == "vectorized_chunk":
                in_shape = graph.ref_shapes.get(step.inputs[0])
                if in_shape is None or len(in_shape) != 3 or not isinstance(in_shape[1], int):
                    continue
                t_len = int(in_shape[1])
                cur_d = int(step.spec["in_chunk_dim"])
                for stage in step.spec["stages"]:
                    skind = stage["kind"]
                    if skind == "linear":
                        rep_node = graph.nodes_by_id[stage["node_ids"][0]]
                        cur_d = int(rep_node.args["out_features"])
                    elif skind in ("rope", "partial_rope"):
                        rsig = stage["rope_sig"]
                        sub_heads, theta, scaling, scale, sp, gs, ad, prf, skip_prefix = rsig
                        eff_d = stage["split_size"] if (skind == "partial_rope" and stage["side"] == "first") else (
                            (cur_d - stage["split_size"]) if skind == "partial_rope" else cur_d
                        )
                        sub_dh = eff_d // sub_heads
                        rdim = _resolve_rotary_dim(sub_dh, prf)
                        eff_t = t_len - skip_prefix
                        key = (rdim, theta, scaling, scale, sp, gs, ad, eff_t)
                        rep_id = stage["rope_node_ids"][0] if skind == "partial_rope" else stage["node_ids"][0]
                        rope_groups.setdefault(key, []).append((step, stage, rep_id))
                continue

            # Standard unfused nodes (RoPE, Attention, SDPA, LatentAttention, BlockSparseAttention, MesaScan)
            if step.kind == "node" and step.node is not None:
                node = step.node
                op = step.op
                in_shape = graph.ref_shapes.get(step.inputs[0]) if step.inputs else None
                if op == "rope" and "coords" not in node.inputs and str(node.args.get("mode", "axial")) == "axial":
                    if in_shape is not None and len(in_shape) in (3, 4):
                        t_axis = 2 if len(in_shape) == 4 else 1
                        if isinstance(in_shape[t_axis], int) and isinstance(in_shape[-1], int):
                            t_len = int(in_shape[t_axis]) - int(node.args.get("skip_prefix", 0))
                            heads = int(node.args.get("heads", 1))
                            dh = int(in_shape[3]) if len(in_shape) == 4 else (int(in_shape[2]) // heads)
                            rdim = _resolve_rotary_dim(dh, float(node.args.get("partial_rotary_factor", 1.0)))
                            sp = node.args.get("spatial_shape", (0, 0))
                            if isinstance(sp, int):
                                sp = (sp, sp)
                            key = (
                                rdim,
                                float(node.args.get("theta", 10000.0)),
                                str(node.args.get("rope_scaling", "none")),
                                float(node.args.get("rope_scale", 1.0)),
                                (int(sp[0]), int(sp[1])),
                                tuple(int(g) for g in node.args.get("grid_shape", ())),
                                tuple(int(a) for a in node.args.get("axes_dims", ())),
                                t_len,
                            )
                            rope_groups.setdefault(key, []).append((step, None, node.id))
                elif op == "attention":
                    if in_shape is not None and len(in_shape) == 3 and isinstance(in_shape[1], int) and isinstance(in_shape[2], int):
                        t_len = int(in_shape[1])
                        if bool(node.args.get("rope", False)):
                            heads = int(node.args["heads"])
                            hd = int(node.args.get("head_dim", 0)) or (int(in_shape[2]) // heads)
                            sp = node.args.get("spatial_shape", (0, 0))
                            if isinstance(sp, int):
                                sp = (sp, sp)
                            spatial_shape = (0, 0) if node.args.get("relative_position_bias", False) else (int(sp[0]), int(sp[1]))
                            key = (
                                hd,
                                float(node.args.get("rope_theta", 10000.0)),
                                str(node.args.get("rope_scaling", "none")),
                                float(node.args.get("rope_scale", 1.0)),
                                spatial_shape,
                                (),
                                (),
                                t_len,
                            )
                            rope_groups.setdefault(key, []).append((step, None, node.id))
                        ws = int(node.args.get("window_size", 0))
                        cs = int(node.args.get("chunk_size", 0))
                        causal = bool(node.args.get("causal", False))
                        if cs > 0:
                            mask_groups.setdefault(("chunk", cs, causal, t_len), []).append(node.id)
                        elif ws > 0:
                            wm = str(node.args.get("window_mode", "1d"))
                            sp = node.args.get("spatial_shape", (0, 0))
                            if isinstance(sp, int):
                                sp = (sp, sp)
                            mask_groups.setdefault(("window", wm, ws, causal, tuple(sp), t_len), []).append(node.id)
                        elif causal and (
                            float(node.args.get("logit_softcap", 0.0)) > 0.0
                            or bool(node.args.get("attention_sinks", False))
                            or bool(node.args.get("relative_position_bias", False))
                        ):
                            mask_groups.setdefault(("causal", t_len), []).append(node.id)
                elif op == "sdpa":
                    if in_shape is not None and len(in_shape) == 3 and isinstance(in_shape[1], int):
                        t_len = int(in_shape[1])
                        ws = int(node.args.get("window_size", 0))
                        cs = int(node.args.get("chunk_size", 0))
                        causal = bool(node.args.get("causal", False))
                        if cs > 0:
                            mask_groups.setdefault(("chunk", cs, causal, t_len), []).append(node.id)
                        elif ws > 0:
                            mask_groups.setdefault(("window", "1d", ws, causal, (0, 0), t_len), []).append(node.id)
                        elif causal and (
                            float(node.args.get("logit_softcap", 0.0)) > 0.0
                            or bool(node.args.get("attention_sinks", False))
                        ):
                            mask_groups.setdefault(("causal", t_len), []).append(node.id)
                elif op == "latent_attention":
                    rdim = int(node.args.get("qk_rope_head_dim", 0))
                    if rdim > 0 and in_shape is not None and len(in_shape) == 3 and isinstance(in_shape[1], int):
                        sp = node.args.get("spatial_shape", (0, 0))
                        if isinstance(sp, int):
                            sp = (sp, sp)
                        key = (
                            rdim,
                            float(node.args.get("rope_theta", 10000.0)),
                            str(node.args.get("rope_scaling", "none")),
                            float(node.args.get("rope_scale", 1.0)),
                            (int(sp[0]), int(sp[1])),
                            (),
                            (),
                            int(in_shape[1]),
                        )
                        rope_groups.setdefault(key, []).append((step, None, node.id))

        tables_hoisted = 0
        total_reuses = 0

        # Create graph-level hoisted RoPE table specs when >= 2 consumers OR fused/vectorized step uses it.
        touched_vec_steps: dict[str, _OptStep] = {}
        for key, entries in rope_groups.items():
            # Count total logical table consumers (a vectorized chunk step already replaces N nodes!).
            fused_entries = [(st, stage, nid) for st, stage, nid in entries if st.kind in ("fused_attention", "vectorized_chunk")]
            if len(entries) >= 2 or fused_entries:
                table_id = graph.fresh_id("rope_tbl")
                first_step = entries[0][0]
                spec = _HoistedTableSpec(
                    table_id=table_id,
                    kind="rope",
                    key=key,
                    consumer_step_ids=list(dict.fromkeys(st.step_id for st, _, _ in fused_entries)),
                    first_dtype_ref=first_step.inputs[0] if first_step.inputs else None,
                )
                if fused_entries:
                    spec.first_dtype_ref = fused_entries[0][0].inputs[0]
                    for st, stage, _ in fused_entries:
                        if stage is not None:
                            stage["uses_hoisted_table"] = True
                            stage["hoisted_table_id"] = table_id
                            touched_vec_steps[st.step_id] = st
                        elif st.kind == "fused_attention":
                            st.spec["uses_hoisted_rope"] = True
                            if table_id not in st.table_deps:
                                st.table_deps = (*st.table_deps, table_id)
                    graph.hoisted_tables.append(spec)
                tables_hoisted += 1
                total_reuses += max(0, len(entries) - 1)
                records.append(
                    FusionRecord(
                        self.name,
                        "hoist_rope_table",
                        tuple(nid for _, _, nid in entries),
                        {
                            "rotary_dim": key[0],
                            "theta": key[1],
                            "rope_scaling": key[2],
                            "positions": key[7],
                            "consumers": len(entries),
                        },
                    )
                )

        # Build deduplicated table_deps in exact stage order for every vectorized_chunk step
        # so multi-RoPE pipelines always bind each stage to its exact hoisted table.
        for st in touched_vec_steps.values():
            ordered_tids: list[str] = []
            for stage in st.spec["stages"]:
                tid = stage.get("hoisted_table_id")
                if tid is not None:
                    if tid not in ordered_tids:
                        ordered_tids.append(tid)
                    stage["hoisted_table_index"] = ordered_tids.index(tid)
            st.table_deps = tuple(ordered_tids)

        # Record mask CSE groups (>= 2 nodes sharing identical mask).
        for mkey, node_ids in mask_groups.items():
            if len(node_ids) >= 2:
                tables_hoisted += 1
                total_reuses += len(node_ids) - 1
                records.append(
                    FusionRecord(
                        self.name,
                        "hoist_attention_mask",
                        tuple(node_ids),
                        {"mask_key": str(mkey), "consumers": len(node_ids)},
                    )
                )

        graph.table_reuses += total_reuses
        return records, tables_hoisted


# ---------------------------------------------------------------------------
# Pass Manager & Static Plan Analysis
# ---------------------------------------------------------------------------


_DEFAULT_PASS_ORDER = (
    "algebraic_simplification",
    "vectorize_chunks",
    "horizontal_linear",
    "cross_node_fusion",
    "hoist_tables",
)


class PassManager:
    """Composable pass pipeline operating on a ``ResolvedPlan`` / ``_OptGraph``."""

    def __init__(self, passes: Sequence[OptimizationPass]) -> None:
        self.passes = tuple(passes)

    @classmethod
    def default(
        cls,
        *,
        algebraic_simplification: bool = True,
        vectorize_chunks: bool = True,
        horizontal_linear: bool = True,
        cross_node_fusion: bool = True,
        hoist_tables: bool = True,
        fuse_residual_norm: bool = True,
        fuse_adaln_residual: bool = True,
        fuse_intra_projections: bool = True,
        fuse_adaln_conditioning: bool = True,
    ) -> PassManager:
        selected: list[OptimizationPass] = []
        if algebraic_simplification:
            selected.append(AlgebraicSimplificationPass())
        if vectorize_chunks:
            selected.append(ChunkVectorizationPass())
        if horizontal_linear:
            selected.append(
                HorizontalLinearFusionPass(
                    fuse_adaln_conditioning=fuse_adaln_conditioning,
                    fuse_intra_projections=fuse_intra_projections,
                )
            )
        if cross_node_fusion and (fuse_residual_norm or fuse_adaln_residual):
            selected.append(
                CrossNodeFusionPass(
                    fuse_residual_norm=fuse_residual_norm,
                    fuse_adaln_residual=fuse_adaln_residual,
                )
            )
        if hoist_tables:
            selected.append(DerivedTableHoistingPass())
        return cls(selected)

    @classmethod
    def from_names(
        cls,
        passes: Sequence[str | OptimizationPass],
        *,
        fuse_residual_norm: bool = True,
        fuse_adaln_residual: bool = True,
        fuse_intra_projections: bool = True,
        fuse_adaln_conditioning: bool = True,
    ) -> PassManager:
        builders = {
            "algebraic_simplification": lambda: AlgebraicSimplificationPass(),
            "vectorize_chunks": lambda: ChunkVectorizationPass(),
            "horizontal_linear": lambda: HorizontalLinearFusionPass(
                fuse_adaln_conditioning=fuse_adaln_conditioning,
                fuse_intra_projections=fuse_intra_projections,
            ),
            "cross_node_fusion": lambda: CrossNodeFusionPass(
                fuse_residual_norm=fuse_residual_norm,
                fuse_adaln_residual=fuse_adaln_residual,
            ),
            "hoist_tables": lambda: DerivedTableHoistingPass(),
        }
        instances: list[OptimizationPass] = []
        for item in passes:
            if isinstance(item, OptimizationPass):
                instances.append(item)
            elif isinstance(item, str) and item in builders:
                instances.append(builders[item]())
            else:
                raise HNDLError(
                    "E_ARGUMENT",
                    f"Unknown optimization pass {item!r}; expected one of {tuple(builders)} or an OptimizationPass",
                )
        return cls(instances)

    def run(
        self,
        graph: _OptGraph,
        *,
        subgraphs: Mapping[str, OptimizationReport] | None = None,
    ) -> OptimizationReport:
        orig_count = len(graph.plan.nodes)
        stats: list[PassStats] = []
        all_fusions: list[FusionRecord] = []
        applied_names: list[str] = []
        total_tables = 0

        for p in self.passes:
            before = len(graph.steps)
            records, tables_hoisted = p.run(graph)
            after = len(graph.steps)
            applied = bool(records) or after != before or tables_hoisted > 0
            if applied:
                applied_names.append(p.name)
            total_tables += tables_hoisted
            all_fusions.extend(records)
            stats.append(
                PassStats(
                    name=p.name,
                    enabled=True,
                    applied=applied,
                    matches=len(records),
                    nodes_before=before,
                    nodes_after=after,
                    nodes_eliminated=max(0, before - after),
                    tables_hoisted=tables_hoisted,
                    records=tuple(records),
                )
            )

        final_count = len(graph.steps)
        eliminated = max(0, orig_count - final_count)
        pct = (100.0 * eliminated / orig_count) if orig_count > 0 else 0.0
        return OptimizationReport(
            original_node_count=orig_count,
            optimized_node_count=final_count,
            nodes_eliminated=eliminated,
            node_reduction_pct=pct,
            passes_applied=tuple(applied_names),
            pass_stats=tuple(stats),
            fusions=tuple(all_fusions),
            hoisted_tables=total_tables,
            table_reuses=graph.table_reuses,
            plan_semantic_digest=graph.plan.semantic_digest,
            subgraphs=subgraphs or {},
        )


def _make_pass_manager(
    *,
    passes: Sequence[str | OptimizationPass] | None = None,
    horizontal_linear: bool = True,
    vectorize_chunks: bool = True,
    hoist_tables: bool = True,
    algebraic_simplification: bool = True,
    cross_node_fusion: bool = True,
    fuse_residual_norm: bool = True,
    fuse_adaln_residual: bool = True,
    fuse_intra_projections: bool = True,
    fuse_adaln_conditioning: bool = True,
) -> PassManager:
    if passes is not None:
        return PassManager.from_names(
            passes,
            fuse_residual_norm=fuse_residual_norm,
            fuse_adaln_residual=fuse_adaln_residual,
            fuse_intra_projections=fuse_intra_projections,
            fuse_adaln_conditioning=fuse_adaln_conditioning,
        )
    return PassManager.default(
        algebraic_simplification=algebraic_simplification,
        vectorize_chunks=vectorize_chunks,
        horizontal_linear=horizontal_linear,
        cross_node_fusion=cross_node_fusion,
        hoist_tables=hoist_tables,
        fuse_residual_norm=fuse_residual_norm,
        fuse_adaln_residual=fuse_adaln_residual,
        fuse_intra_projections=fuse_intra_projections,
        fuse_adaln_conditioning=fuse_adaln_conditioning,
    )


def analyze_plan(
    plan: ResolvedPlan,
    *,
    passes: Sequence[str | OptimizationPass] | None = None,
    horizontal_linear: bool = True,
    vectorize_chunks: bool = True,
    hoist_tables: bool = True,
    algebraic_simplification: bool = True,
    cross_node_fusion: bool = True,
    fuse_residual_norm: bool = True,
    fuse_adaln_residual: bool = True,
    fuse_intra_projections: bool = True,
    fuse_adaln_conditioning: bool = True,
) -> OptimizationReport:
    """Analyze a ``ResolvedPlan`` statically and return an :class:`OptimizationReport`."""
    if not isinstance(plan, ResolvedPlan):
        raise HNDLError("E_ARGUMENT", f"analyze_plan expects a ResolvedPlan, got {type(plan).__name__}")
    pm = _make_pass_manager(
        passes=passes,
        horizontal_linear=horizontal_linear,
        vectorize_chunks=vectorize_chunks,
        hoist_tables=hoist_tables,
        algebraic_simplification=algebraic_simplification,
        cross_node_fusion=cross_node_fusion,
        fuse_residual_norm=fuse_residual_norm,
        fuse_adaln_residual=fuse_adaln_residual,
        fuse_intra_projections=fuse_intra_projections,
        fuse_adaln_conditioning=fuse_adaln_conditioning,
    )
    subgraphs: dict[str, OptimizationReport] = {}
    for node in plan.nodes:
        if node.body is not None:
            subgraphs[node.id] = analyze_plan(
                node.body,
                passes=passes,
                horizontal_linear=horizontal_linear,
                vectorize_chunks=vectorize_chunks,
                hoist_tables=hoist_tables,
                algebraic_simplification=algebraic_simplification,
                cross_node_fusion=cross_node_fusion,
                fuse_residual_norm=fuse_residual_norm,
                fuse_adaln_residual=fuse_adaln_residual,
                fuse_intra_projections=fuse_intra_projections,
                fuse_adaln_conditioning=fuse_adaln_conditioning,
            )
        if node.branches is not None:
            for idx, br in enumerate(node.branches):
                subgraphs[f"{node.id}.branches.{idx}"] = analyze_plan(
                    br,
                    passes=passes,
                    horizontal_linear=horizontal_linear,
                    vectorize_chunks=vectorize_chunks,
                    hoist_tables=hoist_tables,
                    algebraic_simplification=algebraic_simplification,
                    cross_node_fusion=cross_node_fusion,
                    fuse_residual_norm=fuse_residual_norm,
                    fuse_adaln_residual=fuse_adaln_residual,
                    fuse_intra_projections=fuse_intra_projections,
                    fuse_adaln_conditioning=fuse_adaln_conditioning,
                )
    opt_graph = _OptGraph(plan)
    return pm.run(opt_graph, subgraphs=subgraphs)


# ---------------------------------------------------------------------------
# Code generation & binding of live step callables
# ---------------------------------------------------------------------------


def _one(result: Any, port: str) -> torch.Tensor:
    if type(result) is _Tensor:
        return result
    if isinstance(result, dict):
        if result.keys() != {port}:
            raise HNDLError("E_RUNTIME", f"expected exactly the output port {port!r}")
        return result[port]
    if isinstance(result, (tuple, list)):
        if len(result) != 1:
            raise HNDLError("E_RUNTIME", "expected one output tensor")
        return result[0]
    return result


def _many(result: Any, ports: tuple[str, ...]) -> tuple[torch.Tensor, ...]:
    if isinstance(result, dict):
        if result.keys() != set(ports):
            raise HNDLError("E_RUNTIME", f"expected exactly the output ports {ports!r}")
        return tuple(result[port] for port in ports)
    if not isinstance(result, (tuple, list)) or len(result) != len(ports):
        raise HNDLError("E_RUNTIME", f"expected the output ports {ports!r}")
    return tuple(result)


class _OptimizedExecutor(nn.Module):
    """Straight-line generated executor holding step callables and hoisted table pools."""

    def __init__(
        self,
        nodes: nn.ModuleDict,
        steps: tuple[Any, ...],
        hoisters: tuple[Any, ...],
        table_pool: _SharedTablePool,
        all_hook_dicts: tuple[dict, ...],
        eliminated_hook_dicts: tuple[dict, ...],
        can_direct_forward: bool,
        training: bool,
        source_code: str,
    ) -> None:
        super().__init__()
        self.nodes = nodes
        object.__setattr__(self, "_steps", steps)
        object.__setattr__(self, "_hoisters", hoisters)
        object.__setattr__(self, "_table_pool", table_pool)
        object.__setattr__(self, "_hook_dicts", all_hook_dicts)
        object.__setattr__(self, "_eliminated_hook_dicts", eliminated_hook_dicts)
        object.__setattr__(self, "_can_direct_forward", can_direct_forward)
        self.training = training
        self.source_code = source_code

    def clear_step_caches(self) -> None:
        self._table_pool.clear()
        for st in self._steps:
            clear_fn = getattr(st, "clear_cache", None)
            if clear_fn is not None:
                clear_fn()


@lru_cache(maxsize=128)
def _optimized_executor_class(source: str) -> type[_OptimizedExecutor]:
    from . import torch as _runtime

    namespace = {
        "_one": _one,
        "_many": _many,
        "_checkpoint": _runtime._checkpoint_node,
        "_Tensor": _Tensor,
        "torch": torch,
    }
    exec(compile(source, "<hndl optimized graph>", "exec"), namespace)
    return type(
        "OptimizedGraph",
        (_OptimizedExecutor,),
        {
            "forward": namespace["forward"],
            "_forward_fast": namespace["_forward_fast"],
            "__module__": __name__,
        },
    )


def _bind_shared_caches_on_model(model: nn.Module, pool: _SharedTablePool) -> None:
    """Share derived table caches across matching leaf modules (allocated outside inference_mode)."""
    shared_rope = pool._rope
    shared_causal = pool._causal
    shared_mask = pool._mask
    shared_win2d: dict[Any, Any] = {}
    shared_bsa: dict[Any, Any] = {}
    shared_sin_by_sig: dict[tuple[int, int, float], dict[Any, Any]] = {}
    shared_mesa: dict[Any, Any] = {}

    for mod in model.modules():
        if isinstance(mod, Attention):
            mod._rope_cache = shared_rope
            mod._causal_cache = shared_causal
            mod._mask_cache = shared_mask
            mod._win2d_cache = shared_win2d
        elif isinstance(mod, SDPA):
            mod._causal_cache = shared_causal
            mod._mask_cache = shared_mask
        elif isinstance(mod, RoPE) and mod.mode == "axial":
            mod._cache = shared_rope
        elif isinstance(mod, LatentAttention) and hasattr(mod, "_cache"):
            mod._cache = shared_rope
        elif isinstance(mod, BlockSparseAttention):
            mod._mask_cache = shared_bsa
        elif isinstance(mod, SinusoidalEmbed):
            # SinusoidalEmbed._freq_cache only keys on (device, calc_dtype),
            # so share only across instances with identical frequency schedules.
            sig = (int(mod.features), int(mod.D_in), float(mod.max_period))
            mod._freq_cache = shared_sin_by_sig.setdefault(sig, {})
        elif isinstance(mod, MesaScan):
            mod._strict_tril_cache = shared_mesa


def _bind_live_steps(
    graph: _OptGraph,
    model: nn.Module,
    pool: _SharedTablePool,
    *,
    share_leaf_caches: bool,
) -> tuple[tuple[Any, ...], tuple[Any, ...], dict[str, int]]:
    """Bind each IR ``_OptStep`` and ``_HoistedTableSpec`` to live runtime callables."""
    if share_leaf_caches:
        _bind_shared_caches_on_model(model, pool)

    hoisters: list[Any] = []
    table_index: dict[str, int] = {}
    for hspec in graph.hoisted_tables:
        if hspec.kind == "rope":
            rdim, theta, scaling, scale, sp, gs, ad, pos = hspec.key
            table_index[hspec.table_id] = len(hoisters)
            hoisters.append(
                _RopeTableHoister(
                    pool,
                    rotary_dim=rdim,
                    theta=theta,
                    rope_scaling=scaling,
                    rope_scale=scale,
                    spatial_shape=sp,
                    grid_shape=gs,
                    axes_dims=ad,
                    positions=pos,
                )
            )

    steps_callables: list[Any] = []
    for step in graph.steps:
        kind = step.kind
        if kind == "node":
            assert step.node is not None
            obj = model.nodes[f"n_{step.node.id}"]
        elif kind == "horizontal_linear":
            mods = tuple(model.nodes[f"n_{nid}"] for nid in step.spec["node_ids"])
            obj = _HorizontalLinearStep(
                mods,
                has_bias=bool(step.spec["has_bias"]),
                equalized=bool(step.spec["equalized"]),
            )
        elif kind == "horizontal_linear_swiglu":
            lin_mods = tuple(model.nodes[f"n_{nid}"] for nid in step.spec["linear_node_ids"])
            swi_mods = tuple(model.nodes[f"n_{nid}"] for nid in step.spec["swiglu_node_ids"])
            obj = _HorizontalLinearSwiGLUStep(lin_mods, swi_mods, has_bias=bool(step.spec["has_bias"]))
        elif kind == "fused_swiglu":
            obj = _FusedSwiGLUStep(model.nodes[f"n_{step.spec['node_id']}"])
        elif kind == "fused_attention":
            obj = _FusedAttentionStep(
                model.nodes[f"n_{step.spec['node_id']}"],
                uses_hoisted_rope=bool(step.spec.get("uses_hoisted_rope", False)),
            )
        elif kind == "horizontal_adaln_mod":
            mods = tuple(model.nodes[f"n_{nid}"] for nid in step.spec["node_ids"])
            obj = _HorizontalAdaLNModStep(mods)
        elif kind == "adaln_apply":
            obj = _AdaLNApplyStep(
                model.nodes[f"n_{step.spec['node_id']}"],
                expand_gate=bool(step.spec.get("expand_gate", True)),
            )
        elif kind == "vectorized_chunk":
            chunk_mod = model.nodes[f"n_{step.spec['chunk_node_id']}"]
            concat_mod = model.nodes[f"n_{step.spec['concat_node_id']}"]
            live_stages = []
            orig_mods: list[nn.Module] = [chunk_mod]
            for st in step.spec["stages"]:
                st_live = dict(st)
                if st["kind"] == "partial_rope":
                    sp_mods = tuple(model.nodes[f"n_{nid}"] for nid in st["split_node_ids"])
                    rp_mods = tuple(model.nodes[f"n_{nid}"] for nid in st["rope_node_ids"])
                    ct_mods = tuple(model.nodes[f"n_{nid}"] for nid in st["concat_node_ids"])
                    st_live["split_modules"] = sp_mods
                    st_live["rope_modules"] = rp_mods
                    st_live["concat_modules"] = ct_mods
                    st_live["rep_rope_module"] = rp_mods[0]
                    orig_mods.extend(sp_mods)
                    orig_mods.extend(rp_mods)
                    orig_mods.extend(ct_mods)
                else:
                    s_mods = tuple(model.nodes[f"n_{nid}"] for nid in st["node_ids"])
                    st_live["modules"] = s_mods
                    st_live["rep_module"] = s_mods[0]
                    orig_mods.extend(s_mods)
                live_stages.append(st_live)
            orig_mods.append(concat_mod)
            obj = _VectorizedChunkStep(
                num_chunks=int(step.spec["num_chunks"]),
                in_chunk_dim=int(step.spec["in_chunk_dim"]),
                stages=tuple(live_stages),
                chunk_module=chunk_mod,
                concat_module=concat_mod,
                all_original_modules=tuple(orig_mods),
                table_pool=pool if share_leaf_caches else None,
            )
        elif kind == "fused_residual_norm":
            obj = _FusedResidualNormStep(
                model.nodes[f"n_{step.spec['add_node_id']}"],
                model.nodes[f"n_{step.spec['norm_node_id']}"],
                norm_kind=str(step.spec["norm_kind"]),
                return_residual=bool(step.spec["return_residual"]),
            )
        elif kind == "fused_gated_residual":
            obj = _FusedGatedResidualStep(
                model.nodes[f"n_{step.spec['mul_node_id']}"],
                model.nodes[f"n_{step.spec['add_node_id']}"],
                res_first_in_add=bool(step.spec["res_first_in_add"]),
                unexpanded_gate_operand=step.spec.get("unexpanded_gate_operand"),
            )
        elif kind == "fused_gated_residual_adaln":
            obj = _FusedGatedResidualAdaLNStep(
                model.nodes[f"n_{step.spec['mul_node_id']}"],
                model.nodes[f"n_{step.spec['add_node_id']}"],
                model.nodes[f"n_{step.spec['adaln_node_id']}"],
                res_first_in_add=bool(step.spec["res_first_in_add"]),
                return_residual=bool(step.spec["return_residual"]),
                precomputed_params=bool(step.spec["precomputed_params"]),
                expand_gate=bool(step.spec["expand_gate"]),
                unexpanded_gate_operand=step.spec.get("unexpanded_gate_operand"),
            )
        else:
            raise HNDLError("E_INTERNAL", f"Unsupported optimized step kind {kind!r}")
        step.callable_obj = obj
        steps_callables.append(obj)

    return tuple(steps_callables), tuple(hoisters), table_index


def _emit_optimized_forward(
    graph: _OptGraph,
    table_index: dict[str, int],
    *,
    fn_name: str,
    direct: bool,
) -> str:
    refs: dict[str, str] = {f"input:{name}": f"i{idx}" for idx, name in enumerate(graph.input_names)}
    arguments = ", ".join(refs.values())
    lines = [f"def {fn_name}(self, {arguments}):"]
    step_count = len(graph.steps)
    if step_count == 1:
        lines.append("    s0, = self._steps")
    elif step_count > 1:
        lines.append("    " + ", ".join(f"s{i}" for i in range(step_count)) + " = self._steps")

    hoister_count = len(table_index)
    if hoister_count == 1:
        lines.append("    h0, = self._hoisters")
    elif hoister_count > 1:
        lines.append("    " + ", ".join(f"h{i}" for i in range(hoister_count)) + " = self._hoisters")

    output_ref_set = set(graph.output_refs.values())
    last_use: dict[str, int] = {}
    table_first_use: dict[str, int] = {}
    table_last_use: dict[str, int] = {}
    for idx, step in enumerate(graph.steps):
        for ref in step.inputs:
            last_use[ref] = idx
        for tid in step.table_deps:
            if tid not in table_first_use:
                table_first_use[tid] = idx
            table_last_use[tid] = idx

    table_specs = {h.table_id: h for h in graph.hoisted_tables}
    table_vars: dict[str, str] = {}

    for idx, step in enumerate(graph.steps):
        # Emit any hoisted tables whose first use is this step.
        for tid in step.table_deps:
            if tid not in table_vars and table_first_use.get(tid) == idx:
                h_idx = table_index[tid]
                tvar = f"t{h_idx}"
                table_vars[tid] = tvar
                dtype_ref = table_specs[tid].first_dtype_ref
                ref_var = refs[dtype_ref] if (dtype_ref is not None and dtype_ref in refs) else refs[step.inputs[0]]
                lines.append(f"    {tvar} = h{h_idx}({ref_var})")

        bound = [refs[r] for r in step.inputs]
        for tid in step.table_deps:
            bound.append(table_vars[tid])

        svar = f"s{idx}"
        obj = step.callable_obj
        is_fused_helper = not isinstance(obj, nn.Module)

        if is_fused_helper:
            callee = f"{svar}._fast" if direct else svar
            call = f"{callee}({', '.join(bound)})"
        else:
            assert step.node is not None
            callee = f"{svar}.forward" if direct else svar
            call = f"{callee}({', '.join(bound)})"
            if step.node.id in graph.checkpoint_nodes:
                cp_args = (", " + ", ".join(bound)) if bound else ""
                call = (
                    f"(_checkpoint({svar}{cp_args}) "
                    f"if self.training and torch.is_grad_enabled() else {call})"
                )

        variables: list[str] = []
        for out_idx, out_ref in enumerate(step.outputs):
            var = f"v{idx}_{out_idx}"
            refs[out_ref] = var
            variables.append(var)

        if len(variables) == 1:
            v = variables[0]
            lines.append(f"    {v} = {call}")
            if not is_fused_helper:
                assert step.node is not None
                guaranteed_tensor = (
                    direct
                    and type(obj) in _BUILTIN_TENSOR_MODULES
                    and "forward" not in obj.__dict__
                )
                if not guaranteed_tensor:
                    lines.append(f"    if type({v}) is not _Tensor:")
                    lines.append(f"        {v} = _one({v}, {step.node.outputs[0]!r})")
        else:
            if is_fused_helper:
                lines.append(f"    {', '.join(variables)} = {call}")
            else:
                assert step.node is not None
                lines.append(f"    {', '.join(variables)} = _many({call}, {tuple(step.node.outputs)!r})")

        dead_vars: list[str] = []
        for ref in step.inputs:
            if last_use.get(ref) == idx and ref not in output_ref_set and not ref.startswith("input:"):
                dead_vars.append(refs[ref])
        for out_ref in step.outputs:
            if out_ref not in last_use and out_ref not in output_ref_set:
                dead_vars.append(refs[out_ref])
        for tid in step.table_deps:
            if table_last_use.get(tid) == idx:
                dead_vars.append(table_vars[tid])
        if dead_vars:
            # Preserve deterministic order without duplicates.
            unique_dead = list(dict.fromkeys(dead_vars))
            lines.append("    del " + ", ".join(unique_dead))

    outputs = [(name, refs[graph.output_refs[name]]) for name in graph.output_names]
    if len(outputs) == 1:
        lines.append(f"    return {outputs[0][1]}")
    else:
        lines.append("    return {" + ", ".join(f"{name!r}: {val}" for name, val in outputs) + "}")
    return "\n".join(lines) + "\n"


def build_optimized_executor(
    model: nn.Module,
    *,
    passes: Sequence[str | OptimizationPass] | None = None,
    horizontal_linear: bool = True,
    vectorize_chunks: bool = True,
    hoist_tables: bool = True,
    algebraic_simplification: bool = True,
    cross_node_fusion: bool = True,
    fuse_residual_norm: bool = True,
    fuse_adaln_residual: bool = True,
    fuse_intra_projections: bool = True,
    fuse_adaln_conditioning: bool = True,
) -> tuple[OptimizationReport, _OptimizedExecutor]:
    """Run the IR Pass Manager on ``model`` and build a live straight-line ``_OptimizedExecutor``."""
    pm = _make_pass_manager(
        passes=passes,
        horizontal_linear=horizontal_linear,
        vectorize_chunks=vectorize_chunks,
        hoist_tables=hoist_tables,
        algebraic_simplification=algebraic_simplification,
        cross_node_fusion=cross_node_fusion,
        fuse_residual_norm=fuse_residual_norm,
        fuse_adaln_residual=fuse_adaln_residual,
        fuse_intra_projections=fuse_intra_projections,
        fuse_adaln_conditioning=fuse_adaln_conditioning,
    )

    # Collect static subgraph reports for structured ops (loop/moe_block/route_block/etc.).
    subgraphs: dict[str, OptimizationReport] = {}
    for node in model.plan.nodes:
        if node.body is not None:
            subgraphs[node.id] = analyze_plan(
                node.body,
                passes=passes,
                horizontal_linear=horizontal_linear,
                vectorize_chunks=vectorize_chunks,
                hoist_tables=hoist_tables,
                algebraic_simplification=algebraic_simplification,
                cross_node_fusion=cross_node_fusion,
                fuse_residual_norm=fuse_residual_norm,
                fuse_adaln_residual=fuse_adaln_residual,
                fuse_intra_projections=fuse_intra_projections,
                fuse_adaln_conditioning=fuse_adaln_conditioning,
            )
        if node.branches is not None:
            for idx, br in enumerate(node.branches):
                subgraphs[f"{node.id}.branches.{idx}"] = analyze_plan(
                    br,
                    passes=passes,
                    horizontal_linear=horizontal_linear,
                    vectorize_chunks=vectorize_chunks,
                    hoist_tables=hoist_tables,
                    algebraic_simplification=algebraic_simplification,
                    cross_node_fusion=cross_node_fusion,
                    fuse_residual_norm=fuse_residual_norm,
                    fuse_adaln_residual=fuse_adaln_residual,
                    fuse_intra_projections=fuse_intra_projections,
                    fuse_adaln_conditioning=fuse_adaln_conditioning,
                )

    opt_graph = _OptGraph(model.plan, model=model, checkpoint_nodes=model.checkpoint_nodes)
    report = pm.run(opt_graph, subgraphs=subgraphs)

    pool = _SharedTablePool()
    hoist_enabled = any(isinstance(p, DerivedTableHoistingPass) for p in pm.passes)
    steps_callables, hoisters, table_index = _bind_live_steps(
        opt_graph, model, pool, share_leaf_caches=hoist_enabled
    )

    checked_src = _emit_optimized_forward(opt_graph, table_index, fn_name="forward", direct=False)
    fast_src = _emit_optimized_forward(opt_graph, table_index, fn_name="_forward_fast", direct=True)
    source = checked_src + "\n" + fast_src

    all_layers = tuple(model.nodes.values())
    all_hook_dicts = _collect_hook_dicts(all_layers, recurse=True)
    eliminated_mods = tuple(
        model.nodes[f"n_{nid}"]
        for nid in dict.fromkeys(opt_graph.eliminated_node_ids)
        if f"n_{nid}" in model.nodes
    )
    eliminated_hook_dicts = _collect_hook_dicts(eliminated_mods, recurse=True) if eliminated_mods else ()

    can_direct = True
    for st in opt_graph.steps:
        if st.kind == "node":
            layer = st.callable_obj
            if (
                type(layer).__call__ is not nn.Module.__call__
                or "__call__" in layer.__dict__
                or getattr(layer, "_compiled_call_impl", None) is not None
            ):
                can_direct = False
                break

    exec_cls = _optimized_executor_class(source)
    executor = exec_cls(
        model.nodes,
        steps_callables,
        hoisters,
        pool,
        all_hook_dicts,
        eliminated_hook_dicts,
        can_direct,
        model.training,
        checked_src,
    )
    return report, executor


# ---------------------------------------------------------------------------
# OptimizedNetwork wrapper
# ---------------------------------------------------------------------------


class OptimizedNetwork(nn.Module):
    """Training-safe IR-optimized executor sharing a graph's live parameters and ``state_dict``.

    Created by :func:`optimize` or :meth:`GraphModule.optimize`. Preserves every
    original :class:`torch.nn.Parameter` object, checkpoint key, weight tie,
    PyTorch hook, autograd graph, and ``torch.compile(fullgraph=True)`` support.
    """

    def __setattr__(self, name: str, value: Any) -> None:
        if name in {"source", "nodes"} and hasattr(self, name):
            raise TypeError("HNDL architecture is fixed; mutate and rebind the source graph")
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if name in {"source", "nodes"}:
            raise TypeError("HNDL architecture is fixed; mutate and rebind the source graph")
        super().__delattr__(name)

    def __init__(
        self,
        model: nn.Module,
        *,
        passes: Sequence[str | OptimizationPass] | None = None,
        horizontal_linear: bool = True,
        vectorize_chunks: bool = True,
        hoist_tables: bool = True,
        algebraic_simplification: bool = True,
        cross_node_fusion: bool = True,
        fuse_residual_norm: bool = True,
        fuse_adaln_residual: bool = True,
        fuse_intra_projections: bool = True,
        fuse_adaln_conditioning: bool = True,
    ) -> None:
        from . import torch as _runtime

        super().__init__()
        self._options = {
            "passes": tuple(passes) if passes is not None else None,
            "horizontal_linear": bool(horizontal_linear),
            "vectorize_chunks": bool(vectorize_chunks),
            "hoist_tables": bool(hoist_tables),
            "algebraic_simplification": bool(algebraic_simplification),
            "cross_node_fusion": bool(cross_node_fusion),
            "fuse_residual_norm": bool(fuse_residual_norm),
            "fuse_adaln_residual": bool(fuse_adaln_residual),
            "fuse_intra_projections": bool(fuse_intra_projections),
            "fuse_adaln_conditioning": bool(fuse_adaln_conditioning),
        }
        object.__setattr__(self, "source", model)
        self.nodes = model.nodes
        self._parameters = model._parameters
        self._buffers = model._buffers
        self.training = model.training
        self._always_single = isinstance(model, _runtime.Network) and model._single_output
        self._single_input = len(model._input_names) == 1
        self._source_single_output = model._single_output
        self._validated: OrderedDict[Any, bool] = OrderedDict()
        self._validated_keys: frozenset[Any] = frozenset()
        self._last_fast: tuple[Any, ...] | None = None
        self._lock = threading.RLock()
        self._refresh()
        model._prepared_dependents.add(self)

    def _refresh(self) -> None:
        from . import torch as _runtime

        with self._lock:
            self.clear_cache()
            self.training = self.source.training
            self.source._verify_state("build")
            report, executor = build_optimized_executor(self.source, **self._options)
            object.__setattr__(self, "_report", report)
            object.__setattr__(self, "_exec_module", executor)
            self._epoch = getattr(self.source, "_preparation_epoch", 0)
            self._generation = _runtime._watch_generation

    def clear_cache(self) -> None:
        with self._lock:
            self._validated.clear()
            self._validated_keys = frozenset()
            self._last_fast = None
            exec_mod = self.__dict__.get("_exec_module")
            if exec_mod is not None:
                exec_mod.clear_step_caches()

    @property
    def report(self) -> OptimizationReport:
        return self._report

    @property
    def plan_report(self) -> OptimizationReport:
        return self._report

    @property
    def passes_applied(self) -> tuple[str, ...]:
        return self._report.passes_applied

    @property
    def source_code(self) -> str:
        return self._exec_module.source_code

    @property
    def plan(self) -> ResolvedPlan:
        return self.source.plan

    def rebind_state(self) -> None:
        self.source.rebind_state()

    def load_state_dict(self, *args: Any, **kwargs: Any):
        result = super().load_state_dict(*args, **kwargs)
        self._refresh()
        return result

    def __getitem__(self, index: Any) -> nn.Module:
        return self.source[index]

    def param_groups(self, weight_decay: float = 0.01):
        return self.source.param_groups(weight_decay)

    def named_parameter_roles(self):
        return self.source.named_parameter_roles()

    def _apply(self, fn, recurse: bool = True):
        self.clear_cache()
        self.source._apply(fn, recurse=recurse)
        return self

    def train(self, mode: bool = True):
        if not isinstance(mode, bool):
            raise ValueError("training mode is expected to be boolean")
        if self.training != mode:
            self.clear_cache()
        self.training = mode
        self.source.train(mode)
        exec_mod = self.__dict__.get("_exec_module")
        if exec_mod is not None:
            exec_mod.training = mode
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> OptimizedNetwork:
        cloned = type(self)(copy.deepcopy(self.source, memo), **self._options)
        memo[id(self)] = cloned
        for name, value in self.__dict__.items():
            if "hook" in name:
                cloned.__dict__[name] = copy.deepcopy(value, memo)
        return cloned

    def __copy__(self) -> OptimizedNetwork:
        return type(self)(self.source, **self._options)

    def _validate_inputs(self, inputs: tuple[torch.Tensor, ...], *, compiling: bool = False) -> None:
        source = self.source
        leading = inputs[0]
        batch = leading.shape[0] if isinstance(leading, torch.Tensor) and leading.ndim else None
        if compiling:
            compiled = source._trace_program
            check = source._check_traced
        else:
            compiled = source._compiled
            if batch != compiled[0] or source._runtime_dtype is not compiled[1]:
                compiled = source._resolve_shapes(batch, cache=True)
            check = source._check
        _, _, input_program, _, _ = compiled
        for (_, _, expected, dtype, port), value in zip(input_program, inputs):
            check(value, expected, dtype, port, batch)

    def _make_fast_entry(self, generation: int, single_tensor: torch.Tensor) -> tuple[Any, ...] | None:
        exec_mod = self._exec_module
        if not (self._single_input and exec_mod._can_direct_forward):
            return None
        source = self.source
        same, copies, views, store_lens, tensor_ids, _ = source._stores
        all_hooks = (
            source._forward_hooks,
            source._forward_pre_hooks,
            source._backward_hooks,
            source._backward_pre_hooks,
            *exec_mod._hook_dicts,
        )
        return (
            source,
            self._epoch,
            generation,
            source.training,
            single_tensor.shape,
            single_tensor.dtype,
            single_tensor.device,
            exec_mod._forward_fast,
            all_hooks,
            same,
            copies,
            views,
            store_lens,
            tensor_ids,
        )

    def _record_validated(self, key: Any, single_tensor: torch.Tensor | None = None) -> None:
        from . import torch as _runtime

        with self._lock:
            if (
                self._epoch == self.source._preparation_epoch
                and self._generation == _runtime._watch_generation
            ):
                self._validated[key] = True
                if len(self._validated) > 64:
                    self._validated.popitem(last=False)
                self._validated_keys = frozenset(self._validated)
                if single_tensor is not None and not _runtime._autocast_enabled():
                    self._last_fast = self._make_fast_entry(self._generation, single_tensor)

    def forward(
        self,
        *args: torch.Tensor,
        cache: Any = None,
        loop_steps: int | Mapping[str, int] | None = None,
        loop_trace: dict[str, Any] | None = None,
        **named: torch.Tensor,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        from . import torch as _runtime

        # Ultra-fast path for repeated single-tensor calls (no hooks, unchanged state).
        last = self._last_fast
        if (
            last is not None
            and cache is None
            and loop_steps is None
            and loop_trace is None
            and not named
            and len(args) == 1
        ):
            x = args[0]
            (
                source,
                epoch,
                generation,
                training,
                shape,
                dtype,
                device,
                fast_fn,
                all_hooks,
                same,
                copies,
                views,
                store_lens,
                tensor_ids,
            ) = last
            try:
                fast_ok = (
                    type(x) is _Tensor
                    and x.shape == shape
                    and x.dtype is dtype
                    and x.device == device
                    and epoch == source._preparation_epoch
                    and generation == _runtime._watch_generation
                    and training == source.training
                    and not _runtime._autocast_enabled()
                    and not _runtime._is_compiling()
                    and not _get_tracing_state()
                    and not any(all_hooks)
                    and same == copies
                    and tuple(map(len, views)) == store_lens
                    and tuple(map(id, _runtime._chain(views))) == tensor_ids
                )
            except Exception:
                fast_ok = False
            if fast_ok:
                result = fast_fn(x)
                if _runtime._watch_generation != generation:
                    new_gen = _runtime._watch_generation
                    source._verify_state("forward")
                    source._state_checked(new_gen)
                    self._refresh()
                return result if self._always_single else self._format(result, args, named)

        # Root hooks on source or hooks on eliminated algebraic nodes delegate to source so every hook fires.
        if (
            self.source._forward_hooks
            or self.source._forward_pre_hooks
            or self.source._backward_hooks
            or self.source._backward_pre_hooks
            or any(self._exec_module._eliminated_hook_dicts)
        ):
            return self.source(*args, cache=cache, loop_steps=loop_steps, loop_trace=loop_trace, **named)

        if cache is not None and "cache" in self.source._input_set:
            cache = self.source._bind_cache_port(args, named, cache)
        if loop_steps is not None and isinstance(loop_steps, torch.Tensor) and "loop_steps" in self.source._input_set:
            named["loop_steps"] = loop_steps
            loop_steps = None
        if loop_trace is not None and isinstance(loop_trace, torch.Tensor) and "loop_trace" in self.source._input_set:
            named["loop_trace"] = loop_trace
            loop_trace = None
        if loop_trace is not None and not isinstance(loop_trace, dict):
            raise HNDLError("E_ARGUMENT", f"loop_trace must be a dict, got {type(loop_trace).__name__}")

        if cache is not None:
            if _runtime._is_compiling():
                raise HNDLError("E_UNSUPPORTED", "Compile the optimized executor without a stateful cache")
            return self.source(*args, cache=cache, loop_steps=loop_steps, loop_trace=loop_trace, **named)

        inputs = self.source._bind(args, named)
        has_loop_override = loop_steps is not None or loop_trace is not None
        resolved_steps = (
            self.source._resolve_loop_steps(loop_steps) if (has_loop_override or self.source._loop_nodes) else {}
        )
        loop_tok = (
            _runtime._push_loop_runtime(self.source._loop_runtime(resolved_steps, loop_trace))
            if has_loop_override
            else None
        )
        try:
            if _runtime._is_compiling():
                if self._epoch != self.source._preparation_epoch:
                    raise HNDLError(
                        "E_RUNTIME",
                        "optimized executor changed; call source.rebind_state() before compiled execution",
                    )
                self._validate_inputs(inputs, compiling=True)
                result = self._exec_module.forward(*inputs)
                return self._format(result, args, named, compiling=True)

            if (
                self._epoch != self.source._preparation_epoch
                or self._generation != _runtime._watch_generation
                or self.source._stores_changed()
            ):
                self._refresh()

            generation = self._generation
            key = self.source._signature(inputs)
            if key is None or key not in self._validated_keys:
                self._validate_inputs(inputs, compiling=False)
                exec_mod = self._exec_module
                if exec_mod._can_direct_forward and not any(exec_mod._hook_dicts) and not _get_tracing_state():
                    result = exec_mod._forward_fast(*inputs)
                else:
                    result = exec_mod.forward(*inputs)
                if _runtime._watch_generation != generation:
                    new_gen = _runtime._watch_generation
                    self.source._verify_state("forward")
                    self.source._state_checked(new_gen)
                    self._refresh()
                elif key is not None:
                    single_tensor = (
                        inputs[0]
                        if (not has_loop_override and self._single_input and type(inputs[0]) is _Tensor)
                        else None
                    )
                    self._record_validated(key, single_tensor)
            else:
                exec_mod = self._exec_module
                if exec_mod._can_direct_forward and not any(exec_mod._hook_dicts) and not _get_tracing_state():
                    result = exec_mod._forward_fast(*inputs)
                else:
                    result = exec_mod.forward(*inputs)
                if _runtime._watch_generation != generation:
                    new_gen = _runtime._watch_generation
                    self.source._verify_state("forward")
                    self.source._state_checked(new_gen)
                    self._refresh()
                elif (
                    not has_loop_override
                    and self._single_input
                    and not _runtime._autocast_enabled()
                    and type(inputs[0]) is _Tensor
                ):
                    self._last_fast = self._make_fast_entry(generation, inputs[0])

            return result if self._always_single else self._format(result, args, named)
        finally:
            if loop_tok is not None:
                _runtime._pop_loop_runtime(loop_tok)

    def _format(self, result: Any, args: tuple[Any, ...], named: Mapping[str, Any], compiling: bool = False):
        from . import torch as _runtime

        if self._source_single_output:
            if self._always_single or (args and not named):
                return result
            result = {next(iter(self.source.plan.outputs)): result}
        return result if compiling else _runtime.OutputDict(result)

    def extra_repr(self) -> str:
        r = self._report
        return (
            f"nodes={r.original_node_count}->{r.optimized_node_count}, "
            f"fusions={len(r.fusions)}, hoisted_tables={r.hoisted_tables}"
        )


def optimize(
    model: nn.Module,
    *,
    passes: Sequence[str | OptimizationPass] | None = None,
    horizontal_linear: bool = True,
    vectorize_chunks: bool = True,
    hoist_tables: bool = True,
    algebraic_simplification: bool = True,
    cross_node_fusion: bool = True,
    fuse_residual_norm: bool = True,
    fuse_adaln_residual: bool = True,
    fuse_intra_projections: bool = True,
    fuse_adaln_conditioning: bool = True,
) -> OptimizedNetwork:
    """Optimize a built HNDL ``GraphModule`` / ``Network`` using ``ResolvedPlan`` IR passes.

    Returns an :class:`OptimizedNetwork` that shares ``model``'s live parameters,
    ``state_dict`` keys, weight ties, and optimizer state, and exposes an
    inspectable :attr:`OptimizedNetwork.report` (:class:`OptimizationReport`).
    """
    from .prepared import PreparedNetwork
    from .torch import GraphModule

    if isinstance(model, (PreparedNetwork, OptimizedNetwork)):
        source = model.source
    else:
        source = model
    if not isinstance(source, GraphModule):
        raise HNDLError(
            "E_ARGUMENT",
            f"optimize expects a built HNDL GraphModule, Network, or PreparedNetwork, got {type(model).__name__}",
        )
    return OptimizedNetwork(
        source,
        passes=passes,
        horizontal_linear=horizontal_linear,
        vectorize_chunks=vectorize_chunks,
        hoist_tables=hoist_tables,
        algebraic_simplification=algebraic_simplification,
        cross_node_fusion=cross_node_fusion,
        fuse_residual_norm=fuse_residual_norm,
        fuse_adaln_residual=fuse_adaln_residual,
        fuse_intra_projections=fuse_intra_projections,
        fuse_adaln_conditioning=fuse_adaln_conditioning,
    )


import sys as _sys  # noqa: E402
import types as _types  # noqa: E402


class _CallableOptimizeModule(_types.ModuleType):
    """Allow both ``import hndl; hndl.optimize(model)`` and ``from hndl.optimize import optimize``."""

    def __call__(self, model: nn.Module, **kwargs: Any) -> OptimizedNetwork:
        return optimize(model, **kwargs)


_sys.modules[__name__].__class__ = _CallableOptimizeModule

