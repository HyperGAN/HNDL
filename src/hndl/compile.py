"""Direct FX lowering and regional block compilation for HNDL PyTorch graphs.

Lowers a built :class:`hndl.torch.GraphModule` directly from its static
:class:`hndl.types.ResolvedPlan` into a straight-line ``torch.fx.GraphModule``
(bypassing per-node Python validation overhead inside compiled graphs) and
optionally detects structurally isomorphic repeated blocks (e.g. unrolled
``for _ in range(N):`` layers and ``loop(...)`` bodies) so each unique block
structure is compiled once and reused across all instances in O(1) compile time.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
import copy
from dataclasses import dataclass
import hashlib
import json
import keyword
import operator
import threading
import time
import warnings
from typing import Any

import torch
from torch import nn
import torch.fx as fx

from .errors import HNDLError
from .inference import _kv_reuse_scope, _suspend_kv_reuse
from . import torch as _runtime
from .types import (
    FLOW_BLOCK_OP,
    GRAD_BLOCK_OP,
    JVP_BLOCK_OP,
    LOOP_OP,
    MOE_BLOCK_OP,
    ROUTE_BLOCK_OP,
    TTT_BLOCK_OP,
)

__all__ = [
    "COMPILE_MODES",
    "CompileStats",
    "CompiledNetwork",
    "RegionInfo",
    "detect_regions",
    "lower_to_fx",
]

COMPILE_MODES: tuple[str, ...] = (
    "default",
    "reduce-overhead",
    "max-autotune-no-cudagraphs",
    "max-autotune",
)

_Tensor = torch.Tensor

_BUILTIN_SINGLE_TENSOR_MODULES = frozenset({
    nn.Linear, nn.ReLU, nn.GELU, nn.SiLU, nn.Sigmoid, nn.Tanh, nn.ELU,
    nn.LeakyReLU, nn.Hardswish, nn.Mish, nn.Softplus, nn.Identity,
    nn.Dropout, nn.LayerNorm, nn.RMSNorm, nn.BatchNorm1d, nn.BatchNorm2d,
    nn.GroupNorm, nn.Embedding, nn.Conv1d, nn.Conv2d, nn.Conv3d,
    nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d,
    nn.Flatten, nn.Softmax,
})

# Single-node composite HNDL operators heavy enough to merit their own regional
# template even when a repeated block consists of L == 1 HNDL node.
_HEAVY_SINGLE_NODE_OPS = frozenset({
    "transformer_block",
    "resblock",
    "attention",
    "cross_attention",
    "latent_attention",
    "block_sparse_attention",
    "ark_attention",
    "linear_attention",
    "gated_delta_attention",
    "mamba2",
    "mamba3",
    "delta_scan",
    "log_linear_scan",
    "mesa_scan",
    "moe",
    "product_key_experts",
    "swiglu",
    "geglu",
    "feed_forward",
    "adaln_zero",
    "convnext_block",
    "moe_block",
    "route_block",
    "flow_block",
})

# Higher-order AD / vmap constructs that keep their live module outside shared
# functional_call templates so custom autograd / forward_ad / vmap scopes stay intact.
_NON_REGIONAL_OPS = frozenset({
    TTT_BLOCK_OP,
    GRAD_BLOCK_OP,
    JVP_BLOCK_OP,
})

# Derived non-parameter lookup caches cleared on meta templates.
_DERIVED_CACHE_ATTRS = (
    "_rope_cache",
    "_mask_cache",
    "_causal_cache",
    "_win2d_cache",
    "_strict_tril_cache",
    "_cache",
    "_freq_cache",
    "_hndl_attention_masks",
    "_hndl_attention_failures",
)

# Non-registered packed / absorbed / backend cache attributes popped on meta templates
# so zero live device tensors are ever retained on a cloned regional template.
_TEMPLATE_STRIP_ATTRS = (
    "_hndl_packed_layouts",
    "_hndl_project_cache",
    "_hndl_packing_blocked",
    "_hndl_packing_shared",
    "_hndl_packing_owner",
    "_hndl_packing_module_id",
    "_hndl_attention_softcap",
    "_absorbed_W_uk",
    "_absorbed_W_o",
    "_absorbed_W_o_flat",
)

# Mutable runtime configuration attributes (set via configure_* / absorb_weights /
# prepare_attention / etc.) that alter forward math or dispatch semantics.
_RUNTIME_CONFIG_ATTRS: tuple[str, ...] = (
    "_dispatch",
    "_max_padding_bytes",
    "_window_2d_mode",
    "_routing_mode",
    "_routing_ratio",
    "_routing_period",
    "cg_steps",
    "_skip_bounds_check",
    "_weight_absorption",
    "_hndl_flex_attention",
    "_hndl_attention_backend",
    "_hndl_attention_requested",
    "_hndl_grouped_mm",
    "_hndl_kernel_requested",
    "_hndl_kernel_ops",
)

_ATTENTION_BACKEND_CLASS_NAMES = frozenset({
    "Attention",
    "SDPA",
    "CrossAttention",
    "BlockSparseAttention",
})

_KERNEL_DISPATCH_CLASS_NAMES = frozenset({
    "RMSNorm",
    "LayerNorm",
    "SwiGLU",
    "RoPE",
    "Softmax",
    "Attention",
    "SDPA",
    "Mamba2",
    "Mamba3",
    "DeltaScan",
    "GatedDeltaAttention",
    "LinearAttention",
    "MixtureOfExperts",
    "MoEBlockModule",
})

_MAX_REGION_LENGTH = 64
_MAX_VALIDATED_SIGNATURES = 64


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RegionInfo:
    """Metadata describing one structurally isomorphic repeated block family."""

    region_id: str
    signature_hash: str
    node_count: int
    instances: int
    node_ids_per_instance: tuple[tuple[str, ...], ...]
    op_sequence: tuple[str, ...]
    source: str = "graph"


@dataclass
class CompileStats:
    """Diagnostics and compilation metrics for a :class:`CompiledNetwork`."""

    mode: str
    backend: str
    regional: bool
    fullgraph: bool
    dynamic: bool | None
    total_nodes: int
    regions: tuple[RegionInfo, ...]
    unique_regions: int
    total_blocks: int
    regional_node_coverage: int
    compiled_segments: int
    cold_compile_time_s: float | None = None
    compile_count: int = 0
    graph_breaks: int = 0
    fallback_count: int = 0
    fallback_reasons: tuple[str, ...] = ()
    effective_fullgraph: bool = True
    eager_fallback: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "backend": self.backend,
            "regional": self.regional,
            "fullgraph": self.fullgraph,
            "dynamic": self.dynamic,
            "total_nodes": self.total_nodes,
            "unique_regions": self.unique_regions,
            "total_blocks": self.total_blocks,
            "regional_node_coverage": self.regional_node_coverage,
            "compiled_segments": self.compiled_segments,
            "cold_compile_time_s": self.cold_compile_time_s,
            "compile_count": self.compile_count,
            "graph_breaks": self.graph_breaks,
            "fallback_count": self.fallback_count,
            "fallback_reasons": list(self.fallback_reasons),
            "effective_fullgraph": self.effective_fullgraph,
            "eager_fallback": self.eager_fallback,
            "regions": [
                {
                    "region_id": r.region_id,
                    "signature_hash": r.signature_hash,
                    "node_count": r.node_count,
                    "instances": r.instances,
                    "op_sequence": list(r.op_sequence),
                    "source": r.source,
                }
                for r in self.regions
            ],
        }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _unpack_one(result: Any, port: str) -> torch.Tensor:
    if isinstance(result, _Tensor):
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


def _unpack_many(result: Any, ports: tuple[str, ...]) -> tuple[torch.Tensor, ...]:
    if isinstance(result, tuple) and len(result) == len(ports):
        return result
    if isinstance(result, list) and len(result) == len(ports):
        return tuple(result)
    if isinstance(result, dict):
        if result.keys() != set(ports):
            raise HNDLError("E_RUNTIME", f"expected exactly the output ports {ports!r}")
        return tuple(result[port] for port in ports)
    raise HNDLError("E_RUNTIME", f"expected the output ports {ports!r}")


def _valid_arg_names(names: tuple[str, ...]) -> tuple[str, ...]:
    used: set[str] = {"self"}
    result: list[str] = []
    for index, name in enumerate(names):
        if name.isidentifier() and not keyword.iskeyword(name) and name not in used:
            arg = name
        else:
            arg = f"_hndl_in_{index}"
            while arg in used:
                arg += "_"
        used.add(arg)
        result.append(arg)
    return tuple(result)


def _canonical_value(value: Any) -> Any:
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        return ("float", repr(value))
    if isinstance(value, Mapping):
        return tuple(sorted((str(k), _canonical_value(v)) for k, v in value.items()))
    if isinstance(value, (tuple, list)):
        return tuple(_canonical_value(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((_canonical_value(v) for v in value), key=repr))
    if isinstance(value, torch.dtype):
        return str(value)
    return repr(value)


def _hash_signature(sig: Any) -> str:
    payload = json.dumps(sig, default=repr, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _has_module_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
    )


def _has_hooks_recursive(module: nn.Module) -> bool:
    return any(_has_module_hooks(m) for m in module.modules())


def _hook_fingerprint(model: nn.Module) -> tuple[int, ...]:
    counts: list[int] = []
    for m in model.modules():
        counts.append(
            len(m._forward_hooks)
            + len(m._forward_pre_hooks)
            + len(m._backward_hooks)
            + len(m._backward_pre_hooks)
        )
    return tuple(counts)


def _graph_break_count() -> int:
    try:
        from torch._dynamo.utils import counters
        return int(sum(counters["graph_break"].values()))
    except Exception:
        return 0


def _dynamo_fallback_exc_types() -> tuple[type[BaseException], ...]:
    types_list: list[type[BaseException]] = []
    try:
        from torch._dynamo import exc as dynamo_exc
        for name in (
            "Unsupported",
            "UserError",
            "InternalTorchDynamoError",
            "BackendCompilerFailed",
            "FailOnRecompileLimitHit",
        ):
            cls = getattr(dynamo_exc, name, None)
            if isinstance(cls, type) and issubclass(cls, BaseException):
                types_list.append(cls)
    except Exception:
        pass
    return tuple(types_list)


def _short_error_reason(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    if len(text) > 160:
        text = text[:157] + "..."
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def _detach_template_to_meta(module: nn.Module) -> nn.Module:
    """Replace parameters and buffers in a cloned template with zero-memory meta tensors.

    This prevents Dynamo from aliasing Instance 0's live parameter/buffer objects
    onto the template during ``torch.func.functional_call``, while preserving
    Python attributes (such as ``_runtime_device``) and intra-template ties.
    Also strips packed/absorbed/derived tensor caches so zero live device tensors
    are retained on the template.
    """
    memo: dict[int, torch.Tensor] = {}
    for mod in module.modules():
        if isinstance(mod, _OptStepModule):
            step_obj = mod._step
            clear_fn = getattr(step_obj, "clear_cache", None)
            if callable(clear_fn):
                clear_fn()
            if hasattr(step_obj, "_hook_dicts"):
                step_obj._hook_dicts = ()
            if hasattr(step_obj, "_table_pool"):
                step_obj._table_pool = None
            for attr in ("chunk_module", "concat_module", "add_module", "mul_module"):
                if hasattr(step_obj, attr):
                    setattr(step_obj, attr, None)
            if type(step_obj).__name__ == "_AdaLNApplyStep":
                step_obj.module = None
            elif type(step_obj).__name__ == "_FusedGatedResidualAdaLNStep" and getattr(
                step_obj, "precomputed_params", False
            ):
                step_obj.adaln_module = None
            elif type(step_obj).__name__ == "_VectorizedChunkStep":
                cleaned_stages = []
                for st in step_obj.stages:
                    st_copy = {
                        k: v
                        for k, v in st.items()
                        if k not in ("modules", "split_modules", "rope_modules", "concat_modules")
                    }
                    cleaned_stages.append(st_copy)
                step_obj.stages = tuple(cleaned_stages)
        for attr in _DERIVED_CACHE_ATTRS:
            val = mod.__dict__.get(attr)
            if isinstance(val, dict):
                val.clear()
        for attr in _TEMPLATE_STRIP_ATTRS:
            mod.__dict__.pop(attr, None)
        if "_hndl_packing" in mod.__dict__:
            mod.__dict__["_hndl_packing"] = False
        if "_weight_absorption" in mod.__dict__:
            mod.__dict__["_weight_absorption"] = False
        for key, param in list(mod._parameters.items()):
            if param is None:
                continue
            pid = id(param)
            if pid not in memo:
                memo[pid] = nn.Parameter(
                    torch.empty(param.shape, dtype=param.dtype, device="meta"),
                    requires_grad=param.requires_grad,
                )
            mod._parameters[key] = memo[pid]
        for key, buf in list(mod._buffers.items()):
            if buf is None:
                continue
            bid = id(buf)
            if bid not in memo:
                memo[bid] = torch.empty(buf.shape, dtype=buf.dtype, device="meta")
            mod._buffers[key] = memo[bid]
    return module


def _node_runtime_config(layer: nn.Module) -> tuple[Any, ...]:
    """Capture mutable runtime configuration attributes across ``layer`` and its children."""
    entries: list[tuple[str, tuple[tuple[str, Any], ...]]] = []
    for rel_path, mod in layer.named_modules():
        d = mod.__dict__
        attrs = tuple(
            (attr, _canonical_value(d[attr]))
            for attr in _RUNTIME_CONFIG_ATTRS
            if attr in d
        )
        if attrs:
            entries.append((rel_path, attrs))
    return tuple(entries)


def _collect_watched_config_entries(
    source: _runtime.GraphModule,
) -> tuple[tuple[nn.Module, tuple[str, ...]], ...]:
    """Build a minimal list of ``(module, attrs)`` pairs to watch for post-compile config changes."""
    watched: list[tuple[nn.Module, tuple[str, ...]]] = []
    for mod in source.modules():
        d = mod.__dict__
        present = [attr for attr in _RUNTIME_CONFIG_ATTRS if attr in d]
        if type(mod).__name__ in _ATTENTION_BACKEND_CLASS_NAMES:
            for attr in ("_hndl_flex_attention", "_hndl_attention_requested", "_hndl_attention_backend"):
                if attr not in present:
                    present.append(attr)
        if type(mod).__name__ in _KERNEL_DISPATCH_CLASS_NAMES:
            for attr in ("_hndl_kernel_requested", "_hndl_kernel_ops"):
                if attr not in present:
                    present.append(attr)
        if present:
            watched.append((mod, tuple(present)))
    return tuple(watched)


def _runtime_config_fingerprint(
    watched_entries: tuple[tuple[nn.Module, tuple[str, ...]], ...],
) -> tuple[Any, ...]:
    if not watched_entries:
        return ()
    return tuple(
        _canonical_value(mod.__dict__.get(attr))
        for mod, attrs in watched_entries
        for attr in attrs
    )


def _extract_state_slot_spec(
    modules: tuple[nn.Module, ...],
    prefixes: tuple[str, ...],
) -> tuple[tuple[tuple[str, int], ...], int]:
    """Build a canonical ``(dotted_name, unique_slot_index)`` map preserving intra-block ties."""
    name_to_slot: list[tuple[str, int]] = []
    seen: dict[int, int] = {}
    for prefix, mod in zip(prefixes, modules):
        for name, param in mod.named_parameters(remove_duplicate=False):
            tid = id(param)
            if tid not in seen:
                seen[tid] = len(seen)
            full_name = f"{prefix}.{name}" if prefix else name
            name_to_slot.append((full_name, seen[tid]))
        for name, buf in mod.named_buffers(remove_duplicate=False):
            tid = id(buf)
            if tid not in seen:
                seen[tid] = len(seen)
            full_name = f"{prefix}.{name}" if prefix else name
            name_to_slot.append((full_name, seen[tid]))
    return tuple(name_to_slot), len(seen)


def _extract_unique_state(modules: tuple[nn.Module, ...]) -> tuple[torch.Tensor, ...]:
    """Extract live unique parameter and buffer tensors in canonical slot order."""
    tensors: list[torch.Tensor] = []
    seen: set[int] = set()
    for mod in modules:
        for _, param in mod.named_parameters(remove_duplicate=False):
            tid = id(param)
            if tid not in seen:
                seen.add(tid)
                tensors.append(param)
        for _, buf in mod.named_buffers(remove_duplicate=False):
            tid = id(buf)
            if tid not in seen:
                seen.add(tid)
                tensors.append(buf)
    return tuple(tensors)


def _broadcast_halt_weight(weight: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    while weight.ndim < target.ndim:
        weight = weight.unsqueeze(-1)
    return weight


# ---------------------------------------------------------------------------
# Lightweight FX wrapper modules (never own copies of parameters)
# ---------------------------------------------------------------------------


class _FXRoot(nn.Module):
    """Internal container for an FX GraphModule holding references to live layers."""


class _HoisterModule(nn.Module):
    """FX wrapper around an IR-optimizer derived-table hoister."""

    def __init__(self, hoister: Any):
        super().__init__()
        object.__setattr__(self, "_hoister", hoister)

    def forward(self, ref_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._hoister(ref_tensor)


class _OptStepModule(nn.Module):
    """FX wrapper around a fused IR-optimizer step callable and its live leaf modules."""

    def __init__(
        self,
        step_obj: Any,
        ref_modules: tuple[nn.Module, ...],
        num_inputs: int,
        num_table_deps: int,
        *,
        use_fast: bool,
    ):
        super().__init__()
        self._step = step_obj
        self._refs = nn.ModuleList(ref_modules)
        self._num_inputs = num_inputs
        self._num_table_deps = num_table_deps
        self._use_fast = use_fast

    def forward(self, *args: torch.Tensor) -> Any:
        fn = self._step._fast if self._use_fast else self._step
        if self._num_table_deps == 0:
            return fn(*args)
        data_args = args[: self._num_inputs]
        tables = tuple(
            (args[self._num_inputs + 2 * i], args[self._num_inputs + 2 * i + 1])
            for i in range(self._num_table_deps)
        )
        return fn(*data_args, *tables)


_OPT_SPEC_IGNORE_KEYS = frozenset({
    "node_id",
    "node_ids",
    "add_node_id",
    "norm_node_id",
    "mul_node_id",
    "adaln_node_id",
    "chunk_node_id",
    "concat_node_id",
    "linear_node_ids",
    "swiglu_node_ids",
    "split_node_ids",
    "rope_node_ids",
    "concat_node_ids",
    "cond_ref",
})


def _collect_opt_step_ref_modules(step: Any, step_obj: Any) -> tuple[nn.Module, ...]:
    """Return deduplicated live leaf ``nn.Module``s read by ``step_obj._fast``."""
    kind = step.kind
    raw: Sequence[nn.Module]
    if kind == "horizontal_linear":
        raw = step_obj.modules
    elif kind == "horizontal_linear_swiglu":
        raw = (*step_obj.linear_modules, *step_obj.swiglu_modules)
    elif kind in ("fused_swiglu", "fused_attention"):
        raw = (step_obj.module,)
    elif kind == "horizontal_adaln_mod":
        raw = step_obj.adaln_modules
    elif kind in ("adaln_apply", "fused_gated_residual"):
        raw = ()
    elif kind == "fused_residual_norm":
        raw = (step_obj.norm_module,)
    elif kind == "fused_gated_residual_adaln":
        raw = () if step_obj.precomputed_params else (step_obj.adaln_module,)
    elif kind == "vectorized_chunk":
        mods: list[nn.Module] = []
        for st in step_obj.stages:
            if st["kind"] == "partial_rope":
                mods.append(st["rep_rope_module"])
            else:
                mods.append(st["rep_module"])
        raw = mods
    else:
        raw = ()
    seen: set[int] = set()
    unique: list[nn.Module] = []
    for m in raw:
        if id(m) not in seen:
            seen.add(id(m))
            unique.append(m)
    return tuple(unique)


def _canonical_opt_spec(spec: Mapping[str, Any]) -> Any:
    items = []
    for k in sorted(spec):
        if k in _OPT_SPEC_IGNORE_KEYS:
            continue
        v = spec[k]
        if k == "stages" and isinstance(v, (list, tuple)):
            canon_stages = []
            for st in v:
                if isinstance(st, Mapping):
                    canon_stages.append(_canonical_opt_spec(st))
                else:
                    canon_stages.append(_canonical_value(st))
            items.append((k, tuple(canon_stages)))
        else:
            items.append((k, _canonical_value(v)))
    return tuple(items)


def _opt_step_all_inputs(step: Any) -> tuple[str, ...]:
    if not step.table_deps:
        return step.inputs
    return (*step.inputs, *(f"__table:{tid}/{k}" for tid in step.table_deps for k in (0, 1)))


def _adapt_opt_step(
    source: _runtime.GraphModule,
    step: Any,
    step_obj: Any,
    *,
    lower_structured: bool,
    loop_regional_factory=None,
    use_fast: bool = False,
) -> nn.Module:
    if step.kind == "node":
        assert step.node is not None
        return _adapt_node_module(
            source,
            step.node,
            lower_structured=lower_structured,
            loop_regional_factory=loop_regional_factory,
        )
    refs = _collect_opt_step_ref_modules(step, step_obj)
    return _OptStepModule(
        step_obj,
        refs,
        len(step.inputs),
        len(step.table_deps),
        use_fast=use_fast,
    )


class _CheckpointedNode(nn.Module):
    """Wraps a live HNDL node module for activation checkpointing inside FX graphs."""

    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module

    def forward(self, *args: Any) -> Any:
        if self.training and torch.is_grad_enabled():
            return _runtime._checkpoint_node(self.module, *args)
        return self.module(*args)


class _CompiledLoopAdapter(nn.Module):
    """Straight-line FX adapter for a live ``LoopModule``.

    Replaces ``body._execute`` (which re-enters per-node validation) with a
    direct ``torch.fx.GraphModule`` of ``loop_mod.body``, and optionally runs
    one compiled body region across all loop iterations so compile time stays
    O(1) in ``steps`` and runtime ``loop_steps`` overrides require zero
    recompilation.
    """

    def __init__(
        self,
        loop_mod: _runtime.LoopModule,
        body_fx: fx.GraphModule,
        *,
        loop_path: str | None = None,
        regional_body_unit: _CompiledUnit | None = None,
    ):
        super().__init__()
        self.node_id = loop_mod.node_id
        self._loop_path = loop_path if loop_path is not None else loop_mod.node_id
        self._bound_steps: int | None = None
        self.default_steps = loop_mod.default_steps
        self.state_ports = loop_mod.state_ports
        self.const_ports = loop_mod.const_ports
        self.step_input = loop_mod.step_input
        self.step_dtype = loop_mod.step_dtype
        self.backprop_steps = loop_mod.backprop_steps
        self.halt_port = loop_mod.halt_port
        self.halt_mode = loop_mod.halt_mode
        self.halt_threshold = loop_mod.halt_threshold
        self.kv_mode = loop_mod.kv_mode
        self._body_input_sources = loop_mod._body_input_sources
        self._single_body_out = loop_mod._single_body_out
        self._body_runtime_dtype = loop_mod.body._runtime_dtype
        self.body = body_fx
        object.__setattr__(self, "_regional_body_unit", regional_body_unit)
        self._body_output_names = tuple(loop_mod.body.plan.outputs)
        self._body_output_index = {port: idx for idx, port in enumerate(self._body_output_names)}
        self._state_out_indices = tuple(self._body_output_index[p] for p in loop_mod.state_ports)
        self._halt_out_index = (
            self._body_output_index[loop_mod.halt_port]
            if loop_mod.halt_port is not None
            else None
        )

    def _assemble_inputs(self, state_vals, const_vals, step_tensor):
        result = []
        for kind, idx in self._body_input_sources:
            if kind == 0:
                result.append(state_vals[idx])
            elif kind == 1:
                result.append(const_vals[idx])
            else:
                result.append(step_tensor)
        return tuple(result)

    def _run_body(self, body_inputs: tuple[torch.Tensor, ...]) -> Any:
        unit = self.__dict__.get("_regional_body_unit")
        if unit is not None:
            return unit(*body_inputs)
        return self.body(*body_inputs)

    def forward(self, *inputs: torch.Tensor) -> Any:
        n_state = len(self.state_ports)
        state_vals = list(inputs[:n_state])
        const_vals = inputs[n_state:]
        batch = state_vals[0].shape[0]
        device = state_vals[0].device

        if self._bound_steps is not None:
            steps = self._bound_steps
        elif not _runtime._is_compiling():
            rt = _runtime._get_loop_runtime()
            steps = self.default_steps
            if rt is not None:
                steps = rt["steps"].get(self._loop_path, rt["steps"].get(self.node_id, steps))
        else:
            steps = self.default_steps

        grad_enabled = self.training and torch.is_grad_enabled()
        no_grad_until = (
            steps - self.backprop_steps
            if (grad_enabled and self.backprop_steps is not None and steps > self.backprop_steps)
            else 0
        )

        use_reuse = self.kv_mode == "reuse_first"
        reuse_store: dict[Any, Any] | None = {} if use_reuse else None

        use_halt = self.halt_port is not None
        use_early_exit = use_halt and self.halt_mode == "early_exit" and not self.training
        remaining = None
        accum = None
        cum_halt = None
        halted = None

        step_tensor_dtype = (
            torch.int64 if self.step_dtype == "int64" else self._body_runtime_dtype
        ) if self.step_input is not None else None

        for step_idx in range(steps):
            if no_grad_until > 0 and step_idx == no_grad_until:
                state_vals = [s.detach() for s in state_vals]
                if remaining is not None:
                    remaining = remaining.detach()
                if accum is not None:
                    accum = [a.detach() for a in accum]

            step_tensor = (
                torch.full((batch, 1), step_idx, device=device, dtype=step_tensor_dtype)
                if self.step_input is not None
                else None
            )
            body_inputs = self._assemble_inputs(state_vals, const_vals, step_tensor)

            if use_reuse:
                mode = "record" if step_idx == 0 else "reuse"
                reuse_cm = _kv_reuse_scope((mode, reuse_store, {}))
            else:
                reuse_cm = nullcontext()

            with reuse_cm:
                if step_idx < no_grad_until:
                    with torch.no_grad():
                        raw = self._run_body(body_inputs)
                else:
                    raw = self._run_body(body_inputs)

            if self._single_body_out:
                next_states = [raw]
                halt_val = None
            elif isinstance(raw, dict):
                next_states = [raw[port] for port in self.state_ports]
                halt_val = raw[self.halt_port] if use_halt else None
            else:
                next_states = [raw[idx] for idx in self._state_out_indices]
                halt_val = raw[self._halt_out_index] if use_halt else None

            if not use_halt:
                state_vals = next_states
            elif use_early_exit:
                h_prob = halt_val.clamp(0.0, 1.0)
                if remaining is None:
                    remaining = torch.ones_like(h_prob)
                    cum_halt = torch.zeros_like(h_prob)
                    halted = torch.zeros(h_prob.shape, dtype=torch.bool, device=h_prob.device)
                already_halted = halted
                state_vals = [
                    torch.where(_broadcast_halt_weight(already_halted, nxt), prev, nxt)
                    for prev, nxt in zip(state_vals, next_states)
                ]
                p_t = remaining * h_prob
                cum_halt = cum_halt + p_t
                remaining = remaining - p_t
                halted = already_halted | (cum_halt >= self.halt_threshold)
            else:
                h_prob = halt_val.clamp(0.0, 1.0)
                if remaining is None:
                    remaining = torch.ones_like(h_prob)
                if step_idx < steps - 1:
                    p_t = remaining * h_prob
                    remaining = remaining - p_t
                else:
                    p_t = remaining
                if accum is None:
                    accum = [_broadcast_halt_weight(p_t, s) * s for s in next_states]
                else:
                    accum = [a + _broadcast_halt_weight(p_t, s) * s for a, s in zip(accum, next_states)]
                state_vals = next_states

            if use_early_exit and halted is not None:
                capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
                if not _runtime._is_compiling() and not capturing and bool(halted.all().item()):
                    break

        final_states = accum if (use_halt and not use_early_exit) else state_vals
        return final_states[0] if n_state == 1 else tuple(final_states)


class _CompiledMoEBlockAdapter(nn.Module):
    """Straight-line FX adapter for a live ``MoEBlockModule``."""

    def __init__(self, moe_mod: _runtime.MoEBlockModule, expert_fxs: list[fx.GraphModule]):
        super().__init__()
        self.granularity = moe_mod.granularity
        self.top_k = moe_mod.top_k
        self.num_experts = moe_mod.num_experts
        self.scoring = moe_mod.scoring
        self.routed_scaling_factor = moe_mod.routed_scaling_factor
        self._const_per_token = moe_mod._const_per_token
        self._expert_output_shape = moe_mod._expert_output_shape
        self._dispatch = moe_mod._dispatch
        self.router = moe_mod.router
        self.experts = nn.ModuleList(expert_fxs)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        x = inputs[0]
        const_vals = inputs[1:]
        if self.granularity == "token":
            if x.ndim == 3:
                B, T, D = x.shape
                N = B * T
                flat_x = x.reshape(N, D)
            else:
                B = x.shape[0]
                T = None
                N = B
                flat_x = x
            router_feat = flat_x
        else:
            N = x.shape[0]
            T = None
            flat_x = x
            if x.ndim == 2:
                router_feat = x
            elif x.ndim == 3:
                router_feat = x.mean(dim=1)
            elif x.ndim == 4:
                router_feat = x.mean(dim=(2, 3))
            else:
                router_feat = x.mean(dim=tuple(range(2, x.ndim)))

        if not isinstance(N, torch.SymInt) and N == 0:
            prefix = x.shape[:2] if T is not None else x.shape[:1]
            return x.reshape(*prefix, *self._expert_output_shape)

        logits = self.router(router_feat)
        if self.top_k == self.num_experts:
            if self.scoring == "sigmoid":
                scores = torch.sigmoid(logits)
                weights = scores / scores.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            else:
                shifted = logits - logits.detach().max(dim=-1, keepdim=True).values
                ex = torch.exp(shifted)
                weights = ex / ex.sum(dim=-1, keepdim=True)
            if self.routed_scaling_factor != 1.0:
                weights = weights * self.routed_scaling_factor
            if self.granularity == "token" and T is not None:
                dense_consts = tuple(
                    c.reshape(N, c.shape[-1])
                    if per_tok
                    else c.unsqueeze(1).expand(B, T, c.shape[-1]).reshape(N, c.shape[-1])
                    for c, per_tok in zip(const_vals, self._const_per_token)
                )
            else:
                dense_consts = const_vals
            full_inputs = (flat_x, *dense_consts)
            out = None
            for e, expert in enumerate(self.experts):
                y_e = expert(*full_inputs)
                w_e = weights[:, e].reshape((N,) + (1,) * (y_e.ndim - 1)).to(y_e.dtype)
                term = y_e * w_e
                out = term if out is None else out + term
        else:
            top_vals, top_idx = torch.topk(logits, self.top_k, dim=-1)
            if self.scoring == "sigmoid":
                scores = torch.sigmoid(top_vals)
                weights = scores / scores.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            else:
                weights = torch.softmax(top_vals, dim=-1)
            if self.routed_scaling_factor != 1.0:
                weights = weights * self.routed_scaling_factor
            use_dense = (self._dispatch == "dense") or (self._dispatch == "auto" and _runtime._is_compiling())
            if use_dense:
                expert_ids = torch.arange(
                    self.num_experts, device=top_idx.device, dtype=top_idx.dtype
                ).view(1, 1, self.num_experts)
                gate_mask = (top_idx.unsqueeze(-1) == expert_ids).to(weights.dtype)
                gates = (gate_mask * weights.unsqueeze(-1)).sum(dim=1)
                if self.granularity == "token" and T is not None:
                    dense_consts = tuple(
                        c.reshape(N, c.shape[-1])
                        if per_tok
                        else c.unsqueeze(1).expand(B, T, c.shape[-1]).reshape(N, c.shape[-1])
                        for c, per_tok in zip(const_vals, self._const_per_token)
                    )
                else:
                    dense_consts = const_vals
                full_inputs = (flat_x, *dense_consts)
                out = None
                with _suspend_kv_reuse():
                    for e, expert in enumerate(self.experts):
                        y_e = expert(*full_inputs)
                        w_e = gates[:, e].reshape((N,) + (1,) * (y_e.ndim - 1)).to(y_e.dtype)
                        term = y_e * w_e
                        out = term if out is None else out + term
            else:
                if self.granularity == "token" and T is not None:
                    flat_consts = tuple(
                        c.reshape(N, c.shape[-1]) if per_tok else c
                        for c, per_tok in zip(const_vals, self._const_per_token)
                    )
                else:
                    flat_consts = const_vals
                out = None
                for e, expert in enumerate(self.experts):
                    item_idx, k_pos = torch.where(top_idx == e)
                    if item_idx.numel() == 0:
                        continue
                    x_e = flat_x[item_idx]
                    if flat_consts:
                        if self.granularity == "token" and T is not None:
                            sample_idx = None
                            c_list = []
                            for c, per_tok in zip(flat_consts, self._const_per_token):
                                if per_tok:
                                    c_list.append(c[item_idx])
                                else:
                                    if sample_idx is None:
                                        sample_idx = torch.div(item_idx, T, rounding_mode="floor")
                                    c_list.append(c[sample_idx])
                            expert_inputs = (x_e, *c_list)
                        else:
                            expert_inputs = (x_e, *(c[item_idx] for c in flat_consts))
                    else:
                        expert_inputs = (x_e,)
                    with _suspend_kv_reuse():
                        y_e = expert(*expert_inputs)
                    w_e = weights[item_idx, k_pos].reshape((item_idx.shape[0],) + (1,) * (y_e.ndim - 1)).to(y_e.dtype)
                    contrib = y_e * w_e
                    if out is None:
                        out = contrib.new_zeros((N, *y_e.shape[1:]))
                    elif contrib.dtype != out.dtype:
                        contrib = contrib.to(out.dtype)
                    out = out.index_add(0, item_idx, contrib)

        if T is not None:
            out = out.reshape(B, T, *out.shape[1:])
        return out


class _CompiledRouteBlockAdapter(nn.Module):
    """Straight-line FX adapter for a live ``RouteBlockModule``."""

    def __init__(self, route_mod: _runtime.RouteBlockModule, branch_fxs: list[fx.GraphModule]):
        super().__init__()
        self.node_id = route_mod.node_id
        self.num_branches = route_mod.num_branches
        self.granularity = route_mod.granularity
        self._const_per_token = route_mod._const_per_token
        self._single_out = route_mod._single_out
        self._branch_out_keys = route_mod._branch_out_keys
        self._branch_output_shapes = route_mod._branch_output_shapes
        self._dispatch = route_mod._dispatch
        self._skip_bounds_check = route_mod._skip_bounds_check
        branch0 = route_mod.branches[0]
        self._branch_out_dtypes = tuple(
            branch0._runtime_dtype if branch0._output_is_compute.get(k, True) else branch0._output_dtypes[k]
            for k in route_mod._branch_out_keys
        )
        self.branches = nn.ModuleList(branch_fxs)
        self._branch_out_indices = tuple(
            tuple(
                tuple(br.plan.outputs).index(k)
                for k in route_mod._branch_out_keys
            )
            for br in route_mod.branches
        )

    def _unpack_branch(self, raw: Any, branch_idx: int) -> tuple[torch.Tensor, ...]:
        if self._single_out:
            return (raw,)
        if isinstance(raw, Mapping):
            return tuple(raw[k] for k in self._branch_out_keys)
        indices = self._branch_out_indices[branch_idx]
        return tuple(raw[i] for i in indices)

    def _empty_outputs(self, x: torch.Tensor, T: int | None):
        prefix = x.shape[:2] if T is not None else x.shape[:1]
        outs = []
        for shape_tail, out_dtype in zip(self._branch_output_shapes, self._branch_out_dtypes):
            if x.is_floating_point() and out_dtype.is_floating_point:
                t = x.reshape(*prefix, *shape_tail)
                if t.dtype != out_dtype:
                    t = t.to(out_dtype)
                outs.append(t)
            else:
                outs.append(torch.empty((*prefix, *shape_tail), device=x.device, dtype=out_dtype))
        return outs[0] if self._single_out else tuple(outs)

    def forward(self, *inputs: torch.Tensor) -> Any:
        x = inputs[0]
        route_ids = inputs[1]
        const_vals = inputs[2:]
        if self.granularity == "token":
            if x.ndim == 3:
                B, T, D = x.shape
                N = B * T
                flat_x = x.reshape(N, D)
                flat_ids = route_ids.reshape(N)
            else:
                B = x.shape[0]
                T = None
                N = B
                flat_x = x
                flat_ids = route_ids.reshape(N)
        else:
            N = x.shape[0]
            T = None
            flat_x = x
            flat_ids = route_ids.reshape(N)

        if not isinstance(N, torch.SymInt) and N == 0:
            return self._empty_outputs(x, T)

        use_dense = (self._dispatch == "dense") or (self._dispatch == "auto" and _runtime._is_compiling())
        if not _runtime._is_compiling() and not self._skip_bounds_check:
            min_id = int(flat_ids.min().item())
            max_id = int(flat_ids.max().item())
            if min_id < 0 or max_id >= self.num_branches:
                raise HNDLError(
                    "E_RUNTIME",
                    f"route_block {self.node_id!r} route_ids values must lie in [0, {self.num_branches}), "
                    f"got range [{min_id}, {max_id}]",
                    node=self.node_id,
                )

        if use_dense:
            if self.granularity == "token" and T is not None:
                dense_consts = tuple(
                    c.reshape(N, c.shape[-1])
                    if per_tok
                    else c.unsqueeze(1).expand(B, T, c.shape[-1]).reshape(N, c.shape[-1])
                    for c, per_tok in zip(const_vals, self._const_per_token)
                )
            else:
                dense_consts = const_vals
            full_inputs = (flat_x, *dense_consts)
            outs = None
            with _suspend_kv_reuse():
                for m, branch in enumerate(self.branches):
                    raw_m = branch(*full_inputs)
                    b_outs = self._unpack_branch(raw_m, m)
                    mask_bool = flat_ids == m
                    if outs is None:
                        outs = []
                        for y_m in b_outs:
                            mask_k = mask_bool.reshape((N,) + (1,) * (y_m.ndim - 1))
                            outs.append((y_m & mask_k) if y_m.dtype == torch.bool else (y_m * mask_k.to(y_m.dtype)))
                    else:
                        for k, y_m in enumerate(b_outs):
                            mask_k = mask_bool.reshape((N,) + (1,) * (y_m.ndim - 1))
                            if y_m.dtype == torch.bool:
                                outs[k] = outs[k] | (y_m & mask_k)
                            else:
                                outs[k] = outs[k] + y_m * mask_k.to(y_m.dtype)
        else:
            if self.granularity == "token" and T is not None:
                flat_consts = tuple(
                    c.reshape(N, c.shape[-1]) if per_tok else c
                    for c, per_tok in zip(const_vals, self._const_per_token)
                )
            else:
                flat_consts = const_vals
            outs = None
            for m, branch in enumerate(self.branches):
                item_idx = torch.nonzero(flat_ids == m, as_tuple=False).squeeze(-1)
                if item_idx.numel() == 0:
                    continue
                x_m = flat_x[item_idx]
                if flat_consts:
                    if self.granularity == "token" and T is not None:
                        sample_idx = None
                        c_list = []
                        for c, per_tok in zip(flat_consts, self._const_per_token):
                            if per_tok:
                                c_list.append(c[item_idx])
                            else:
                                if sample_idx is None:
                                    sample_idx = torch.div(item_idx, T, rounding_mode="floor")
                                c_list.append(c[sample_idx])
                        branch_inputs = (x_m, *c_list)
                    else:
                        branch_inputs = (x_m, *(c[item_idx] for c in flat_consts))
                else:
                    branch_inputs = (x_m,)
                with _suspend_kv_reuse():
                    raw_m = branch(*branch_inputs)
                b_outs = self._unpack_branch(raw_m, m)
                if outs is None:
                    outs = [y_m.new_zeros((N, *y_m.shape[1:])) for y_m in b_outs]
                for k, y_m in enumerate(b_outs):
                    if y_m.dtype != outs[k].dtype:
                        y_m = y_m.to(outs[k].dtype)
                    outs[k] = outs[k].index_copy(0, item_idx, y_m)

        if T is not None:
            outs = [o.reshape(B, T, *o.shape[1:]) for o in outs]
        return outs[0] if self._single_out else tuple(outs)


class _CompiledFlowBlockAdapter(nn.Module):
    """Straight-line FX adapter for a live ``FlowBlockModule``."""

    def __init__(self, flow_mod: _runtime.FlowBlockModule, cond_fx: fx.GraphModule):
        super().__init__()
        self.reverse = flow_mod.reverse
        self.scale_clamp = flow_mod.scale_clamp
        self._single_cond_out = flow_mod._single_cond_out
        self.conditioner = cond_fx

    def _unpack_conditioner_output(self, raw: Any) -> tuple[torch.Tensor, torch.Tensor]:
        if self._single_cond_out:
            return raw.chunk(2, dim=-1)
        if isinstance(raw, Mapping):
            return raw["mu"], raw["log_scale"]
        return raw[0], raw[1]

    def _clamp_log_scale(self, log_scale: torch.Tensor) -> torch.Tensor:
        if self.scale_clamp is None:
            return log_scale
        return self.scale_clamp * torch.tanh(log_scale / self.scale_clamp)

    def forward(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = inputs[0]
        const_vals = inputs[1:]
        if not isinstance(x.shape[0], torch.SymInt) and x.shape[0] == 0:
            z_empty = x + 0 if x.requires_grad else x.clone()
            return z_empty, x.new_zeros((0, 1))
        u = x.flip(1) if self.reverse else x
        u_shift = torch.cat((torch.zeros_like(u[:, :1]), u[:, :-1]), dim=1)
        raw = self.conditioner(u_shift, *const_vals)
        mu_raw, ls_raw = self._unpack_conditioner_output(raw)
        acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        u_acc = u.to(acc_dtype)
        mu_tail = mu_raw[:, 1:].to(acc_dtype)
        ls_tail = self._clamp_log_scale(ls_raw[:, 1:].to(acc_dtype))
        z_tail = (u_acc[:, 1:] - mu_tail) * torch.exp(-ls_tail)
        z_scan = torch.cat((u_acc[:, :1], z_tail), dim=1).to(x.dtype)
        log_det = (-ls_tail.sum(dim=(1, 2))).unsqueeze(-1).to(x.dtype)
        z = z_scan.flip(1) if self.reverse else z_scan
        return z, log_det


# ---------------------------------------------------------------------------
# Direct ResolvedPlan -> torch.fx.GraphModule lowering
# ---------------------------------------------------------------------------


def _adapt_node_module(
    model: _runtime.GraphModule,
    node,
    *,
    lower_structured: bool,
    loop_regional_factory=None,
    loop_paths: Mapping[Any, tuple[str, str]] | None = None,
) -> nn.Module:
    layer = model.nodes[f"n_{node.id}"]
    adapted: nn.Module = layer
    effective_loop_paths = loop_paths if loop_paths is not None else getattr(model, "_loop_paths", None)
    if lower_structured and not _has_hooks_recursive(layer):
        if node.op == LOOP_OP and isinstance(layer, _runtime.LoopModule):
            body_fx = lower_to_fx(layer.body, lower_structured=True, _loop_paths=effective_loop_paths)
            regional_unit = None
            if loop_regional_factory is not None:
                regional_unit = loop_regional_factory(node, layer, body_fx)
            lpath = effective_loop_paths[layer][0] if (effective_loop_paths and layer in effective_loop_paths) else layer.node_id
            adapted = _CompiledLoopAdapter(layer, body_fx, loop_path=lpath, regional_body_unit=regional_unit)
        elif node.op == MOE_BLOCK_OP and isinstance(layer, _runtime.MoEBlockModule):
            expert_fxs = [lower_to_fx(exp, lower_structured=True, _loop_paths=effective_loop_paths) for exp in layer.experts]
            adapted = _CompiledMoEBlockAdapter(layer, expert_fxs)
        elif node.op == ROUTE_BLOCK_OP and isinstance(layer, _runtime.RouteBlockModule):
            branch_fxs = [lower_to_fx(br, lower_structured=True, _loop_paths=effective_loop_paths) for br in layer.branches]
            adapted = _CompiledRouteBlockAdapter(layer, branch_fxs)
        elif node.op == FLOW_BLOCK_OP and isinstance(layer, _runtime.FlowBlockModule):
            cond_fx = lower_to_fx(layer.conditioner, lower_structured=True, _loop_paths=effective_loop_paths)
            adapted = _CompiledFlowBlockAdapter(layer, cond_fx)

    if node.id in model.checkpoint_nodes:
        adapted = _CheckpointedNode(adapted)
    return adapted


def _is_guaranteed_single_tensor(layer: nn.Module) -> bool:
    if isinstance(layer, (_CheckpointedNode, _CompiledMoEBlockAdapter)):
        return True
    return type(layer) in _BUILTIN_SINGLE_TENSOR_MODULES and "forward" not in layer.__dict__


def _unwrap_graph_module(model: Any, caller: str) -> _runtime.GraphModule:
    from .prepared import PreparedNetwork

    source = model
    while isinstance(source, (PreparedNetwork, CompiledNetwork)):
        source = source.source
    if not isinstance(source, _runtime.GraphModule):
        raise HNDLError(
            "E_ARGUMENT",
            f"{caller} expects a built HNDL GraphModule, Network, PreparedNetwork, or CompiledNetwork",
        )
    return source


def lower_to_fx(
    model: _runtime.GraphModule,
    *,
    lower_structured: bool = True,
    optimize: bool | Mapping[str, Any] = False,
    _loop_paths: Mapping[Any, tuple[str, str]] | None = None,
) -> fx.GraphModule:
    """Lower a built HNDL ``GraphModule`` directly from ``ResolvedPlan`` into a ``torch.fx.GraphModule``.

    The returned ``torch.fx.GraphModule`` executes a straight-line SSA graph
    over the live submodules of ``model.nodes`` (sharing parameters, buffers,
    hooks, and optimizer state with ``model``) without per-node Python contract
    validation overhead. Pass ``optimize=True`` (or a mapping of IR pass options)
    to apply training-safe ``ResolvedPlan`` IR optimizations before FX lowering.
    """
    source = _unwrap_graph_module(model, "lower_to_fx")
    if optimize:
        from .optimize import build_optimized_graph

        opt_opts = dict(optimize) if isinstance(optimize, Mapping) else {}
        opt_graph, _, steps_callables, hoisters, table_index, _, _, _ = build_optimized_graph(
            source, **opt_opts
        )
        return _lower_opt_graph_to_fx(
            source,
            opt_graph,
            steps_callables,
            hoisters,
            table_index,
            lower_structured=lower_structured,
        )
    effective_loop_paths = _loop_paths if _loop_paths is not None else getattr(source, "_loop_paths", None)

    plan = source.plan
    root = _FXRoot()
    root.training = source.training
    fx_graph = fx.Graph()

    arg_names = _valid_arg_names(source._input_names)
    env: dict[str, fx.Node] = {}
    for port_name, arg_name in zip(source._input_names, arg_names):
        env[f"input:{port_name}"] = fx_graph.placeholder(arg_name)

    for node in plan.nodes:
        sub_name = f"n_{node.id}"
        adapted = _adapt_node_module(
            source,
            node,
            lower_structured=lower_structured,
            loop_paths=effective_loop_paths,
        )
        root.add_module(sub_name, adapted)
        bound = tuple(env[node.inputs[port]] for port in source._port_orders[node.id])
        raw_node = fx_graph.call_module(sub_name, args=bound)
        if len(node.outputs) == 1:
            out_port = node.outputs[0]
            if _is_guaranteed_single_tensor(adapted):
                env[f"node:{node.id}/{out_port}"] = raw_node
            else:
                env[f"node:{node.id}/{out_port}"] = fx_graph.call_function(_unpack_one, args=(raw_node, out_port))
        else:
            unpacked = fx_graph.call_function(_unpack_many, args=(raw_node, tuple(node.outputs)))
            for out_idx, out_port in enumerate(node.outputs):
                env[f"node:{node.id}/{out_port}"] = fx_graph.call_function(operator.getitem, args=(unpacked, out_idx))

    out_nodes = tuple(env[entry["ref"]] for entry in plan.outputs.values())
    if len(out_nodes) == 1:
        fx_graph.output(out_nodes[0])
    else:
        fx_graph.output(out_nodes)
    fx_graph.lint()

    gm = fx.GraphModule(root, fx_graph)
    gm.training = source.training
    return gm


def _lower_slice_to_fx(
    source: _runtime.GraphModule,
    node_indices: tuple[int, ...],
    ext_in_refs: tuple[str, ...],
    live_out_refs: tuple[str, ...],
    *,
    canonical_names: bool,
    lower_structured: bool = True,
    loop_regional_factory=None,
) -> tuple[fx.GraphModule, tuple[nn.Module, ...], tuple[str, ...]]:
    """Lower a contiguous or selected slice of ``source.plan.nodes`` into a standalone ``torch.fx.GraphModule``."""
    plan = source.plan
    root = _FXRoot()
    root.training = source.training
    fx_graph = fx.Graph()

    env: dict[str, fx.Node] = {}
    for idx, ref in enumerate(ext_in_refs):
        env[ref] = fx_graph.placeholder(f"in_{idx}")

    slice_modules: list[nn.Module] = []
    slice_prefixes: list[str] = []

    for local_idx, global_idx in enumerate(node_indices):
        node = plan.nodes[global_idx]
        sub_name = f"local_{local_idx}" if canonical_names else f"n_{node.id}"
        adapted = _adapt_node_module(
            source,
            node,
            lower_structured=lower_structured,
            loop_regional_factory=loop_regional_factory,
        )
        root.add_module(sub_name, adapted)
        slice_modules.append(adapted)
        slice_prefixes.append(sub_name)

        bound = tuple(env[node.inputs[port]] for port in source._port_orders[node.id])
        raw_node = fx_graph.call_module(sub_name, args=bound)
        if len(node.outputs) == 1:
            out_port = node.outputs[0]
            if _is_guaranteed_single_tensor(adapted):
                env[f"node:{node.id}/{out_port}"] = raw_node
            else:
                env[f"node:{node.id}/{out_port}"] = fx_graph.call_function(_unpack_one, args=(raw_node, out_port))
        else:
            unpacked = fx_graph.call_function(_unpack_many, args=(raw_node, tuple(node.outputs)))
            for out_idx, out_port in enumerate(node.outputs):
                env[f"node:{node.id}/{out_port}"] = fx_graph.call_function(operator.getitem, args=(unpacked, out_idx))

    out_nodes = tuple(env[ref] for ref in live_out_refs)
    if len(out_nodes) == 1:
        fx_graph.output(out_nodes[0])
    else:
        fx_graph.output(out_nodes)
    fx_graph.lint()

    gm = fx.GraphModule(root, fx_graph)
    gm.training = source.training
    return gm, tuple(slice_modules), tuple(slice_prefixes)


def _lower_opt_graph_to_fx(
    source: _runtime.GraphModule,
    opt_graph: Any,
    steps_callables: tuple[Any, ...],
    hoisters: tuple[Any, ...],
    table_index: dict[str, int],
    *,
    lower_structured: bool = True,
) -> fx.GraphModule:
    """Lower an entire IR-optimized ``_OptGraph`` directly into one flat ``torch.fx.GraphModule``."""
    root = _FXRoot()
    root.training = source.training
    fx_graph = fx.Graph()

    arg_names = _valid_arg_names(source._input_names)
    env: dict[str, fx.Node] = {}
    for port_name, arg_name in zip(source._input_names, arg_names):
        env[f"input:{port_name}"] = fx_graph.placeholder(arg_name)

    table_specs = {h.table_id: h for h in opt_graph.hoisted_tables}
    emitted_tables: set[str] = set()

    for idx, (step, step_obj) in enumerate(zip(opt_graph.steps, steps_callables)):
        for tid in step.table_deps:
            if tid not in emitted_tables:
                h_idx = table_index[tid]
                h_mod = _HoisterModule(hoisters[h_idx])
                h_name = f"hoist_{h_idx}"
                root.add_module(h_name, h_mod)
                dtype_ref = table_specs[tid].first_dtype_ref
                ref_node = env[dtype_ref] if (dtype_ref is not None and dtype_ref in env) else env[step.inputs[0]]
                t_pair = fx_graph.call_module(h_name, args=(ref_node,))
                env[f"__table:{tid}/0"] = fx_graph.call_function(operator.getitem, args=(t_pair, 0))
                env[f"__table:{tid}/1"] = fx_graph.call_function(operator.getitem, args=(t_pair, 1))
                emitted_tables.add(tid)

        sub_name = f"step_{idx}"
        adapted = _adapt_opt_step(
            source,
            step,
            step_obj,
            lower_structured=lower_structured,
            use_fast=False,
        )
        root.add_module(sub_name, adapted)
        bound = tuple(env[ref] for ref in _opt_step_all_inputs(step))
        raw_node = fx_graph.call_module(sub_name, args=bound)
        if len(step.outputs) == 1:
            out_ref = step.outputs[0]
            if step.kind == "node" and not _is_guaranteed_single_tensor(adapted):
                out_port = step.node.outputs[0]
                env[out_ref] = fx_graph.call_function(_unpack_one, args=(raw_node, out_port))
            else:
                env[out_ref] = raw_node
        else:
            if step.kind == "node":
                unpacked = fx_graph.call_function(_unpack_many, args=(raw_node, tuple(step.node.outputs)))
            else:
                unpacked = raw_node
            for out_idx, out_ref in enumerate(step.outputs):
                env[out_ref] = fx_graph.call_function(operator.getitem, args=(unpacked, out_idx))

    out_nodes = tuple(env[opt_graph.output_refs[name]] for name in opt_graph.output_names)
    if len(out_nodes) == 1:
        fx_graph.output(out_nodes[0])
    else:
        fx_graph.output(out_nodes)
    fx_graph.lint()

    gm = fx.GraphModule(root, fx_graph)
    gm.training = source.training
    return gm


def _lower_opt_slice_to_fx(
    source: _runtime.GraphModule,
    opt_graph: Any,
    steps_callables: tuple[Any, ...],
    step_indices: tuple[int, ...],
    ext_in_refs: tuple[str, ...],
    live_out_refs: tuple[str, ...],
    *,
    canonical_names: bool,
    lower_structured: bool = True,
    loop_regional_factory=None,
    hoisters: tuple[Any, ...] = (),
    table_index: Mapping[str, int] | None = None,
    internal_hoist_tids: frozenset[str] = frozenset(),
) -> tuple[fx.GraphModule, tuple[nn.Module, ...], tuple[str, ...]]:
    """Lower a slice of ``opt_graph.steps`` into a standalone ``torch.fx.GraphModule``."""
    root = _FXRoot()
    root.training = source.training
    fx_graph = fx.Graph()

    env: dict[str, fx.Node] = {}
    for idx, ref in enumerate(ext_in_refs):
        env[ref] = fx_graph.placeholder(f"in_{idx}")

    table_specs = {h.table_id: h for h in opt_graph.hoisted_tables}
    emitted_tables: set[str] = set()
    slice_modules: list[nn.Module] = []
    slice_prefixes: list[str] = []

    for local_idx, global_idx in enumerate(step_indices):
        step = opt_graph.steps[global_idx]
        step_obj = steps_callables[global_idx]
        for tid in step.table_deps:
            if tid in internal_hoist_tids and tid not in emitted_tables:
                assert table_index is not None
                h_idx = table_index[tid]
                h_mod = _HoisterModule(hoisters[h_idx])
                h_name = f"hoist_{h_idx}"
                root.add_module(h_name, h_mod)
                dtype_ref = table_specs[tid].first_dtype_ref
                ref_node = env[dtype_ref] if (dtype_ref is not None and dtype_ref in env) else env[step.inputs[0]]
                t_pair = fx_graph.call_module(h_name, args=(ref_node,))
                env[f"__table:{tid}/0"] = fx_graph.call_function(operator.getitem, args=(t_pair, 0))
                env[f"__table:{tid}/1"] = fx_graph.call_function(operator.getitem, args=(t_pair, 1))
                emitted_tables.add(tid)

        sub_name = f"local_{local_idx}" if canonical_names else f"step_{global_idx}"
        adapted = _adapt_opt_step(
            source,
            step,
            step_obj,
            lower_structured=lower_structured,
            loop_regional_factory=loop_regional_factory,
            use_fast=canonical_names,
        )
        root.add_module(sub_name, adapted)
        slice_modules.append(adapted)
        slice_prefixes.append(sub_name)

        bound = tuple(env[ref] for ref in _opt_step_all_inputs(step))
        raw_node = fx_graph.call_module(sub_name, args=bound)
        if len(step.outputs) == 1:
            out_ref = step.outputs[0]
            if step.kind == "node" and not _is_guaranteed_single_tensor(adapted):
                out_port = step.node.outputs[0]
                env[out_ref] = fx_graph.call_function(_unpack_one, args=(raw_node, out_port))
            else:
                env[out_ref] = raw_node
        else:
            if step.kind == "node":
                unpacked = fx_graph.call_function(_unpack_many, args=(raw_node, tuple(step.node.outputs)))
            else:
                unpacked = raw_node
            for out_idx, out_ref in enumerate(step.outputs):
                env[out_ref] = fx_graph.call_function(operator.getitem, args=(unpacked, out_idx))

    out_nodes = tuple(env[ref] for ref in live_out_refs)
    if len(out_nodes) == 1:
        fx_graph.output(out_nodes[0])
    else:
        fx_graph.output(out_nodes)
    fx_graph.lint()

    gm = fx.GraphModule(root, fx_graph)
    gm.training = source.training
    return gm, tuple(slice_modules), tuple(slice_prefixes)


# ---------------------------------------------------------------------------
# Structural isomorphism & regional block detection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BlockInstance:
    start: int
    length: int
    ext_in_refs: tuple[str, ...]
    live_out_refs: tuple[str, ...]


@dataclass(frozen=True)
class _RegionGroup:
    region_id: str
    signature_hash: str
    length: int
    op_sequence: tuple[str, ...]
    instances: tuple[_BlockInstance, ...]


def _contains_higher_order_ad(node) -> bool:
    """Return True if ``node`` is or recursively contains a higher-order AD / vmap op."""
    if node.op in _NON_REGIONAL_OPS:
        return True
    if node.body is not None:
        if any(_contains_higher_order_ad(child) for child in node.body.nodes):
            return True
    if node.branches is not None:
        for branch in node.branches:
            if any(_contains_higher_order_ad(child) for child in branch.nodes):
                return True
    return False


def _node_structural_signature(source: _runtime.GraphModule, index: int) -> tuple[Any, bool, bool, bool]:
    """Compute canonical structural signature and eligibility flags for ``plan.nodes[index]``."""
    node = source.plan.nodes[index]
    layer = source.nodes[f"n_{node.id}"]
    port_order = tuple(source._port_orders[node.id])
    effective = source._effective_dtype
    in_dtypes = tuple(
        (p, str(effective(source._port_dtypes[node.id][p], (node.id, p) in source._symbolic_compute_ports)))
        for p in port_order
    )
    out_dtypes = tuple(
        (p, str(effective(source._port_dtypes[node.id][p], (node.id, p) in source._symbolic_compute_ports)))
        for p in node.outputs
    )
    in_shapes = tuple((p, tuple(node.input_shapes[p])) for p in port_order)
    out_shapes = tuple((p, tuple(node.output_shapes[p])) for p in node.outputs)

    # Record per-node parameter & buffer schemas (including intra-node aliases)
    # so weight shapes, dtypes, trainability, and parametrizations match exactly.
    seen_ids: dict[int, int] = {}
    param_spec = []
    for pname, p in layer.named_parameters(remove_duplicate=False):
        tid = id(p)
        if tid not in seen_ids:
            seen_ids[tid] = len(seen_ids)
        param_spec.append((pname, tuple(p.shape), str(p.dtype), bool(p.requires_grad), p.device.type, seen_ids[tid]))
    buf_spec = []
    for bname, b in layer.named_buffers(remove_duplicate=False):
        tid = id(b)
        if tid not in seen_ids:
            seen_ids[tid] = len(seen_ids)
        buf_spec.append((bname, tuple(b.shape), str(b.dtype), b.device.type, seen_ids[tid]))

    layer_cfg = _node_runtime_config(layer)
    body_digest = node.body.semantic_digest if node.body is not None else None
    branches_digest = tuple(b.semantic_digest for b in node.branches) if node.branches is not None else None

    sig = (
        node.op,
        _canonical_value(node.args),
        port_order,
        in_shapes,
        out_shapes,
        in_dtypes,
        out_dtypes,
        node.id in source.checkpoint_nodes,
        f"{type(layer).__module__}.{type(layer).__qualname__}",
        layer_cfg,
        body_digest,
        branches_digest,
        tuple(param_spec),
        tuple(buf_spec),
    )
    has_hooks = _has_hooks_recursive(layer)
    has_absorbed = any(getattr(m, "_weight_absorption", False) for m in layer.modules())
    eligible = (not has_hooks) and (not has_absorbed) and (not _contains_higher_order_ad(node))
    alias = source._alias(node.op)
    heavy_single = (alias in _HEAVY_SINGLE_NODE_OPS) or (len(param_spec) >= 3)
    has_params = len(param_spec) > 0
    return sig, eligible, heavy_single, has_params


def _block_interface_and_signature(
    source: _runtime.GraphModule,
    node_sigs: tuple[Any, ...],
    ref_producer: Mapping[str, int],
    last_use_index: Mapping[str, int],
    output_refs: frozenset[str],
    start: int,
    length: int,
) -> tuple[Any, tuple[str, ...], tuple[str, ...]] | None:
    """Compute canonical relative-edge signature, external inputs, and live outputs for ``[start, start + length)``."""
    plan = source.plan
    end = start + length

    ext_in_map: dict[str, int] = {}
    ext_in_refs: list[str] = []
    rel_edges: list[tuple[Any, ...]] = []

    for rel_i in range(length):
        node = plan.nodes[start + rel_i]
        node_edges: list[Any] = []
        for port in source._port_orders[node.id]:
            ref = node.inputs[port]
            prod_idx = ref_producer.get(ref, -1)
            if start <= prod_idx < end:
                prod_node = plan.nodes[prod_idx]
                _, _, out_port = ref.partition("/")
                out_port_idx = prod_node.outputs.index(out_port)
                node_edges.append(("local", prod_idx - start, out_port_idx))
            else:
                ext_idx = ext_in_map.get(ref)
                if ext_idx is None:
                    ext_idx = len(ext_in_refs)
                    ext_in_map[ref] = ext_idx
                    ext_in_refs.append(ref)
                node_edges.append(("ext", ext_idx))
        rel_edges.append(tuple(node_edges))

    live_out_refs: list[str] = []
    live_out_rel: list[tuple[int, int]] = []
    for rel_i in range(length):
        node = plan.nodes[start + rel_i]
        for out_port_idx, out_port in enumerate(node.outputs):
            ref = f"node:{node.id}/{out_port}"
            if ref in output_refs or last_use_index.get(ref, -1) >= end:
                live_out_refs.append(ref)
                live_out_rel.append((rel_i, out_port_idx))

    if not live_out_refs:
        return None

    # Record intra-block parameter & buffer aliasing topology across all L nodes.
    seen_ids: dict[int, int] = {}
    intra_aliases: list[int] = []
    for rel_i in range(length):
        node = plan.nodes[start + rel_i]
        layer = source.nodes[f"n_{node.id}"]
        for _, p in layer.named_parameters(remove_duplicate=False):
            tid = id(p)
            if tid not in seen_ids:
                seen_ids[tid] = len(seen_ids)
            intra_aliases.append(seen_ids[tid])
        for _, b in layer.named_buffers(remove_duplicate=False):
            tid = id(b)
            if tid not in seen_ids:
                seen_ids[tid] = len(seen_ids)
            intra_aliases.append(seen_ids[tid])

    block_sig = (
        node_sigs[start:end],
        tuple(rel_edges),
        tuple(live_out_rel),
        tuple(intra_aliases),
    )
    return block_sig, tuple(ext_in_refs), tuple(live_out_refs)


def _select_non_overlapping(starts: list[int], length: int) -> list[int]:
    chosen: list[int] = []
    next_free = 0
    for s in sorted(starts):
        if s >= next_free:
            chosen.append(s)
            next_free = s + length
    return chosen


def _detect_graph_region_groups(
    source: _runtime.GraphModule,
    *,
    min_instances: int = 2,
) -> list[_RegionGroup]:
    """Detect maximal non-overlapping structurally isomorphic repeated block groups."""
    plan = source.plan
    n = len(plan.nodes)
    if n < min_instances:
        return []

    node_sigs_list: list[Any] = []
    eligible: list[bool] = []
    heavy_single: list[bool] = []
    has_params_list: list[bool] = []
    ref_producer: dict[str, int] = {}
    last_use_index: dict[str, int] = {}
    output_refs = frozenset(entry["ref"] for entry in plan.outputs.values())

    for idx, node in enumerate(plan.nodes):
        sig, elig, heavy, has_p = _node_structural_signature(source, idx)
        node_sigs_list.append(sig)
        eligible.append(elig)
        heavy_single.append(heavy)
        has_params_list.append(has_p)
        for out_port in node.outputs:
            ref_producer[f"node:{node.id}/{out_port}"] = idx
        for ref in node.inputs.values():
            last_use_index[ref] = idx

    node_sigs = tuple(node_sigs_list)
    max_len = min(_MAX_REGION_LENGTH, n // min_instances)

    # Candidate groups keyed by exact structural block signature.
    candidates: list[tuple[Any, int, list[_BlockInstance]]] = []

    for length in range(1, max_len + 1):
        buckets: dict[tuple[Any, ...], list[int]] = {}
        for s in range(0, n - length + 1):
            if not all(eligible[s : s + length]):
                continue
            if length == 1 and not heavy_single[s]:
                continue
            if length == 2 and not any(has_params_list[s : s + length]):
                continue
            key = node_sigs[s : s + length]
            buckets.setdefault(key, []).append(s)

        surviving_any = False
        for starts in buckets.values():
            if len(starts) < min_instances:
                continue
            if len(_select_non_overlapping(starts, length)) < min_instances:
                continue
            surviving_any = True

            by_block_sig: dict[Any, list[_BlockInstance]] = {}
            for s in starts:
                info = _block_interface_and_signature(
                    source, node_sigs, ref_producer, last_use_index, output_refs, s, length
                )
                if info is None:
                    continue
                bsig, ext_in, live_out = info
                by_block_sig.setdefault(bsig, []).append(
                    _BlockInstance(start=s, length=length, ext_in_refs=ext_in, live_out_refs=live_out)
                )

            for bsig, insts in by_block_sig.items():
                if len(insts) < min_instances:
                    continue
                by_start = {inst.start: inst for inst in insts}
                chosen_starts = _select_non_overlapping(list(by_start), length)
                if len(chosen_starts) >= min_instances:
                    candidates.append((bsig, length, [by_start[s] for s in chosen_starts]))

        if not surviving_any and length >= 2:
            # No repeating L-gram exists, so no longer repeating block can exist.
            break

    if not candidates:
        return []

    # Greedily select non-overlapping region groups maximizing (coverage = K * L, K, -L).
    # Breaking ties by larger K automatically selects the atomic period (e.g. 12x 6-node
    # blocks rather than 6x 12-node double-blocks or 2x 36-node mega-blocks).
    covered = [False] * n
    selected: list[_RegionGroup] = []

    while True:
        best_score: tuple[int, int, int] | None = None
        best_choice: tuple[Any, int, list[_BlockInstance]] | None = None

        for bsig, length, insts in candidates:
            free_starts = [inst.start for inst in insts if not any(covered[inst.start : inst.start + length])]
            if len(free_starts) < min_instances:
                continue
            chosen_starts = _select_non_overlapping(free_starts, length)
            k = len(chosen_starts)
            if k < min_instances:
                continue
            score = (k * length, k, -length)
            if best_score is None or score > best_score:
                by_start = {inst.start: inst for inst in insts}
                best_score = score
                best_choice = (bsig, length, [by_start[s] for s in chosen_starts])

        if best_choice is None:
            break

        bsig, length, chosen_insts = best_choice
        for inst in chosen_insts:
            for idx in range(inst.start, inst.start + length):
                covered[idx] = True

        first = chosen_insts[0]
        op_seq = tuple(source._alias(plan.nodes[i].op) for i in range(first.start, first.start + length))
        selected.append(
            _RegionGroup(
                region_id=f"region_{len(selected)}",
                signature_hash=_hash_signature(bsig),
                length=length,
                op_sequence=op_seq,
                instances=tuple(chosen_insts),
            )
        )

    # Order regions by first appearance in the graph for readable stats.
    selected.sort(key=lambda g: g.instances[0].start)
    return [
        _RegionGroup(
            region_id=f"region_{i}",
            signature_hash=g.signature_hash,
            length=g.length,
            op_sequence=g.op_sequence,
            instances=g.instances,
        )
        for i, g in enumerate(selected)
    ]


def _opt_step_structural_signature(
    source: _runtime.GraphModule,
    opt_graph: Any,
    step: Any,
    step_obj: Any,
    plan_idx_by_id: Mapping[str, int],
) -> tuple[Any, bool, bool, bool]:
    """Compute canonical structural signature and eligibility flags for one ``_OptStep``."""
    if step.kind == "node":
        assert step.node is not None
        sig, elig, heavy, has_p = _node_structural_signature(source, plan_idx_by_id[step.node.id])
        return ("node", sig, len(step.table_deps)), elig, heavy, has_p

    ref_mods = _collect_opt_step_ref_modules(step, step_obj)
    seen_ids: dict[int, int] = {}
    param_spec = []
    buf_spec = []
    cfg_spec = []
    has_absorbed = False
    for r_idx, mod in enumerate(ref_mods):
        if any(getattr(m, "_weight_absorption", False) for m in mod.modules()):
            has_absorbed = True
        cfg_spec.append((r_idx, _node_runtime_config(mod)))
        for pname, p in mod.named_parameters(remove_duplicate=False):
            tid = id(p)
            if tid not in seen_ids:
                seen_ids[tid] = len(seen_ids)
            param_spec.append((r_idx, pname, tuple(p.shape), str(p.dtype), bool(p.requires_grad), p.device.type, seen_ids[tid]))
        for bname, b in mod.named_buffers(remove_duplicate=False):
            tid = id(b)
            if tid not in seen_ids:
                seen_ids[tid] = len(seen_ids)
            buf_spec.append((r_idx, bname, tuple(b.shape), str(b.dtype), b.device.type, seen_ids[tid]))

    has_hooks = any(
        _has_hooks_recursive(source.nodes[f"n_{nid}"])
        for nid in step.source_node_ids
        if f"n_{nid}" in source.nodes
    )
    has_higher_order = any(
        _contains_higher_order_ad(opt_graph.nodes_by_id[nid])
        for nid in step.source_node_ids
        if nid in opt_graph.nodes_by_id
    )
    in_shapes = tuple(tuple(opt_graph.ref_shapes.get(r, ())) for r in step.inputs)
    out_shapes = tuple(tuple(opt_graph.ref_shapes.get(r, ())) for r in step.outputs)
    sig = (
        "opt",
        step.kind,
        step.op,
        _canonical_opt_spec(step.spec),
        in_shapes,
        out_shapes,
        len(step.table_deps),
        tuple(cfg_spec),
        tuple(param_spec),
        tuple(buf_spec),
    )
    eligible = (
        (not has_hooks)
        and (not has_absorbed)
        and (not has_higher_order)
        and step.kind != "horizontal_adaln_mod"
    )
    heavy_single = (
        step.kind in ("fused_attention", "fused_swiglu", "vectorized_chunk", "horizontal_linear", "horizontal_linear_swiglu")
        or len(param_spec) >= 3
    )
    has_params = len(param_spec) > 0
    return sig, eligible, heavy_single, has_params


def _opt_block_interface_and_signature(
    source: _runtime.GraphModule,
    opt_graph: Any,
    steps_callables: tuple[Any, ...],
    step_sigs: tuple[Any, ...],
    ref_producer: Mapping[str, int],
    last_use_index: Mapping[str, int],
    output_refs: frozenset[str],
    start: int,
    length: int,
) -> tuple[Any, tuple[str, ...], tuple[str, ...]] | None:
    end = start + length
    ext_in_map: dict[str, int] = {}
    ext_in_refs: list[str] = []
    rel_edges: list[tuple[Any, ...]] = []

    for rel_i in range(length):
        step = opt_graph.steps[start + rel_i]
        step_edges: list[Any] = []
        for ref in _opt_step_all_inputs(step):
            prod_idx = ref_producer.get(ref, -1)
            if start <= prod_idx < end:
                prod_step = opt_graph.steps[prod_idx]
                out_port_idx = prod_step.outputs.index(ref)
                step_edges.append(("local", prod_idx - start, out_port_idx))
            else:
                ext_idx = ext_in_map.get(ref)
                if ext_idx is None:
                    ext_idx = len(ext_in_refs)
                    ext_in_map[ref] = ext_idx
                    ext_in_refs.append(ref)
                step_edges.append(("ext", ext_idx))
        rel_edges.append(tuple(step_edges))

    live_out_refs: list[str] = []
    live_out_rel: list[tuple[int, int]] = []
    for rel_i in range(length):
        step = opt_graph.steps[start + rel_i]
        for out_port_idx, ref in enumerate(step.outputs):
            if ref in output_refs or last_use_index.get(ref, -1) >= end:
                live_out_refs.append(ref)
                live_out_rel.append((rel_i, out_port_idx))

    if not live_out_refs:
        return None

    seen_ids: dict[int, int] = {}
    intra_aliases: list[int] = []
    for rel_i in range(length):
        g_idx = start + rel_i
        step = opt_graph.steps[g_idx]
        step_obj = steps_callables[g_idx]
        mods = (source.nodes[f"n_{step.node.id}"],) if step.kind == "node" else _collect_opt_step_ref_modules(step, step_obj)
        for mod in mods:
            for _, p in mod.named_parameters(remove_duplicate=False):
                tid = id(p)
                if tid not in seen_ids:
                    seen_ids[tid] = len(seen_ids)
                intra_aliases.append(seen_ids[tid])
            for _, b in mod.named_buffers(remove_duplicate=False):
                tid = id(b)
                if tid not in seen_ids:
                    seen_ids[tid] = len(seen_ids)
                intra_aliases.append(seen_ids[tid])

    block_sig = (
        step_sigs[start:end],
        tuple(rel_edges),
        tuple(live_out_rel),
        tuple(intra_aliases),
    )
    return block_sig, tuple(ext_in_refs), tuple(live_out_refs)


def _detect_opt_region_groups(
    source: _runtime.GraphModule,
    opt_graph: Any,
    steps_callables: tuple[Any, ...],
    *,
    min_instances: int = 2,
) -> list[_RegionGroup]:
    """Detect maximal non-overlapping structurally isomorphic repeated blocks on an ``_OptGraph``."""
    steps = opt_graph.steps
    n = len(steps)
    if n < min_instances:
        return []

    plan_idx_by_id = {node.id: i for i, node in enumerate(source.plan.nodes)}
    step_sigs_list: list[Any] = []
    eligible: list[bool] = []
    heavy_single: list[bool] = []
    has_params_list: list[bool] = []
    ref_producer: dict[str, int] = {}
    last_use_index: dict[str, int] = {}
    output_refs = frozenset(opt_graph.output_refs.values())

    for idx, (step, step_obj) in enumerate(zip(steps, steps_callables)):
        sig, elig, heavy, has_p = _opt_step_structural_signature(
            source, opt_graph, step, step_obj, plan_idx_by_id
        )
        step_sigs_list.append(sig)
        eligible.append(elig)
        heavy_single.append(heavy)
        has_params_list.append(has_p)
        for out_ref in step.outputs:
            ref_producer[out_ref] = idx
        for ref in _opt_step_all_inputs(step):
            last_use_index[ref] = idx

    step_sigs = tuple(step_sigs_list)
    max_len = min(_MAX_REGION_LENGTH, n // min_instances)
    candidates: list[tuple[Any, int, list[_BlockInstance]]] = []

    for length in range(1, max_len + 1):
        buckets: dict[tuple[Any, ...], list[int]] = {}
        for s in range(0, n - length + 1):
            if not all(eligible[s : s + length]):
                continue
            if length == 1 and not heavy_single[s]:
                continue
            if length == 2 and not any(has_params_list[s : s + length]):
                continue
            key = step_sigs[s : s + length]
            buckets.setdefault(key, []).append(s)

        surviving_any = False
        for starts in buckets.values():
            if len(starts) < min_instances:
                continue
            if len(_select_non_overlapping(starts, length)) < min_instances:
                continue
            surviving_any = True

            by_block_sig: dict[Any, list[_BlockInstance]] = {}
            for s in starts:
                info = _opt_block_interface_and_signature(
                    source,
                    opt_graph,
                    steps_callables,
                    step_sigs,
                    ref_producer,
                    last_use_index,
                    output_refs,
                    s,
                    length,
                )
                if info is None:
                    continue
                bsig, ext_in, live_out = info
                by_block_sig.setdefault(bsig, []).append(
                    _BlockInstance(start=s, length=length, ext_in_refs=ext_in, live_out_refs=live_out)
                )

            for bsig, insts in by_block_sig.items():
                if len(insts) < min_instances:
                    continue
                by_start = {inst.start: inst for inst in insts}
                chosen_starts = _select_non_overlapping(list(by_start), length)
                if len(chosen_starts) >= min_instances:
                    candidates.append((bsig, length, [by_start[s] for s in chosen_starts]))

        if not surviving_any and length >= 2:
            break

    if not candidates:
        return []

    covered = [False] * n
    selected: list[_RegionGroup] = []

    while True:
        best_score: tuple[int, int, int] | None = None
        best_choice: tuple[Any, int, list[_BlockInstance]] | None = None

        for bsig, length, insts in candidates:
            free_starts = [inst.start for inst in insts if not any(covered[inst.start : inst.start + length])]
            if len(free_starts) < min_instances:
                continue
            chosen_starts = _select_non_overlapping(free_starts, length)
            k = len(chosen_starts)
            if k < min_instances:
                continue
            score = (k * length, k, -length)
            if best_score is None or score > best_score:
                by_start = {inst.start: inst for inst in insts}
                best_score = score
                best_choice = (bsig, length, [by_start[s] for s in chosen_starts])

        if best_choice is None:
            break

        bsig, length, chosen_insts = best_choice
        for inst in chosen_insts:
            for idx in range(inst.start, inst.start + length):
                covered[idx] = True

        first = chosen_insts[0]
        op_seq = tuple(steps[i].op for i in range(first.start, first.start + length))
        selected.append(
            _RegionGroup(
                region_id=f"region_{len(selected)}",
                signature_hash=_hash_signature(bsig),
                length=length,
                op_sequence=op_seq,
                instances=tuple(chosen_insts),
            )
        )

    selected.sort(key=lambda g: g.instances[0].start)
    return [
        _RegionGroup(
            region_id=f"region_{i}",
            signature_hash=g.signature_hash,
            length=g.length,
            op_sequence=g.op_sequence,
            instances=g.instances,
        )
        for i, g in enumerate(selected)
    ]


def detect_regions(
    model: _runtime.GraphModule,
    *,
    min_instances: int = 2,
) -> tuple[RegionInfo, ...]:
    """Detect structurally isomorphic repeated blocks and recurrent loop bodies in ``model``."""
    source = _unwrap_graph_module(model, "detect_regions")

    groups = _detect_graph_region_groups(source, min_instances=min_instances)
    regions: list[RegionInfo] = []
    covered_nodes: set[int] = set()
    for g in groups:
        node_ids_per_inst = tuple(
            tuple(source.plan.nodes[i].id for i in range(inst.start, inst.start + inst.length))
            for inst in g.instances
        )
        for inst in g.instances:
            covered_nodes.update(range(inst.start, inst.start + inst.length))
        regions.append(
            RegionInfo(
                region_id=g.region_id,
                signature_hash=g.signature_hash,
                node_count=g.length,
                instances=len(g.instances),
                node_ids_per_instance=node_ids_per_inst,
                op_sequence=g.op_sequence,
                source="graph",
            )
        )

    # Also detect LoopModule bodies (one compiled body executed for `default_steps` iterations).
    for idx, node in enumerate(source.plan.nodes):
        if idx in covered_nodes or node.op != LOOP_OP:
            continue
        layer = source.nodes[f"n_{node.id}"]
        if (
            isinstance(layer, _runtime.LoopModule)
            and layer.default_steps >= min_instances
            and layer.kv_mode != "reuse_first"
            and not _has_hooks_recursive(layer)
            and not _contains_higher_order_ad(node)
        ):
            body_nodes = layer.body.plan.nodes
            body_ids = tuple(bn.id for bn in body_nodes)
            body_ops = tuple(layer.body._alias(bn.op) for bn in body_nodes)
            regions.append(
                RegionInfo(
                    region_id=f"loop_{node.id}",
                    signature_hash=layer.body.plan.semantic_digest[:16],
                    node_count=len(body_nodes),
                    instances=layer.default_steps,
                    node_ids_per_instance=tuple(body_ids for _ in range(layer.default_steps)),
                    op_sequence=body_ops,
                    source="loop",
                )
            )
    return tuple(regions)


# ---------------------------------------------------------------------------
# Compiled execution units with safe fallback diagnostics
# ---------------------------------------------------------------------------


def _build_torch_compile_kwargs(
    *,
    mode: str,
    backend: str,
    fullgraph: bool,
    dynamic: bool | None,
    options: Mapping[str, Any] | None,
    disable: bool,
    device_type: str,
) -> tuple[dict[str, Any], bool]:
    """Translate HNDL compile presets into ``torch.compile`` keyword arguments."""
    kwargs: dict[str, Any] = {
        "backend": backend,
        "fullgraph": fullgraph,
        "dynamic": dynamic,
        "disable": disable,
    }
    uses_cudagraphs = False

    if disable or backend != "inductor":
        if options is not None:
            kwargs["options"] = dict(options)
        return kwargs, False

    mode_opts: dict[str, Any] = {}
    try:
        listed = torch._inductor.list_mode_options()
        if mode in listed:
            mode_opts = dict(listed[mode])
    except Exception:
        if mode == "reduce-overhead":
            mode_opts = {"triton.cudagraphs": True}
        elif mode == "max-autotune-no-cudagraphs":
            mode_opts = {"max_autotune": True, "coordinate_descent_tuning": True}
        elif mode == "max-autotune":
            mode_opts = {
                "max_autotune": True,
                "triton.cudagraphs": True,
                "coordinate_descent_tuning": True,
            }

    if options is not None:
        merged = {**mode_opts, **dict(options)}
    else:
        merged = dict(mode_opts)

    uses_cudagraphs = bool(merged.get("triton.cudagraphs", False)) and device_type == "cuda"
    if uses_cudagraphs:
        try:
            import torch._inductor.config as inductor_cfg
            if hasattr(inductor_cfg.triton, "cudagraph_trees_generation_cloning"):
                merged.setdefault("triton.cudagraph_trees_generation_cloning", "user_visible")
        except Exception:
            pass

    if merged:
        kwargs["options"] = merged
    else:
        kwargs["mode"] = mode
    return kwargs, uses_cudagraphs


class _CompiledUnit:
    """Wraps one callable compiled via ``torch.compile`` with lazy stats & safe fallback."""

    def __init__(
        self,
        label: str,
        eager_fn,
        *,
        compile_kwargs: dict[str, Any],
        fallback: bool,
        stats: CompileStats,
        warn_on_fallback: bool = True,
    ):
        self.label = label
        self._eager_fn = eager_fn
        self._compile_kwargs = dict(compile_kwargs)
        self._fallback = fallback
        self._stats = stats
        self._warn_on_fallback = warn_on_fallback
        self._compiled_once = False
        self._active_fn = (
            eager_fn
            if compile_kwargs.get("disable", False)
            else torch.compile(eager_fn, **self._compile_kwargs)
        )

    def _record_fallback(self, reason: str, *, eager: bool = False) -> None:
        self._stats.fallback_count += 1
        self._stats.fallback_reasons = (*self._stats.fallback_reasons, reason)
        self._stats.effective_fullgraph = False
        if eager:
            self._stats.eager_fallback = True
        if self._warn_on_fallback:
            warnings.warn(f"hndl.compile fallback ({reason})", RuntimeWarning, stacklevel=4)

    def __call__(self, *args: Any) -> Any:
        if self._compiled_once:
            try:
                return self._active_fn(*args)
            except Exception as exc:
                return self._handle_exception(exc, args, first_call=False)

        t0 = time.perf_counter()
        gb_before = _graph_break_count()
        try:
            out = self._active_fn(*args)
        except Exception as exc:
            out = self._handle_exception(exc, args, first_call=True)

        elapsed = time.perf_counter() - t0
        gb_after = _graph_break_count()
        self._stats.graph_breaks += max(0, gb_after - gb_before)
        self._stats.compile_count += 1
        if self._stats.cold_compile_time_s is None:
            self._stats.cold_compile_time_s = elapsed
        else:
            self._stats.cold_compile_time_s += elapsed
        self._compiled_once = True
        return out

    def _handle_exception(self, exc: Exception, args: tuple[Any, ...], *, first_call: bool) -> Any:
        fallback_excs = _dynamo_fallback_exc_types()
        is_compiler_err = (
            (bool(fallback_excs) and isinstance(exc, fallback_excs))
            or type(exc).__module__.startswith(("torch._dynamo", "torch._inductor", "torch._functorch"))
        )
        if not self._fallback or not is_compiler_err:
            raise exc
        gb_before = _graph_break_count() if not first_call else 0
        if self._compile_kwargs.get("fullgraph", False):
            reason = f"{self.label}: fullgraph=True -> fullgraph=False ({_short_error_reason(exc)})"
            self._record_fallback(reason, eager=False)
            relaxed = dict(self._compile_kwargs, fullgraph=False)
            self._compile_kwargs = relaxed
            self._active_fn = torch.compile(self._eager_fn, **relaxed)
            try:
                out = self._active_fn(*args)
            except Exception as exc2:
                is_compiler_err2 = (
                    (bool(fallback_excs) and isinstance(exc2, fallback_excs))
                    or type(exc2).__module__.startswith(("torch._dynamo", "torch._inductor", "torch._functorch"))
                )
                if not is_compiler_err2:
                    raise
                reason2 = f"{self.label}: fullgraph=False -> eager ({_short_error_reason(exc2)})"
                self._record_fallback(reason2, eager=True)
                self._active_fn = self._eager_fn
                out = self._active_fn(*args)
        else:
            reason = f"{self.label}: compile -> eager ({_short_error_reason(exc)})"
            self._record_fallback(reason, eager=True)
            self._active_fn = self._eager_fn
            out = self._active_fn(*args)
        if not first_call:
            self._stats.graph_breaks += max(0, _graph_break_count() - gb_before)
        return out


class _RegionalInstanceRunner(nn.Module):
    """FX leaf module invoking a shared compiled canonical block template with one instance's live state."""

    def __init__(
        self,
        unit: _CompiledUnit,
        live_modules: tuple[nn.Module, ...],
        n_inputs: int,
    ):
        super().__init__()
        object.__setattr__(self, "_unit", unit)
        object.__setattr__(self, "_live_modules", live_modules)
        self._n_inputs = n_inputs
        object.__setattr__(self, "_cached_state", _extract_unique_state(live_modules))

    def refresh_state(self) -> None:
        object.__setattr__(self, "_cached_state", _extract_unique_state(self._live_modules))

    def forward(self, *inputs: torch.Tensor) -> Any:
        state = self._cached_state
        if not state:
            return self._unit(*inputs)
        return self._unit(*inputs, *state)


class _SegmentRunner(nn.Module):
    """FX leaf module invoking one compiled non-regional FX segment."""

    def __init__(self, unit: _CompiledUnit, segment_fx: fx.GraphModule):
        super().__init__()
        object.__setattr__(self, "_unit", unit)
        object.__setattr__(self, "_segment_fx", segment_fx)

    def forward(self, *inputs: torch.Tensor) -> Any:
        return self._unit(*inputs)


class _EagerNodeRunner(nn.Module):
    """FX leaf module executing a hooked node directly on its live module."""

    def __init__(self, layer: nn.Module):
        super().__init__()
        object.__setattr__(self, "_layer", layer)

    def forward(self, *inputs: torch.Tensor) -> Any:
        return self._layer(*inputs)


# ---------------------------------------------------------------------------
# Regional FX planner (builds outer FX GraphModule + shared compiled regions)
# ---------------------------------------------------------------------------


def _build_segmented_plan(
    source: _runtime.GraphModule,
    *,
    groups: list[_RegionGroup],
    compile_kwargs: dict[str, Any],
    fallback: bool,
    stats: CompileStats,
    warn_on_fallback: bool,
    regional_loops: bool,
) -> tuple[
    fx.GraphModule,
    list[nn.Module],
    list[_RegionalInstanceRunner],
    list[RegionInfo],
    int,
    int,
]:
    """Partition ``source.plan`` into compiled canonical regions, segments, and eager islands."""
    plan = source.plan
    n = len(plan.nodes)
    isolate_higher_order = fallback and not compile_kwargs.get("disable", False)

    # Map each starting node index of a regional block instance to (group_idx, inst_idx, inst).
    instance_at_start: dict[int, tuple[int, int, _BlockInstance]] = {}
    node_to_region: dict[int, int] = {}
    for g_idx, g in enumerate(groups):
        for inst_idx, inst in enumerate(g.instances):
            instance_at_start[inst.start] = (g_idx, inst_idx, inst)
            for idx in range(inst.start, inst.start + inst.length):
                node_to_region[idx] = g_idx

    # Build ONE canonical meta-template FX GraphModule + ONE _CompiledUnit per unique region group.
    region_units: list[_CompiledUnit] = []
    region_templates: list[fx.GraphModule] = []
    region_infos: list[RegionInfo] = []
    compiled_unit_count = 0

    for g in groups:
        inst0 = g.instances[0]
        inst0_indices = tuple(range(inst0.start, inst0.start + inst0.length))
        inst0_fx, inst0_mods, inst0_prefixes = _lower_slice_to_fx(
            source,
            inst0_indices,
            inst0.ext_in_refs,
            inst0.live_out_refs,
            canonical_names=True,
            lower_structured=True,
        )
        slot_map, n_slots = _extract_state_slot_spec(inst0_mods, inst0_prefixes)
        template_fx = _detach_template_to_meta(copy.deepcopy(inst0_fx))
        template_fx.train(source.training)
        region_templates.append(template_fx)

        n_in = len(inst0.ext_in_refs)
        if n_slots == 0:
            def _make_stateless_fn(tpl: fx.GraphModule):
                def _run(*args: torch.Tensor) -> Any:
                    return tpl(*args)
                return _run
            template_callable = _make_stateless_fn(template_fx)
        else:
            def _make_stateful_fn(
                tpl: fx.GraphModule,
                smap: tuple[tuple[str, int], ...],
                num_in: int,
            ):
                def _run(*args: torch.Tensor) -> Any:
                    in_tensors = args[:num_in]
                    state_tensors = args[num_in:]
                    state_dict = {k: state_tensors[slot] for k, slot in smap}
                    return torch.func.functional_call(tpl, state_dict, in_tensors)
                return _run
            template_callable = _make_stateful_fn(template_fx, slot_map, n_in)

        unit = _CompiledUnit(
            label=g.region_id,
            eager_fn=template_callable,
            compile_kwargs=compile_kwargs,
            fallback=fallback,
            stats=stats,
            warn_on_fallback=warn_on_fallback,
        )
        region_units.append(unit)
        compiled_unit_count += 1
        region_infos.append(
            RegionInfo(
                region_id=g.region_id,
                signature_hash=g.signature_hash,
                node_count=g.length,
                instances=len(g.instances),
                node_ids_per_instance=tuple(
                    tuple(plan.nodes[i].id for i in range(inst.start, inst.start + inst.length))
                    for inst in g.instances
                ),
                op_sequence=g.op_sequence,
                source="graph",
            )
        )

    # Precompute liveness for non-regional segment output detection.
    output_refs = frozenset(entry["ref"] for entry in plan.outputs.values())
    ref_producer: dict[str, int] = {}
    last_use_index: dict[str, int] = {}
    for idx, node in enumerate(plan.nodes):
        for out_port in node.outputs:
            ref_producer[f"node:{node.id}/{out_port}"] = idx
        for ref in node.inputs.values():
            last_use_index[ref] = idx

    # Build top-level orchestrator torch.fx.GraphModule combining regional
    # instances and non-regional compiled segments.
    outer_root = _FXRoot()
    outer_root.training = source.training
    outer_graph = fx.Graph()

    arg_names = _valid_arg_names(source._input_names)
    env: dict[str, fx.Node] = {}
    for port_name, arg_name in zip(source._input_names, arg_names):
        env[f"input:{port_name}"] = outer_graph.placeholder(arg_name)

    trainable_submodules: list[nn.Module] = [*region_templates]
    instance_runners: list[_RegionalInstanceRunner] = []
    loop_region_coverage = 0
    seg_counter = 0

    def _make_loop_regional_unit(loop_node, loop_mod: _runtime.LoopModule, body_fx: fx.GraphModule):
        nonlocal compiled_unit_count, loop_region_coverage
        if loop_mod.default_steps < 2 or loop_mod.kv_mode == "reuse_first" or _has_hooks_recursive(loop_mod):
            return None
        trainable_submodules.append(body_fx)
        body_unit = _CompiledUnit(
            label=f"loop_{loop_node.id}",
            eager_fn=body_fx,
            compile_kwargs=compile_kwargs,
            fallback=fallback,
            stats=stats,
            warn_on_fallback=warn_on_fallback,
        )
        compiled_unit_count += 1
        body_nodes = loop_mod.body.plan.nodes
        body_ids = tuple(bn.id for bn in body_nodes)
        body_ops = tuple(loop_mod.body._alias(bn.op) for bn in body_nodes)
        region_infos.append(
            RegionInfo(
                region_id=f"loop_{loop_node.id}",
                signature_hash=loop_mod.body.plan.semantic_digest[:16],
                node_count=len(body_nodes),
                instances=loop_mod.default_steps,
                node_ids_per_instance=tuple(body_ids for _ in range(loop_mod.default_steps)),
                op_sequence=body_ops,
                source="loop",
            )
        )
        loop_region_coverage += 1
        return body_unit

    def _flush_segment(seg_indices: list[int]) -> None:
        nonlocal seg_counter, compiled_unit_count
        if not seg_indices:
            return
        seg_set = set(seg_indices)
        seg_end = seg_indices[-1] + 1

        ext_in_seen: set[str] = set()
        ext_in_refs: list[str] = []
        for idx in seg_indices:
            node = plan.nodes[idx]
            for port in source._port_orders[node.id]:
                ref = node.inputs[port]
                if ref_producer.get(ref, -1) not in seg_set and ref not in ext_in_seen:
                    ext_in_seen.add(ref)
                    ext_in_refs.append(ref)

        live_out_refs: list[str] = []
        for idx in seg_indices:
            node = plan.nodes[idx]
            for out_port in node.outputs:
                ref = f"node:{node.id}/{out_port}"
                if ref in output_refs or last_use_index.get(ref, -1) >= seg_end:
                    live_out_refs.append(ref)

        if not live_out_refs:
            return

        seg_fx, _, _ = _lower_slice_to_fx(
            source,
            tuple(seg_indices),
            tuple(ext_in_refs),
            tuple(live_out_refs),
            canonical_names=False,
            lower_structured=True,
            loop_regional_factory=None,
        )
        trainable_submodules.append(seg_fx)
        seg_label = f"segment_{seg_counter}"
        seg_unit = _CompiledUnit(
            label=seg_label,
            eager_fn=seg_fx,
            compile_kwargs=compile_kwargs,
            fallback=fallback,
            stats=stats,
            warn_on_fallback=warn_on_fallback,
        )
        compiled_unit_count += 1
        runner = _SegmentRunner(seg_unit, seg_fx)
        sub_name = f"seg_{seg_counter}"
        seg_counter += 1
        outer_root.add_module(sub_name, runner)
        bound = tuple(env[ref] for ref in ext_in_refs)
        raw = outer_graph.call_module(sub_name, args=bound)
        if len(live_out_refs) == 1:
            env[live_out_refs[0]] = raw
        else:
            for out_idx, ref in enumerate(live_out_refs):
                env[ref] = outer_graph.call_function(operator.getitem, args=(raw, out_idx))

    cursor = 0
    pending_segment: list[int] = []

    while cursor < n:
        if cursor in instance_at_start:
            _flush_segment(pending_segment)
            pending_segment = []

            g_idx, inst_idx, inst = instance_at_start[cursor]
            inst_indices = tuple(range(inst.start, inst.start + inst.length))
            # Build adapted modules for this instance so live tensors match template slot order.
            live_mods = tuple(
                _adapt_node_module(source, plan.nodes[i], lower_structured=True)
                for i in inst_indices
            )
            runner = _RegionalInstanceRunner(
                unit=region_units[g_idx],
                live_modules=live_mods,
                n_inputs=len(inst.ext_in_refs),
            )
            instance_runners.append(runner)
            sub_name = f"reg_{g_idx}_inst_{inst_idx}"
            outer_root.add_module(sub_name, runner)
            bound = tuple(env[ref] for ref in inst.ext_in_refs)
            raw = outer_graph.call_module(sub_name, args=bound)
            if len(inst.live_out_refs) == 1:
                env[inst.live_out_refs[0]] = raw
            else:
                for out_idx, ref in enumerate(inst.live_out_refs):
                    env[ref] = outer_graph.call_function(operator.getitem, args=(raw, out_idx))
            cursor += inst.length
            continue

        node = plan.nodes[cursor]
        layer = source.nodes[f"n_{node.id}"]
        # A regional LoopModule body runs outside a compiled segment to avoid nested torch.compile.
        if (
            regional_loops
            and node.op == LOOP_OP
            and isinstance(layer, _runtime.LoopModule)
            and layer.default_steps >= 2
            and layer.kv_mode != "reuse_first"
            and not _has_hooks_recursive(layer)
            and not _contains_higher_order_ad(node)
        ):
            _flush_segment(pending_segment)
            pending_segment = []

            adapted_loop = _adapt_node_module(
                source,
                node,
                lower_structured=True,
                loop_regional_factory=_make_loop_regional_unit,
            )
            trainable_submodules.append(adapted_loop)
            sub_name = f"loop_{node.id}"
            outer_root.add_module(sub_name, adapted_loop)
            bound = tuple(env[node.inputs[port]] for port in source._port_orders[node.id])
            raw = outer_graph.call_module(sub_name, args=bound)
            if len(node.outputs) == 1:
                env[f"node:{node.id}/{node.outputs[0]}"] = raw
            else:
                unpacked = outer_graph.call_function(_unpack_many, args=(raw, tuple(node.outputs)))
                for out_idx, out_port in enumerate(node.outputs):
                    env[f"node:{node.id}/{out_port}"] = outer_graph.call_function(
                        operator.getitem, args=(unpacked, out_idx)
                    )
            cursor += 1
            continue

        # Isolate higher-order AD / vmap ops (grad_block, jvp_block, ttt_block) as eager
        # islands when fallback=True, because AOTAutograd cannot double-backward / vmap-grad them.
        if isolate_higher_order and _contains_higher_order_ad(node):
            _flush_segment(pending_segment)
            pending_segment = []

            alias = source._alias(node.op)
            reason = f"node {node.id!r} ({alias}): kept eager (higher-order AD/vmap unsupported by AOTAutograd)"
            stats.fallback_count += 1
            stats.fallback_reasons = (*stats.fallback_reasons, reason)
            stats.effective_fullgraph = False
            stats.eager_fallback = True
            if warn_on_fallback:
                warnings.warn(f"hndl.compile fallback ({reason})", RuntimeWarning, stacklevel=4)

            sub_name = f"eager_{node.id}"
            adapted = _CheckpointedNode(layer) if node.id in source.checkpoint_nodes else _EagerNodeRunner(layer)
            trainable_submodules.append(adapted)
            outer_root.add_module(sub_name, adapted)
            bound = tuple(env[node.inputs[port]] for port in source._port_orders[node.id])
            raw = outer_graph.call_module(sub_name, args=bound)
            if len(node.outputs) == 1:
                out_port = node.outputs[0]
                env[f"node:{node.id}/{out_port}"] = outer_graph.call_function(_unpack_one, args=(raw, out_port))
            else:
                unpacked = outer_graph.call_function(_unpack_many, args=(raw, tuple(node.outputs)))
                for out_idx, out_port in enumerate(node.outputs):
                    env[f"node:{node.id}/{out_port}"] = outer_graph.call_function(
                        operator.getitem, args=(unpacked, out_idx)
                    )
            cursor += 1
            continue

        # Hooked nodes execute eagerly on their live module when fallback=True so hooks always fire cleanly.
        if fallback and _has_hooks_recursive(layer):
            _flush_segment(pending_segment)
            pending_segment = []

            reason = f"node {node.id!r} ({source._alias(node.op)}): kept eager to preserve PyTorch hooks"
            stats.fallback_count += 1
            stats.fallback_reasons = (*stats.fallback_reasons, reason)
            stats.effective_fullgraph = False

            sub_name = f"hooked_{node.id}"
            adapted = _CheckpointedNode(layer) if node.id in source.checkpoint_nodes else _EagerNodeRunner(layer)
            trainable_submodules.append(adapted)
            outer_root.add_module(sub_name, adapted)
            bound = tuple(env[node.inputs[port]] for port in source._port_orders[node.id])
            raw = outer_graph.call_module(sub_name, args=bound)
            if len(node.outputs) == 1:
                out_port = node.outputs[0]
                env[f"node:{node.id}/{out_port}"] = outer_graph.call_function(_unpack_one, args=(raw, out_port))
            else:
                unpacked = outer_graph.call_function(_unpack_many, args=(raw, tuple(node.outputs)))
                for out_idx, out_port in enumerate(node.outputs):
                    env[f"node:{node.id}/{out_port}"] = outer_graph.call_function(
                        operator.getitem, args=(unpacked, out_idx)
                    )
            cursor += 1
            continue

        pending_segment.append(cursor)
        cursor += 1

    _flush_segment(pending_segment)

    out_nodes = tuple(env[entry["ref"]] for entry in plan.outputs.values())
    if len(out_nodes) == 1:
        outer_graph.output(out_nodes[0])
    else:
        outer_graph.output(out_nodes)
    outer_graph.lint()

    outer_fx = fx.GraphModule(outer_root, outer_graph)
    outer_fx.training = source.training
    total_cov = len(node_to_region) + loop_region_coverage
    return outer_fx, trainable_submodules, instance_runners, region_infos, compiled_unit_count, total_cov


def _build_optimized_segmented_plan(
    source: _runtime.GraphModule,
    *,
    opt_graph: Any,
    steps_callables: tuple[Any, ...],
    hoisters: tuple[Any, ...],
    table_index: Mapping[str, int],
    groups: list[_RegionGroup],
    compile_kwargs: dict[str, Any],
    fallback: bool,
    stats: CompileStats,
    warn_on_fallback: bool,
    regional_loops: bool,
) -> tuple[
    fx.GraphModule,
    list[nn.Module],
    list[_RegionalInstanceRunner],
    list[RegionInfo],
    int,
    int,
]:
    """Partition an IR-optimized ``_OptGraph`` into compiled canonical regions, segments, and eager islands."""
    steps = opt_graph.steps
    n = len(steps)
    isolate_higher_order = fallback and not compile_kwargs.get("disable", False)

    instance_at_start: dict[int, tuple[int, int, _BlockInstance]] = {}
    step_to_region: dict[int, int] = {}
    for g_idx, g in enumerate(groups):
        for inst_idx, inst in enumerate(g.instances):
            instance_at_start[inst.start] = (g_idx, inst_idx, inst)
            for idx in range(inst.start, inst.start + inst.length):
                step_to_region[idx] = g_idx

    region_units: list[_CompiledUnit] = []
    region_templates: list[fx.GraphModule] = []
    region_infos: list[RegionInfo] = []
    compiled_unit_count = 0

    for g in groups:
        inst0 = g.instances[0]
        inst0_indices = tuple(range(inst0.start, inst0.start + inst0.length))
        inst0_fx, inst0_mods, inst0_prefixes = _lower_opt_slice_to_fx(
            source,
            opt_graph,
            steps_callables,
            inst0_indices,
            inst0.ext_in_refs,
            inst0.live_out_refs,
            canonical_names=True,
            lower_structured=True,
        )
        slot_map, n_slots = _extract_state_slot_spec(inst0_mods, inst0_prefixes)
        template_fx = _detach_template_to_meta(copy.deepcopy(inst0_fx))
        template_fx.train(source.training)
        region_templates.append(template_fx)

        n_in = len(inst0.ext_in_refs)
        if n_slots == 0:
            def _make_stateless_fn(tpl: fx.GraphModule):
                def _run(*args: torch.Tensor) -> Any:
                    return tpl(*args)
                return _run
            template_callable = _make_stateless_fn(template_fx)
        else:
            def _make_stateful_fn(
                tpl: fx.GraphModule,
                smap: tuple[tuple[str, int], ...],
                num_in: int,
            ):
                def _run(*args: torch.Tensor) -> Any:
                    in_tensors = args[:num_in]
                    state_tensors = args[num_in:]
                    state_dict = {k: state_tensors[slot] for k, slot in smap}
                    return torch.func.functional_call(tpl, state_dict, in_tensors)
                return _run
            template_callable = _make_stateful_fn(template_fx, slot_map, n_in)

        unit = _CompiledUnit(
            label=g.region_id,
            eager_fn=template_callable,
            compile_kwargs=compile_kwargs,
            fallback=fallback,
            stats=stats,
            warn_on_fallback=warn_on_fallback,
        )
        region_units.append(unit)
        compiled_unit_count += 1
        region_infos.append(
            RegionInfo(
                region_id=g.region_id,
                signature_hash=g.signature_hash,
                node_count=g.length,
                instances=len(g.instances),
                node_ids_per_instance=tuple(
                    tuple(steps[i].step_id for i in range(inst.start, inst.start + inst.length))
                    for inst in g.instances
                ),
                op_sequence=g.op_sequence,
                source="graph",
            )
        )

    output_refs = frozenset(opt_graph.output_refs.values())
    ref_producer: dict[str, int] = {}
    last_use_index: dict[str, int] = {}
    table_last_use: dict[str, int] = {}
    for idx, step in enumerate(steps):
        for out_ref in step.outputs:
            ref_producer[out_ref] = idx
        for ref in _opt_step_all_inputs(step):
            last_use_index[ref] = idx
        for tid in step.table_deps:
            table_last_use[tid] = idx

    table_specs = {h.table_id: h for h in opt_graph.hoisted_tables}
    emitted_tables: set[str] = set()

    outer_root = _FXRoot()
    outer_root.training = source.training
    outer_graph = fx.Graph()

    arg_names = _valid_arg_names(source._input_names)
    env: dict[str, fx.Node] = {}
    for port_name, arg_name in zip(source._input_names, arg_names):
        env[f"input:{port_name}"] = outer_graph.placeholder(arg_name)

    trainable_submodules: list[nn.Module] = [*region_templates]
    instance_runners: list[_RegionalInstanceRunner] = []
    loop_region_coverage = 0
    seg_counter = 0

    def _emit_outer_hoister(tid: str, fallback_ref: str) -> None:
        if tid in emitted_tables:
            return
        h_idx = table_index[tid]
        h_mod = _HoisterModule(hoisters[h_idx])
        h_name = f"hoist_{h_idx}"
        outer_root.add_module(h_name, h_mod)
        dtype_ref = table_specs[tid].first_dtype_ref
        ref_node = env[dtype_ref] if (dtype_ref is not None and dtype_ref in env) else env[fallback_ref]
        t_pair = outer_graph.call_module(h_name, args=(ref_node,))
        env[f"__table:{tid}/0"] = outer_graph.call_function(operator.getitem, args=(t_pair, 0))
        env[f"__table:{tid}/1"] = outer_graph.call_function(operator.getitem, args=(t_pair, 1))
        emitted_tables.add(tid)

    def _ensure_tables_for_refs(refs: Sequence[str], fallback_ref: str) -> None:
        for ref in refs:
            if ref.startswith("__table:"):
                tid = ref[len("__table:") :].partition("/")[0]
                _emit_outer_hoister(tid, fallback_ref)

    def _make_loop_regional_unit(loop_node, loop_mod: _runtime.LoopModule, body_fx: fx.GraphModule):
        nonlocal compiled_unit_count, loop_region_coverage
        if loop_mod.default_steps < 2 or loop_mod.kv_mode == "reuse_first" or _has_hooks_recursive(loop_mod):
            return None
        trainable_submodules.append(body_fx)
        body_unit = _CompiledUnit(
            label=f"loop_{loop_node.id}",
            eager_fn=body_fx,
            compile_kwargs=compile_kwargs,
            fallback=fallback,
            stats=stats,
            warn_on_fallback=warn_on_fallback,
        )
        compiled_unit_count += 1
        body_nodes = loop_mod.body.plan.nodes
        body_ids = tuple(bn.id for bn in body_nodes)
        body_ops = tuple(loop_mod.body._alias(bn.op) for bn in body_nodes)
        region_infos.append(
            RegionInfo(
                region_id=f"loop_{loop_node.id}",
                signature_hash=loop_mod.body.plan.semantic_digest[:16],
                node_count=len(body_nodes),
                instances=loop_mod.default_steps,
                node_ids_per_instance=tuple(body_ids for _ in range(loop_mod.default_steps)),
                op_sequence=body_ops,
                source="loop",
            )
        )
        loop_region_coverage += 1
        return body_unit

    def _flush_segment(seg_indices: list[int]) -> None:
        nonlocal seg_counter, compiled_unit_count
        if not seg_indices:
            return
        seg_set = set(seg_indices)
        seg_end = seg_indices[-1] + 1

        # Determine which hoisted tables needed by this segment can be hoisted in outer_fx vs internally.
        internal_hoist: set[str] = set()
        for idx in seg_indices:
            st = steps[idx]
            for tid in st.table_deps:
                if tid in emitted_tables:
                    continue
                dtype_ref = table_specs[tid].first_dtype_ref
                fb_ref = dtype_ref if dtype_ref is not None else st.inputs[0]
                if fb_ref in env:
                    _emit_outer_hoister(tid, fb_ref)
                else:
                    internal_hoist.add(tid)

        ext_in_seen: set[str] = set()
        ext_in_refs: list[str] = []
        for idx in seg_indices:
            st = steps[idx]
            for ref in _opt_step_all_inputs(st):
                if ref.startswith("__table:"):
                    tid = ref[len("__table:") :].partition("/")[0]
                    if tid in internal_hoist:
                        continue
                if ref_producer.get(ref, -1) not in seg_set and ref not in ext_in_seen:
                    ext_in_seen.add(ref)
                    ext_in_refs.append(ref)

        live_out_refs: list[str] = []
        for idx in seg_indices:
            st = steps[idx]
            for out_ref in st.outputs:
                if out_ref in output_refs or last_use_index.get(out_ref, -1) >= seg_end:
                    live_out_refs.append(out_ref)
        for tid in sorted(internal_hoist):
            if table_last_use.get(tid, -1) >= seg_end:
                live_out_refs.append(f"__table:{tid}/0")
                live_out_refs.append(f"__table:{tid}/1")
            emitted_tables.add(tid)

        if not live_out_refs:
            return

        seg_fx, _, _ = _lower_opt_slice_to_fx(
            source,
            opt_graph,
            steps_callables,
            tuple(seg_indices),
            tuple(ext_in_refs),
            tuple(live_out_refs),
            canonical_names=False,
            lower_structured=True,
            loop_regional_factory=None,
            hoisters=hoisters,
            table_index=table_index,
            internal_hoist_tids=frozenset(internal_hoist),
        )
        trainable_submodules.append(seg_fx)
        seg_label = f"segment_{seg_counter}"
        seg_unit = _CompiledUnit(
            label=seg_label,
            eager_fn=seg_fx,
            compile_kwargs=compile_kwargs,
            fallback=fallback,
            stats=stats,
            warn_on_fallback=warn_on_fallback,
        )
        compiled_unit_count += 1
        runner = _SegmentRunner(seg_unit, seg_fx)
        sub_name = f"seg_{seg_counter}"
        seg_counter += 1
        outer_root.add_module(sub_name, runner)
        bound = tuple(env[ref] for ref in ext_in_refs)
        raw = outer_graph.call_module(sub_name, args=bound)
        if len(live_out_refs) == 1:
            env[live_out_refs[0]] = raw
        else:
            for out_idx, ref in enumerate(live_out_refs):
                env[ref] = outer_graph.call_function(operator.getitem, args=(raw, out_idx))

    cursor = 0
    pending_segment: list[int] = []

    while cursor < n:
        if cursor in instance_at_start:
            _flush_segment(pending_segment)
            pending_segment = []

            g_idx, inst_idx, inst = instance_at_start[cursor]
            fallback_ref = next((r for r in inst.ext_in_refs if not r.startswith("__table:")), f"input:{source._input_names[0]}")
            _ensure_tables_for_refs(inst.ext_in_refs, fallback_ref)

            inst_indices = tuple(range(inst.start, inst.start + inst.length))
            live_mods = tuple(
                _adapt_opt_step(
                    source,
                    steps[i],
                    steps_callables[i],
                    lower_structured=True,
                    use_fast=True,
                )
                for i in inst_indices
            )
            runner = _RegionalInstanceRunner(
                unit=region_units[g_idx],
                live_modules=live_mods,
                n_inputs=len(inst.ext_in_refs),
            )
            instance_runners.append(runner)
            sub_name = f"reg_{g_idx}_inst_{inst_idx}"
            outer_root.add_module(sub_name, runner)
            bound = tuple(env[ref] for ref in inst.ext_in_refs)
            raw = outer_graph.call_module(sub_name, args=bound)
            if len(inst.live_out_refs) == 1:
                env[inst.live_out_refs[0]] = raw
            else:
                for out_idx, ref in enumerate(inst.live_out_refs):
                    env[ref] = outer_graph.call_function(operator.getitem, args=(raw, out_idx))
            cursor += inst.length
            continue

        step = steps[cursor]
        step_obj = steps_callables[cursor]
        if step.kind == "node" and step.node is not None:
            node = step.node
            layer = source.nodes[f"n_{node.id}"]
            if (
                regional_loops
                and node.op == LOOP_OP
                and isinstance(layer, _runtime.LoopModule)
                and layer.default_steps >= 2
                and layer.kv_mode != "reuse_first"
                and not _has_hooks_recursive(layer)
                and not _contains_higher_order_ad(node)
            ):
                _flush_segment(pending_segment)
                pending_segment = []

                adapted_loop = _adapt_node_module(
                    source,
                    node,
                    lower_structured=True,
                    loop_regional_factory=_make_loop_regional_unit,
                )
                trainable_submodules.append(adapted_loop)
                sub_name = f"loop_{node.id}"
                outer_root.add_module(sub_name, adapted_loop)
                bound = tuple(env[ref] for ref in step.inputs)
                raw = outer_graph.call_module(sub_name, args=bound)
                if len(step.outputs) == 1:
                    env[step.outputs[0]] = raw
                else:
                    unpacked = outer_graph.call_function(_unpack_many, args=(raw, tuple(node.outputs)))
                    for out_idx, out_ref in enumerate(step.outputs):
                        env[out_ref] = outer_graph.call_function(operator.getitem, args=(unpacked, out_idx))
                cursor += 1
                continue

            if isolate_higher_order and _contains_higher_order_ad(node):
                _flush_segment(pending_segment)
                pending_segment = []

                alias = source._alias(node.op)
                reason = f"node {node.id!r} ({alias}): kept eager (higher-order AD/vmap unsupported by AOTAutograd)"
                stats.fallback_count += 1
                stats.fallback_reasons = (*stats.fallback_reasons, reason)
                stats.effective_fullgraph = False
                stats.eager_fallback = True
                if warn_on_fallback:
                    warnings.warn(f"hndl.compile fallback ({reason})", RuntimeWarning, stacklevel=4)

                sub_name = f"eager_{node.id}"
                adapted = _CheckpointedNode(layer) if node.id in source.checkpoint_nodes else _EagerNodeRunner(layer)
                trainable_submodules.append(adapted)
                outer_root.add_module(sub_name, adapted)
                bound = tuple(env[ref] for ref in step.inputs)
                raw = outer_graph.call_module(sub_name, args=bound)
                if len(step.outputs) == 1:
                    env[step.outputs[0]] = outer_graph.call_function(_unpack_one, args=(raw, node.outputs[0]))
                else:
                    unpacked = outer_graph.call_function(_unpack_many, args=(raw, tuple(node.outputs)))
                    for out_idx, out_ref in enumerate(step.outputs):
                        env[out_ref] = outer_graph.call_function(operator.getitem, args=(unpacked, out_idx))
                cursor += 1
                continue

            if fallback and _has_hooks_recursive(layer):
                _flush_segment(pending_segment)
                pending_segment = []

                reason = f"node {node.id!r} ({source._alias(node.op)}): kept eager to preserve PyTorch hooks"
                stats.fallback_count += 1
                stats.fallback_reasons = (*stats.fallback_reasons, reason)
                stats.effective_fullgraph = False

                sub_name = f"hooked_{node.id}"
                adapted = _CheckpointedNode(layer) if node.id in source.checkpoint_nodes else _EagerNodeRunner(layer)
                trainable_submodules.append(adapted)
                outer_root.add_module(sub_name, adapted)
                bound = tuple(env[ref] for ref in step.inputs)
                raw = outer_graph.call_module(sub_name, args=bound)
                if len(step.outputs) == 1:
                    env[step.outputs[0]] = outer_graph.call_function(_unpack_one, args=(raw, node.outputs[0]))
                else:
                    unpacked = outer_graph.call_function(_unpack_many, args=(raw, tuple(node.outputs)))
                    for out_idx, out_ref in enumerate(step.outputs):
                        env[out_ref] = outer_graph.call_function(operator.getitem, args=(unpacked, out_idx))
                cursor += 1
                continue
        elif fallback and any(
            _has_hooks_recursive(source.nodes[f"n_{nid}"])
            for nid in step.source_node_ids
            if f"n_{nid}" in source.nodes
        ):
            _flush_segment(pending_segment)
            pending_segment = []
            _ensure_tables_for_refs(_opt_step_all_inputs(step), step.inputs[0])

            reason = f"step {step.step_id!r} ({step.op}): kept eager to preserve PyTorch hooks"
            stats.fallback_count += 1
            stats.fallback_reasons = (*stats.fallback_reasons, reason)
            stats.effective_fullgraph = False

            sub_name = f"hooked_{step.step_id}"
            adapted = _adapt_opt_step(source, step, step_obj, lower_structured=True, use_fast=False)
            trainable_submodules.append(adapted)
            outer_root.add_module(sub_name, adapted)
            bound = tuple(env[ref] for ref in _opt_step_all_inputs(step))
            raw = outer_graph.call_module(sub_name, args=bound)
            if len(step.outputs) == 1:
                env[step.outputs[0]] = raw
            else:
                for out_idx, out_ref in enumerate(step.outputs):
                    env[out_ref] = outer_graph.call_function(operator.getitem, args=(raw, out_idx))
            cursor += 1
            continue

        pending_segment.append(cursor)
        cursor += 1

    _flush_segment(pending_segment)

    out_nodes = tuple(env[opt_graph.output_refs[name]] for name in opt_graph.output_names)
    if len(out_nodes) == 1:
        outer_graph.output(out_nodes[0])
    else:
        outer_graph.output(out_nodes)
    outer_graph.lint()

    outer_fx = fx.GraphModule(outer_root, outer_graph)
    outer_fx.training = source.training
    total_cov = len(step_to_region) + loop_region_coverage
    return outer_fx, trainable_submodules, instance_runners, region_infos, compiled_unit_count, total_cov


# ---------------------------------------------------------------------------
# CompiledNetwork wrapper & public hndl.compile entry point
# ---------------------------------------------------------------------------


class CompiledNetwork(nn.Module):
    """Compiled executor sharing a ``GraphModule``'s live parameters, buffers, and hooks.

    Lowers the model's ``ResolvedPlan`` directly into a ``torch.fx.GraphModule``
    and compiles either the full flat graph (``regional=False``) or each unique
    repeated block template once (``regional=True``) via ``torch.compile``.
    Input contracts are enforced once per input signature before entering
    compiled execution.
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
        model: _runtime.GraphModule,
        *,
        mode: str = "default",
        regional: bool = True,
        fullgraph: bool = True,
        dynamic: bool | None = None,
        backend: str = "inductor",
        options: Mapping[str, Any] | None = None,
        fallback: bool = True,
        disable: bool = False,
        warn_on_fallback: bool = True,
        optimize: bool | Mapping[str, Any] = False,
        verify: str = "strict",
        _register_dependent: bool = True,
    ):
        super().__init__()
        source = _unwrap_graph_module(model, "hndl.compile")

        if mode is None:
            mode = "default"
        if mode not in COMPILE_MODES:
            raise HNDLError(
                "E_ARGUMENT",
                f"mode must be one of {COMPILE_MODES}, got {mode!r}",
            )
        if type(regional) is not bool:
            raise HNDLError("E_ARGUMENT", "regional must be a boolean")
        if type(fullgraph) is not bool:
            raise HNDLError("E_ARGUMENT", "fullgraph must be a boolean")
        if dynamic is not None and type(dynamic) is not bool:
            raise HNDLError("E_ARGUMENT", "dynamic must be True, False, or None")
        if type(fallback) is not bool:
            raise HNDLError("E_ARGUMENT", "fallback must be a boolean")
        if type(disable) is not bool:
            raise HNDLError("E_ARGUMENT", "disable must be a boolean")
        if options is not None and not isinstance(options, Mapping):
            raise HNDLError("E_ARGUMENT", "options must be a Mapping or None")
        if verify not in {"strict", "epoch"}:
            raise ValueError("verify must be 'strict' or 'epoch'")

        object.__setattr__(self, "source", source)
        self.nodes = source.nodes
        self._parameters = source._parameters
        self._buffers = source._buffers

        self._mode = mode
        self._regional = regional
        self._fullgraph = fullgraph
        self._dynamic = dynamic
        self._backend = backend
        self._options = dict(options) if options is not None else None
        self._fallback = fallback
        self._disable = disable
        self._warn_on_fallback = warn_on_fallback
        if isinstance(optimize, Mapping):
            self._optimize_enabled = True
            self._optimize_options: dict[str, Any] = dict(optimize)
        else:
            self._optimize_enabled = bool(optimize)
            self._optimize_options = {}
        self._verify = verify
        self._verify_epoch_only = verify == "epoch"
        self._opt_report: Any = None
        self._opt_pool: Any = None
        self._opt_steps_callables: tuple[Any, ...] = ()
        self._opt_eliminated_hook_dicts: tuple[dict, ...] = ()

        self._lock = threading.RLock()
        self.training = source.training
        self._always_single = isinstance(source, _runtime.Network) and source._single_output
        self._single_input = len(source._input_names) == 1
        self._output_names = tuple(source.plan.outputs)
        self._single_output = source._single_output
        self._validated: OrderedDict[Any, bool] = OrderedDict()
        self._validated_keys: frozenset[Any] = frozenset()
        self._layout_key: Any = None
        self._hook_fp: tuple[int, ...] = ()
        self._watched_config_entries: tuple[tuple[nn.Module, tuple[str, ...]], ...] = ()
        self._config_fp: tuple[Any, ...] = ()
        self._loop_adapters: tuple[_CompiledLoopAdapter, ...] = ()
        self._trainable_submodules: list[nn.Module] = []
        self._instance_runners: list[_RegionalInstanceRunner] = []
        self._uses_cudagraphs = False

        self._build_compiled_plan()
        if _register_dependent:
            source._prepared_dependents.add(self)

    def _compute_layout_key(self) -> tuple[Any, ...]:
        source = self.source
        return (
            source._runtime_device,
            source._runtime_dtype,
            tuple(id(m) for m in source.nodes.values()),
            tuple(
                (id(p), tuple(p.shape), p.dtype, p.requires_grad)
                for p in source.parameters()
            ),
            tuple((id(b), tuple(b.shape), b.dtype) for b in source.buffers()),
            _hook_fingerprint(source),
            _runtime_config_fingerprint(self._watched_config_entries),
        )

    def _build_compiled_plan(self) -> None:
        from .kernels import prepare_kernels_for_compile

        source = self.source
        source._verify_state("build")
        self.training = source.training
        prepare_kernels_for_compile(source)
        device_type = source._runtime_device.type
        compile_kwargs, uses_cudagraphs = _build_torch_compile_kwargs(
            mode=self._mode,
            backend=self._backend,
            fullgraph=self._fullgraph,
            dynamic=self._dynamic,
            options=self._options,
            disable=self._disable,
            device_type=device_type,
        )
        self._uses_cudagraphs = uses_cudagraphs

        if self._optimize_enabled:
            from .optimize import build_optimized_graph

            (
                opt_graph,
                opt_report,
                steps_callables,
                hoisters,
                table_index,
                pool,
                _all_hook_dicts,
                eliminated_hook_dicts,
            ) = build_optimized_graph(source, **self._optimize_options)
            self._opt_report = opt_report
            self._opt_pool = pool
            self._opt_steps_callables = steps_callables
            self._opt_eliminated_hook_dicts = eliminated_hook_dicts

            stats = CompileStats(
                mode=self._mode,
                backend=self._backend,
                regional=self._regional,
                fullgraph=self._fullgraph,
                dynamic=self._dynamic,
                total_nodes=len(opt_graph.steps),
                regions=(),
                unique_regions=0,
                total_blocks=0,
                regional_node_coverage=0,
                compiled_segments=0,
                effective_fullgraph=self._fullgraph,
            )

            has_higher_order = (
                self._fallback
                and not compile_kwargs.get("disable", False)
                and any(
                    st.kind == "node" and st.node is not None and _contains_higher_order_ad(st.node)
                    for st in opt_graph.steps
                )
            )
            has_node_hooks = any(
                _has_hooks_recursive(source.nodes[f"n_{nid}"])
                for st in opt_graph.steps
                for nid in st.source_node_ids
                if f"n_{nid}" in source.nodes
            )
            groups = _detect_opt_region_groups(source, opt_graph, steps_callables, min_instances=2) if self._regional else []
            has_regional_loops = self._regional and any(
                st.kind == "node"
                and st.node is not None
                and st.node.op == LOOP_OP
                and isinstance(source.nodes[f"n_{st.node.id}"], _runtime.LoopModule)
                and source.nodes[f"n_{st.node.id}"].default_steps >= 2
                and source.nodes[f"n_{st.node.id}"].kv_mode != "reuse_first"
                and not _has_hooks_recursive(source.nodes[f"n_{st.node.id}"])
                and not _contains_higher_order_ad(st.node)
                for st in opt_graph.steps
            )
            use_segmented = bool(groups or has_regional_loops or has_higher_order or (has_node_hooks and self._fallback))
            if use_segmented:
                (
                    outer_fx,
                    trainable_subs,
                    inst_runners,
                    region_infos,
                    compiled_segs,
                    coverage,
                ) = _build_optimized_segmented_plan(
                    source,
                    opt_graph=opt_graph,
                    steps_callables=steps_callables,
                    hoisters=hoisters,
                    table_index=table_index,
                    groups=groups,
                    compile_kwargs=compile_kwargs,
                    fallback=self._fallback,
                    stats=stats,
                    warn_on_fallback=self._warn_on_fallback,
                    regional_loops=self._regional,
                )
                stats.regions = tuple(region_infos)
                stats.unique_regions = len(region_infos)
                stats.total_blocks = sum(r.instances for r in region_infos)
                stats.regional_node_coverage = coverage
                stats.compiled_segments = compiled_segs
                object.__setattr__(self, "_fx_module", outer_fx)
                object.__setattr__(self, "_executor", outer_fx)
                self._trainable_submodules = trainable_subs
                self._instance_runners = inst_runners
            else:
                flat_fx = _lower_opt_graph_to_fx(
                    source, opt_graph, steps_callables, hoisters, table_index, lower_structured=True
                )
                stats.compiled_segments = 1
                flat_unit = _CompiledUnit(
                    label="graph",
                    eager_fn=flat_fx,
                    compile_kwargs=compile_kwargs,
                    fallback=self._fallback,
                    stats=stats,
                    warn_on_fallback=self._warn_on_fallback,
                )
                object.__setattr__(self, "_fx_module", flat_fx)
                object.__setattr__(self, "_executor", flat_unit)
                self._trainable_submodules = [flat_fx]
                self._instance_runners = []
        else:
            self._opt_report = None
            self._opt_pool = None
            self._opt_steps_callables = ()
            self._opt_eliminated_hook_dicts = ()
            stats = CompileStats(
                mode=self._mode,
                backend=self._backend,
                regional=self._regional,
                fullgraph=self._fullgraph,
                dynamic=self._dynamic,
                total_nodes=len(source.plan.nodes),
                regions=(),
                unique_regions=0,
                total_blocks=0,
                regional_node_coverage=0,
                compiled_segments=0,
                effective_fullgraph=self._fullgraph,
            )

            has_higher_order = (
                self._fallback
                and not compile_kwargs.get("disable", False)
                and any(_contains_higher_order_ad(node) for node in source.plan.nodes)
            )
            has_node_hooks = any(
                _has_hooks_recursive(source.nodes[f"n_{node.id}"]) for node in source.plan.nodes
            )

            groups = _detect_graph_region_groups(source, min_instances=2) if self._regional else []
            has_regional_loops = self._regional and any(
                node.op == LOOP_OP
                and isinstance(source.nodes[f"n_{node.id}"], _runtime.LoopModule)
                and source.nodes[f"n_{node.id}"].default_steps >= 2
                and source.nodes[f"n_{node.id}"].kv_mode != "reuse_first"
                and not _has_hooks_recursive(source.nodes[f"n_{node.id}"])
                and not _contains_higher_order_ad(node)
                for node in source.plan.nodes
            )

            use_segmented = bool(groups or has_regional_loops or has_higher_order or (has_node_hooks and self._fallback))
            if use_segmented:
                (
                    outer_fx,
                    trainable_subs,
                    inst_runners,
                    region_infos,
                    compiled_segs,
                    coverage,
                ) = _build_segmented_plan(
                    source,
                    groups=groups,
                    compile_kwargs=compile_kwargs,
                    fallback=self._fallback,
                    stats=stats,
                    warn_on_fallback=self._warn_on_fallback,
                    regional_loops=self._regional,
                )
                stats.regions = tuple(region_infos)
                stats.unique_regions = len(region_infos)
                stats.total_blocks = sum(r.instances for r in region_infos)
                stats.regional_node_coverage = coverage
                stats.compiled_segments = compiled_segs
                object.__setattr__(self, "_fx_module", outer_fx)
                object.__setattr__(self, "_executor", outer_fx)
                self._trainable_submodules = trainable_subs
                self._instance_runners = inst_runners
            else:
                flat_fx = lower_to_fx(source, lower_structured=True)
                stats.compiled_segments = 1
                flat_unit = _CompiledUnit(
                    label="graph",
                    eager_fn=flat_fx,
                    compile_kwargs=compile_kwargs,
                    fallback=self._fallback,
                    stats=stats,
                    warn_on_fallback=self._warn_on_fallback,
                )
                object.__setattr__(self, "_fx_module", flat_fx)
                object.__setattr__(self, "_executor", flat_unit)
                self._trainable_submodules = [flat_fx]
                self._instance_runners = []

        object.__setattr__(self, "_stats", stats)
        self._validated.clear()
        self._validated_keys = frozenset()
        self._epoch = getattr(source, "_preparation_epoch", 0)
        self._generation = _runtime._watch_generation
        self._hook_fp = _hook_fingerprint(source)
        self._watched_config_entries = _collect_watched_config_entries(source)
        self._config_fp = _runtime_config_fingerprint(self._watched_config_entries)
        # Collect all lowered loop adapters so runtime loop_steps bind directly without
        # touching thread-local state inside traced graphs.
        adapters: list[_CompiledLoopAdapter] = []
        seen_adapters: set[int] = set()
        for root_mod in (self._fx_module, *self._trainable_submodules):
            for mod in root_mod.modules():
                if isinstance(mod, _CompiledLoopAdapter) and id(mod) not in seen_adapters:
                    seen_adapters.add(id(mod))
                    adapters.append(mod)
        self._loop_adapters = tuple(adapters)
        self._layout_key = self._compute_layout_key()

    def clear_cache(self) -> None:
        """Forget validated input signatures (called on device/dtype moves or rebind)."""
        with self._lock:
            self._validated.clear()
            self._validated_keys = frozenset()
            if self._opt_pool is not None:
                self._opt_pool.clear()
            for st in self._opt_steps_callables:
                clear_fn = getattr(st, "clear_cache", None)
                if callable(clear_fn):
                    clear_fn()

    @property
    def optimization_report(self):
        return self._opt_report

    def _sync_training_mode(self, mode: bool) -> None:
        self.training = mode
        fx_mod = self.__dict__.get("_fx_module")
        if fx_mod is not None:
            fx_mod.training = mode
        for sub in self._trainable_submodules:
            sub.train(mode)

    def _refresh(self) -> None:
        with self._lock:
            source = self.source
            source._verify_state("build")
            new_layout = self._compute_layout_key()
            if new_layout != self._layout_key:
                self._build_compiled_plan()
            else:
                self._sync_training_mode(source.training)
                for runner in self._instance_runners:
                    runner.refresh_state()
                self._validated.clear()
                self._validated_keys = frozenset()
                self._epoch = getattr(source, "_preparation_epoch", 0)
                self._generation = _runtime._watch_generation
                self._hook_fp = _hook_fingerprint(source)

    @property
    def compile_stats(self) -> CompileStats:
        return self._stats

    @property
    def fx_graph(self) -> fx.GraphModule:
        """The lowered ``torch.fx.GraphModule`` representing this compiled graph."""
        return self._fx_module

    @property
    def graph_module(self) -> fx.GraphModule:
        """Alias for :attr:`fx_graph`."""
        return self._fx_module

    @property
    def plan(self):
        return self.source.plan

    def __getitem__(self, key):
        return self.source[key]

    def param_groups(self, weight_decay: float = 0.01):
        return self.source.param_groups(weight_decay)

    def load_state_dict(self, *args, **kwargs):
        result = super().load_state_dict(*args, **kwargs)
        self._refresh()
        return result

    def _apply(self, fn, recurse: bool = True):
        self.clear_cache()
        self.source._apply(fn, recurse=recurse)
        return self

    def train(self, mode: bool = True):
        if not isinstance(mode, bool):
            raise ValueError("training mode is expected to be boolean")
        if self.training != mode:
            self.clear_cache()
        self._sync_training_mode(mode)
        self.source.train(mode)
        return self

    def __deepcopy__(self, memo):
        opt_arg = dict(self._optimize_options) if (self._optimize_enabled and self._optimize_options) else self._optimize_enabled
        result = type(self)(
            copy.deepcopy(self.source, memo),
            mode=self._mode,
            regional=self._regional,
            fullgraph=self._fullgraph,
            dynamic=self._dynamic,
            backend=self._backend,
            options=self._options,
            fallback=self._fallback,
            disable=self._disable,
            warn_on_fallback=self._warn_on_fallback,
            optimize=opt_arg,
            verify=self._verify,
        )
        memo[id(self)] = result
        for name, value in self.__dict__.items():
            if "hook" in name:
                result.__dict__[name] = copy.deepcopy(value, memo)
        return result

    def __copy__(self):
        opt_arg = dict(self._optimize_options) if (self._optimize_enabled and self._optimize_options) else self._optimize_enabled
        return type(self)(
            self.source,
            mode=self._mode,
            regional=self._regional,
            fullgraph=self._fullgraph,
            dynamic=self._dynamic,
            backend=self._backend,
            options=self._options,
            fallback=self._fallback,
            disable=self._disable,
            warn_on_fallback=self._warn_on_fallback,
            optimize=opt_arg,
            verify=self._verify,
        )

    def _validate_inputs(self, inputs: tuple[Any, ...]) -> None:
        source = self.source
        leading = inputs[0]
        batch = leading.shape[0] if isinstance(leading, _Tensor) and leading.ndim else None
        effective = source._effective_dtype
        for name, value in zip(source._input_names, inputs):
            spec = source._spec_inputs[name]
            expected = source._resolve(spec, batch)
            dtype = effective(
                source._input_dtypes[name],
                source.plan.inputs[name]["dtype"] in _runtime.COMPUTE_DTYPES,
            )
            port = (f"input {name!r}", spec, None)
            source._check(value, expected, dtype, port, batch)

    def _record_validated(self, sig: Any) -> None:
        with self._lock:
            self._validated[sig] = True
            if len(self._validated) > _MAX_VALIDATED_SIGNATURES:
                self._validated.popitem(last=False)
            self._validated_keys = frozenset(self._validated)

    def _input_signature(self, inputs: tuple[Any, ...]) -> Any:
        source = self.source
        if self._single_input:
            v = inputs[0]
            if type(v) is not _Tensor:
                return None
            return (source.training, _runtime._autocast_enabled(), v.shape, v.dtype, v.device)
        key: list[Any] = [source.training, _runtime._autocast_enabled()]
        for v in inputs:
            if type(v) is not _Tensor:
                return None
            key.extend((v.shape, v.dtype, v.device))
        return tuple(key)

    def forward(
        self,
        *args: Any,
        cache=None,
        loop_steps=None,
        loop_trace=None,
        **named: Any,
    ) -> Any:
        source = self.source
        if _has_module_hooks(source) or (
            self._opt_eliminated_hook_dicts and any(self._opt_eliminated_hook_dicts)
        ):
            return source(*args, cache=cache, loop_steps=loop_steps, loop_trace=loop_trace, **named)

        if cache is not None and "cache" in source._input_set:
            cache = source._bind_cache_port(args, named, cache)
        if loop_steps is not None and isinstance(loop_steps, _Tensor) and "loop_steps" in source._input_set:
            named["loop_steps"] = loop_steps
            loop_steps = None
        if loop_trace is not None and isinstance(loop_trace, _Tensor) and "loop_trace" in source._input_set:
            named["loop_trace"] = loop_trace
            loop_trace = None
        if loop_trace is not None and not isinstance(loop_trace, dict):
            raise HNDLError("E_ARGUMENT", f"loop_trace must be a dict, got {type(loop_trace).__name__}")

        if cache is not None or loop_trace is not None:
            return source(*args, cache=cache, loop_steps=loop_steps, loop_trace=loop_trace, **named)

        inputs = source._bind(args, named)

        # Keep in sync with moves, casts, training toggles, rebinds, config updates, or hooks.
        if self._verify_epoch_only:
            needs_refresh = (
                self._epoch != source._preparation_epoch
                or self._generation != _runtime._watch_generation
                or (
                    bool(self._watched_config_entries)
                    and _runtime_config_fingerprint(self._watched_config_entries) != self._config_fp
                )
            )
        else:
            needs_refresh = (
                self._epoch != source._preparation_epoch
                or self._generation != _runtime._watch_generation
                or source._stores_changed()
                or _hook_fingerprint(source) != self._hook_fp
                or (
                    bool(self._watched_config_entries)
                    and _runtime_config_fingerprint(self._watched_config_entries) != self._config_fp
                )
            )
        if needs_refresh:
            self._refresh()

        sig = self._input_signature(inputs)
        if sig is None or sig not in self._validated_keys:
            self._validate_inputs(inputs)
            if sig is not None:
                self._record_validated(sig)

        bound_adapters: list[tuple[_CompiledLoopAdapter, int | None]] = []
        if loop_steps is not None:
            resolved_steps = source._resolve_loop_steps(loop_steps)
            for adapter in self._loop_adapters:
                bound_adapters.append((adapter, adapter._bound_steps))
                adapter._bound_steps = resolved_steps.get(adapter._loop_path, adapter.default_steps)

        try:
            if (
                self._uses_cudagraphs
                and inputs
                and isinstance(inputs[0], _Tensor)
                and inputs[0].device.type == "cuda"
                and not _runtime._is_compiling()
            ):
                torch.compiler.cudagraph_mark_step_begin()
            raw = self._executor(*inputs)
            if self._stats.cold_compile_time_s is None:
                self._stats.cold_compile_time_s = 0.0
        finally:
            for adapter, prev_steps in bound_adapters:
                adapter._bound_steps = prev_steps

        if _runtime._watch_generation != self._generation:
            new_gen = _runtime._watch_generation
            source._verify_state("forward")
            source._state_checked(new_gen)
            self._refresh()

        return self._format(raw, args, named)

    def _format(self, raw: Any, args: tuple[Any, ...], named: Mapping[str, Any]) -> Any:
        if self._single_output:
            if self._always_single or (args and not named):
                return raw
            return _runtime.OutputDict({self._output_names[0]: raw})
        if isinstance(raw, dict):
            return _runtime.OutputDict(raw)
        return _runtime.OutputDict(zip(self._output_names, raw))

    def extra_repr(self) -> str:
        s = self._stats
        return (
            f"mode={s.mode!r}, regional={s.regional}, fullgraph={s.fullgraph}, "
            f"unique_regions={s.unique_regions}, total_blocks={s.total_blocks}, "
            f"segments={s.compiled_segments}"
        )
