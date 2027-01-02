"""PyTorch construction and execution for concrete HNDL plans."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager, nullcontext
import copy
from dataclasses import dataclass
import heapq
import itertools
import operator
import os
from pathlib import Path
import re
import threading
from types import MappingProxyType
from typing import TYPE_CHECKING, Any
import weakref

import torch
from torch.func import functional_call as _functional_call, grad as _func_grad, jvp as _func_jvp, vmap as _func_vmap
from torch.nn import functional as _F
from torch.nn.attention import SDPBackend as _SDPBackend, sdpa_kernel as _sdpa_kernel
from torch.overrides import TorchFunctionMode as _TorchFunctionMode
from torch.utils.checkpoint import checkpoint as _checkpoint
from torch import nn
from torch.nn.modules import module as _torch_module

from .errors import HNDLError, describe_iterations
from .inference import InferenceCache, _get_kv_reuse, _kv_reuse_scope, _suspend_kv_reuse
from .matching import _json_plain, align_plans
from .operator import COMPUTE_DTYPES
from .settings import MATRIX_SCHEMES, normalize_initialization
from .types import (EXTERNAL_OUTPUT, FLOW_BLOCK_OP, GRAD_BLOCK_OP, JVP_BLOCK_OP, LOOP_OP, MOE_BLOCK_OP,
                    ROUTE_BLOCK_OP, STRUCTURED_OPS, TTT_BLOCK_OP, _collect_loop_defaults, _is_chain, _loop_aliases,
                    _resolve_loop_steps, batch_multiple, contract_header, jvp_primal_ports, jvp_tangent_ports,
                    moe_block_router_dim)

if TYPE_CHECKING:
    from .registry import Registry
    from .types import ResolvedPlan

__all__ = [
    "ExportModule",
    "FlowBlockModule",
    "GradBlockModule",
    "GraphModule",
    "InferenceCache",
    "JVPBlockModule",
    "KeyMatch",
    "LoopModule",
    "MoEBlockModule",
    "Network",
    "RouteBlockModule",
    "TTTBlockModule",
    "WeightMatchReceipt",
    "build",
    "construct",
    "invert_flow",
    "load_matched_state_dict",
    "load_weights",
    "match_state_dict",
    "network",
    "network_file",
    "network_from_callable",
    "parameter_counts",
    "parameter_roles",
    "prepare_for_export",
]

# Build metadata a copied network shares with its original: immutable records
# describing the resolved architecture, never the parameters that train.
SHARED_METADATA = frozenset({"plan", "build_receipt", "_port_orders", "_port_dtypes",
                             "_input_names", "_input_set", "_input_dtypes", "_output_dtypes",
                             "_build_dtype", "_node_labels", "_single_output",
                             "_spec_inputs", "_spec_outputs", "_spec_in", "_spec_out",
                             "_symbolic_compute_ports", "_output_is_compute", "checkpoint_nodes",
                             "_loop_nodes", "_has_early_exit"})

_LOOP_RUNTIME_DEPTH = 0
_LOOP_RUNTIME_STACKS = {}


def _get_loop_runtime() -> dict[str, Any] | None:
    if not _LOOP_RUNTIME_DEPTH:
        return None
    stack = _LOOP_RUNTIME_STACKS.get(threading.get_ident())
    return stack[-1] if stack else None


def _push_loop_runtime(state: dict[str, Any]) -> int:
    global _LOOP_RUNTIME_DEPTH
    tid = threading.get_ident()
    _LOOP_RUNTIME_STACKS.setdefault(tid, []).append(state)
    _LOOP_RUNTIME_DEPTH += 1
    return tid


def _pop_loop_runtime(tid: int) -> None:
    global _LOOP_RUNTIME_DEPTH
    _LOOP_RUNTIME_DEPTH -= 1
    stack = _LOOP_RUNTIME_STACKS.get(tid)
    if stack:
        stack.pop()
        if not stack:
            _LOOP_RUNTIME_STACKS.pop(tid, None)

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16,
          "float64": torch.float64, "int64": torch.int64, "int32": torch.int32, "bool": torch.bool}

#: Distinguishes "no batch resolved yet" from a legitimately resolved ``None``.
_UNSET = object()

#: The resolved-shape cache before any call: batch, dtype, then three programs.
_UNCOMPILED = (_UNSET, None, (), (), ())

#: How many distinct validated input signatures a graph remembers before it
#: forgets them all and starts again; bounds the cache under varying batch sizes.
_MAX_SIGNATURES = 64



#: How the note HNDL adds to an exception raised inside a node begins.
_NOTE_PREFIX = "HNDL:"

_is_compiling = torch.compiler.is_compiling
_compiling_simulated = False


@contextmanager
def _compiling():
    """Simulate torch.compiler.is_compiling() for testing."""
    global _is_compiling, _compiling_simulated
    saved_fn = _is_compiling
    saved_flag = _compiling_simulated

    def _always_compiling():
        return True

    _is_compiling = _always_compiling
    _compiling_simulated = True
    try:
        yield
    finally:
        _is_compiling = saved_fn
        _compiling_simulated = saved_flag
# One C call answering "is any autocast region active"; the public query needs
# a device type per call and costs three times as much.
_autocast_enabled = getattr(torch._C, "_is_any_autocast_enabled", None) or (
    lambda: torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"))

# Every module inside a built graph is watched. Registering a parameter,
# buffer or submodule on one --- ``register_*`` or plain attribute assignment,
# including assigning ``None`` over a registered buffer or submodule ---
# advances ``_watch_generation``, which is how a graph learns, for the price
# of one integer comparison per call, that its registered state may have
# changed. ``itertools.count`` hands out unique values even under concurrent
# bumps, so a generation observed once is never observed again after a change.
#
# PyTorch runs no hook for three edits: ``del`` of a registered name, assigning
# ``None`` over a registered *parameter*, and writing ``_parameters``,
# ``_buffers`` or ``_modules`` directly. Each graph therefore also records
# what those dictionaries held when its state last matched the build ---
# which names, which of them were ``None``, and which submodules --- and
# every call compares that record with the live dictionaries in C (see
# ``GraphModule._record_stores``).
#
# Keyed by ``id`` rather than held in a WeakSet so that a module defining
# ``__eq__`` without ``__hash__`` can still be watched; an entry disappears
# with its module, before that ``id`` can be reused.
_watched = weakref.WeakValueDictionary()
_ticks = itertools.count(1)
_watch_generation = 0

_Tensor = torch.Tensor
_chain = itertools.chain.from_iterable
_is = operator.is_
#: Paired with dictionary values by ``map(_is, ...)``; never exhausted.
_NONES = itertools.repeat(None)


def _registration_hook(module, name, value):
    global _watch_generation
    wr = _watched.data.get(id(module))
    if wr is not None and wr() is module:
        _watch_generation = next(_ticks)
    # Returning None leaves the registration exactly as the caller asked.


def _watch(state_program):
    for row in state_program:
        _watched[id(row[0])] = row[0]


for _register in (_torch_module.register_module_parameter_registration_hook,
                  _torch_module.register_module_buffer_registration_hook,
                  _torch_module.register_module_module_registration_hook):
    _register(_registration_hook)
del _register


def _dtype_text(dtype):
    return "any" if dtype is None else str(dtype).removeprefix("torch.")


def _contract_text(spec, batch):
    """A compiled contract shape in HNDL notation, batch entries bound: ``[B=32, 64]``."""
    parts = []
    for dimension in spec:
        if type(dimension) is tuple:
            multiple, text = dimension
            parts.append(text if multiple is None or batch is None else f"{text}={multiple * batch}")
        else:
            parts.append(str(dimension))
    return "[" + ", ".join(parts) + "]"


def _tensor_text(value):
    if not isinstance(value, torch.Tensor):
        return type(value).__name__
    return f"{_shape_text(tuple(value.shape))}:{_dtype_text(value.dtype)} on {value.device}"


def _module_kind(module):
    return "None" if module is None else type(module).__name__


def _source_position(node):
    """The ``(line, column, iterations)`` a declarative frontend recorded for a node, if any.

    ``iterations`` holds one ``(index, count)`` per config loop the node was
    unrolled from, outermost first.
    """
    source = node.source if isinstance(node.source, Mapping) else {}
    return source.get("line"), source.get("column"), source.get("iterations")


def _compile_shape(shape):
    """A contract shape with its batch entries pre-parsed, once, at build time.

    Every dimension becomes either a plain ``int`` or a
    ``(multiple_or_None, original_text)`` pair, so resolving a port against a
    concrete batch is a multiplication rather than a regular-expression match.
    """
    return tuple(d if not isinstance(d, str) else (batch_multiple(d), d) for d in shape)


class _NodeModules(nn.ModuleDict):
    """Registered modules whose graph structure is fixed after construction."""

    def __init__(self, modules):
        self._locked = False
        super().__init__(modules)
        self._locked = True

    def add_module(self, name, module):
        if self._locked:
            raise TypeError("HNDL architecture is fixed; resolve and build a new plan")
        super().add_module(name, module)

    def __delitem__(self, key):
        raise TypeError("HNDL architecture is fixed; resolve and build a new plan")

    def clear(self):
        raise TypeError("HNDL architecture is fixed; resolve and build a new plan")

    def __setattr__(self, name, value):
        if getattr(self, "_locked", False) and name in self._modules:
            raise TypeError("HNDL architecture is fixed; resolve and build a new plan")
        super().__setattr__(name, value)

    def __delattr__(self, name):
        if name in self._modules:
            raise TypeError("HNDL architecture is fixed; resolve and build a new plan")
        super().__delattr__(name)


def _shape_text(shape: Sequence[Any]) -> str:
    return "[" + ", ".join(map(str, shape)) + "]"




class OutputDict(dict):
    """A mapping of model outputs that forwards tensor attributes when single-output."""

    def __getattr__(self, name: str):
        if len(self) == 1:
            val = next(iter(self.values()))
            if hasattr(val, name):
                return getattr(val, name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")


def _broadcast_halt_weight(weight: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    while weight.ndim < target.ndim:
        weight = weight.unsqueeze(-1)
    return weight


class LoopModule(nn.Module):
    """Recurrent loop executing one shared body GraphModule for R passes."""

    _supports_inference_cache = True

    def __init__(
        self,
        node,
        *,
        device,
        registry=None,
        limits=None,
        checkpoint=False,
        init_policy="default",
        _allow_meta=False,
        _inherit_seed_mode=False,
    ):
        super().__init__()
        self.node_id = node.id
        self.default_steps = int(node.args["steps"])
        self.state_ports = tuple(node.args["state_ports"])
        self.const_ports = tuple(node.args["const_ports"])
        self.step_input = node.args.get("step_input")
        self.step_dtype = node.args.get("step_dtype", "int64")
        self.backprop_steps = node.args.get("backprop_steps")
        self.halt_port = node.args.get("halt_port")
        self.halt_mode = node.args.get("halt_mode", "ponder")
        self.halt_threshold = float(node.args.get("halt_threshold", 0.99))
        self.kv_mode = node.args.get("kv_mode", "per_iteration")
        self.body = _build(
            node.body,
            device=device,
            initialization_seed=None,
            registry=registry,
            facade=False,
            limits=limits,
            checkpoint=checkpoint,
            init_policy=init_policy,
            _allow_meta=_allow_meta,
            _inherit_seed_mode=_inherit_seed_mode,
        )
        sources = []
        state_index = {port: idx for idx, port in enumerate(self.state_ports)}
        const_index = {port: idx for idx, port in enumerate(self.const_ports)}
        for name in self.body._input_names:
            if name in state_index:
                sources.append((0, state_index[name]))
            elif name in const_index:
                sources.append((1, const_index[name]))
            else:
                sources.append((2, 0))
        self._body_input_sources = tuple(sources)
        self._single_body_out = (self.halt_port is None and len(self.state_ports) == 1)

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

    def _run_body_once(self, body_inputs, cache, effective_node_id, step_idx):
        if cache is not None:
            from .streaming import execute_nested
            with cache._scope(f"{effective_node_id}/iter{step_idx}"):
                return execute_nested(
                    self.body,
                    body_inputs,
                    cache,
                    single=self._single_body_out,
                    input_axes=getattr(self, "_hndl_stream_input_axes", None),
                )
        if hasattr(self.body, "_execute"):
            return self.body._execute(body_inputs, single=self._single_body_out)
        return self.body(*body_inputs)

    def forward(self, *inputs, cache=None, node_id=None):
        n_state = len(self.state_ports)
        state_vals = list(inputs[:n_state])
        const_vals = inputs[n_state:]
        batch = state_vals[0].shape[0]
        device = state_vals[0].device

        rt = _get_loop_runtime()
        steps = self.default_steps
        if rt is not None:
            path, trace_key = rt["paths"].get(self, (self.node_id, self.node_id))
            steps = rt["steps"].get(path, steps)
        trace = rt["trace"] if rt is not None else None
        effective_node_id = node_id if isinstance(node_id, str) and node_id else self.node_id

        trace_states = [] if trace is not None else None
        trace_halts = [] if (trace is not None and self.halt_port is not None) else None

        grad_enabled = self.training and torch.is_grad_enabled()
        no_grad_until = (
            steps - self.backprop_steps
            if (grad_enabled and self.backprop_steps is not None and steps > self.backprop_steps)
            else 0
        )

        use_reuse = self.kv_mode == "reuse_first"
        reuse_store = {} if use_reuse else None

        use_halt = self.halt_port is not None
        use_early_exit = use_halt and self.halt_mode == "early_exit" and not self.training
        remaining = None
        accum = None
        cum_halt = None
        halted = None

        step_tensor_dtype = (
            torch.int64 if self.step_dtype == "int64" else self.body._runtime_dtype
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
                if cache is not None:
                    mode = "record_cached" if step_idx == 0 else "reuse_cached"
                else:
                    mode = "record" if step_idx == 0 else "reuse"
                reuse_cm = _kv_reuse_scope((mode, reuse_store, {}))
            else:
                reuse_cm = nullcontext()
            with reuse_cm:
                if step_idx < no_grad_until:
                    with torch.no_grad():
                        raw = self._run_body_once(body_inputs, cache, effective_node_id, step_idx)
                else:
                    raw = self._run_body_once(body_inputs, cache, effective_node_id, step_idx)

            if self._single_body_out:
                next_states = [raw]
                halt_val = None
            else:
                next_states = [raw[port] for port in self.state_ports]
                halt_val = raw[self.halt_port] if use_halt else None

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

            if trace_states is not None:
                if n_state == 1:
                    trace_states.append(state_vals[0])
                else:
                    trace_states.append({p: v for p, v in zip(self.state_ports, state_vals)})
            if trace_halts is not None:
                trace_halts.append(halt_val)

            if use_early_exit and halted is not None:
                capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
                can_break = (not _is_compiling() and not capturing
                             and (cache is None or self.kv_mode == "reuse_first"))
                if can_break and bool(halted.all().item()):
                    break

        if trace is not None:
            trace[trace_key] = trace_states
            if trace_halts is not None:
                trace[f"{trace_key}:halt"] = trace_halts

        final_states = accum if (use_halt and not use_early_exit) else state_vals
        return final_states[0] if n_state == 1 else tuple(final_states)

    def extra_repr(self):
        parts = [f"steps={self.default_steps}", f"kv_mode={self.kv_mode!r}"]
        if self.step_input is not None:
            parts.append(f"step_input={self.step_input!r}")
        if self.backprop_steps is not None:
            parts.append(f"backprop_steps={self.backprop_steps}")
        if self.halt_port is not None:
            parts.append(f"halt_port={self.halt_port!r}, halt_mode={self.halt_mode!r}")
        return ", ".join(parts)


class MoEBlockModule(nn.Module):
    """Block-level Mixture of Experts routing inputs across independent expert subgraphs."""

    def __init__(
        self,
        node,
        *,
        device,
        registry=None,
        limits=None,
        checkpoint=False,
        init_policy="default",
        _allow_meta=False,
        _inherit_seed_mode=False,
        _meta_single_expert=False,
    ):
        super().__init__()
        self.node_id = node.id
        self.num_experts = int(node.args["experts"])
        self.top_k = int(node.args["top_k"])
        self._dispatch = "auto"
        self.granularity = str(node.args["granularity"])
        self.scoring = str(node.args["scoring"])
        self.routed_scaling_factor = float(node.args["routed_scaling_factor"])
        self.router_bias = bool(node.args["router_bias"])
        self.const_ports = tuple(node.args["const_ports"])
        x_shape = tuple(node.input_shapes["x"])
        self.router_dim = moe_block_router_dim(x_shape, self.granularity)
        self._expert_output_shape = tuple(node.body.output_shape[1:])
        self._x_ndim = len(x_shape)
        self._const_per_token = tuple(
            (self.granularity == "token" and self._x_ndim == 3 and len(node.input_shapes[c]) == 3)
            for c in self.const_ports
        )
        dtype = DTYPES[node.body.dtype]
        device_obj = device if isinstance(device, torch.device) else torch.device(device)
        prev_dtype = torch.get_default_dtype()
        set_default = (
            not _inherit_seed_mode
            and dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        )
        if set_default and dtype != prev_dtype:
            torch.set_default_dtype(dtype)
        try:
            if device_obj.type == "cpu" and getattr(torch._C, "_len_torch_function_stack", lambda: 1)() == 0:
                self.router = nn.Linear(self.router_dim, self.num_experts, bias=self.router_bias)
            else:
                with torch.device(device_obj):
                    self.router = nn.Linear(self.router_dim, self.num_experts, bias=self.router_bias)
        finally:
            if set_default and dtype != prev_dtype:
                torch.set_default_dtype(prev_dtype)
        if device_obj.type != "meta":
            self.router = self.router.to(device=device_obj, dtype=dtype)
        n_build = 1 if _meta_single_expert else self.num_experts
        self.experts = nn.ModuleList(
            _build(
                node.body,
                device=device_obj,
                initialization_seed=None,
                registry=registry,
                facade=False,
                limits=limits,
                checkpoint=checkpoint,
                init_policy=init_policy,
                _allow_meta=_allow_meta,
                _inherit_seed_mode=_inherit_seed_mode,
            )
            for _ in range(n_build)
        )

    def configure_dispatch(self, mode: str = "auto"):
        """Select automatic, sparse, or static dense-masked expert dispatch.

        In ``"auto"`` mode, eager execution skips unselected experts while
        compiled/exported execution (``torch.compiler.is_compiling()``) uses
        static dense-masked routing to avoid data-dependent control flow.
        """
        if mode not in ("auto", "sparse", "dense"):
            raise ValueError("MoEBlockModule dispatch must be 'auto', 'sparse', or 'dense'")
        self._dispatch = mode
        return self

    def forward(self, *inputs):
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

        if N == 0:
            # No expert runs to supply a shape. Keep the input gradient path
            # even when the expert changes the width or spatial dimensions.
            prefix = x.shape[:2] if T is not None else x.shape[:1]
            return x.reshape(*prefix, *self._expert_output_shape)

        logits = self.router(router_feat)
        if self.top_k == self.num_experts:
            # Dense/soft routing without topk sorting kinks: smooth (C^inf) and fwAD (+ R1 backward) compatible.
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
                y_e = expert._execute(full_inputs, single=True) if hasattr(expert, "_execute") else expert(*full_inputs)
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
            use_dense = (self._dispatch == "dense") or (self._dispatch == "auto" and _is_compiling())
            if use_dense:
                expert_ids = self._buffers.get("_export_expert_ids")
                if expert_ids is None or expert_ids.device != top_idx.device:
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
                        y_e = (
                            expert._execute(full_inputs, single=True)
                            if hasattr(expert, "_execute")
                            else expert(*full_inputs)
                        )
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
                use_fused_permute = False
                if (
                    flat_x.device.type == "cuda"
                    and flat_x.ndim == 2
                    and not flat_consts
                    and len(self._expert_output_shape) == 1
                ):
                    from .kernels._dispatch import has_kernel_dispatch

                    if has_kernel_dispatch("moe", self):
                        from .kernels.registry import _requested_backend, resolve_kernel

                        req, _ = _requested_backend(self, "moe")
                        res = resolve_kernel(
                            "moe",
                            backend=req,
                            tensors=(flat_x,),
                            kwargs={"compute_dtype": flat_x.dtype, "dispatch": self._dispatch},
                            owner=self,
                            strict=False,
                        )
                        if res.provider_name == "triton_moe" and res.provider is not None:
                            triton_moe_mod = res.provider.ensure_loaded()
                            if triton_moe_mod is not None and triton_moe_mod.can_use_triton_moe(
                                flat_x.device, flat_x.dtype
                            ):
                                fused_moe_routing = triton_moe_mod.fused_moe_routing
                                can_use_triton_moe = triton_moe_mod.can_use_triton_moe
                                use_fused_permute = True
                if use_fused_permute:
                    offsets, inv_order, sort_order = fused_moe_routing(top_idx, self.num_experts)
                    routed_x = torch.ops.hndl.moe_permute(flat_x, sort_order, inv_order, None, int(self.top_k))
                    offs_cpu = offsets.tolist()
                    y_parts = []
                    prev_end = 0
                    with _suspend_kv_reuse():
                        for e, expert in enumerate(self.experts):
                            end_m = offs_cpu[e]
                            if end_m > prev_end:
                                x_e = routed_x[prev_end:end_m]
                                y_e = (
                                    expert._execute((x_e,), single=True)
                                    if hasattr(expert, "_execute")
                                    else expert(x_e)
                                )
                                y_parts.append(y_e)
                            prev_end = end_m
                    y_sorted = y_parts[0] if len(y_parts) == 1 else torch.cat(y_parts, dim=0)
                    if y_sorted.ndim == 2 and can_use_triton_moe(y_sorted.device, y_sorted.dtype):
                        out = torch.ops.hndl.moe_unpermute(
                            y_sorted, sort_order, inv_order, weights.reshape(-1), int(self.top_k), 1.0
                        )
                    else:
                        order_l = sort_order.to(torch.int64)
                        tok_ids = torch.div(order_l, self.top_k, rounding_mode="floor")
                        w_sorted = weights.reshape(-1)[order_l].reshape((y_sorted.shape[0],) + (1,) * (y_sorted.ndim - 1))
                        contrib = y_sorted * w_sorted.to(y_sorted.dtype)
                        out = contrib.new_zeros((N, *y_sorted.shape[1:])).index_add(0, tok_ids, contrib)
                else:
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
                            y_e = (
                                expert._execute(expert_inputs, single=True)
                                if hasattr(expert, "_execute")
                                else expert(*expert_inputs)
                            )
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

    def extra_repr(self):
        parts = [
            f"experts={self.num_experts}",
            f"top_k={self.top_k}",
            f"granularity={self.granularity!r}",
            f"scoring={self.scoring!r}",
        ]
        if self.routed_scaling_factor != 1.0:
            parts.append(f"routed_scaling_factor={self.routed_scaling_factor}")
        if self.router_bias:
            parts.append("router_bias=True")
        return ", ".join(parts)


class RouteBlockModule(nn.Module):
    """Deterministic index-based routing across heterogeneous branch subgraphs."""

    def __init__(
        self,
        node,
        *,
        device,
        registry=None,
        limits=None,
        checkpoint=False,
        init_policy="default",
        _allow_meta=False,
        _inherit_seed_mode=False,
    ):
        super().__init__()
        self.node_id = node.id
        self.num_branches = len(node.branches)
        self._dispatch = "auto"
        self._skip_bounds_check = False
        self.granularity = str(node.args["granularity"])
        self.const_ports = tuple(node.args["const_ports"])
        self.output_ports = tuple(node.outputs)
        self._single_out = len(self.output_ports) == 1
        x_shape = tuple(node.input_shapes["x"])
        self._x_ndim = len(x_shape)
        self._const_per_token = tuple(
            (self.granularity == "token" and self._x_ndim == 3 and len(node.input_shapes[c]) == 3)
            for c in self.const_ports
        )
        branch0_outs = node.branches[0].outputs
        self._branch_out_keys = tuple(
            port if port in branch0_outs else EXTERNAL_OUTPUT
            for port in self.output_ports
        )
        self._branch_output_shapes = tuple(
            tuple(branch0_outs[k]["shape"][1:]) for k in self._branch_out_keys
        )
        device_obj = device if isinstance(device, torch.device) else torch.device(device)
        self.branches = nn.ModuleList(
            _build(
                branch_plan,
                device=device_obj,
                initialization_seed=None,
                registry=registry,
                facade=False,
                limits=limits,
                checkpoint=checkpoint,
                init_policy=init_policy,
                _allow_meta=_allow_meta,
                _inherit_seed_mode=_inherit_seed_mode,
            )
            for branch_plan in node.branches
        )

    def configure_dispatch(self, mode: str = "auto"):
        """Select automatic, sparse, or static dense-masked branch dispatch.

        In ``"auto"`` mode, eager execution skips empty branches while
        compiled/exported execution (``torch.compiler.is_compiling()``) uses
        static dense-masked routing to avoid data-dependent control flow.
        """
        if mode not in ("auto", "sparse", "dense"):
            raise ValueError("RouteBlockModule dispatch must be 'auto', 'sparse', or 'dense'")
        self._dispatch = mode
        return self

    def _unpack_branch_result(self, raw):
        if self._single_out:
            return (raw,)
        if isinstance(raw, Mapping):
            return tuple(raw[k] for k in self._branch_out_keys)
        return tuple(raw)

    def _empty_outputs(self, x, T):
        prefix = x.shape[:2] if T is not None else x.shape[:1]
        branch0 = self.branches[0]
        outs = []
        for idx, shape_tail in enumerate(self._branch_output_shapes):
            b_key = self._branch_out_keys[idx]
            if hasattr(branch0, "_output_dtypes"):
                is_comp = branch0._output_is_compute.get(b_key, True)
                out_dtype = branch0._runtime_dtype if is_comp else branch0._output_dtypes[b_key]
            else:
                out_dtype = x.dtype
            if x.is_floating_point() and out_dtype.is_floating_point:
                t = x.reshape(*prefix, *shape_tail)
                if t.dtype != out_dtype:
                    t = t.to(out_dtype)
                outs.append(t)
            else:
                outs.append(torch.empty((*prefix, *shape_tail), device=x.device, dtype=out_dtype))
        return outs[0] if self._single_out else tuple(outs)

    def forward(self, *inputs):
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

        if N == 0:
            return self._empty_outputs(x, T)

        use_dense = (self._dispatch == "dense") or (self._dispatch == "auto" and _is_compiling())
        if not _is_compiling() and not self._skip_bounds_check:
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
                    raw_m = (
                        branch._execute(full_inputs, single=self._single_out)
                        if hasattr(branch, "_execute")
                        else branch(*full_inputs)
                    )
                    b_outs = self._unpack_branch_result(raw_m)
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
                    raw_m = (
                        branch._execute(branch_inputs, single=self._single_out)
                        if hasattr(branch, "_execute")
                        else branch(*branch_inputs)
                    )
                b_outs = self._unpack_branch_result(raw_m)
                if outs is None:
                    outs = [y_m.new_zeros((N, *y_m.shape[1:])) for y_m in b_outs]
                for k, y_m in enumerate(b_outs):
                    if y_m.dtype != outs[k].dtype:
                        y_m = y_m.to(outs[k].dtype)
                    outs[k] = outs[k].index_copy(0, item_idx, y_m)

        if T is not None:
            outs = [o.reshape(B, T, *o.shape[1:]) for o in outs]
        return outs[0] if self._single_out else tuple(outs)

    def extra_repr(self):
        parts = [f"branches={self.num_branches}", f"granularity={self.granularity!r}"]
        if not self._single_out:
            parts.append(f"outputs={self.output_ports!r}")
        if self._dispatch != "auto":
            parts.append(f"dispatch={self._dispatch!r}")
        return ", ".join(parts)


_FUNCTIONAL_EVAL_DEPTH = 0
_FUNCTIONAL_EVAL_THREADS: dict[int, int] = {}


@contextmanager
def _functional_eval_scope():
    global _FUNCTIONAL_EVAL_DEPTH
    tid = threading.get_ident()
    _FUNCTIONAL_EVAL_THREADS[tid] = _FUNCTIONAL_EVAL_THREADS.get(tid, 0) + 1
    _FUNCTIONAL_EVAL_DEPTH += 1
    try:
        yield
    finally:
        _FUNCTIONAL_EVAL_DEPTH -= 1
        remaining = _FUNCTIONAL_EVAL_THREADS[tid] - 1
        if remaining:
            _FUNCTIONAL_EVAL_THREADS[tid] = remaining
        else:
            _FUNCTIONAL_EVAL_THREADS.pop(tid, None)


def _in_functional_eval() -> bool:
    return bool(_FUNCTIONAL_EVAL_DEPTH and _FUNCTIONAL_EVAL_THREADS.get(threading.get_ident(), 0))


class TTTBlockModule(nn.Module):
    """Higher-order chunkwise test-time training (fast-weight) neural memory block."""

    _supports_inference_cache = True
    _hndl_cuda_graph_safe = False

    def __init__(
        self,
        node,
        *,
        device,
        registry=None,
        limits=None,
        checkpoint=False,
        init_policy="default",
        _allow_meta=False,
        _inherit_seed_mode=False,
    ):
        super().__init__()
        self.node_id = node.id
        self.chunk_size = int(node.args["chunk_size"])
        self.loss = str(node.args["loss"])
        self.huber_delta = float(node.args["huber_delta"])
        self.grad_clip = None if node.args["grad_clip"] is None else float(node.args["grad_clip"])
        self.default_lr = float(node.args["default_lr"])
        self.default_decay = float(node.args["default_decay"])
        self.default_momentum = float(node.args["default_momentum"])
        self.bound_ports = tuple(
            p for p in ("q", "k", "v", "lr", "decay", "momentum") if p in node.inputs
        )
        self.has_lr_port = "lr" in node.inputs
        self.has_decay_port = "decay" in node.inputs
        self.has_momentum_port = "momentum" in node.inputs
        self.use_momentum = self.has_momentum_port or (self.default_momentum > 0.0)
        self.out_features = int(node.output_shapes["out"][-1])

        device_obj = device if isinstance(device, torch.device) else torch.device(device)
        self.memory = _build(
            node.body,
            device=device_obj,
            initialization_seed=None,
            registry=registry,
            facade=False,
            limits=limits,
            checkpoint=checkpoint,
            init_policy=init_policy,
            _allow_meta=_allow_meta,
            _inherit_seed_mode=_inherit_seed_mode,
        )
        if not any(True for _ in self.memory.parameters()):
            raise HNDLError(
                "E_CONSTRAINT",
                f"TTT block {node.id!r} memory subgraph must have at least one parameter",
                node=node.id,
            )
        for sub_mod in self.memory.modules():
            if sub_mod is self.memory:
                continue
            if getattr(sub_mod, "_supports_inference_cache", False):
                raise HNDLError(
                    "E_UNSUPPORTED",
                    f"TTT block {node.id!r} memory subgraph cannot contain stateful module {type(sub_mod).__name__}",
                    node=node.id,
                )

    def _unpack_inputs(self, args, lr, decay, momentum):
        if len(args) == len(self.bound_ports):
            mapping = dict(zip(self.bound_ports, args))
            q = mapping["q"]
            k = mapping["k"]
            v = mapping["v"]
            lr_t = mapping.get("lr", lr)
            decay_t = mapping.get("decay", decay)
            mom_t = mapping.get("momentum", momentum)
            return q, k, v, lr_t, decay_t, mom_t
        if len(args) == 3:
            return args[0], args[1], args[2], lr, decay, momentum
        raise TypeError(
            f"TTTBlockModule expected {len(self.bound_ports)} positional inputs {self.bound_ports}, got {len(args)}"
        )

    def _collect_memory_state(self):
        unique_params = dict(self.memory.named_parameters())
        id_to_canon = {id(p): name for name, p in unique_params.items()}
        alias_map = tuple(
            (name, id_to_canon[id(p)])
            for name, p in self.memory.named_parameters(remove_duplicate=False)
            if name != id_to_canon[id(p)]
        )
        buffers = dict(self.memory.named_buffers())
        return unique_params, alias_map, buffers

    def _make_functional_fns(self, alias_map, buffers):
        memory_mod = self.memory
        loss_kind = self.loss
        huber_delta = self.huber_delta

        def _expand(params):
            if not alias_map:
                return params
            full = dict(params)
            for alias_name, canon_name in alias_map:
                full[alias_name] = params[canon_name]
            return full

        def _eval_one(params, x_b):
            return _functional_call(memory_mod, (_expand(params), buffers), (x_b,), tie_weights=False)

        def _loss_one(params, k_b, v_b):
            pred = _functional_call(memory_mod, (_expand(params), buffers), (k_b,), tie_weights=False)
            if loss_kind == "huber":
                return _F.huber_loss(pred, v_b, reduction="mean", delta=huber_delta)
            return _F.mse_loss(pred, v_b, reduction="mean")

        return _func_vmap(_eval_one), _func_vmap(_func_grad(_loss_one))

    def _compute_inner_grads(self, grad_fn, fast_params, alias_map, buffers, k_c, v_c):
        if torch.is_grad_enabled():
            return grad_fn(fast_params, k_c, v_c)
        if torch.is_inference_mode_enabled():
            memory_mod = self.memory
            loss_kind = self.loss
            huber_delta = self.huber_delta
            with torch.inference_mode(False), torch.enable_grad():
                fp_grad = {n: p.detach().clone() for n, p in fast_params.items()}
                buf_grad = {n: b.detach().clone() for n, b in buffers.items()}
                k_grad = k_c.detach().clone()
                v_grad = v_c.detach().clone()

                def _loss_inf(params, k_b, v_b):
                    if alias_map:
                        full = dict(params)
                        for alias_name, canon_name in alias_map:
                            full[alias_name] = params[canon_name]
                    else:
                        full = params
                    pred = _functional_call(memory_mod, (full, buf_grad), (k_b,), tie_weights=False)
                    if loss_kind == "huber":
                        return _F.huber_loss(pred, v_b, reduction="mean", delta=huber_delta)
                    return _F.mse_loss(pred, v_b, reduction="mean")

                grads = _func_vmap(_func_grad(_loss_inf))(fp_grad, k_grad, v_grad)
            return {n: g.detach() for n, g in grads.items()}
        with torch.enable_grad():
            grads = grad_fn(fast_params, k_c, v_c)
        return {n: g.detach() for n, g in grads.items()}

    def _update_step(self, fast_params, mom_state, grads, B, lr_c, decay_c, mom_c, use_mom):
        if self.grad_clip is not None:
            acc_dtype = torch.float64 if any(g.dtype == torch.float64 for g in grads.values()) else torch.float32
            sq_norms = [g.to(acc_dtype).reshape(B, -1).square().sum(dim=-1) for g in grads.values()]
            total_sq = torch.stack(sq_norms, dim=0).sum(dim=0)
            total_norm = (total_sq + 1e-12).sqrt()
            clip_coef = (self.grad_clip / total_norm).clamp(max=1.0)
            grads = {
                n: g * clip_coef.reshape((B,) + (1,) * (g.ndim - 1)).to(g.dtype)
                for n, g in grads.items()
            }

        new_fast = {}
        new_mom = {} if use_mom else None
        for name, p in fast_params.items():
            g = grads[name]
            view_shape = (B,) + (1,) * (p.ndim - 1)
            lr_v = lr_c.reshape(view_shape).to(p.dtype) if isinstance(lr_c, torch.Tensor) else lr_c
            dc_v = decay_c.reshape(view_shape).to(p.dtype) if isinstance(decay_c, torch.Tensor) else decay_c
            if use_mom:
                mm_v = mom_c.reshape(view_shape).to(p.dtype) if isinstance(mom_c, torch.Tensor) else mom_c
                s = mm_v * mom_state[name] - lr_v * g
                new_mom[name] = s
                new_fast[name] = (1.0 - dc_v) * p + s
            else:
                new_fast[name] = (1.0 - dc_v) * p - lr_v * g
        return new_fast, new_mom

    def forward(
        self,
        *inputs: torch.Tensor,
        lr: torch.Tensor | None = None,
        decay: torch.Tensor | None = None,
        momentum: torch.Tensor | None = None,
        cache: InferenceCache | None = None,
        node_id: str | None = None,
    ) -> torch.Tensor:
        q, k, v, lr_t, decay_t, mom_t = self._unpack_inputs(inputs, lr, decay, momentum)
        B, T, _ = q.shape
        use_mom = (mom_t is not None) or (self.default_momentum > 0.0)
        C = self.chunk_size

        if cache is not None:
            state = cache._node(self, node_id or self.node_id, q, "ttt_memory")
            init_params, alias_map, init_buffers = self._collect_memory_state()
            if state.position == 0 and not state.tensors:
                fast_params = {
                    name: p.detach().unsqueeze(0).expand(B, *p.shape).contiguous()
                    for name, p in init_params.items()
                }
                mom_state = (
                    {name: torch.zeros_like(fp) for name, fp in fast_params.items()}
                    if use_mom
                    else None
                )
            else:
                fast_params = {name: state.tensors[f"fp:{name}"] for name in init_params}
                mom_state = (
                    {name: state.tensors[f"ms:{name}"] for name in init_params}
                    if use_mom
                    else None
                )
            read_fn, grad_fn = self._make_functional_fns(alias_map, init_buffers)
            outs = []
            offset = 0
            pos = state.position
            with _functional_eval_scope():
                while offset < T:
                    pending = pos % C
                    take = min(C - pending, T - offset)
                    end = offset + take
                    y_sub = read_fn(fast_params, q[:, offset:end])
                    outs.append(y_sub)
                    if pending == 0 and take == C:
                        k_c = k[:, offset:end]
                        v_c = v[:, offset:end]
                        lr_c = lr_t[:, offset:end, 0].mean(dim=1) if lr_t is not None else self.default_lr
                        dc_c = decay_t[:, offset:end, 0].mean(dim=1) if decay_t is not None else self.default_decay
                        mm_c = mom_t[:, offset:end, 0].mean(dim=1) if mom_t is not None else self.default_momentum
                        grads = self._compute_inner_grads(grad_fn, fast_params, alias_map, init_buffers, k_c, v_c)
                        fast_params, mom_state = self._update_step(
                            fast_params, mom_state, grads, B, lr_c, dc_c, mm_c, use_mom,
                        )
                    else:
                        if "buf_k" not in state.tensors:
                            state.tensors["buf_k"] = k.new_empty((B, C, k.shape[2]))
                            state.tensors["buf_v"] = v.new_empty((B, C, v.shape[2]))
                            if lr_t is not None:
                                state.tensors["buf_lr"] = lr_t.new_empty((B, C, 1))
                            if decay_t is not None:
                                state.tensors["buf_decay"] = decay_t.new_empty((B, C, 1))
                            if mom_t is not None:
                                state.tensors["buf_momentum"] = mom_t.new_empty((B, C, 1))
                        state.tensors["buf_k"][:, pending:pending + take].copy_(k[:, offset:end])
                        state.tensors["buf_v"][:, pending:pending + take].copy_(v[:, offset:end])
                        if lr_t is not None:
                            state.tensors["buf_lr"][:, pending:pending + take].copy_(lr_t[:, offset:end])
                        if decay_t is not None:
                            state.tensors["buf_decay"][:, pending:pending + take].copy_(decay_t[:, offset:end])
                        if mom_t is not None:
                            state.tensors["buf_momentum"][:, pending:pending + take].copy_(mom_t[:, offset:end])
                        if pending + take == C:
                            k_c = state.tensors["buf_k"]
                            v_c = state.tensors["buf_v"]
                            lr_c = state.tensors["buf_lr"][:, :, 0].mean(dim=1) if lr_t is not None else self.default_lr
                            dc_c = state.tensors["buf_decay"][:, :, 0].mean(dim=1) if decay_t is not None else self.default_decay
                            mm_c = state.tensors["buf_momentum"][:, :, 0].mean(dim=1) if mom_t is not None else self.default_momentum
                            grads = self._compute_inner_grads(grad_fn, fast_params, alias_map, init_buffers, k_c, v_c)
                            fast_params, mom_state = self._update_step(
                                fast_params, mom_state, grads, B, lr_c, dc_c, mm_c, use_mom,
                            )
                    pos += take
                    offset = end
            for name, fp in fast_params.items():
                state.tensors[f"fp:{name}"] = fp.detach()
            if use_mom and mom_state is not None:
                for name, ms in mom_state.items():
                    state.tensors[f"ms:{name}"] = ms.detach()
            if pos % C == 0:
                for buf_key in ("buf_k", "buf_v", "buf_lr", "buf_decay", "buf_momentum"):
                    state.tensors.pop(buf_key, None)
            state.position = pos
            return outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)

        if B == 0 or T == 0:
            return q.new_zeros((B, T, self.out_features))

        init_params, alias_map, init_buffers = self._collect_memory_state()
        fast_params = {name: p.unsqueeze(0).expand(B, *p.shape) for name, p in init_params.items()}
        mom_state = {name: torch.zeros_like(fp) for name, fp in fast_params.items()} if use_mom else None
        read_fn, grad_fn = self._make_functional_fns(alias_map, init_buffers)
        outs = []
        with _functional_eval_scope():
            for t0 in range(0, T, C):
                t1 = min(T, t0 + C)
                y_c = read_fn(fast_params, q[:, t0:t1])
                outs.append(y_c)
                if t1 < T:
                    k_c = k[:, t0:t1]
                    v_c = v[:, t0:t1]
                    lr_c = lr_t[:, t0:t1, 0].mean(dim=1) if lr_t is not None else self.default_lr
                    dc_c = decay_t[:, t0:t1, 0].mean(dim=1) if decay_t is not None else self.default_decay
                    mm_c = mom_t[:, t0:t1, 0].mean(dim=1) if mom_t is not None else self.default_momentum
                    grads = self._compute_inner_grads(grad_fn, fast_params, alias_map, init_buffers, k_c, v_c)
                    fast_params, mom_state = self._update_step(
                        fast_params, mom_state, grads, B, lr_c, dc_c, mm_c, use_mom,
                    )
        return outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)

    def extra_repr(self):
        parts = [f"chunk_size={self.chunk_size}", f"loss={self.loss!r}"]
        if self.loss == "huber":
            parts.append(f"huber_delta={self.huber_delta}")
        if self.grad_clip is not None:
            parts.append(f"grad_clip={self.grad_clip}")
        if self.use_momentum:
            parts.append("momentum=True")
        return ", ".join(parts)


class FlowBlockModule(nn.Module):
    """Higher-order invertible autoregressive affine flow block (TarFlow / STARFlow / MAF)."""

    def __init__(
        self,
        node,
        *,
        device,
        registry=None,
        limits=None,
        checkpoint=False,
        init_policy="default",
        _allow_meta=False,
        _inherit_seed_mode=False,
    ):
        super().__init__()
        self.node_id = node.id
        self.reverse = bool(node.args.get("reverse", False))
        scale_clamp = node.args.get("scale_clamp", 5.0)
        self.scale_clamp = None if scale_clamp is None else float(scale_clamp)
        self.const_ports = tuple(node.args.get("const_ports", ()))
        self._single_cond_out = len(node.body.outputs) == 1
        self._stream_spec_cache = None
        device_obj = device if isinstance(device, torch.device) else torch.device(device)
        self.conditioner = _build(
            node.body,
            device=device_obj,
            initialization_seed=None,
            registry=registry,
            facade=False,
            limits=limits,
            checkpoint=checkpoint,
            init_policy=init_policy,
            _allow_meta=_allow_meta,
            _inherit_seed_mode=_inherit_seed_mode,
        )

    def _unpack_conditioner_output(self, raw):
        if self._single_cond_out:
            if isinstance(raw, Mapping):
                raw = next(iter(raw.values()))
            return raw.chunk(2, dim=-1)
        if isinstance(raw, Mapping):
            return raw["mu"], raw["log_scale"]
        return raw[0], raw[1]

    def _clamp_log_scale(self, log_scale: torch.Tensor) -> torch.Tensor:
        if self.scale_clamp is None:
            return log_scale
        return self.scale_clamp * torch.tanh(log_scale / self.scale_clamp)

    def _bind_inverse_consts(self, const_args, const, const_kwargs):
        if not self.const_ports:
            if const_args or const is not None or const_kwargs:
                raise HNDLError(
                    "E_BINDING",
                    f"flow_block {self.node_id!r} accepts no const inputs",
                    node=self.node_id,
                )
            return ()
        bound: dict[str, torch.Tensor] = {}
        if const is not None:
            if not isinstance(const, Mapping):
                raise HNDLError("E_ARGUMENT", "const must be a mapping of port name to tensor", node=self.node_id)
            for key, val in const.items():
                if key not in self.const_ports:
                    raise HNDLError(
                        "E_BINDING",
                        f"Unknown const port {key!r} for flow_block {self.node_id!r}; expected {self.const_ports}",
                        node=self.node_id,
                    )
                bound[key] = val
        if len(const_args) > len(self.const_ports):
            raise HNDLError(
                "E_BINDING",
                f"flow_block {self.node_id!r} expects at most {len(self.const_ports)} positional const inputs, got {len(const_args)}",
                node=self.node_id,
            )
        for key, val in zip(self.const_ports, const_args):
            if key in bound:
                raise HNDLError("E_BINDING", f"Duplicate const input {key!r} for flow_block {self.node_id!r}", node=self.node_id)
            bound[key] = val
        for key, val in const_kwargs.items():
            if key not in self.const_ports:
                raise HNDLError(
                    "E_BINDING",
                    f"Unknown const port {key!r} for flow_block {self.node_id!r}; expected {self.const_ports}",
                    node=self.node_id,
                )
            if key in bound:
                raise HNDLError("E_BINDING", f"Duplicate const input {key!r} for flow_block {self.node_id!r}", node=self.node_id)
            bound[key] = val
        missing = [p for p in self.const_ports if p not in bound]
        if missing:
            raise HNDLError(
                "E_BINDING",
                f"Missing const input(s) for flow_block {self.node_id!r}: {', '.join(missing)}",
                node=self.node_id,
            )
        return tuple(bound[p] for p in self.const_ports)

    def _streaming_spec(self):
        """Return tuple of per-const sequence flags if conditioner supports InferenceCache, else None."""
        cond = self.conditioner
        if not isinstance(cond, GraphModule):
            return None
        key = (id(cond), cond._preparation_epoch, _watch_generation)
        cached = self._stream_spec_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        from .streaming import _axes_info
        from .operators.attention import Attention
        from .operators.latent_attention import LatentAttention
        from .operators.shift import Shift

        spec = None
        try:
            axes, stateful = _axes_info(cond)
            if stateful and axes.get("input:x") == 1:
                ok = True
                x_len = cond.plan.inputs["x"]["shape"][1]
                for c in self.const_ports:
                    c_shape = cond.plan.inputs[c]["shape"]
                    if len(c_shape) not in (2, 3):
                        ok = False
                        break
                    if f"input:{c}" in axes and (axes[f"input:{c}"] != 1 or c_shape[1] != x_len):
                        ok = False
                        break
                if ok:
                    for sub in cond.modules():
                        if isinstance(sub, Attention):
                            if (not sub.causal or sub.relative_position_bias or sub.spatial_shape != (0, 0)
                                    or (sub.rope and sub.rope_scaling == "yarn")):
                                ok = False
                                break
                        elif isinstance(sub, LatentAttention):
                            if (not sub.causal or sub.spatial_shape != (0, 0)
                                    or (sub.qk_rope_head_dim and sub.rope_scaling == "yarn")):
                                ok = False
                                break
                        elif isinstance(sub, Shift):
                            if sub.steps < 0:
                                ok = False
                                break
                if ok:
                    spec = tuple((f"input:{c}" in axes) for c in self.const_ports)
        except HNDLError:
            spec = None
        self._stream_spec_cache = (key, spec)
        return spec

    def forward(self, *inputs):
        x = inputs[0]
        const_vals = inputs[1:]
        if x.shape[0] == 0:
            z_empty = x + 0 if x.requires_grad else x.clone()
            return z_empty, x.new_zeros((0, 1))
        u = x.flip(1) if self.reverse else x
        u_shift = torch.cat((torch.zeros_like(u[:, :1]), u[:, :-1]), dim=1)
        cond_inputs = (u_shift, *const_vals)
        raw = (
            self.conditioner._execute(cond_inputs, single=self._single_cond_out)
            if hasattr(self.conditioner, "_execute")
            else self.conditioner(*cond_inputs)
        )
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

    def inverse(
        self,
        z: torch.Tensor,
        *const_args: torch.Tensor,
        const: Mapping[str, torch.Tensor] | None = None,
        use_cache: bool | None = None,
        **const_kwargs: torch.Tensor,
    ) -> torch.Tensor:
        """Exact sequential autoregressive inverse mapping latent ``z`` back to ``x``."""
        if not isinstance(z, torch.Tensor) or z.ndim != 3:
            raise HNDLError(
                "E_RUNTIME",
                f"flow_block {self.node_id!r} inverse expects a rank-3 tensor z[B, T, D]",
                node=self.node_id,
            )
        const_vals = self._bind_inverse_consts(const_args, const, const_kwargs)
        B, T, D = z.shape
        if B == 0:
            return z + 0 if z.requires_grad else z.clone()
        z_scan = z.flip(1) if self.reverse else z
        if T <= 1:
            x_scan = z_scan + 0 if z_scan.requires_grad else z_scan.clone()
            return x_scan.flip(1) if self.reverse else x_scan

        if use_cache not in (None, True, False):
            raise ValueError(f"use_cache must be None, True, or False, got {use_cache!r}")

        stream_spec = self._streaming_spec()
        if use_cache is True:
            if self.training or torch.is_grad_enabled():
                raise HNDLError(
                    "E_RUNTIME",
                    "KV-cached flow inverse requires eval() and torch.no_grad() or inference_mode()",
                    node=self.node_id,
                )
            if _is_compiling():
                raise HNDLError(
                    "E_UNSUPPORTED",
                    "KV-cached flow inverse is eager-only; use use_cache=False under torch.compile",
                    node=self.node_id,
                )
            if stream_spec is None:
                raise HNDLError(
                    "E_UNSUPPORTED",
                    f"flow_block {self.node_id!r} conditioner is not causally streamable with InferenceCache",
                    node=self.node_id,
                )
            do_cache = True
        elif use_cache is False:
            do_cache = False
        else:
            do_cache = (
                not self.training
                and not torch.is_grad_enabled()
                and not _is_compiling()
                and stream_spec is not None
            )

        acc_dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
        if do_cache:
            cache = InferenceCache(max_seq_len=T)
            x_scan = torch.empty_like(z_scan)
            x_scan[:, 0] = z_scan[:, 0]
            step0_consts = tuple(c[:, 0:1] if is_seq else c for c, is_seq in zip(const_vals, stream_spec))
            self.conditioner._execute(
                (torch.zeros_like(z_scan[:, :1]), *step0_consts),
                single=self._single_cond_out,
                cache=cache,
            )
            for t in range(1, T):
                step_consts = tuple(c[:, t:t + 1] if is_seq else c for c, is_seq in zip(const_vals, stream_spec))
                raw_t = self.conditioner._execute(
                    (x_scan[:, t - 1:t], *step_consts),
                    single=self._single_cond_out,
                    cache=cache,
                )
                mu_t, ls_t = self._unpack_conditioner_output(raw_t)
                mu_acc = mu_t.to(acc_dtype)
                ls_acc = self._clamp_log_scale(ls_t.to(acc_dtype))
                x_t = (mu_acc + torch.exp(ls_acc) * z_scan[:, t:t + 1].to(acc_dtype)).to(z.dtype)
                x_scan[:, t:t + 1] = x_t
        elif not torch.is_grad_enabled():
            x_scan = torch.empty_like(z_scan)
            x_scan[:, 0] = z_scan[:, 0]
            u_buf = torch.zeros_like(z_scan)
            for t in range(1, T):
                u_buf[:, t] = x_scan[:, t - 1]
                cond_inputs = (u_buf, *const_vals)
                raw = (
                    self.conditioner._execute(cond_inputs, single=self._single_cond_out)
                    if hasattr(self.conditioner, "_execute")
                    else self.conditioner(*cond_inputs)
                )
                mu_all, ls_all = self._unpack_conditioner_output(raw)
                mu_acc = mu_all[:, t].to(acc_dtype)
                ls_acc = self._clamp_log_scale(ls_all[:, t].to(acc_dtype))
                x_scan[:, t] = (mu_acc + torch.exp(ls_acc) * z_scan[:, t].to(acc_dtype)).to(z.dtype)
        else:
            recovered = [z_scan[:, :1]]
            zeros_1 = torch.zeros_like(z_scan[:, :1])
            for t in range(1, T):
                parts = [zeros_1, *recovered]
                if t < T - 1:
                    parts.append(torch.zeros((B, T - 1 - t, D), device=z.device, dtype=z.dtype))
                u_buf = torch.cat(parts, dim=1)
                cond_inputs = (u_buf, *const_vals)
                raw = (
                    self.conditioner._execute(cond_inputs, single=self._single_cond_out)
                    if hasattr(self.conditioner, "_execute")
                    else self.conditioner(*cond_inputs)
                )
                mu_all, ls_all = self._unpack_conditioner_output(raw)
                mu_acc = mu_all[:, t:t + 1].to(acc_dtype)
                ls_acc = self._clamp_log_scale(ls_all[:, t:t + 1].to(acc_dtype))
                x_t = (mu_acc + torch.exp(ls_acc) * z_scan[:, t:t + 1].to(acc_dtype)).to(z.dtype)
                recovered.append(x_t)
            x_scan = torch.cat(recovered, dim=1)

        return x_scan.flip(1) if self.reverse else x_scan

    def extra_repr(self):
        parts = [f"reverse={self.reverse}"]
        if self.scale_clamp is not None:
            parts.append(f"scale_clamp={self.scale_clamp}")
        else:
            parts.append("scale_clamp=None")
        if self.const_ports:
            parts.append(f"const_ports={self.const_ports!r}")
        return ", ".join(parts)


_GRAD_MATH_SDPA_DEPTH = 0
_GRAD_MATH_SDPA_COUNTS: dict[int, int] = {}


def _is_grad_math_sdpa() -> bool:
    if not _GRAD_MATH_SDPA_DEPTH:
        return False
    return _GRAD_MATH_SDPA_COUNTS.get(threading.get_ident(), 0) > 0


@contextmanager
def _grad_math_sdpa_scope():
    global _GRAD_MATH_SDPA_DEPTH
    tid = threading.get_ident()
    _GRAD_MATH_SDPA_COUNTS[tid] = _GRAD_MATH_SDPA_COUNTS.get(tid, 0) + 1
    _GRAD_MATH_SDPA_DEPTH += 1
    try:
        with _sdpa_kernel(_SDPBackend.MATH):
            yield
    finally:
        _GRAD_MATH_SDPA_DEPTH -= 1
        rem = _GRAD_MATH_SDPA_COUNTS.get(tid, 1) - 1
        if rem > 0:
            _GRAD_MATH_SDPA_COUNTS[tid] = rem
        else:
            _GRAD_MATH_SDPA_COUNTS.pop(tid, None)


class GradBlockModule(nn.Module):
    """Higher-order input-gradient block computing ``(out, d(out.sum())/dx)`` with optional higher-order graph."""

    _hndl_cuda_graph_safe = False

    def __init__(
        self,
        node,
        *,
        device,
        registry=None,
        limits=None,
        checkpoint=False,
        init_policy="default",
        _allow_meta=False,
        _inherit_seed_mode=False,
    ):
        super().__init__()
        self.node_id = node.id
        self.create_graph = str(node.args.get("create_graph", "auto"))
        self.const_ports = tuple(node.args.get("const_ports", ()))
        self._out_tail_shape = tuple(node.output_shapes["out"][1:])
        device_obj = device if isinstance(device, torch.device) else torch.device(device)
        self.fn = _build(
            node.body,
            device=device_obj,
            initialization_seed=None,
            registry=registry,
            facade=False,
            limits=limits,
            checkpoint=checkpoint,
            init_policy=init_policy,
            _allow_meta=_allow_meta,
            _inherit_seed_mode=_inherit_seed_mode,
        )

    def _run_fn(self, x_req: torch.Tensor, const_vals: tuple[torch.Tensor, ...]) -> torch.Tensor:
        fn_inputs = (x_req, *const_vals)
        if hasattr(self.fn, "_execute"):
            return self.fn._execute(fn_inputs, single=True)
        return self.fn(*fn_inputs)

    def forward(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = inputs[0]
        const_vals = inputs[1:]
        if x.shape[0] == 0:
            out_empty = x.new_zeros((0, *self._out_tail_shape))
            grad_empty = (x * 0) if (torch.is_grad_enabled() and x.requires_grad) else torch.zeros_like(x)
            return out_empty, grad_empty
        outer_grad = torch.is_grad_enabled()
        if self.create_graph == "auto":
            cg = outer_grad
        elif self.create_graph == "always":
            cg = True
        else:
            cg = False
        retain = cg or outer_grad

        if torch.is_inference_mode_enabled():
            with torch.inference_mode(False), torch.enable_grad():
                x_req = x.detach().clone().requires_grad_(True)
                c_in = tuple(c.detach().clone() for c in const_vals)
                cm = _grad_math_sdpa_scope() if cg else nullcontext()
                with cm:
                    out = self._run_fn(x_req, c_in)
                    if not out.requires_grad:
                        grad_x = torch.zeros_like(x_req)
                    else:
                        grad_x = torch.autograd.grad(
                            out.sum(),
                            x_req,
                            create_graph=cg,
                            retain_graph=cg,
                            allow_unused=True,
                        )[0]
                        if grad_x is None:
                            grad_x = torch.zeros_like(x_req)
                if not cg:
                    out = out.detach()
                    grad_x = grad_x.detach()
            return out, grad_x

        with torch.enable_grad():
            if not outer_grad and not cg:
                x_req = x.detach().requires_grad_(True)
                c_in = tuple(c.detach() for c in const_vals)
            else:
                x_req = x if x.requires_grad else x.detach().requires_grad_(True)
                c_in = const_vals
            cm = _grad_math_sdpa_scope() if cg else nullcontext()
            with cm:
                out = self._run_fn(x_req, c_in)
                if not out.requires_grad:
                    grad_x = torch.zeros_like(x_req)
                else:
                    grad_x = torch.autograd.grad(
                        out.sum(),
                        x_req,
                        create_graph=cg,
                        retain_graph=retain,
                        allow_unused=True,
                    )[0]
                    if grad_x is None:
                        grad_x = torch.zeros_like(x_req)
            if not outer_grad and not cg:
                out = out.detach()
                grad_x = grad_x.detach()
        return out, grad_x

    def extra_repr(self) -> str:
        parts = [f"create_graph={self.create_graph!r}"]
        if self.const_ports:
            parts.append(f"const_ports={self.const_ports!r}")
        return ", ".join(parts)


_JVP_ACTIVE_DEPTH = 0
_JVP_ACTIVE_COUNTS: dict[int, int] = {}


def _is_jvp_active() -> bool:
    if not _JVP_ACTIVE_DEPTH:
        return False
    return _JVP_ACTIVE_COUNTS.get(threading.get_ident(), 0) > 0


@contextmanager
def _jvp_active_scope():
    global _JVP_ACTIVE_DEPTH
    tid = threading.get_ident()
    _JVP_ACTIVE_COUNTS[tid] = _JVP_ACTIVE_COUNTS.get(tid, 0) + 1
    _JVP_ACTIVE_DEPTH += 1
    try:
        yield
    finally:
        _JVP_ACTIVE_DEPTH -= 1
        rem = _JVP_ACTIVE_COUNTS.get(tid, 1) - 1
        if rem > 0:
            _JVP_ACTIVE_COUNTS[tid] = rem
        else:
            _JVP_ACTIVE_COUNTS.pop(tid, None)


class _AlignDualTangentDtypeMode(_TorchFunctionMode):
    """Keep dual tangents aligned with fp16/bf16 primal dtypes across PyTorch norm kernels."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor):
            if out.dtype in (torch.float16, torch.bfloat16):
                p, t = torch.autograd.forward_ad.unpack_dual(out)
                if t is not None and t.dtype != p.dtype:
                    return torch.autograd.forward_ad.make_dual(p, t.to(p.dtype))
            return out
        if isinstance(out, tuple):
            changed = False
            items = []
            for item in out:
                if isinstance(item, torch.Tensor) and item.dtype in (torch.float16, torch.bfloat16):
                    p, t = torch.autograd.forward_ad.unpack_dual(item)
                    if t is not None and t.dtype != p.dtype:
                        items.append(torch.autograd.forward_ad.make_dual(p, t.to(p.dtype)))
                        changed = True
                        continue
                items.append(item)
            if changed:
                return tuple(items)
        return out


class JVPBlockModule(nn.Module):
    """Higher-order forward-mode Jacobian-vector product block computing ``(out, J_fn(primals) @ tangents)``."""

    _hndl_cuda_graph_safe = False

    def __init__(
        self,
        node,
        *,
        device,
        registry=None,
        limits=None,
        checkpoint=False,
        init_policy="default",
        _allow_meta=False,
        _inherit_seed_mode=False,
    ):
        super().__init__()
        self.node_id = node.id
        self.num_primals = int(node.args.get("num_primals", 1))
        self.stop_tangent_grad = bool(node.args.get("stop_tangent_grad", False))
        self.const_ports = tuple(node.args.get("const_ports", ()))
        self._out_tail_shape = tuple(node.output_shapes["out"][1:])
        device_obj = device if isinstance(device, torch.device) else torch.device(device)
        # Inner body executes without per-node activation checkpointing so forward-mode dual
        # tensors never mismatch primal-only checkpoint recomputation; the JVPBlockModule itself
        # remains checkpointable by an enclosing GraphModule.
        self.fn = _build(
            node.body,
            device=device_obj,
            initialization_seed=None,
            registry=registry,
            facade=False,
            limits=limits,
            checkpoint=False,
            init_policy=init_policy,
            _allow_meta=_allow_meta,
            _inherit_seed_mode=_inherit_seed_mode,
        )

    def _run_fn(self, fn_inputs: tuple[torch.Tensor, ...]) -> torch.Tensor:
        if hasattr(self.fn, "_execute"):
            return self.fn._execute(fn_inputs, single=True)
        return self.fn(*fn_inputs)

    def forward(self, *inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k = self.num_primals
        primals = inputs[:k]
        tangents = inputs[k : 2 * k]
        const_vals = inputs[2 * k :]

        if primals[0].shape[0] == 0:
            out_empty = primals[0].new_zeros((0, *self._out_tail_shape))
            dout_empty = primals[0].new_zeros((0, *self._out_tail_shape))
            if torch.is_grad_enabled():
                dep = None
                for t in (*primals, *const_vals):
                    if t.requires_grad:
                        z = t.sum() * 0
                        dep = z if dep is None else (dep + z)
                if dep is not None:
                    out_empty = out_empty + dep
                if not self.stop_tangent_grad:
                    tdep = dep
                    for t in tangents:
                        if t.requires_grad:
                            z = t.sum() * 0
                            tdep = z if tdep is None else (tdep + z)
                    if tdep is not None:
                        dout_empty = dout_empty + tdep
            return out_empty, dout_empty

        need_align = any(p.dtype in (torch.float16, torch.bfloat16) for p in primals)

        if torch.is_inference_mode_enabled():
            with _jvp_active_scope(), torch.inference_mode(False), torch.no_grad():
                p_in = tuple(p.detach().clone() for p in primals)
                t_in = tuple(t.detach().clone() for t in tangents)
                c_in = tuple(c.detach().clone() for c in const_vals)
                align_cm = _AlignDualTangentDtypeMode() if need_align else nullcontext()
                with torch.autograd.forward_ad.dual_level(), align_cm:
                    dual_primals = tuple(
                        torch.autograd.forward_ad.make_dual(p, t) for p, t in zip(p_in, t_in)
                    )
                    y = self._run_fn((*dual_primals, *c_in))
                    out, dout = torch.autograd.forward_ad.unpack_dual(y)
                    if dout is None:
                        dout = torch.zeros_like(out)
            return out, dout

        if not torch.is_grad_enabled():
            align_cm = _AlignDualTangentDtypeMode() if need_align else nullcontext()
            with _jvp_active_scope(), torch.autograd.forward_ad.dual_level(), align_cm:
                dual_primals = tuple(
                    torch.autograd.forward_ad.make_dual(p.detach(), t.detach())
                    for p, t in zip(primals, tangents)
                )
                c_in = tuple(c.detach() for c in const_vals)
                y = self._run_fn((*dual_primals, *c_in))
                out, dout = torch.autograd.forward_ad.unpack_dual(y)
                if dout is None:
                    dout = torch.zeros_like(out)
            return out, dout

        if self.stop_tangent_grad:
            align_cm = _AlignDualTangentDtypeMode() if need_align else nullcontext()
            with _jvp_active_scope(), torch.autograd.forward_ad.dual_level(), align_cm:
                dual_primals = tuple(
                    torch.autograd.forward_ad.make_dual(p, t.detach())
                    for p, t in zip(primals, tangents)
                )
                y = self._run_fn((*dual_primals, *const_vals))
                out, dout = torch.autograd.forward_ad.unpack_dual(y)
                if dout is None:
                    dout = torch.zeros_like(out)
                else:
                    dout = dout.detach()
            return out, dout

        with _jvp_active_scope():
            def _call(*p_args: torch.Tensor) -> torch.Tensor:
                cm = _AlignDualTangentDtypeMode() if need_align else nullcontext()
                with cm:
                    return self._run_fn((*p_args, *const_vals))

            out, dout = _func_jvp(_call, primals, tangents)
        return out, dout

    def extra_repr(self) -> str:
        parts = [
            f"num_primals={self.num_primals}",
            f"stop_tangent_grad={self.stop_tangent_grad}",
        ]
        if self.const_ports:
            parts.append(f"const_ports={self.const_ports!r}")
        return ", ".join(parts)


def _checkpoint_node(module, *args):
    # Replaying only one participant cannot reconstruct a shared first-pass KV store.
    if _get_kv_reuse() is not None or _is_jvp_active():
        return module(*args)
    runtime = _get_loop_runtime()
    need_loop = runtime is not None and isinstance(
        module, (LoopModule, MoEBlockModule, RouteBlockModule, TTTBlockModule, FlowBlockModule, GradBlockModule, JVPBlockModule)
    )
    need_math = _is_grad_math_sdpa()
    if not need_loop and not need_math:
        return _checkpoint(module, *args, use_reentrant=False)

    replay = dict(runtime, trace=None) if need_loop else None

    def run(*inputs):
        cm = _grad_math_sdpa_scope() if need_math else nullcontext()
        with cm:
            if not need_loop or _get_loop_runtime() is runtime:
                return module(*inputs)
            token = _push_loop_runtime(replay)
            try:
                return module(*inputs)
            finally:
                _pop_loop_runtime(token)

    return _checkpoint(run, *args, use_reentrant=False)


def _tied_slots(model):
    """Remember registered aliases before PyTorch replaces buffers or parameters."""
    first = {}
    aliases = []
    for module in model.modules():
        for store in (module._parameters, module._buffers):
            for name, tensor in store.items():
                if tensor is None:
                    continue
                key = id(tensor)
                if key in first:
                    aliases.append((store, name, *first[key]))
                else:
                    first[key] = (store, name)
    return aliases


class GraphModule(nn.Module):
    """Execute a frozen graph once per node and return named output tensors.

    Validation happens once per *input signature*, not once per call. The
    first call whose external inputs have a given shape, dtype and device ---
    in a given training mode and autocast state --- checks every port of every
    node against the plan and then checks that no module created or removed
    registered state. Later calls with the same signature compare that
    signature and then run the modules back to back.

    What was validated is forgotten when it may no longer hold: moving or
    casting the module (``.to()``, ``.cuda()``, ``.double()``, ...),
    registering a parameter, buffer or submodule on any module in the graph,
    and, on any such module, removing an entry of ``_parameters``,
    ``_buffers`` or ``_modules``, setting one to ``None``, adding one, or
    replacing a submodule (``del``, ``module.weight = None``, a direct write)
    all re-check the registered state before the next call and revalidate
    every port on it. A tensor swapped in under a registered name without a
    hook, as ``torch.func.functional_call`` does, is not a change: it runs on
    the unchecked path, like a parameter updated in place. Not detected
    either: replacing a whole ``_parameters``/``_buffers``/``_modules``
    dictionary, reordering one, removing one name and adding another in the
    same ``_parameters`` or ``_buffers`` between two calls, and swapping in a
    submodule whose ``__eq__`` says it equals the old one.

    An exception raised inside a node's module propagates as itself --- same
    type, message and traceback --- with one note naming the node, its
    operation and source line, the tensors it received, and any change to
    registered state that explains it. ``E_RUNTIME`` is kept for what HNDL's
    own checks find.
    """

    def __init__(self, plan, modules, device, receipt, port_orders, checkpoint_nodes=None):
        super().__init__()
        self.plan = plan
        self._preparation_epoch = 0
        self._prepared_dependents = weakref.WeakSet()
        self.nodes = _NodeModules(modules)
        self._runtime_device = device
        self.checkpoint_nodes = frozenset(checkpoint_nodes or ())
        # The compute dtype the plan was built at, and the one it runs at now:
        # casting the module with .double(), .half() or .to(dtype=...) moves the
        # second without rewriting the build-time declarations below.
        self._build_dtype = DTYPES[plan.dtype]
        self._runtime_dtype = self._build_dtype
        self._chain = _is_chain(plan)
        self._port_orders = port_orders
        self._input_names = tuple(plan.inputs)
        self._input_set = frozenset(self._input_names)
        self._input_dtypes = MappingProxyType(
            {name: DTYPES[entry["dtype"]] for name, entry in plan.inputs.items()})
        self._port_dtypes = {}
        self._symbolic_compute_ports = set()
        produced = {f"input:{name}": entry["dtype"] for name, entry in plan.inputs.items()}
        produced_is_compute = {f"input:{name}": entry["dtype"] in COMPUTE_DTYPES for name, entry in plan.inputs.items()}
        for node in plan.nodes:
            if node.op == LOOP_OP:
                declared = {}
                for port, producer_ref in node.inputs.items():
                    d = produced[producer_ref]
                    declared[port] = d
                    if produced_is_compute.get(producer_ref, False):
                        self._symbolic_compute_ports.add((node.id, port))
                for port in node.outputs:
                    producer_ref = node.inputs[port]
                    d = produced[producer_ref]
                    declared[port] = d
                    if produced_is_compute.get(producer_ref, False):
                        self._symbolic_compute_ports.add((node.id, port))
                self._port_dtypes[node.id] = {port: None if name == "any" else DTYPES[name] for port, name in declared.items()}
                for port in node.outputs:
                    ref = f"node:{node.id}/{port}"
                    produced[ref] = plan.dtype if declared[port] == "any" else declared[port]
                    produced_is_compute[ref] = (node.id, port) in self._symbolic_compute_ports
                continue
            if node.op == MOE_BLOCK_OP:
                declared = {}
                for port, producer_ref in node.inputs.items():
                    d = produced[producer_ref]
                    declared[port] = d
                    if produced_is_compute.get(producer_ref, False):
                        self._symbolic_compute_ports.add((node.id, port))
                declared["out"] = plan.dtype
                self._symbolic_compute_ports.add((node.id, "out"))
                self._port_dtypes[node.id] = {port: None if name == "any" else DTYPES[name] for port, name in declared.items()}
                ref = f"node:{node.id}/out"
                produced[ref] = plan.dtype
                produced_is_compute[ref] = True
                continue
            if node.op == ROUTE_BLOCK_OP:
                declared = {}
                for port, producer_ref in node.inputs.items():
                    d = produced[producer_ref]
                    declared[port] = d
                    if produced_is_compute.get(producer_ref, False):
                        self._symbolic_compute_ports.add((node.id, port))
                layer = self.nodes[f"n_{node.id}"]
                branch0 = layer.branches[0]
                dtype_to_name = {v: k for k, v in DTYPES.items()}
                for port, b_key in zip(node.outputs, layer._branch_out_keys):
                    out_torch_dt = branch0._output_dtypes[b_key]
                    out_is_comp = branch0._output_is_compute.get(b_key, False)
                    out_dt_name = plan.dtype if out_is_comp else dtype_to_name[out_torch_dt]
                    declared[port] = out_dt_name
                    if out_is_comp:
                        self._symbolic_compute_ports.add((node.id, port))
                    ref = f"node:{node.id}/{port}"
                    produced[ref] = out_dt_name
                    produced_is_compute[ref] = out_is_comp
                self._port_dtypes[node.id] = {port: None if name == "any" else DTYPES[name] for port, name in declared.items()}
                continue
            if node.op == TTT_BLOCK_OP:
                declared = {}
                for port, producer_ref in node.inputs.items():
                    d = produced[producer_ref]
                    declared[port] = d
                    if produced_is_compute.get(producer_ref, False):
                        self._symbolic_compute_ports.add((node.id, port))
                declared["out"] = plan.dtype
                self._symbolic_compute_ports.add((node.id, "out"))
                self._port_dtypes[node.id] = {port: None if name == "any" else DTYPES[name] for port, name in declared.items()}
                ref = f"node:{node.id}/out"
                produced[ref] = plan.dtype
                produced_is_compute[ref] = True
                continue
            if node.op == FLOW_BLOCK_OP:
                declared = {}
                for port, producer_ref in node.inputs.items():
                    d = produced[producer_ref]
                    declared[port] = d
                    if produced_is_compute.get(producer_ref, False):
                        self._symbolic_compute_ports.add((node.id, port))
                for port in ("z", "log_det"):
                    declared[port] = plan.dtype
                    self._symbolic_compute_ports.add((node.id, port))
                    ref = f"node:{node.id}/{port}"
                    produced[ref] = plan.dtype
                    produced_is_compute[ref] = True
                self._port_dtypes[node.id] = {port: None if name == "any" else DTYPES[name] for port, name in declared.items()}
                continue
            if node.op == GRAD_BLOCK_OP:
                declared = {}
                for port, producer_ref in node.inputs.items():
                    d = produced[producer_ref]
                    declared[port] = d
                    if produced_is_compute.get(producer_ref, False):
                        self._symbolic_compute_ports.add((node.id, port))
                for port in ("out", "grad_x"):
                    declared[port] = plan.dtype
                    self._symbolic_compute_ports.add((node.id, port))
                    ref = f"node:{node.id}/{port}"
                    produced[ref] = plan.dtype
                    produced_is_compute[ref] = True
                self._port_dtypes[node.id] = {port: None if name == "any" else DTYPES[name] for port, name in declared.items()}
                continue
            if node.op == JVP_BLOCK_OP:
                declared = {}
                for port, producer_ref in node.inputs.items():
                    d = produced[producer_ref]
                    declared[port] = d
                    if produced_is_compute.get(producer_ref, False):
                        self._symbolic_compute_ports.add((node.id, port))
                for port in ("out", "dout"):
                    declared[port] = plan.dtype
                    self._symbolic_compute_ports.add((node.id, port))
                    ref = f"node:{node.id}/{port}"
                    produced[ref] = plan.dtype
                    produced_is_compute[ref] = True
                self._port_dtypes[node.id] = {port: None if name == "any" else DTYPES[name] for port, name in declared.items()}
                continue
            spec = plan.registry.by_identity(node.op)
            declared = {}
            for port in (*node.inputs, *node.outputs):
                if spec._variadic_member(spec.variadic, port):
                    raw_d = spec.inputs[0].dtype
                elif spec._variadic_member(spec.variadic_output, port):
                    raw_d = spec.outputs[0].dtype
                else:
                    raw_d = spec._port_dtypes.get(port, "compute")

                if spec.identity == "cast" and port in spec.output_ports:
                    target_dtype = node.args.get("dtype", "compute")
                    declared[port] = plan.dtype if target_dtype == "compute" else target_dtype
                    if target_dtype == "compute":
                        self._symbolic_compute_ports.add((node.id, port))
                elif port in node.inputs and raw_d == "any":
                    producer_ref = node.inputs[port]
                    if produced_is_compute.get(producer_ref, False):
                        self._symbolic_compute_ports.add((node.id, port))
                    declared[port] = spec.port_dtype(port, plan.dtype)
                else:
                    d = spec.port_dtype(port, plan.dtype)
                    declared[port] = d
                    if raw_d == "compute":
                        self._symbolic_compute_ports.add((node.id, port))
            self._port_dtypes[node.id] = {port: None if name == "any" else DTYPES[name] for port, name in declared.items()}
            for port in node.outputs:
                ref = f"node:{node.id}/{port}"
                produced[ref] = plan.dtype if declared[port] == "any" else declared[port]
                produced_is_compute[ref] = (node.id, port) in self._symbolic_compute_ports

        defaults = _collect_loop_defaults(plan)
        self._loop_nodes = MappingProxyType(defaults)
        # Expert copies share a logical path, while nested local IDs may repeat.
        short = {path: name for name, path in _loop_aliases(defaults).items()}
        self._loop_paths = {}
        for node in plan.nodes:
            if node.body is None and node.branches is None:
                continue
            layer = self.nodes[f"n_{node.id}"]
            if node.op == LOOP_OP:
                self._loop_paths[layer] = (node.id, node.id)
                bodies = ((None, layer.body),)
            elif node.op == MOE_BLOCK_OP:
                bodies = tuple((None, exp) for exp in layer.experts)
            elif node.op == TTT_BLOCK_OP:
                bodies = ((None, layer.memory),)
            elif node.op == FLOW_BLOCK_OP:
                bodies = ((None, layer.conditioner),)
            elif node.op in (GRAD_BLOCK_OP, JVP_BLOCK_OP):
                bodies = ((None, layer.fn),)
            else:
                bodies = tuple((f"branches.{idx}", br) for idx, br in enumerate(layer.branches))
            for sub_prefix, body in bodies:
                for module, (suffix, _) in body._loop_paths.items():
                    path = f"{node.id}/{sub_prefix}/{suffix}" if sub_prefix is not None else f"{node.id}/{suffix}"
                    self._loop_paths[module] = (path, short.get(path, path))
        self._has_early_exit = any(m.halt_port is not None and m.halt_mode == "early_exit"
                                   for m in self._loop_paths)

        self._output_dtypes = MappingProxyType(
            {name: DTYPES[produced[entry["ref"]]] for name, entry in plan.outputs.items()})
        self._output_is_compute = {name: produced_is_compute.get(entry["ref"], False) for name, entry in plan.outputs.items()}
        # What an error needs to name a node: its operation and source position,
        # including the loop iterations a config unrolled it from.
        self._node_labels = MappingProxyType(
            {node.id: (self._alias(node.op), *_source_position(node)) for node in plan.nodes})
        self._state_program = self._state_snapshot()
        # Contract shapes with their batch entries pre-parsed; _resolve_shapes
        # turns these into concrete expectations once per distinct batch size.
        self._spec_inputs = {name: _compile_shape(entry["shape"]) for name, entry in plan.inputs.items()}
        self._spec_outputs = {name: _compile_shape(entry["shape"]) for name, entry in plan.outputs.items()}
        self._spec_in = {node.id: {port: _compile_shape(shape) for port, shape in node.input_shapes.items()}
                         for node in plan.nodes}
        self._spec_out = {node.id: {port: _compile_shape(shape) for port, shape in node.output_shapes.items()}
                          for node in plan.nodes}
        self._compiled = _UNCOMPILED
        # Dynamo in PyTorch 2.6 cannot traverse the plan's frozen mappings.
        # Bake its module/port tuples here and bind the live batch while tracing.
        self._trace_program = self._resolve_shapes(None, cache=False)
        self._fast = self._build_fast_program()
        # Input signatures whose calls passed every check, and the watch
        # generation and store contents at which the registered state last
        # matched the build (``None`` forces a full re-check before the next call).
        self._validated = {}
        _watch(self._state_program)
        self._state_seen = _watch_generation
        self._stores = self._record_stores()
        self._single_output = len(plan.outputs) == 1
        self.build_receipt = MappingProxyType(receipt)

    @contextmanager
    def allow_state_mutation(self):
        """Bless external parameter / submodule mutation during PEFT, quantization or adaptation."""
        self._mutation_allowed = True
        try:
            yield self
        finally:
            self.rebind_state()
            self._mutation_allowed = False

    def rebind_state(self):
        """Re-synchronize state snapshot and C-speed stores record after external modifications."""
        for prepared in tuple(self._prepared_dependents):
            prepared.clear_cache()
        self._state_program = self._state_snapshot()
        _watch(self._state_program)
        global _watch_generation
        self._state_seen = _watch_generation
        self._stores = self._record_stores()
        self._fast = self._build_fast_program()
        self._compiled = _UNCOMPILED
        self._trace_program = self._resolve_shapes(None, cache=False)
        self._validated.clear()
        self._preparation_epoch += 1
        self._notify_prepared()

    def _notify_prepared(self):
        for prepared in tuple(self._prepared_dependents):
            prepared._refresh()

    def train(self, mode=True):
        changed = self.training != mode
        super().train(mode)
        if changed and hasattr(self, "_prepared_dependents"):
            self._preparation_epoch += 1
            self._notify_prepared()
        return self

    def prepare(
        self,
        example_inputs=None,
        *,
        backend="generated",
        optimize=False,
        kernels="auto",
        pack=False,
        attention_backend="reference",
        verify="strict",
        max_graphs=4,
        max_graph_bytes=256 * 1024 * 1024,
        clone_outputs=True,
        compile_mode="default",
        regional=True,
        fullgraph=True,
        dynamic=None,
        compile_backend="inductor",
        compile_options=None,
        fallback=True,
        warn_on_fallback=True,
    ):
        """Prepare an optimized, compiled, or CUDA-graph executor sharing these parameters.

        This is the single unified HNDL execution preparation path:

        - ``backend="generated"`` (default): straight-line generated PyTorch executor.
        - ``backend="cuda_graph"``: captured CUDA graph replay (requires eval + no_grad/inference_mode).
        - ``backend="compile"``: direct FX lowering + optional regional block compilation via ``torch.compile``.
        - ``backend="auto"``: selects between generated and CUDA graph replay on eligible inference calls.
        - ``optimize=True`` (or dict of IR pass options): applies training-safe ``ResolvedPlan`` IR
          optimization passes; composes before FX lowering/compilation when ``backend="compile"``.
        - ``kernels="auto"`` (or ``"triton"``, ``"reference"``, a provider name, or ``{op: backend}``):
          configures the unified ``hndl.kernels`` provider dispatch chain.
        - ``verify="strict"`` (default) checks module stores on every call; ``verify="epoch"`` checks
          preparation epoch and registration generation in O(1) time.
        """
        from .prepared import PreparedNetwork
        return PreparedNetwork(
            self,
            example_inputs,
            backend=backend,
            optimize=optimize,
            kernels=kernels,
            pack=pack,
            attention_backend=attention_backend,
            verify=verify,
            max_graphs=max_graphs,
            max_graph_bytes=max_graph_bytes,
            clone_outputs=clone_outputs,
            compile_mode=compile_mode,
            regional=regional,
            fullgraph=fullgraph,
            dynamic=dynamic,
            compile_backend=compile_backend,
            compile_options=compile_options,
            fallback=fallback,
            warn_on_fallback=warn_on_fallback,
        )

    def prepare_for_export(self, example_inputs=None, **options):
        """Return a non-mutating static-export copy lowered for ``torch.export`` / ONNX."""
        from .export import prepare_for_export
        return prepare_for_export(self, example_inputs, **options)

    def export(self, directory, example_inputs, **options):
        """Compile and cache an inference deployment package (AOTInductor)."""
        from .deployment import export
        return export(self, example_inputs, directory, **options)

    def __setattr__(self, name, value):
        if name in ("nodes", "plan") and hasattr(self, name):
            raise TypeError("HNDL architecture is fixed; resolve and build a new plan")
        super().__setattr__(name, value)

    def __delattr__(self, name):
        if name in ("nodes", "plan"):
            raise TypeError("HNDL architecture is fixed; resolve and build a new plan")
        super().__delattr__(name)

    def __deepcopy__(self, memo):
        """Copy every module, parameter and buffer; share the resolved plan.

        ``nn.Module`` has no copy protocol of its own, so the default one
        pickles the instance dictionary, which the plan's frozen mappings
        refuse. Copying the dictionary entry by entry instead preserves the
        module internals exactly --- parameters with their ``requires_grad``
        flags, buffers, submodules, hooks and the training mode --- while the
        architecture records are shared rather than duplicated.
        """
        result = type(self).__new__(type(self))
        memo[id(self)] = result
        for name, value in self.__dict__.items():
            if name in {"_stores", "_prepared_dependents", "_trace_program", "_inference_guard_plan",
                        "_stream_executor", "_stream_axes", "_stream_validated", "_stream_token"}:
                # Guard views and executors must bind to the clone on its first decode.
                continue
            # The architecture lock guards attribute writes; this rebuilds the
            # instance dictionary directly, exactly as unpickling would.
            object.__setattr__(result, name, value if name in SHARED_METADATA
                               else copy.deepcopy(value, memo))
        # Cheap insurance: the clone rebuilds its baked programs against its own
        # modules rather than trusting a structure copied mid-flight, validates
        # its first call afresh, and watches its own modules for registrations.
        object.__setattr__(result, "_compiled", _UNCOMPILED)
        object.__setattr__(result, "_trace_program", result._resolve_shapes(None, cache=False))
        object.__setattr__(result, "_fast", result._build_fast_program())
        object.__setattr__(result, "_validated", {})
        object.__setattr__(result, "_prepared_dependents", weakref.WeakSet())
        object.__setattr__(result, "_stores", result._record_stores())
        _watch(result._state_program)
        return result

    def __copy__(self):
        """A second handle on the same graph: every tensor stays shared."""
        result = type(self).__new__(type(self))
        result.__dict__.update(self.__dict__)
        return result

    def __reduce__(self):
        raise TypeError(
            f"{type(self).__name__} cannot be pickled because its plan holds frozen mappings; "
            "save plan.to_json() next to torch.save(model.state_dict()) and rebuild with "
            "hndl.torch.build(), or use copy.deepcopy() for an in-memory copy")

    def _apply(self, fn, recurse=True):
        for prepared in tuple(self._prepared_dependents):
            prepared.clear_cache()
        aliases = _tied_slots(self) if recurse else ()
        super()._apply(fn, recurse=recurse)
        for store, name, source, key in aliases:
            store[name] = source[key]
        # An empty tensor also tracks device moves and dtype casts for
        # parameterless graphs, which hold no state of their own to follow.
        probe = fn(torch.empty(0, device=self._runtime_device, dtype=self._runtime_dtype))
        self._runtime_device = probe.device
        # ``.double()``, ``.half()`` and ``.to(dtype=...)`` cast floating state
        # only; a probe that came back integral means no compute-dtype change.
        if (probe.is_floating_point() or probe.is_complex()) and self._runtime_dtype != probe.dtype:
            self._runtime_dtype = probe.dtype
            self._trace_program = self._resolve_shapes(None, cache=False)
        # Every validated signature named the old device and dtype. A move is
        # also a natural point to re-check registered state in full, which
        # catches the edits no registration hook reports (see _state_seen).
        self._validated.clear()
        self._validated = {}
        self._state_seen = None
        self._preparation_epoch += 1
        self._notify_prepared()
        return self

    def _effective_dtype(self, dtype, is_compute=True):
        """The dtype a port carries now, after any floating-point cast.

        Ports declared at the plan's compute dtype follow the module through
        ``.double()``, ``.half()`` and ``.to(dtype=...)``, exactly as its
        parameters do. Integer and boolean ports --- token ids, masks --- and
        ports declared ``any`` are untouched, because those casts leave
        non-floating state alone.
        """
        if not is_compute:
            return dtype
        return self._runtime_dtype if dtype is not None and dtype == self._build_dtype else dtype

    # -- errors -------------------------------------------------------------

    def _node_name(self, node_id):
        """``linear 'head'``: the operation and the node, as an error names them."""
        return f"{self._node_labels[node_id][0]} {node_id!r}"

    def _error(self, message, node_id=None, code="E_RUNTIME"):
        if node_id is None:
            return HNDLError(code, message)
        _, line, column, iterations = self._node_labels[node_id]
        return HNDLError(code, message, node=node_id, line=line, column=column, iterations=iterations)

    def _port_error(self, port, value, dtype, batch, problem):
        """An ``E_RUNTIME`` for one port, with the contract beside the tensor."""
        where, spec, node_id = port
        lines = [f"{where}: {problem}"]
        if batch is not None and batch <= 0:
            batch = None  # an empty batch binds no B worth printing
        if isinstance(value, torch.Tensor):
            lines.append(f"  expected {_contract_text(spec, batch)}:{_dtype_text(dtype)} on {self._runtime_device}")
            lines.append(f"  got      {_tensor_text(value)}")
            first = self._input_names[0]
            if (batch is not None and where != f"input {first!r}" and value.ndim == len(spec)
                    and any(type(d) is tuple and d[0] is not None and size != d[0] * batch
                            for d, size in zip(spec, value.shape))):
                lines.append(f"  B={batch} is this call's batch size, read from input {first!r}")
        return self._error("\n".join(lines), node_id)

    def _annotate_failure(self, node_id, error, bound, batch, after_validation):
        """Add HNDL's context to an exception out of one node, as a note.

        The exception itself propagates unchanged --- same type, same message,
        same traceback --- so callers that catch ``RuntimeError`` (or an
        out-of-memory error, to shrink the batch) keep working; the note is
        what the traceback prints after the message. Everything here runs only
        after a failure, and an exception passing out through several graphs
        (a graph used as a node of another) keeps the innermost node's note.
        """
        if isinstance(error, HNDLError) and error.node is not None:
            return  # an HNDL check already named its node
        if any(isinstance(note, str) and note.startswith(_NOTE_PREFIX)
               for note in getattr(error, "__notes__", ())):
            return
        try:
            error.add_note(self._failure_note(node_id, error, bound, batch, after_validation))
        except Exception:  # noqa: BLE001 - a note must never replace the real error
            pass

    def _failure_note(self, node_id, error, bound, batch, after_validation):
        label, line, column, iterations = self._node_labels[node_id]
        position = "".join(f", {key} {value}" for key, value in (("line", line), ("column", column))
                           if value is not None)
        if iterations:
            position += f", {describe_iterations(iterations)}"
        lines = [f"{_NOTE_PREFIX} raised inside node {node_id!r} ({label}{position})"]
        if not self._state_matches():
            # State removed between calls breaks forward rather than reporting
            # itself; say so, because that is the cause the error hides.
            _, listed = self._state_summary()
            lines.append(f"  registered state no longer matches the build: {listed}")
        elif after_validation:
            # The signature was validated earlier, so a node input that now
            # breaks its contract means an upstream module changed its output.
            compiled = self._compiled
            if batch != compiled[0] or self._runtime_dtype is not compiled[1]:
                compiled = self._resolve_shapes(batch)
            entry = next(entry for entry in compiled[3] if entry[5] == node_id)
            for (_, expected, dtype, port), value in zip(entry[1], bound):
                try:
                    self._check(value, expected, dtype, port, batch)
                except HNDLError as mismatch:
                    lines.extend("  " + text for text in mismatch.message.splitlines())
                    lines.append("  (an earlier call with the same input signature passed every check, "
                                 "so an upstream module now produces a different tensor)")
                    break
        effective = self._effective_dtype
        for port, value in zip(self._port_orders[node_id], bound):
            spec = self._spec_in[node_id][port]
            dtype = effective(self._port_dtypes[node_id][port], (node_id, port) in self._symbolic_compute_ports)
            lines.append(f"  input {port!r}: got {_tensor_text(value)}; contract "
                         f"{_contract_text(spec, batch)}:{_dtype_text(dtype)} on {self._runtime_device}")
        if type(error).__module__.startswith(("torch._dynamo", "torch._inductor")):
            lines.append("  the error came from torch.compile compiling or running this node's module; "
                         "run it without torch.compile to see the eager error")
        return "\n".join(lines)

    # -- registered state ---------------------------------------------------

    def _state_snapshot(self):
        """Record what ``named_parameters``/``named_buffers`` see, per module.

        The dotted names those walks produce are a pure function of three
        things: the order ``modules()`` visits, each module's path from the
        root, and the keys each module contributes. Freezing the visited
        modules in one flat tuple --- alongside the child mapping that fixes
        every path --- lets :meth:`_state_matches` re-derive the same answer
        without recursing through ``named_modules`` or building a single string.

        Each row is ``(module, parameter_keys, buffer_keys, children, path,
        node_id)``. ``children`` is the module's ``_modules`` mapping as
        key/value pairs, so a submodule swapped out under an unchanged key is
        still a change. The key tuples are filtered exactly as PyTorch filters
        them: ``None`` slots are skipped, and a tensor already seen earlier in
        the walk is skipped, with parameters and buffers de-duplicated
        independently. ``path`` and ``node_id`` are only read to word errors.
        """
        owners = {}
        for key, layer in self.nodes._modules.items():
            for module in layer.modules():
                owners.setdefault(id(module), key.removeprefix("n_"))
        program, seen_parameters, seen_buffers = [], set(), set()
        for path, module in self.named_modules():
            keys = []
            versions = {}
            for store, seen in ((module._parameters, seen_parameters),
                                (module._buffers, seen_buffers)):
                contributed = []
                for key, value in store.items():
                    if value is None or id(value) in seen:
                        continue
                    seen.add(id(value))
                    contributed.append(key)
                    if getattr(value, "_version", None) is not None:
                        versions[key] = value._version
                keys.append(tuple(contributed))
            program.append((module, keys[0], keys[1], tuple(module._modules.items()),
                            path, owners.get(id(module)), versions))
        return tuple(program)

    def _state_matches(self):
        """Whether every module still registers exactly what it did at build.

        Replays the build-time walk against the flat program instead of
        recursing through the module tree again. Pinning every module's child
        mapping keeps the two trees identical --- nothing can be grafted in
        unseen --- so comparing each module's contributed keys answers exactly
        what comparing the dotted name tuples used to answer. ``set.add``
        returns None, so its clause always passes and only records the tensor.
        """
        seen_parameters, seen_buffers = set(), set()
        for module, parameters, buffers, children, _, _, versions in self._state_program:
            if (tuple(module._modules.items()) != children
                    or tuple([key for key, value in module._parameters.items()
                              if value is not None and id(value) not in seen_parameters
                              and not seen_parameters.add(id(value))]) != parameters
                    or tuple([key for key, value in module._buffers.items()
                              if value is not None and id(value) not in seen_buffers
                              and not seen_buffers.add(id(value))]) != buffers):
                return False
            if _compiling_simulated and any(
                getattr(module._parameters.get(k), "_version", None) != v
                for k, v in versions.items() if k in module._parameters
            ):
                return False
        return True

    def _record_stores(self):
        """What each call compares to catch the registered-state edits no hook reports.

        Returns ``(same, copies, views, shape)``, taken whenever the
        registered state has just been found to match the build. ``same``
        holds every module's ``_modules`` and every ``_parameters`` or
        ``_buffers`` that is empty, and ``copies`` a copy of each, so
        ``same == copies`` catches a submodule added, removed, set to ``None``
        or replaced, and any entry added to an empty dictionary, in C at about
        10-15 ns per dictionary.

        The non-empty ``_parameters`` and ``_buffers`` are compared by
        ``shape`` instead: the length of each (``views`` holds their values)
        followed by whether each value is ``None``. That catches an entry
        removed, added or set to ``None`` without ever touching a tensor.
        Copies of these dictionaries would hold their tensors alive, and
        comparing them would run an elementwise ``==`` whenever a tensor had
        been swapped in under the same name, as ``torch.func.functional_call``
        does on every call. A swapped tensor is deliberately not a change: it
        registers no new name and runs on the unchecked path, as a parameter
        updated in place does. Neither is a name removed and another added in
        the same dictionary, a reordered dictionary, or a whole dictionary
        replaced (``module._parameters = {...}``): the record watches the
        dictionaries themselves.
        """
        modules = [row[0] for row in self._state_program]
        tensor_stores = [store for module in modules for store in (module._parameters, module._buffers)]
        same = tuple([module._modules for module in modules] + [store for store in tensor_stores if not store])
        views = tuple([store.values() for store in tensor_stores if store])
        store_lens = tuple(map(len, views))
        tensor_ids = tuple(map(id, _chain(views)))
        shape = [*store_lens, *map(_is, _chain(views), _NONES),
                 *[(t.dtype, t.device) if t is not None else None for t in _chain(views)]]
        return same, tuple(map(dict, same)), views, store_lens, tensor_ids, shape

    def _state_checked(self, generation):
        """Record that the registered state matched the build at ``generation``."""
        self._state_seen = generation
        self._stores = self._record_stores()

    def _state_changes(self):
        """What differs from the build-time walk, as ``(node_id, text)`` pairs."""
        changes = []
        seen = {"parameter": set(), "buffer": set()}
        for module, parameters, buffers, children, path, node_id, versions in self._state_program:
            prefix = f"{path}." if path else ""
            if _compiling_simulated:
                for k, v in versions.items():
                    val = module._parameters.get(k)
                    if val is not None and getattr(val, "_version", None) != v:
                        changes.append((node_id, f"parameter '{prefix}{k}' was modified"))
            for kind, store, recorded in (("parameter", module._parameters, parameters),
                                          ("buffer", module._buffers, buffers)):
                ids, current = seen[kind], []
                for key, value in store.items():
                    if value is not None and id(value) not in ids:
                        ids.add(id(value))
                        current.append(key)
                if tuple(current) == recorded:
                    continue
                for key in recorded:
                    if key not in current:
                        how = ("removed" if key not in store else "set to None" if store[key] is None
                               else "re-registered as an alias of an earlier tensor")
                        changes.append((node_id, f"{kind} '{prefix}{key}' was {how}"))
                changes.extend((node_id, f"{kind} '{prefix}{key}' was added")
                               for key in current if key not in recorded)
                if set(current) == set(recorded):
                    changes.append((node_id, f"the {kind}s of '{path}' were re-registered in a different order"))
            now, before = module._modules, dict(children)
            if tuple(now.items()) == children:
                continue
            for key, child in before.items():
                if key not in now:
                    changes.append((node_id, f"submodule '{prefix}{key}' was removed"))
                elif now[key] is not child:
                    how = (f"filled in with {_module_kind(now[key])} (it was None at build)" if child is None
                           else f"replaced ({_module_kind(child)} -> {_module_kind(now[key])})")
                    changes.append((node_id, f"submodule '{prefix}{key}' was {how}"))
            changes.extend((node_id, f"submodule '{prefix}{key}' was added ({_module_kind(child)})")
                           for key, child in now.items() if key not in before)
            if set(now) == set(before) and all(now[key] is child for key, child in before.items()):
                changes.append((node_id, f"the submodules of '{path}' were re-registered in a different order"))
        return changes

    def _state_summary(self):
        """The first node whose registered state changed, and every change, as text."""
        changes = self._state_changes() or [(None, "the module tree differs from the one recorded at build")]
        node_id = next((owner for owner, _ in changes if owner is not None), None)
        listed = "; ".join(text for _, text in changes[:6])
        if len(changes) > 6:
            listed += f"; and {len(changes) - 6} more"
        return node_id, listed

    def _state_error(self, when):
        """``E_RUNTIME`` naming the node whose registered state changed, and how."""
        node_id, listed = self._state_summary()
        subject = self._node_name(node_id) if node_id is not None else "the network"
        phrase = "changed during forward" if when == "forward" else "no longer matches the build"
        lines = [f"registered state of {subject} {phrase}: {listed}"]
        lines.append("  HNDL fixes every parameter, buffer and submodule when it builds a plan, so state "
                     "added or removed later is not trained, seeded or saved as the plan describes; "
                     "create it in __init__, or resolve and build a new plan to change the architecture")
        return self._error("\n".join(lines), node_id)

    def _verify_state(self, when):
        if not self._state_matches():
            raise self._state_error(when)

    # -- the checked program ------------------------------------------------

    @staticmethod
    def _resolve(spec, batch):
        """A compiled shape as concrete sizes, or the entry that is not a batch axis.

        A port a batch-axis join or split produced carries ``"k*B"``, which
        means ``k`` times this call's batch, not the batch itself. An entry that
        is symbolic but not a batch dimension comes back as the original string,
        which :meth:`_check` reports from the port that actually carries it ---
        keeping that a runtime error rather than promoting it to build time.
        """
        resolved = []
        for dimension in spec:
            if type(dimension) is tuple:
                multiple, text = dimension
                if multiple is None:
                    return text
                resolved.append(None if batch is None else multiple * batch)
            else:
                resolved.append(dimension)
        return tuple(resolved)

    def _resolve_shapes(self, batch, cache=True):
        """Bind every port's expected shape and dtype to this batch, once.

        The whole program is published as a single tuple, so a caller on
        another thread reads either the entire previous program or the entire
        new one --- never a half-rebuilt mixture of the two.
        """
        resolve, effective = self._resolve, self._effective_dtype
        expected_in = {node: {p: resolve(s, batch) for p, s in ports.items()}
                       for node, ports in self._spec_in.items()}
        expected_out = {node: {p: resolve(s, batch) for p, s in ports.items()}
                        for node, ports in self._spec_out.items()}
        effdt = {node: {p: effective(d, (node, p) in self._symbolic_compute_ports) for p, d in ports.items()}
                 for node, ports in self._port_dtypes.items()}
        compiled = (
            batch, self._runtime_dtype,
            tuple((name, f"input:{name}", resolve(self._spec_inputs[name], batch),
                   effective(self._input_dtypes[name], self.plan.inputs[name]["dtype"] in COMPUTE_DTYPES),
                   (f"input {name!r}", self._spec_inputs[name], None))
                  for name in self._input_names),
            self._build_program(expected_in, expected_out, effdt),
            tuple((name, entry["ref"], resolve(self._spec_outputs[name], batch),
                   effective(self._output_dtypes[name], self._output_is_compute.get(name, False)),
                   (f"output {name!r}", self._spec_outputs[name], None))
                  for name, entry in self.plan.outputs.items()))
        if cache:
            self._compiled = compiled
        return compiled

    def _build_program(self, expected_in, expected_out, effdt):
        """Bake the per-call constants --- labels, module handles, port sets --- into tuples."""
        program = []
        for node in self.plan.nodes:
            name = self._node_name(node.id)
            program.append((
                self.nodes[f"n_{node.id}"],
                tuple((node.inputs[port], expected_in[node.id][port], effdt[node.id][port],
                       (f"{name} input {port!r} (from {node.inputs[port]})",
                        self._spec_in[node.id][port], node.id))
                      for port in self._port_orders[node.id]),
                tuple((f"node:{node.id}/{port}", expected_out[node.id][port], effdt[node.id][port],
                       (f"{name} output {port!r}", self._spec_out[node.id][port], node.id))
                      for port in node.outputs),
                node.outputs, frozenset(node.outputs), node.id))
        return tuple(program)

    def _build_fast_program(self):
        """The unchecked loop: every tensor lives in a numbered slot.

        External inputs take the first slots in declaration order and every
        node output the next free one, recycling intermediate slots when their
        last consumer finishes.
        """
        output_refs = {entry["ref"] for entry in self.plan.outputs.values()}
        last_consumer = {}
        for i, node in enumerate(self.plan.nodes):
            for in_ref in node.inputs.values():
                last_consumer[in_ref] = i
        for ref in output_refs:
            last_consumer[ref] = len(self.plan.nodes)

        slots = {f"input:{name}": index for index, name in enumerate(self._input_names)}
        num_inputs = len(self._input_names)
        free_slots = []
        free_set = set()
        next_slot = num_inputs

        program = []
        for i, node in enumerate(self.plan.nodes):
            ins = tuple(slots[node.inputs[port]] for port in self._port_orders[node.id])
            outs = []
            for port in node.outputs:
                ref = f"node:{node.id}/{port}"
                if free_slots:
                    slot = heapq.heappop(free_slots)
                    free_set.remove(slot)
                else:
                    slot = next_slot
                    next_slot += 1
                slots[ref] = slot
                outs.append(slot)

            to_clear = []
            # After outputs are allocated, recycle dead inputs
            for in_ref in node.inputs.values():
                if not in_ref.startswith("input:") and last_consumer.get(in_ref) == i:
                    dead_slot = slots[in_ref]
                    if dead_slot not in free_set:
                        heapq.heappush(free_slots, dead_slot)
                        free_set.add(dead_slot)
                        to_clear.append(dead_slot)

            # Also recycle any outputs that have no consumers and are not graph outputs
            for port in node.outputs:
                ref = f"node:{node.id}/{port}"
                if ref not in last_consumer:
                    dead_slot = slots[ref]
                    if dead_slot not in free_set:
                        heapq.heappush(free_slots, dead_slot)
                        free_set.add(dead_slot)
                        to_clear.append(dead_slot)

            fast_ins = ins[0] if len(ins) == 1 else operator.itemgetter(*ins) if len(ins) > 1 else None
            program.append((
                self.nodes[f"n_{node.id}"],
                fast_ins,
                outs[0] if len(outs) == 1 else None,
                (ins, tuple(outs), node.outputs, frozenset(node.outputs), node.id),
                tuple(to_clear),
            ))

        max_slot = max(slots.values()) if slots else num_inputs - 1
        total_slots = max(max_slot + 1, num_inputs)
        padding = (None,) * (total_slots - num_inputs)
        outputs = tuple((name, slots[entry["ref"]]) for name, entry in self.plan.outputs.items())
        return padding, tuple(program), outputs

    def _check(self, value, expected, dtype, port, batch):
        if not isinstance(value, torch.Tensor):
            raise self._port_error(port, value, dtype, batch, f"expected a tensor, got {type(value).__name__}")
        if type(expected) is str:
            raise self._port_error(port, value, dtype, batch,
                                   f"contract entry {expected!r} is not a batch dimension")
        if value.shape != expected or value.ndim == 0 or value.shape[0] <= 0:
            if value.ndim == 0:
                problem = f"expected shape {_contract_text(port[1], batch)}, got a 0-dimensional tensor"
            elif value.shape[0] <= 0 and value.ndim == len(expected):
                problem = f"batch size must be positive, got shape {_shape_text(tuple(value.shape))}"
            else:
                problem = (f"expected shape {_contract_text(port[1], batch)}, "
                           f"got {_shape_text(tuple(value.shape))}")
            raise self._port_error(port, value, dtype, batch, problem)
        if dtype is not None and value.dtype != dtype:
            raise self._port_error(port, value, dtype, batch,
                                   f"expected dtype {_dtype_text(dtype)}, got {_dtype_text(value.dtype)}")
        if value.device != self._runtime_device:
            raise self._port_error(port, value, dtype, batch,
                                   f"expected device {self._runtime_device}, got {value.device}")

    def _check_traced(self, value, expected, dtype, port, batch):
        # Static predicates become Dynamo guards. Symbolic batch constraints
        # remain traceable without formatting SymInts in an exception.
        expected = self._resolve(port[1], batch)
        label = "E_RUNTIME: " + port[0]
        torch._assert(isinstance(value, torch.Tensor), label + " expected a tensor")
        torch._assert(value.ndim > 0 and value.shape == expected, label + " shape mismatch")
        torch._assert(value.shape[0] > 0, label + " expected a positive batch size")
        torch._assert(dtype is None or value.dtype == dtype, label + " dtype mismatch")
        torch._assert(value.device == self._runtime_device, label + " device mismatch")

    def _split_result(self, result, out_ports, out_set, node_id):
        """A module's return value as one value per declared output port."""
        if isinstance(result, dict) and set(result) == out_set:
            return tuple(result[port] for port in out_ports)
        if isinstance(result, (tuple, list)) and len(result) == len(out_ports):
            return tuple(result)
        if len(out_ports) == 1:
            return (result,)
        if isinstance(result, dict):
            got = f"a dict with keys {tuple(result)}"
        elif isinstance(result, (tuple, list)):
            got = f"a {type(result).__name__} of {len(result)} values"
        else:
            got = f"one {type(result).__name__}"
        raise self._error(f"{self._node_name(node_id)} returned {got}; expected output ports {out_ports}, "
                          "as a tuple or list in that order or a dict with exactly those keys", node_id)

    def _run_checked(self, inputs, compiling, cache=None):
        """One call with every port checked before and after its node."""
        if type(inputs) is not tuple:
            inputs = tuple(inputs[n] for n in self._input_names)
        leading = inputs[0]
        batch = leading.shape[0] if isinstance(leading, torch.Tensor) and leading.ndim else None
        # The resolved expectations depend on the batch and on the dtype casts
        # ``_apply`` records; the device is read live by ``_check`` instead, so
        # ``.to(device)`` needs no invalidation.
        if compiling and not _compiling_simulated:
            compiled = self._trace_program
            check = self._check_traced
        else:
            compiled = self._compiled
            if batch != compiled[0] or self._runtime_dtype is not compiled[1]:
                compiled = self._resolve_shapes(batch, cache=not compiling)
            check = self._check
        _, _, input_program, node_program, output_program = compiled
        values = {}
        for (name, key, expected, dtype, port), value in zip(input_program, inputs):
            check(value, expected, dtype, port, batch)
            values[key] = value
        for module, ins, outs, out_ports, out_set, node_id in node_program:
            bound = []
            for ref, expected, dtype, port in ins:
                value = values[ref]
                check(value, expected, dtype, port, batch)
                bound.append(value)
            if cache is not None and getattr(module, "_supports_inference_cache", False):
                result = module(*bound, cache=cache, node_id=node_id)
            elif self.training and node_id in self.checkpoint_nodes and torch.is_grad_enabled():
                result = _checkpoint_node(module, *bound)
            elif compiling:
                result = module(*bound)
            else:
                try:
                    result = module(*bound)
                except Exception as error:
                    self._annotate_failure(node_id, error, bound, batch, after_validation=False)
                    raise
            for (key, expected, dtype, port), value in zip(
                    outs, self._split_result(result, out_ports, out_set, node_id)):
                check(value, expected, dtype, port, batch)
                values[key] = value
        outputs = {} if compiling else OutputDict()
        for name, ref, expected, dtype, port in output_program:
            value = values[ref]
            check(value, expected, dtype, port, batch)
            outputs[name] = value
        return outputs

    def _signature(self, inputs):
        """What a validated call is keyed on, or ``None`` for a non-tensor input."""
        if type(inputs) is not tuple:
            inputs = tuple(inputs[n] for n in self._input_names)
        if len(inputs) == 1:
            v = inputs[0]
            if not isinstance(v, torch.Tensor):
                return None
            return (self.training, _autocast_enabled(), v.shape, v.dtype, v.device)
        key = [self.training, _autocast_enabled()]
        for v in inputs:
            if not isinstance(v, torch.Tensor):
                return None
            key += (v.shape, v.dtype, v.device)
        return tuple(key)

    def _validate(self, inputs, signature, generation, stores_changed=False, cache=None):
        """The first call for a signature: check everything, then remember it."""
        if stores_changed or generation != self._state_seen:
            # A parameter, buffer or submodule was registered, removed or
            # replaced on a module of this graph since the last check: confirm
            # the state still matches the build, and forget every validated
            # signature, because a parameter replaced under the same name can
            # change any shape. The stores are recorded once, after the call.
            self._verify_state("build")
            self._validated = {}
            self._state_seen = generation
        outputs = self._run_checked(inputs, compiling=False, cache=cache)
        generation = _watch_generation
        self._verify_state("forward")
        self._state_checked(generation)
        validated = self._validated
        if len(validated) >= _MAX_SIGNATURES:
            validated.clear()
        if cache is None:
            validated[signature] = True
        return outputs

    def _stores_changed(self):
        """Check the watched stores without retaining replacement tensors."""
        same, copies, views, store_lens, tensor_ids, shape = self._stores
        try:
            if same != copies or tuple(map(len, views)) != store_lens:
                return True
            if tuple(map(id, _chain(views))) != tensor_ids:
                dtypes_devices = [(x.dtype, x.device) if x is not None else None for x in _chain(views)]
                return [*store_lens, *map(_is, _chain(views), _NONES), *dtypes_devices] != shape
            return False
        except Exception:  # A user module's __eq__ may raise.
            return True

    def _execute(self, inputs, single=False, cache=None):
        if type(inputs) is not tuple:
            inputs = tuple(inputs[n] for n in self._input_names)
        if cache is None and _in_functional_eval():
            padding, program, output_slots = self._fast
            values = [*inputs, *padding]
            for module, ins, out, node, to_clear in program:
                result = (module(values[ins]) if type(ins) is int
                          else module(*ins(values)) if ins is not None
                          else module())
                if out is not None and isinstance(result, torch.Tensor):
                    values[out] = result
                else:
                    _, outs, out_ports, out_set, node_id = node
                    for slot, value in zip(outs, self._split_result(result, out_ports, out_set, node_id)):
                        values[slot] = value
                for slot in to_clear:
                    values[slot] = None
            if single:
                return values[output_slots[0][1]]
            return OutputDict((name, values[slot]) for name, slot in output_slots)
        if cache is not None:
            from .streaming import execute
            return execute(self, inputs, cache, single=single)
        if _is_compiling():
            # Traced once per guard set, so the full checks cost nothing per
            # call there and dynamo turns them into guards.
            self._verify_state("build")
            outputs = self._run_checked(inputs, compiling=True, cache=cache)
            self._verify_state("forward")
            if single:
                return next(iter(outputs.values()))
            return outputs
        generation = _watch_generation
        signature = self._signature(inputs)
        # _record_stores, compared: submodules and empty stores by identity,
        # the other stores by length and which values are None.
        changed = self._stores_changed()
        if changed or generation != self._state_seen or signature not in self._validated:
            outputs = self._validate(inputs, signature, generation, changed)
            if single:
                return next(iter(outputs.values()))
            return outputs
        padding, program, output_slots = self._fast
        values = [*inputs, *padding]
        try:
            for module, ins, out, node, to_clear in program:
                node_id = node[4]
                if self.training and node_id in self.checkpoint_nodes and torch.is_grad_enabled():
                    args = (values[ins],) if type(ins) is int else ins(values) if ins is not None else ()
                    result = _checkpoint_node(module, *args)
                else:
                    result = (module(values[ins]) if type(ins) is int
                              else module(*ins(values)) if ins is not None
                              else module())
                if out is not None and type(result) is _Tensor:
                    values[out] = result
                else:
                    _, outs, out_ports, out_set, node_id = node
                    for slot, value in zip(outs, self._split_result(result, out_ports, out_set, node_id)):
                        values[slot] = value
                for slot in to_clear:
                    values[slot] = None
        except Exception as error:
            ins, _, _, _, node_id = node
            leading = values[0]
            self._annotate_failure(node_id, error, [values[slot] for slot in ins],
                                   leading.shape[0] if leading.ndim else None, after_validation=True)
            raise
        if _watch_generation != generation:
            # Something registered state while this call ran --- perhaps one
            # of its own modules. Check it now, as the first call would have.
            generation = _watch_generation
            self._verify_state("forward")
            self._state_checked(generation)
        if single:
            return values[output_slots[0][1]]
        return OutputDict((name, values[slot]) for name, slot in output_slots)

    def _resolve_loop_steps(self, loop_steps) -> dict[str, int]:
        try:
            return _resolve_loop_steps(self._loop_nodes, loop_steps)
        except ValueError as exc:
            raise HNDLError("E_ARGUMENT", str(exc)) from exc

    def _loop_runtime(self, resolved_steps, trace):
        return {"steps": resolved_steps, "trace": trace, "paths": self._loop_paths}

    def _active_loop_steps_key(self) -> tuple[tuple[str, int], ...]:
        if not self._loop_nodes:
            return ()
        rt = _get_loop_runtime()
        steps = rt["steps"] if rt is not None else self._loop_nodes
        return tuple((nid, steps.get(nid, default)) for nid, default in sorted(self._loop_nodes.items()))

    def _bind_cache_port(self, args, named, cache):
        if isinstance(cache, InferenceCache):
            if "cache" in self._input_names[len(args):]:
                raise HNDLError("E_BINDING", "supply the 'cache' tensor positionally when also passing a decoding session")
            return cache
        named["cache"] = cache
        return None

    def _bind(self, args, kwargs):
        """Bind runtime tensors to the declared external inputs, in order."""
        names = self._input_names
        if not kwargs and len(args) == len(names):
            return args if type(args) is tuple else tuple(args)
        if not args and kwargs.keys() == self._input_set:
            return tuple(kwargs[n] for n in names)
        expected = "Expected exactly the external tensor inputs " + ", ".join(repr(n) for n in names)
        if len(args) > len(names):
            raise HNDLError("E_BINDING", expected)
        bound = dict(zip(names, args))
        for name, value in kwargs.items():
            if name in bound:
                raise HNDLError("E_BINDING", f"Input {name!r} was supplied twice")
            bound[name] = value
        if set(bound) != set(names):
            raise HNDLError("E_BINDING", expected)
        return tuple(bound[n] for n in names)

    def forward(
        self,
        *inputs: torch.Tensor,
        cache: InferenceCache | None = None,
        loop_steps: int | Mapping[str, int] | None = None,
        loop_trace: dict[str, Any] | None = None,
        **named: torch.Tensor,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        if cache is not None and "cache" in self._input_set:
            cache = self._bind_cache_port(inputs, named, cache)
        if loop_steps is not None and isinstance(loop_steps, torch.Tensor) and "loop_steps" in self._input_set:
            named["loop_steps"] = loop_steps
            loop_steps = None
        if loop_trace is not None and isinstance(loop_trace, torch.Tensor) and "loop_trace" in self._input_set:
            named["loop_trace"] = loop_trace
            loop_trace = None
        if loop_trace is not None and not isinstance(loop_trace, dict):
            raise HNDLError("E_ARGUMENT", f"loop_trace must be a dict, got {type(loop_trace).__name__}")
        single = bool(inputs and not named and self._single_output)
        bound = self._bind(inputs, named)
        if loop_steps is not None or loop_trace is not None:
            resolved_steps = self._resolve_loop_steps(loop_steps)
            token = _push_loop_runtime(self._loop_runtime(resolved_steps, loop_trace))
            try:
                return self._execute(bound, single=single, cache=cache)
            finally:
                _pop_loop_runtime(token)
        return self._execute(bound, single=single, cache=cache)

    def named_parameter_roles(self):
        """Yield each parameter once under its named_parameters() path and semantic role."""
        roles = parameter_roles(self)
        by_id = {}
        for name, param in self.named_parameters(remove_duplicate=False):
            role = roles[name]
            # A tied output projection can also be an embedding. Preserve the
            # more specific role whichever alias was registered first.
            if param not in by_id:
                by_id[param] = (name, role)
            elif by_id[param][1] in ("bias", "projection_weight") and role not in ("bias", "projection_weight"):
                by_id[param] = (by_id[param][0], role)
        for param, (name, role) in by_id.items():
            yield name, param, role

    @torch.no_grad()
    def initialize_weights(self, *, weight=None, bias=None, seed=None,
                           respect_overrides=True, preserve_pretrained=True):
        """Initialize projection weights and biases in place. Omitted roles keep their values.

        Constructor-specific state, embeddings and normalization parameters retain
        their values. Explicit node overrides and checkpoint trunks are protected
        by default, including aliases and nodes inside registered subgraphs.
        """
        policy = normalize_initialization({role: value for role, value in
                                           (("projection_weight", weight), ("bias", bias))
                                           if value is not None})["overrides"]
        protected = set()
        for module in self.modules():
            if preserve_pretrained and _pretrained_module(module):
                protected.update(module.parameters())
            if respect_overrides and isinstance(module, GraphModule):
                for node in module.plan.nodes:
                    layer = module[node.id]
                    protected.update(layer.get_parameter(path) for path in node.initialization["overrides"])

        # Stage the values: a scheme or backend error must leave every live
        # parameter (and its optimizer references and packed storage) intact.
        assignments = {}
        with _initialization_rng(self._runtime_device, seed):
            for name, param, role in self.named_parameter_roles():
                if role in policy and param not in protected:
                    value = torch.empty_like(param)
                    _apply_initializer(value, policy[role], name, None)
                    assignments[param] = value
        _check_initialization_storage(self, assignments)
        for param, value in assignments.items():
            param.copy_(value)

    def param_groups(self, weight_decay: float = 0.01) -> list[dict[str, Any]]:
        """Partition model parameters into weight-decay and no-decay groups."""
        all_params = list(self.parameters())
        if not all_params:
            return []

        no_decay_node_ops = {
            "rms_norm", "layer_norm", "group_norm", "batch_norm", "instance_norm",
            "adaptive_norm", "adaln_zero", "grn", "l2_norm", "dy_tanh",
            "embedding", "pos_embed", "cls_token", "learned_scale",
        }
        no_decay_param_names = {
            "bias", "A_log", "dt_bias", "D", "alpha", "learned_scale", "gamma", "beta",
        }

        decay_params: list[torch.nn.Parameter] = []
        no_decay_params: list[torch.nn.Parameter] = []

        all_plan_nodes = {}

        def _index_nodes(p):
            for n in p.nodes:
                alias = p._operation_name(n.op) if hasattr(p, "_operation_name") else n.op.split("@")[0]
                all_plan_nodes.setdefault(n.id, alias)
                if n.body is not None:
                    _index_nodes(n.body)
                if n.branches is not None:
                    for b in n.branches:
                        _index_nodes(b)

        _index_nodes(self.plan)

        seen = set()
        for name, param in self.named_parameters():
            if id(param) in seen:
                continue
            seen.add(id(param))

            if param.ndim < 2:
                no_decay_params.append(param)
                continue

            base_name = name.split(".")[-1]
            if base_name in no_decay_param_names or base_name.endswith("bias"):
                no_decay_params.append(param)
                continue

            is_no_decay_node = False
            parts = name.split(".")
            for part in parts:
                if part.startswith("n_"):
                    nid = part[2:]
                    if all_plan_nodes.get(nid) in no_decay_node_ops:
                        is_no_decay_node = True
                        break

            if is_no_decay_node:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        groups = []
        if decay_params:
            groups.append({"params": decay_params, "weight_decay": float(weight_decay)})
        if no_decay_params:
            groups.append({"params": no_decay_params, "weight_decay": 0.0})
        return groups

    def __getitem__(self, key: str | int | slice) -> nn.Module:
        if isinstance(key, str):
            try:
                return self.nodes[f"n_{key}"]
            except KeyError:
                for n in self.plan.nodes:
                    if n.source and n.source.get("binding") == key:
                        return self.nodes[f"n_{n.id}"]
                available = [n.id for n in self.plan.nodes]
                for n in self.plan.nodes:
                    if n.source and n.source.get("binding"):
                        available.append(n.source["binding"])
                import difflib

                matches = difflib.get_close_matches(key, available, n=1)
                suggestion = f". Did you mean {matches[0]!r}?" if matches else ""
                raise KeyError(f"{key}{suggestion}") from None
        if not self._chain:
            raise TypeError("Branched graphs support node-name lookup only")
        layers = tuple(self.nodes.values())
        if isinstance(key, slice):
            if key.step is not None and key.step != 1:
                raise ValueError(f"GraphModule slice step must be 1; got {key.step}")
            selected = tuple(self.plan.nodes)[key]
            return nn.Sequential(OrderedDict((f"n_{n.id}", self.nodes[f"n_{n.id}"]) for n in selected))
        if type(key) is int:
            return layers[key]
        raise TypeError("Layer index must be an integer, slice, or node name")

    def __len__(self) -> int:
        if not self._chain:
            raise TypeError("Branched graphs support node-name lookup only")
        return len(self.plan.nodes)

    def __iter__(self):
        if not self._chain:
            raise TypeError("Branched graphs support node-name lookup only")
        return iter(self.nodes.values())

    def _alias(self, op: str) -> str:
        if op == LOOP_OP:
            return "loop"
        if op == MOE_BLOCK_OP:
            return "moe_block"
        if op == ROUTE_BLOCK_OP:
            return "route_block"
        if op == TTT_BLOCK_OP:
            return "ttt_block"
        if op == FLOW_BLOCK_OP:
            return "flow_block"
        if op == GRAD_BLOCK_OP:
            return "grad_block"
        if op == JVP_BLOCK_OP:
            return "jvp_block"
        registry = self.plan.registry
        try:
            return registry.by_identity(op).alias if registry is not None else op.split("@")[0]
        except HNDLError:
            return op.split("@")[0]

    def __repr__(self) -> str:
        lines = [contract_header(self.plan, type(self).__name__)]
        rows = [("index", "name", "operation", "input shape", "output shape")
                if self._chain else ("name", "operation", "input shapes", "output shapes")]
        for i, node in enumerate(self.plan.nodes):
            operation = self._alias(node.op)
            if self._chain:
                rows.append((str(i), node.id, operation,
                             _shape_text(next(iter(node.input_shapes.values()))),
                             _shape_text(next(iter(node.output_shapes.values())))))
            else:
                inputs = ", ".join(f"{p}={node.inputs[p]}:{_shape_text(s)}" for p, s in node.input_shapes.items())
                outputs = ", ".join(f"{p}={_shape_text(s)}" for p, s in node.output_shapes.items())
                rows.append((node.id, operation, inputs, outputs))
        widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
        lines.extend("  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip()
                     for row in rows)
        return "\n".join(lines)


class Network(GraphModule):
    """Tensor facade over the graph: one tensor out, or a dict of named outputs."""

    def forward(
        self,
        *inputs: torch.Tensor,
        cache: InferenceCache | None = None,
        loop_steps: int | Mapping[str, int] | None = None,
        loop_trace: dict[str, Any] | None = None,
        **named: torch.Tensor,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        if cache is not None and "cache" in self._input_set:
            cache = self._bind_cache_port(inputs, named, cache)
        if loop_steps is not None and isinstance(loop_steps, torch.Tensor) and "loop_steps" in self._input_set:
            named["loop_steps"] = loop_steps
            loop_steps = None
        if loop_trace is not None and isinstance(loop_trace, torch.Tensor) and "loop_trace" in self._input_set:
            named["loop_trace"] = loop_trace
            loop_trace = None
        if loop_trace is not None and not isinstance(loop_trace, dict):
            raise HNDLError("E_ARGUMENT", f"loop_trace must be a dict, got {type(loop_trace).__name__}")
        bound = self._bind(inputs, named)
        if loop_steps is not None or loop_trace is not None:
            resolved_steps = self._resolve_loop_steps(loop_steps)
            token = _push_loop_runtime(self._loop_runtime(resolved_steps, loop_trace))
            try:
                return self._execute(bound, single=self._single_output, cache=cache)
            finally:
                _pop_loop_runtime(token)
        return self._execute(bound, single=self._single_output, cache=cache)


@contextmanager
def _initialization_rng(device, seed):
    if seed is None:
        yield
        return
    if type(seed) is not int:
        raise HNDLError("E_SCHEMA", "initialization_seed must be an integer or None")
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        # torch.manual_seed seeds every CUDA device; only touch this scope.
        torch.random.default_generator.manual_seed(seed)
        if devices:
            torch.cuda.default_generators[device.index].manual_seed(seed)
        yield


def _symbol_values(spec, node):
    """Resolved values of the shape symbols a module constructor requests."""
    values = {}
    shapes = {**node.input_shapes, **node.output_shapes}
    from .operator import ELLIPSIS, Sym
    for port in (*spec.inputs, *spec.outputs):
        if port.pattern is None or port.name not in shapes:
            continue
        shape = shapes[port.name]
        pattern = port.pattern
        if ELLIPSIS in pattern:
            index = pattern.index(ELLIPSIS)
            middle = len(shape) - (len(pattern) - 1)
            pattern = pattern[:index] + (None,) * middle + pattern[index + 1:]
        for axis, dimension in enumerate(pattern):
            if isinstance(dimension, Sym) and dimension.name not in values:
                values[dimension.name] = shape[axis] // dimension.scale
    return values


def construct(spec, node, device, dtype, initialization_seed=None, *, _inherit_seed_mode=False):
    """Instantiate one operator's module from concrete plan arguments."""
    # A resolved node omits arguments added after release that hold their
    # default (``Arg(since=...)``); the module still receives every argument.
    kwargs = {name: arg.default for name, arg in spec.args.items() if arg.since is not None}
    kwargs.update(node.args)
    if spec.init_symbols:
        symbols = _symbol_values(spec, node)
        for name in spec.init_symbols:
            kwargs[name] = symbols[name]
    for name in spec.init_shapes:
        kwargs[name] = {port: tuple(shape) for port, shape in getattr(node, name).items()}
    device_obj = device if isinstance(device, torch.device) else torch.device(device)
    prev_dtype = torch.get_default_dtype()
    set_default = (
        initialization_seed is None
        and not _inherit_seed_mode
        and dtype is not None
        and hasattr(dtype, "is_floating_point")
        and dtype.is_floating_point
        and dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    )
    if set_default and dtype != prev_dtype:
        torch.set_default_dtype(dtype)
    try:
        if device_obj.type == "cpu" and getattr(torch._C, "_len_torch_function_stack", lambda: 1)() == 0:
            layer = spec.module(**kwargs)
        else:
            with torch.device(device_obj):
                layer = spec.module(**kwargs)
    finally:
        if set_default and dtype != prev_dtype:
            torch.set_default_dtype(prev_dtype)
    if not isinstance(layer, nn.Module):
        raise HNDLError("E_REGISTRY", f"{node.id}: operator {spec.alias} did not construct an nn.Module")
    if device_obj.type == "meta":
        # The allocation-free probe only measures; never move a module onto meta.
        return layer
    for path, role in spec.param_roles.items():
        parent, _, name = path.rpartition(".")
        if parent:
            try:
                child = layer.get_submodule(parent)
            except AttributeError:  # Optional child omitted by this node's configuration.
                continue
            child.__hndl_param_roles__ = {**getattr(child, "__hndl_param_roles__", {}), name: role}
    return layer.to(device=device_obj, dtype=dtype)


def _state_bytes(module, compute_dtype=None, *, tied_tensors=()):
    """Unique registered parameter/buffer storage, including nonpersistent buffers.

    With ``compute_dtype`` the count assumes floating tensors will be cast to
    it, which is how the allocation-free probe predicts the real footprint.
    """
    storages = {}
    for value in (*module.parameters(), *module.buffers()):
        if value in tied_tensors:
            continue
        storage = value.untyped_storage()
        key = (value.device, storage._cdata) if value.device.type == "meta" else (value.device, storage.data_ptr())
        if compute_dtype is not None and value.is_floating_point():
            elem_size = torch.finfo(compute_dtype).bits // 8
            nbytes = (storage.nbytes() // value.element_size()) * elem_size
        else:
            nbytes = storage.nbytes()
        storages[key] = max(storages.get(key, 0), nbytes)
    return sum(storages.values())


def parameter_counts(
    plan: ResolvedPlan,
    *,
    registry: Registry | None = None,
    unique: bool = False,
) -> dict[str, int | None]:
    """Count parameters per node using allocation-free meta-device construction.

    With ``unique=True``, charge a tied parameter only to its first owner so
    the counts sum to the model total. An unavailable meta probe returns None.
    """
    from .registry import Registry
    registry = registry if registry is not None else plan.registry or Registry.builtins()
    counts: dict[str, int | None] = {}
    sources = {ref.split(".", 1)[0] for node in plan.nodes for ref in node.parameter_ties.values()}
    layers = {}
    with registry.activated():
        for node in plan.nodes:
            if node.op == LOOP_OP:
                inner_counts = parameter_counts(node.body, registry=registry, unique=unique)
                counts[node.id] = None if any(v is None for v in inner_counts.values()) else sum(inner_counts.values())
                continue
            if node.op == MOE_BLOCK_OP:
                if node.parameter_ties or node.id in sources:
                    try:
                        layer = MoEBlockModule(node, device="meta", registry=registry, _allow_meta=True)
                        tied = _tie_parameters(layer, node, layers, compute_dtype=DTYPES[plan.dtype])
                    except Exception:
                        counts[node.id] = None
                        continue
                    if node.id in sources:
                        layers[f"n_{node.id}"] = layer
                    counts[node.id] = sum(p.numel() for p in layer.parameters() if not unique or p not in tied)
                    continue
                inner_counts = parameter_counts(node.body, registry=registry, unique=unique)
                if any(v is None for v in inner_counts.values()):
                    counts[node.id] = None
                    continue
                rdim = moe_block_router_dim(node.input_shapes["x"], str(node.args["granularity"]))
                num_experts = int(node.args["experts"])
                router_params = rdim * num_experts + (num_experts if node.args.get("router_bias") else 0)
                counts[node.id] = router_params + num_experts * sum(inner_counts.values())
                continue
            if node.op == ROUTE_BLOCK_OP:
                if node.parameter_ties or node.id in sources:
                    try:
                        layer = RouteBlockModule(node, device="meta", registry=registry, _allow_meta=True)
                        tied = _tie_parameters(layer, node, layers, compute_dtype=DTYPES[plan.dtype])
                    except Exception:
                        counts[node.id] = None
                        continue
                    if node.id in sources:
                        layers[f"n_{node.id}"] = layer
                    counts[node.id] = sum(p.numel() for p in layer.parameters() if not unique or p not in tied)
                    continue
                total_p = 0
                failed = False
                for branch in node.branches:
                    inner_counts = parameter_counts(branch, registry=registry, unique=unique)
                    if any(v is None for v in inner_counts.values()):
                        failed = True
                        break
                    total_p += sum(inner_counts.values())
                counts[node.id] = None if failed else total_p
                continue
            if node.op in (TTT_BLOCK_OP, FLOW_BLOCK_OP, GRAD_BLOCK_OP, JVP_BLOCK_OP):
                if node.parameter_ties or node.id in sources:
                    try:
                        cls = (
                            TTTBlockModule if node.op == TTT_BLOCK_OP
                            else FlowBlockModule if node.op == FLOW_BLOCK_OP
                            else GradBlockModule if node.op == GRAD_BLOCK_OP
                            else JVPBlockModule
                        )
                        layer = cls(node, device="meta", registry=registry, _allow_meta=True)
                        tied = _tie_parameters(layer, node, layers, compute_dtype=DTYPES[plan.dtype])
                    except Exception:
                        counts[node.id] = None
                        continue
                    if node.id in sources:
                        layers[f"n_{node.id}"] = layer
                    counts[node.id] = sum(p.numel() for p in layer.parameters() if not unique or p not in tied)
                    continue
                inner_counts = parameter_counts(node.body, registry=registry, unique=unique)
                counts[node.id] = None if any(v is None for v in inner_counts.values()) else sum(inner_counts.values())
                continue
            spec = registry.by_identity(node.op)
            try:
                layer = construct(spec, node, "meta", DTYPES[plan.dtype])
                tied = _tie_parameters(layer, node, layers, compute_dtype=DTYPES[plan.dtype])
            except Exception:
                counts[node.id] = None
                continue
            if node.id in sources:
                layers[f"n_{node.id}"] = layer
            counts[node.id] = sum(p.numel() for p in layer.parameters() if not unique or p not in tied)
    return counts


def _pretrained_module(module):
    return getattr(getattr(module, "__hndl_operator__", None), "identity", None) == "pretrained"


def _standard_roles(module):
    if isinstance(module, (nn.Linear, nn.modules.conv._ConvNd)):
        return {"weight": "projection_weight", "bias": "bias"}
    if isinstance(module, (nn.LayerNorm, nn.GroupNorm, nn.RMSNorm, nn.modules.batchnorm._BatchNorm,
                           nn.modules.instancenorm._InstanceNorm)):
        return {"weight": "norm_scale", "bias": "norm_bias"}
    if isinstance(module, (nn.Embedding, nn.EmbeddingBag)):
        return {"weight": "embedding"}
    if isinstance(module, nn.MultiheadAttention):
        return {"in_proj_weight": "projection_weight", "q_proj_weight": "projection_weight",
                "k_proj_weight": "projection_weight", "v_proj_weight": "projection_weight",
                "in_proj_bias": "bias", "bias_k": "bias", "bias_v": "bias"}
    return {}


def parameter_roles(module: nn.Module) -> dict[str, str]:
    """Map registered parameter paths (including aliases) to initialization roles.

    Explicit operator declarations override the roles of nested torch layers.
    Third-party operators can declare nonstandard paths with @operator(param_roles=...).
    """
    roles = {}
    pretrained = []
    for prefix, child in module.named_modules(remove_duplicate=False):
        prefix = prefix + "." if prefix else ""
        if _pretrained_module(child):
            pretrained.append(prefix)
        spec = getattr(child, "__hndl_operator__", None)
        declared = {**_standard_roles(child), **getattr(spec, "param_roles", {}),
                    **getattr(child, "__hndl_param_roles__", {})}
        for path, role in declared.items():
            # spectral_norm exposes the trainable weight under its original path.
            if "." not in path and nn.utils.parametrize.is_parametrized(child, path):
                path = f"parametrizations.{path}.original"
            roles.setdefault(prefix + path, role)
    result = {}
    for path, _ in module.named_parameters(remove_duplicate=False):
        if path in roles:
            result[path] = roles[path]
        elif any(path.startswith(prefix) for prefix in pretrained):
            result[path] = "operator_state"
        else:
            raise HNDLError("E_INITIALIZATION", f"Missing parameter role for {path!r}; declare it with param_roles")
    return result


def _check_initialization_storage(module, assignments):
    """Reject overlapping registered state while allowing disjoint packed views."""
    if not assignments:
        return
    spans = {}
    for tensor in itertools.chain(module.parameters(), module.buffers()):
        if not tensor.numel():
            continue
        start = tensor.data_ptr()
        extent = 1 + sum((n - 1) * stride for n, stride in zip(tensor.shape, tensor.stride()))
        end = start + extent * tensor.element_size()
        key = (tensor.device, tensor.untyped_storage().data_ptr())
        spans.setdefault(key, []).append((start, end, tensor in assignments))
    for intervals in spans.values():
        previous_end = written_end = 0
        for start, end, written in sorted(intervals):
            if start < written_end or (written and start < previous_end):
                raise HNDLError("E_INITIALIZATION", "Initializer targets overlapping registered parameter or buffer storage")
            previous_end = max(previous_end, end)
            if written:
                written_end = end


def _init_icnr(
    parameter,
    *,
    scale=2,
    base="kaiming_normal",
    a=0.0,
    mode="fan_in",
    nonlinearity="leaky_relu",
    gain=1.0,
):
    if parameter.dim() < 2:
        raise ValueError(
            f"icnr requires a parameter of at least two dimensions; got shape {tuple(parameter.shape)}"
        )
    factor = scale * scale
    if parameter.shape[0] % factor != 0:
        raise ValueError(
            f"icnr(scale={scale}) requires dim 0 ({parameter.shape[0]}) to be divisible by scale**2 = {factor}"
        )
    sub = parameter.shape[0] // factor
    work_dtype = (
        torch.float32
        if base == "orthogonal" and parameter.dtype in (torch.float16, torch.bfloat16)
        else parameter.dtype
    )
    with torch.no_grad():
        kernel = torch.empty((sub, *parameter.shape[1:]), device=parameter.device, dtype=work_dtype)
        if base == "kaiming_normal":
            nn.init.kaiming_normal_(kernel, a=a, mode=mode, nonlinearity=nonlinearity)
        elif base == "kaiming_uniform":
            nn.init.kaiming_uniform_(kernel, a=a, mode=mode, nonlinearity=nonlinearity)
        elif base == "xavier_normal":
            nn.init.xavier_normal_(kernel, gain=gain)
        elif base == "xavier_uniform":
            nn.init.xavier_uniform_(kernel, gain=gain)
        elif base == "orthogonal":
            nn.init.orthogonal_(kernel, gain=gain)
        else:
            raise ValueError(f"Unsupported icnr base initializer {base!r}")
        expanded = kernel.repeat_interleave(factor, dim=0)
        if expanded.dtype != parameter.dtype:
            expanded = expanded.to(parameter.dtype)
        return parameter.copy_(expanded)


INITIALIZERS = {
    "xavier_uniform": nn.init.xavier_uniform_,
    "xavier_normal": nn.init.xavier_normal_,
    "kaiming_uniform": nn.init.kaiming_uniform_,
    "kaiming_normal": nn.init.kaiming_normal_,
    "truncated_normal": nn.init.trunc_normal_,
    "normal": nn.init.normal_,
    "uniform": nn.init.uniform_,
    "orthogonal": nn.init.orthogonal_,
    "icnr": _init_icnr,
}


def _initializer_identity(value):
    """Compare two overrides exactly, distinguishing +0.0 from -0.0."""
    if isinstance(value, Mapping):
        return tuple(sorted((key, item.hex() if type(item) is float else item)
                            for key, item in value.items()))
    # float.hex distinguishes +0.0 and -0.0, which fill_ preserves.
    return value.hex()


def _apply_initializer(parameter, override, name, node_id):
    """Fill one parameter in place; scheme draws come from the active RNG."""
    if not isinstance(override, Mapping):
        parameter.fill_(override)
        return
    kind = override["kind"]
    arguments = {key: item for key, item in override.items() if key != "kind"}
    try:
        if kind == "orthogonal" and parameter.dtype in (torch.float16, torch.bfloat16):
            # QR is unavailable in reduced precision on CPU and CUDA.
            work = torch.empty_like(parameter, dtype=torch.float32)
            nn.init.orthogonal_(work, **arguments)
            parameter.copy_(work)
        else:
            INITIALIZERS[kind](parameter, **arguments)
    except (ArithmeticError, ValueError, RuntimeError) as exc:
        raise HNDLError("E_INITIALIZATION",
                        f"Initializer {kind} cannot initialize parameter {name!r} with shape "
                        f"{tuple(parameter.shape)}: {exc}", node=node_id) from None


def _prepare_parameter_settings(layer, node, dtype):
    """Validate exact targets and aliases without changing any parameter."""
    parameters = dict(layer.named_parameters(remove_duplicate=False))
    buffers = dict(layer.named_buffers(remove_duplicate=False))
    initialization = node.initialization["overrides"]
    trainability = node.trainability["overrides"]
    default_trainability = node.trainability["default"]

    for code, assignments in (("E_INITIALIZATION", initialization), ("E_TRAINABILITY", trainability)):
        for name in sorted(assignments):
            if name not in parameters:
                if name in buffers:
                    detail = "is a buffer, not a parameter"
                else:
                    import difflib

                    matches = difflib.get_close_matches(name, parameters.keys(), n=1)
                    suggestion = f". Did you mean {matches[0]!r}?" if matches else ""
                    detail = f"is not a registered parameter{suggestion}"
                raise HNDLError(code, f"Parameter target {name!r} {detail}", node=node.id)

    by_id, names, storage_groups, buffer_storages = {}, {}, {}, set()
    for name, parameter in parameters.items():
        identity = id(parameter)
        by_id[identity] = parameter
        names.setdefault(identity, []).append(name)
        storage = parameter.untyped_storage()
        if storage.nbytes():
            key = (parameter.device, storage.data_ptr())
            storage_groups.setdefault(key, set()).add(identity)
    for buffer in buffers.values():
        storage = buffer.untyped_storage()
        if storage.nbytes():
            buffer_storages.add((buffer.device, storage.data_ptr()))

    constants, flags = {}, {}
    for assignments, destination, code in (
        (initialization, constants, "E_INITIALIZATION"),
        (trainability, flags, "E_TRAINABILITY"),
    ):
        for name in sorted(assignments):
            identity = id(parameters[name])
            value = assignments[name]
            previous = destination.get(identity)
            if identity in destination and (
                _initializer_identity(previous) != _initializer_identity(value)
                if code == "E_INITIALIZATION" else previous != value
            ):
                raise HNDLError(code, f"Conflicting settings for aliases of parameter {names[identity]!r}", node=node.id)
            destination[identity] = value

    effective_flags = {identity: flags.get(identity, parameter.requires_grad if default_trainability is None
                                           else default_trainability)
                       for identity, parameter in by_id.items()}
    for key, identities in storage_groups.items():
        if identities & constants.keys():
            if len(identities) > 1:
                raise HNDLError("E_INITIALIZATION", "Constant override targets distinct parameters sharing storage; use one Parameter with named aliases instead", node=node.id)
            if key in buffer_storages:
                raise HNDLError("E_INITIALIZATION", "Constant override targets parameter storage also registered as a buffer", node=node.id)
        touched = default_trainability is not None or bool(identities & flags.keys())
        if touched and len({effective_flags[identity] for identity in identities}) > 1:
            raise HNDLError("E_TRAINABILITY", "Parameters sharing storage have conflicting effective trainability settings", node=node.id)

    result = []
    for identity, parameter in by_id.items():
        constant = constants.get(identity)
        flag = effective_flags[identity] if default_trainability is not None or identity in flags else None
        target = names[identity][0]
        if constant is not None and parameter.dtype != dtype:
            kind = "constant" if not isinstance(constant, Mapping) else f"{constant['kind']}"
            raise HNDLError("E_INITIALIZATION", f"Parameter {target!r} has unsupported {kind}-initialization dtype {parameter.dtype}; expected {dtype}", node=node.id)
        # Rank is checked before any node is touched so a rejected scheme never
        # leaves an earlier node's parameters half initialized.
        if isinstance(constant, Mapping) and constant["kind"] in MATRIX_SCHEMES and parameter.dim() < 2:
            raise HNDLError("E_INITIALIZATION", f"Initializer {constant['kind']} requires a parameter of at least two dimensions; {target!r} has shape {tuple(parameter.shape)}", node=node.id)
        if isinstance(constant, Mapping) and constant["kind"] == "icnr":
            factor = constant["scale"] * constant["scale"]
            if parameter.shape[0] % factor != 0:
                raise HNDLError(
                    "E_INITIALIZATION",
                    f"Initializer icnr(scale={constant['scale']}) requires dim 0 of {target!r} to be divisible by "
                    f"scale**2 = {factor}; got shape {tuple(parameter.shape)}",
                    node=node.id,
                )
        if flag is True and not (parameter.is_floating_point() or parameter.is_complex()):
            raise HNDLError("E_TRAINABILITY", f"Parameter {target!r} with dtype {parameter.dtype} cannot require gradients", node=node.id)
        result.append((parameter, target, constant, flag))
    return result


def _get_parameter_or_buffer(module: nn.Module, name: str) -> torch.Tensor:
    curr = module
    for part in name.split("."):
        curr = getattr(curr, part)
    # Disabled parameters (e.g. Linear(bias=False)) still have an attribute.
    if not isinstance(curr, torch.Tensor):
        raise AttributeError(name)
    return curr


def _set_parameter_or_buffer(module: nn.Module, name: str, tensor: torch.Tensor) -> None:
    parts = name.split(".")
    curr = module
    for part in parts[:-1]:
        curr = getattr(curr, part)
    setattr(curr, parts[-1], tensor)


def _collect_wildcard_entries(module: nn.Module, prefix: str):
    """Collect matching parameters and persistent buffers under ``prefix``."""
    params: dict[str, tuple[str, nn.Parameter]] = {}
    for full_name, param in module.named_parameters(remove_duplicate=False):
        if prefix == "" or full_name.startswith(prefix):
            rel = full_name[len(prefix):]
            params[rel] = (full_name, param)
    bufs: dict[str, tuple[str, torch.Tensor]] = {}
    for mod_path, submod in module.named_modules(remove_duplicate=False):
        non_persistent = getattr(submod, "_non_persistent_buffers_set", ())
        for buf_name, buf in submod._buffers.items():
            if buf is None or buf_name in non_persistent:
                continue
            full_name = f"{mod_path}.{buf_name}" if mod_path else buf_name
            if prefix == "" or full_name.startswith(prefix):
                rel = full_name[len(prefix):]
                bufs[rel] = (full_name, buf)
    return params, bufs


def _tie_parameters(layer, node, modules, *, compute_dtype=None):
    """Bind declared ties (exact or wildcard) to earlier layers on the build or meta device."""
    tied_tensors = set()
    for target_p, source_ref in node.parameter_ties.items():
        if "." not in source_ref:
            raise HNDLError("E_SCHEMA", f"Tied parameter source reference must be 'node_id.param', got {source_ref!r}", node=node.id)
        source_node_id, source_p = source_ref.split(".", 1)
        source_key = f"n_{source_node_id}"
        if source_key not in modules:
            raise HNDLError("E_SCHEMA", f"Tied parameter source node {source_node_id!r} not found or not preceding {node.id}", node=node.id)
        source_layer = modules[source_key]
        if target_p == "*" or target_p.endswith(".*"):
            if source_p != "*" and not source_p.endswith(".*"):
                raise HNDLError("E_SCHEMA", f"Wildcard tie target {target_p!r} requires wildcard source, got {source_ref!r}", node=node.id)
            target_prefix = "" if target_p == "*" else target_p[:-1]
            source_prefix = "" if source_p == "*" else source_p[:-1]
            if target_prefix:
                try:
                    layer.get_submodule(target_prefix[:-1])
                except AttributeError:
                    raise HNDLError("E_SCHEMA", f"Tied parameter target prefix {target_p!r} does not exist on {node.id}", node=node.id)
            if source_prefix:
                try:
                    source_layer.get_submodule(source_prefix[:-1])
                except AttributeError:
                    raise HNDLError("E_SCHEMA", f"Tied parameter source prefix {source_ref!r} does not exist", node=node.id)
            t_params, t_bufs = _collect_wildcard_entries(layer, target_prefix)
            s_params, s_bufs = _collect_wildcard_entries(source_layer, source_prefix)
            if set(t_params) != set(s_params):
                raise HNDLError(
                    "E_SCHEMA",
                    f"Wildcard tie parameter mismatch between {node.id}.{target_p} and {source_ref}: "
                    f"target={sorted(t_params)}, source={sorted(s_params)}",
                    node=node.id,
                )
            if set(t_bufs) != set(s_bufs):
                raise HNDLError(
                    "E_SCHEMA",
                    f"Wildcard tie persistent buffer mismatch between {node.id}.{target_p} and {source_ref}: "
                    f"target={sorted(t_bufs)}, source={sorted(s_bufs)}",
                    node=node.id,
                )
            for t_map, s_map in ((t_params, s_params), (t_bufs, s_bufs)):
                for rel, (t_full, target_tensor) in t_map.items():
                    s_full, source_tensor = s_map[rel]
                    if source_tensor.shape != target_tensor.shape:
                        raise HNDLError(
                            "E_SCHEMA",
                            f"Tied parameter shape mismatch: {source_node_id}.{s_full} shape {list(source_tensor.shape)} != {t_full} shape {list(target_tensor.shape)}",
                            node=node.id,
                        )
                    both_cast = compute_dtype is not None and source_tensor.is_floating_point() and target_tensor.is_floating_point()
                    if source_tensor.dtype != target_tensor.dtype and not both_cast:
                        raise HNDLError(
                            "E_SCHEMA",
                            f"Tied parameter dtype mismatch: {source_node_id}.{s_full} dtype {source_tensor.dtype} != {t_full} dtype {target_tensor.dtype}",
                            node=node.id,
                        )
                    _set_parameter_or_buffer(layer, t_full, source_tensor)
                    tied_tensors.add(source_tensor)
            continue
        try:
            source_tensor = _get_parameter_or_buffer(source_layer, source_p)
        except AttributeError:
            raise HNDLError("E_SCHEMA", f"Tied parameter source {source_ref} does not exist", node=node.id)
        try:
            target_tensor = _get_parameter_or_buffer(layer, target_p)
        except AttributeError:
            raise HNDLError("E_SCHEMA", f"Tied parameter target {target_p} does not exist on {node.id}", node=node.id)
        if source_tensor.shape != target_tensor.shape:
            raise HNDLError("E_SCHEMA", f"Tied parameter shape mismatch: {source_ref} shape {list(source_tensor.shape)} != {target_p} shape {list(target_tensor.shape)}", node=node.id)
        # A probe retains any explicit constructor dtype. Real modules have
        # already been converted to their plan compute dtype before tying.
        both_cast = compute_dtype is not None and source_tensor.is_floating_point() and target_tensor.is_floating_point()
        if source_tensor.dtype != target_tensor.dtype and not both_cast:
            raise HNDLError("E_SCHEMA", f"Tied parameter dtype mismatch: {source_ref} dtype {source_tensor.dtype} != {target_p} dtype {target_tensor.dtype}", node=node.id)
        _set_parameter_or_buffer(layer, target_p, source_tensor)
        tied_tensors.add(source_tensor)
    return tied_tensors


def _depth_scaled_exit_weights(layer: nn.Module) -> list[torch.Tensor]:
    """Return residual-branch exit projection weight tensors for a layer."""
    if hasattr(layer, "attn") and hasattr(layer, "ffn"):
        weights = []
        o_proj = getattr(layer.attn, "o_proj", None)
        if getattr(o_proj, "weight", None) is not None:
            weights.append(o_proj.weight)
        down = getattr(layer.ffn, "down", None)
        if getattr(down, "weight", None) is not None:
            weights.append(down.weight)
        if weights:
            return weights
    if isinstance(layer, (MoEBlockModule, RouteBlockModule, TTTBlockModule, FlowBlockModule, GradBlockModule, JVPBlockModule)):
        weights = []
        if isinstance(layer, MoEBlockModule):
            subgraphs = layer.experts
        elif isinstance(layer, RouteBlockModule):
            subgraphs = layer.branches
        elif isinstance(layer, TTTBlockModule):
            subgraphs = (layer.memory,)
        elif isinstance(layer, FlowBlockModule):
            subgraphs = (layer.conditioner,)
        else:
            subgraphs = (layer.fn,)
        for sub in subgraphs:
            for sub_node in reversed(sub.plan.nodes):
                sub_mod = sub.nodes[f"n_{sub_node.id}"]
                sub_w = _depth_scaled_exit_weights(sub_mod)
                if sub_w:
                    weights.extend(sub_w)
                    break
        if weights:
            return weights
    if hasattr(layer, "experts") and isinstance(layer.experts, nn.ModuleList):
        weights = []
        for expert in layer.experts:
            down = getattr(expert, "down", None)
            if getattr(down, "weight", None) is not None:
                weights.append(down.weight)
        if weights:
            return weights
    if hasattr(layer, "weight") and layer.weight is not None:
        return [layer.weight]
    if hasattr(layer, "o_proj") and getattr(layer.o_proj, "weight", None) is not None:
        return [layer.o_proj.weight]
    if hasattr(layer, "out_proj") and getattr(layer.out_proj, "weight", None) is not None:
        return [layer.out_proj.weight]
    if hasattr(layer, "down") and getattr(layer.down, "weight", None) is not None:
        return [layer.down.weight]
    if hasattr(layer, "conv3") and getattr(layer.conv3, "weight", None) is not None:
        return [layer.conv3.weight]
    if hasattr(layer, "conv2") and getattr(layer.conv2, "weight", None) is not None:
        return [layer.conv2.weight]
    for p in reversed(list(layer.parameters())):
        if p.ndim >= 2:
            return [p]
    return []


def _apply_depth_scaled_init(plan: ResolvedPlan, modules: Mapping[str, nn.Module]) -> None:
    """Scale residual branch exit projection weights by 1 / sqrt(2 * N_layers)."""
    def _op_alias(node) -> str:
        if plan.registry is not None:
            try:
                return plan.registry.by_identity(node.op).alias
            except HNDLError:
                pass
        return node.op.split("@")[0]

    add_nodes = [n for n in plan.nodes if _op_alias(n) == "add"]
    composite_nodes = [n for n in plan.nodes if _op_alias(n) in ("transformer_block", "resblock")]
    if not add_nodes and not composite_nodes:
        return

    node_by_id = {n.id: n for n in plan.nodes}
    producer_of: dict[str, str] = {}
    for n in plan.nodes:
        for port in n.output_shapes:
            producer_of[f"node:{n.id}/{port}"] = n.id
            producer_of[f"{n.id}:{port}"] = n.id
        producer_of[n.id] = n.id

    def get_ancestors(node_id: str) -> set[str]:
        ancestors = set()
        queue = [node_id]
        while queue:
            curr = queue.pop(0)
            if curr in node_by_id:
                for ref in node_by_id[curr].inputs.values():
                    parent = producer_of.get(ref)
                    if parent and parent not in ancestors:
                        ancestors.add(parent)
                        queue.append(parent)
        return ancestors

    def has_params(nid: str) -> bool:
        mod = modules.get(f"n_{nid}")
        return mod is not None and any(p.numel() > 0 for p in mod.parameters())

    def find_exit_projection(start_node_id: str, shortcut_ancestors: set[str]) -> str | None:
        curr = start_node_id
        while curr:
            if has_params(curr):
                return curr
            c_node = node_by_id.get(curr)
            if not c_node or not c_node.inputs:
                break
            next_curr = None
            for ref in c_node.inputs.values():
                parent = producer_of.get(ref)
                if parent and parent not in shortcut_ancestors:
                    next_curr = parent
                    break
            if next_curr is None:
                ref = next(iter(c_node.inputs.values()))
                next_curr = producer_of.get(ref)
            curr = next_curr
        return None

    exit_projections: list[str] = []
    seen_exits: set[str] = set()

    def record_exit(nid: str | None) -> None:
        if nid is not None and nid not in seen_exits:
            seen_exits.add(nid)
            exit_projections.append(nid)

    for add_node in add_nodes:
        refs = list(add_node.inputs.values())
        if len(refs) != 2:
            continue
        p0 = producer_of.get(refs[0])
        p1 = producer_of.get(refs[1])
        if p0 is None and p1 is not None:
            record_exit(find_exit_projection(p1, set()))
        elif p1 is None and p0 is not None:
            record_exit(find_exit_projection(p0, set()))
        elif p0 is not None and p1 is not None:
            anc0 = get_ancestors(p0)
            anc1 = get_ancestors(p1)
            if p0 in anc1:
                record_exit(find_exit_projection(p1, anc0 | {p0}))
            elif p1 in anc0:
                record_exit(find_exit_projection(p0, anc1 | {p1}))
            else:
                if has_params(p1) and not has_params(p0):
                    exit_node = find_exit_projection(p1, anc0 | {p0})
                elif has_params(p0) and not has_params(p1):
                    exit_node = find_exit_projection(p0, anc1 | {p1})
                else:
                    exit_node = find_exit_projection(p1, set()) or find_exit_projection(p0, set())
                record_exit(exit_node)

    for node in composite_nodes:
        record_exit(node.id)

    num_layers = len(exit_projections)
    if num_layers == 0:
        return

    import math
    lambda_factor = 1.0 / math.sqrt(2.0 * num_layers)

    scaled_ids: set[int] = set()
    with torch.no_grad():
        for nid in exit_projections:
            layer = modules.get(f"n_{nid}")
            if layer is None:
                continue
            for param in _depth_scaled_exit_weights(layer):
                pid = id(param)
                if pid not in scaled_ids:
                    scaled_ids.add(pid)
                    param.mul_(lambda_factor)


def _build(
    plan,
    *,
    device,
    initialization_seed=None,
    registry=None,
    facade=False,
    limits=None,
    checkpoint=False,
    init_policy="default",
    _allow_meta=False,
    _inherit_seed_mode=False,
):
    if plan.dtype not in ("float32", "float16", "bfloat16"):
        raise HNDLError("E_SCHEMA", f"Unsupported plan dtype {plan.dtype!r}")
    dtype = DTYPES[plan.dtype]
    device = torch.device(device)
    if device.type == "cpu":
        device = torch.device("cpu")
    allowed_devices = ("cpu", "cuda", "meta") if _allow_meta else ("cpu", "cuda")
    if device.type not in allowed_devices:
        raise HNDLError("E_SCHEMA", f"Unsupported execution device {device}; use cpu or cuda")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise HNDLError("E_RUNTIME", "CUDA was requested but is unavailable")
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        if device.index >= torch.cuda.device_count():
            raise HNDLError("E_RUNTIME", f"CUDA device {device.index} is unavailable")
    registry = registry if registry is not None else plan.registry
    if registry is None:
        from .registry import Registry
        registry = Registry.builtins()
    from .resolver import validate_concrete_plan, _limits
    bounds = _limits(limits)
    limits_items = tuple(sorted(limits.items())) if isinstance(limits, dict) else ()
    bounds_items = tuple(sorted(bounds.items()))
    stamp = getattr(plan, "_validated_stamp", None)
    if stamp != (id(registry), limits_items) and stamp != (id(registry), bounds_items):
        plan = validate_concrete_plan(plan, registry=registry, limits=limits)
    specs = {node.id: (None if node.op in STRUCTURED_OPS else registry.by_identity(node.op)) for node in plan.nodes}
    port_orders = {
        node.id: (
            (tuple(node.args["state_ports"]) + tuple(node.args["const_ports"]))
            if node.op == LOOP_OP
            else ("x", *tuple(node.args["const_ports"]))
            if node.op == MOE_BLOCK_OP
            else ("x", "route_ids", *tuple(node.args["const_ports"]))
            if node.op == ROUTE_BLOCK_OP
            else tuple(p for p in ("q", "k", "v", "lr", "decay", "momentum") if p in node.inputs)
            if node.op == TTT_BLOCK_OP
            else ("x", *tuple(node.args["const_ports"]))
            if node.op == FLOW_BLOCK_OP
            else ("x", *tuple(node.args["const_ports"]))
            if node.op == GRAD_BLOCK_OP
            else (
                *jvp_primal_ports(int(node.args["num_primals"])),
                *jvp_tangent_ports(int(node.args["num_primals"])),
                *tuple(node.args["const_ports"]),
            )
            if node.op == JVP_BLOCK_OP
            else specs[node.id].input_ports_for(node.args, node.inputs)
        )
        for node in plan.nodes
    }

    if checkpoint is True:
        HEAVY_BLOCKS = {
            "transformer_block", "moe", "attention", "masked_attention", "cross_attention",
            "latent_attention", "gated_delta_attention", "ark_attention", "joint_attention", "mamba2", "mamba3", "sdpa",
        }
        checkpoint_nodes = {
            node.id for node in plan.nodes
            if specs[node.id] is not None and (
                node.op.split("@")[0] in HEAVY_BLOCKS
                or getattr(specs[node.id], "alias", "") in HEAVY_BLOCKS
                or getattr(specs[node.id], "identity", "") in HEAVY_BLOCKS
            )
        }
    elif isinstance(checkpoint, (Sequence, set)) and not isinstance(checkpoint, str):
        checkpoint_nodes = set(checkpoint)
    elif checkpoint is False or checkpoint is None:
        checkpoint_nodes = set()
    else:
        raise HNDLError("E_ARGUMENT", f"Invalid checkpoint argument {checkpoint!r}; expected bool or sequence of node IDs")

    if init_policy not in ("default", "depth_scaled"):
        raise HNDLError("E_ARGUMENT", f"Unknown init_policy {init_policy!r}; expected 'default' or 'depth_scaled'")

    # Bound registered storage with an allocation-free meta construction first.
    total = 0
    unbounded = set()
    tie_sources = {ref.split(".", 1)[0] for node in plan.nodes for ref in node.parameter_ties.values()}
    probes = {}
    if device.type != "meta":
        with registry.activated():
            for node in plan.nodes:
                # If an earlier source cannot be probed, size this node after
                # binding the real tensors. This also handles transitive ties.
                if any(ref.split(".", 1)[0] in unbounded for ref in node.parameter_ties.values()):
                    unbounded.add(node.id)
                    continue
                try:
                    if node.op == LOOP_OP:
                        probe = LoopModule(
                            node, device="meta", registry=registry, limits=bounds, _allow_meta=True,
                        )
                    elif node.op == MOE_BLOCK_OP:
                        use_single = not node.parameter_ties and node.id not in tie_sources
                        probe = MoEBlockModule(
                            node,
                            device="meta",
                            registry=registry,
                            limits=bounds,
                            _allow_meta=True,
                            _meta_single_expert=use_single,
                        )
                    elif node.op == ROUTE_BLOCK_OP:
                        probe = RouteBlockModule(
                            node,
                            device="meta",
                            registry=registry,
                            limits=bounds,
                            _allow_meta=True,
                        )
                    elif node.op == TTT_BLOCK_OP:
                        probe = TTTBlockModule(
                            node,
                            device="meta",
                            registry=registry,
                            limits=bounds,
                            _allow_meta=True,
                        )
                    elif node.op == FLOW_BLOCK_OP:
                        probe = FlowBlockModule(
                            node,
                            device="meta",
                            registry=registry,
                            limits=bounds,
                            _allow_meta=True,
                        )
                    elif node.op == GRAD_BLOCK_OP:
                        probe = GradBlockModule(
                            node,
                            device="meta",
                            registry=registry,
                            limits=bounds,
                            _allow_meta=True,
                        )
                    elif node.op == JVP_BLOCK_OP:
                        probe = JVPBlockModule(
                            node,
                            device="meta",
                            registry=registry,
                            limits=bounds,
                            _allow_meta=True,
                        )
                    else:
                        probe = construct(specs[node.id], node, "meta", dtype)
                except Exception:
                    unbounded.add(node.id)
                    continue
                tied = _tie_parameters(probe, node, probes, compute_dtype=dtype) if node.parameter_ties else ()
                if node.op == MOE_BLOCK_OP and not node.parameter_ties and node.id not in tie_sources:
                    total += _state_bytes(probe.router, dtype) + int(node.args["experts"]) * _state_bytes(probe.experts[0], dtype)
                else:
                    total += _state_bytes(probe, dtype, tied_tensors=tied)
                if total > bounds["max_state_bytes"]:
                    raise HNDLError("E_RESOURCE", "Plan exceeds max_state_bytes before allocation", node=node.id)
                if node.id in tie_sources:
                    probes[f"n_{node.id}"] = probe
        probes.clear()

    modules = OrderedDict()
    module_owners, tensor_owners, storage_owners = {}, {}, {}

    def check_ownership(layer, node_id, tied_tensors=()):
        owned = [(module_owners, id(child)) for child in layer.modules()]
        for tensor in (*layer.parameters(), *layer.buffers()):
            if tensor in tied_tensors:
                continue
            owned.append((tensor_owners, id(tensor)))
            storage = tensor.untyped_storage()
            if storage.nbytes():
                s_key = (tensor.device, storage._cdata) if tensor.device.type == "meta" else (tensor.device, storage.data_ptr())
                owned.append((storage_owners, s_key))
        for owners, key in owned:
            if key in owners and owners[key] != node_id:
                raise HNDLError("E_REGISTRY", f"{node_id}: operator reuses a module or registered state from node {owners[key]}; each node must own an independent instance")
        for owners, key in owned:
            owners[key] = node_id

    seed_mode = _inherit_seed_mode or (initialization_seed is not None)
    with registry.activated(), _initialization_rng(device, initialization_seed):
        for node in plan.nodes:
            if node.op == LOOP_OP:
                layer = LoopModule(
                    node,
                    device=device,
                    registry=registry,
                    limits=bounds,
                    checkpoint=checkpoint if isinstance(checkpoint, bool) else False,
                    init_policy=init_policy,
                    _allow_meta=(device.type == "meta"),
                    _inherit_seed_mode=seed_mode,
                )
            elif node.op == MOE_BLOCK_OP:
                layer = MoEBlockModule(
                    node,
                    device=device,
                    registry=registry,
                    limits=bounds,
                    checkpoint=checkpoint if isinstance(checkpoint, bool) else False,
                    init_policy=init_policy,
                    _allow_meta=(device.type == "meta"),
                    _inherit_seed_mode=seed_mode,
                )
            elif node.op == ROUTE_BLOCK_OP:
                layer = RouteBlockModule(
                    node,
                    device=device,
                    registry=registry,
                    limits=bounds,
                    checkpoint=checkpoint if isinstance(checkpoint, bool) else False,
                    init_policy=init_policy,
                    _allow_meta=(device.type == "meta"),
                    _inherit_seed_mode=seed_mode,
                )
            elif node.op == TTT_BLOCK_OP:
                layer = TTTBlockModule(
                    node,
                    device=device,
                    registry=registry,
                    limits=bounds,
                    checkpoint=checkpoint if isinstance(checkpoint, bool) else False,
                    init_policy=init_policy,
                    _allow_meta=(device.type == "meta"),
                    _inherit_seed_mode=seed_mode,
                )
            elif node.op == FLOW_BLOCK_OP:
                layer = FlowBlockModule(
                    node,
                    device=device,
                    registry=registry,
                    limits=bounds,
                    checkpoint=checkpoint if isinstance(checkpoint, bool) else False,
                    init_policy=init_policy,
                    _allow_meta=(device.type == "meta"),
                    _inherit_seed_mode=seed_mode,
                )
            elif node.op == GRAD_BLOCK_OP:
                layer = GradBlockModule(
                    node,
                    device=device,
                    registry=registry,
                    limits=bounds,
                    checkpoint=checkpoint if isinstance(checkpoint, bool) else False,
                    init_policy=init_policy,
                    _allow_meta=(device.type == "meta"),
                    _inherit_seed_mode=seed_mode,
                )
            elif node.op == JVP_BLOCK_OP:
                layer = JVPBlockModule(
                    node,
                    device=device,
                    registry=registry,
                    limits=bounds,
                    checkpoint=checkpoint if isinstance(checkpoint, bool) else False,
                    init_policy=init_policy,
                    _allow_meta=(device.type == "meta"),
                    _inherit_seed_mode=seed_mode,
                )
            else:
                layer = construct(
                    specs[node.id], node, device, dtype,
                    initialization_seed=initialization_seed,
                    _inherit_seed_mode=_inherit_seed_mode,
                )
            tied_tensors = _tie_parameters(layer, node, modules, compute_dtype=(dtype if device.type == "meta" else None))
            check_ownership(layer, node.id, tied_tensors=tied_tensors)
            if device.type == "meta":
                total += _state_bytes(layer, dtype, tied_tensors=tied_tensors)
                if total > bounds["max_state_bytes"]:
                    raise HNDLError("E_RESOURCE", "Plan exceeds max_state_bytes before allocation", node=node.id)
            elif node.id in unbounded:
                total += _state_bytes(layer, tied_tensors=tied_tensors)
                if total > bounds["max_state_bytes"]:
                    raise HNDLError("E_RESOURCE", "Plan exceeds max_state_bytes", node=node.id)
            modules[f"n_{node.id}"] = layer
        if device.type != "meta":
            # Resolve every target before applying settings to any graph node.
            settings = [
                [] if node.op == LOOP_OP else _prepare_parameter_settings(modules[f"n_{node.id}"], node, dtype)
                for node in plan.nodes
            ]
            # Validate cross-node init / trainability consistency on tied parameters before mutating anything.
            seen_init: dict[int, tuple[Any, str, str]] = {}
            seen_trainable: dict[int, tuple[bool, str, str]] = {}
            for node, assignments in zip(plan.nodes, settings):
                for parameter, target, override, trainable in assignments:
                    pid = id(parameter)
                    if override is not None:
                        ident = _initializer_identity(override)
                        if pid in seen_init and seen_init[pid][0] != ident:
                            prev_node = seen_init[pid][1]
                            raise HNDLError(
                                "E_INITIALIZATION",
                                f"Conflicting initialization for tied parameter {target!r}: "
                                f"node {prev_node!r} and node {node.id!r} specify different initializers",
                                node=node.id,
                            )
                        seen_init.setdefault(pid, (ident, node.id, target))
                    if trainable is not None:
                        if pid in seen_trainable and seen_trainable[pid][0] != trainable:
                            prev_val, prev_node, _ = seen_trainable[pid]
                            raise HNDLError(
                                "E_TRAINABILITY",
                                f"Conflicting trainability for tied parameter {target!r}: "
                                f"node {prev_node!r} set {prev_val}, node {node.id!r} set {trainable}",
                                node=node.id,
                            )
                        seen_trainable.setdefault(pid, (trainable, node.id, target))

            applied_init: set[int] = set()
            with torch.no_grad():
                for node, assignments in zip(plan.nodes, settings):
                    for parameter, target, override, trainable in assignments:
                        pid = id(parameter)
                        if override is not None and pid not in applied_init:
                            _apply_initializer(parameter, override, target, node.id)
                            applied_init.add(pid)
                        if trainable is not None:
                            parameter.requires_grad_(trainable)
                    modules[f"n_{node.id}"].train(modules[f"n_{node.id}"].training)

            if init_policy == "depth_scaled":
                _apply_depth_scaled_init(plan, modules)

    receipt = {"torch_version": str(torch.__version__), "device": str(device), "dtype": plan.dtype,
               "initialization_seed": initialization_seed,
               "seed_mode": "caller" if initialization_seed is None else "isolated",
               "state_bytes": total}
    cls = Network if facade else GraphModule
    return cls(plan, modules, device, receipt, port_orders, checkpoint_nodes=checkpoint_nodes)


def build(
    plan: ResolvedPlan,
    *,
    device: str | torch.device,
    initialization_seed: int | None = None,
    registry: Registry | None = None,
    limits: Mapping[str, int] | None = None,
    checkpoint: bool | Sequence[str] = False,
    init_policy: str = "default",
) -> GraphModule:
    """Build a concrete plan; forward accepts named inputs and returns a dict."""
    return _build(
        plan,
        device=device,
        initialization_seed=initialization_seed,
        registry=registry,
        limits=limits,
        checkpoint=checkpoint,
        init_policy=init_policy,
    )


def _network(
    resolve_name: str,
    source: Any,
    *,
    input_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
    output_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
    device: str | torch.device,
    dtype: str = "float32",
    registry: Registry | None = None,
    initialization_seed: int | None = None,
    limits: Mapping[str, int] | None = None,
    input_dtype: str | Mapping[str, str] | None = None,
    checkpoint: bool | Sequence[str] = False,
    init_policy: str = "default",
) -> Network:
    import hndl
    resolve = getattr(hndl, resolve_name)
    plan = resolve(source, input_shape=input_shape, output_shape=output_shape,
                   dtype=dtype, registry=registry, limits=limits, input_dtype=input_dtype)
    return _build(
        plan,
        device=device,
        initialization_seed=initialization_seed,
        registry=registry,
        facade=True,
        limits=limits,
        checkpoint=checkpoint,
        init_policy=init_policy,
    )


def network(
    source: str,
    *,
    input_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
    output_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
    device: str | torch.device,
    dtype: str = "float32",
    registry: Registry | None = None,
    initialization_seed: int | None = None,
    limits: Mapping[str, int] | None = None,
    input_dtype: str | Mapping[str, str] | None = None,
    checkpoint: bool | Sequence[str] = False,
    init_policy: str = "default",
) -> Network:
    """Resolve declarative source and return a tensor-in/tensor-out module."""
    return _network(
        "resolve",
        source,
        input_shape=input_shape,
        output_shape=output_shape,
        device=device,
        dtype=dtype,
        registry=registry,
        initialization_seed=initialization_seed,
        limits=limits,
        input_dtype=input_dtype,
        checkpoint=checkpoint,
        init_policy=init_policy,
    )


def network_file(
    path: str | os.PathLike[str],
    *,
    input_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
    output_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
    device: str | torch.device,
    dtype: str = "float32",
    registry: Registry | None = None,
    initialization_seed: int | None = None,
    limits: Mapping[str, int] | None = None,
    input_dtype: str | Mapping[str, str] | None = None,
    checkpoint: bool | Sequence[str] = False,
    init_policy: str = "default",
) -> Network:
    """Read declarative UTF-8 source and construct its resolved network."""
    return _network(
        "resolve_file",
        path,
        input_shape=input_shape,
        output_shape=output_shape,
        device=device,
        dtype=dtype,
        registry=registry,
        initialization_seed=initialization_seed,
        limits=limits,
        input_dtype=input_dtype,
        checkpoint=checkpoint,
        init_policy=init_policy,
    )


def network_from_callable(
    fn: Callable[..., Any],
    *,
    input_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
    output_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
    device: str | torch.device,
    dtype: str = "float32",
    registry: Registry | None = None,
    initialization_seed: int | None = None,
    limits: Mapping[str, int] | None = None,
    input_dtype: str | Mapping[str, str] | None = None,
    checkpoint: bool | Sequence[str] = False,
    init_policy: str = "default",
) -> Network:
    """Capture trusted Python exactly once, then construct the resolved network."""
    return _network(
        "resolve_callable",
        fn,
        input_shape=input_shape,
        output_shape=output_shape,
        device=device,
        dtype=dtype,
        registry=registry,
        initialization_seed=initialization_seed,
        limits=limits,
        input_dtype=input_dtype,
        checkpoint=checkpoint,
        init_policy=init_policy,
    )


def load_weights(
    model: GraphModule | Network,
    source: str | Path | dict[str, torch.Tensor] | Mapping[str, torch.Tensor],
    *,
    key_map: Mapping[str, str] | Callable[[str], str] | None = None,
    strict: bool = True,
) -> None:
    """Load external checkpoint state dict into an HNDL model with key remapping."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix == ".safetensors":
            try:
                from safetensors.torch import load_file  # type: ignore
                state_dict = load_file(str(path))
            except ImportError:
                raise HNDLError("E_RUNTIME", "safetensors package required to load .safetensors files")
        else:
            state_dict = torch.load(path, map_location="cpu", weights_only=True)
    elif isinstance(source, Mapping):
        state_dict = dict(source)
    else:
        raise TypeError(f"source must be a path or state dict Mapping, got {type(source).__name__}")

    target_keys = set(model.state_dict().keys())
    remapped = {}
    for k, v in state_dict.items():
        if key_map is not None:
            if callable(key_map):
                new_k = key_map(k)
            else:
                new_k = k
                for prefix, repl in key_map.items():
                    if k.startswith(prefix):
                        new_k = repl + k[len(prefix):]
                        break
        else:
            new_k = k

        if new_k in target_keys:
            remapped[new_k] = v
        elif f"nodes.n_{new_k}" in target_keys:
            remapped[f"nodes.n_{new_k}"] = v
        elif f"nodes.{new_k}" in target_keys:
            remapped[f"nodes.{new_k}"] = v
        else:
            remapped[new_k] = v

    with model.allow_state_mutation():
        model.load_state_dict(remapped, strict=strict)


@dataclass(frozen=True)
class KeyMatch:
    """One matched source-to-target parameter key pair."""

    source_key: str
    target_key: str
    source_node: str | None
    target_node: str | None
    tier: int
    score: float
    shape: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_key": self.source_key,
            "target_key": self.target_key,
            "source_node": self.source_node,
            "target_node": self.target_node,
            "tier": int(self.tier),
            "score": float(self.score),
            "shape": list(self.shape),
        }


@dataclass(frozen=True)
class WeightMatchReceipt:
    """Structured receipt describing matched, unmatched, and ambiguous weights."""

    matched: tuple[KeyMatch, ...]
    unmatched_target: tuple[str, ...]
    unmatched_source: tuple[str, ...]
    ambiguous: tuple[dict[str, Any], ...]
    buffers_loaded: tuple[str, ...]
    buffers_unmatched_target: tuple[str, ...]
    matched_param_count: int
    total_target_param_count: int
    new_param_count: int
    dropped_source_param_count: int
    alignment: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "matched": [m.to_dict() for m in self.matched],
            "unmatched_target": list(self.unmatched_target),
            "unmatched_source": list(self.unmatched_source),
            "ambiguous": [_json_plain(entry) for entry in self.ambiguous],
            "buffers_loaded": list(self.buffers_loaded),
            "buffers_unmatched_target": list(self.buffers_unmatched_target),
            "matched_param_count": int(self.matched_param_count),
            "total_target_param_count": int(self.total_target_param_count),
            "new_param_count": int(self.new_param_count),
            "dropped_source_param_count": int(self.dropped_source_param_count),
            "alignment": _json_plain(self.alignment) if self.alignment is not None else None,
        }


_RE_TRAILING_AUTO = re.compile(r"_n[0-9]+$")
_RE_BARE_AUTO = re.compile(r"^n[0-9]+$")


def _dtype_compatible(src: torch.Tensor, dst: torch.Tensor) -> bool:
    """Enforce floating/integer/bool/complex dtype family compatibility."""
    if dst.is_floating_point():
        return src.is_floating_point()
    if dst.is_complex():
        return src.is_complex()
    if dst.dtype == torch.bool:
        return src.dtype == torch.bool
    return not src.is_floating_point() and not src.is_complex() and src.dtype != torch.bool


def _parse_node_subpath(
    key: str,
    known_node_ids: set[str] | None = None,
) -> tuple[str | None, str]:
    """Extract ``(node_id, subpath)`` from a state-dict key with prefix normalization."""
    rest: str | None = None
    if key.startswith("nodes.n_"):
        rest = key[8:]
    elif ".nodes.n_" in key:
        rest = key.split(".nodes.n_", 1)[1]
    elif key.startswith("n_"):
        cand = key[2:]
        nid, sep, sub = cand.partition(".")
        if sep and (known_node_ids is None or nid in known_node_ids):
            return nid, sub
    if rest is not None:
        nid, sep, sub = rest.partition(".")
        if sep and (known_node_ids is None or nid in known_node_ids):
            return nid, sub
        return None, key
    if known_node_ids is not None:
        nid, sep, sub = key.partition(".")
        if sep and nid in known_node_ids:
            return nid, sub
    return None, key


def _normalize_to_target_key(key: str, target_keys: set[str]) -> str:
    """Normalize wrapper/node prefixes (``nodes.n_``, ``network.nodes.n_``, etc.) to a target key."""
    if key in target_keys:
        return key
    for prefix in ("network.", "module.", "model."):
        if key.startswith(prefix):
            stripped = key[len(prefix):]
            if stripped in target_keys:
                return stripped
    if ".nodes.n_" in key:
        cand = "nodes.n_" + key.split(".nodes.n_", 1)[1]
        if cand in target_keys:
            return cand
    if key.startswith("n_"):
        cand = "nodes." + key
        if cand in target_keys:
            return cand
    cand = "nodes.n_" + key
    if cand in target_keys:
        return cand
    return key


def _strip_auto_id(node_id: str) -> str:
    if _RE_BARE_AUTO.match(node_id):
        return ""
    return _RE_TRAILING_AUTO.sub("", node_id)


def _tensor_storage_key(tensor: torch.Tensor) -> tuple[Any, ...] | None:
    if tensor.numel() == 0:
        return None
    try:
        ptr = tensor.untyped_storage().data_ptr()
    except Exception:
        return None
    if ptr == 0:
        return None
    return (tensor.device, ptr, int(tensor.storage_offset()), tuple(tensor.shape), tuple(tensor.stride()))


def _plan_state_dict_match(
    model: nn.Module,
    state_dict: Mapping[str, torch.Tensor],
    *,
    source_plan: ResolvedPlan | None = None,
    source_buffers: Mapping[str, torch.Tensor] | None = None,
    min_similarity: float = 0.45,
    strict_ambiguous: bool = False,
    copy_buffers: bool = True,
) -> tuple[
    WeightMatchReceipt,
    list[tuple[torch.Tensor, torch.Tensor]],
    list[tuple[torch.Tensor, torch.Tensor]],
]:
    if not isinstance(state_dict, Mapping):
        raise TypeError(f"state_dict must be a Mapping, got {type(state_dict).__name__}")
    if source_buffers is not None and not isinstance(source_buffers, Mapping):
        raise TypeError(f"source_buffers must be a Mapping or None, got {type(source_buffers).__name__}")

    target_plan = getattr(model, "plan", None)
    if source_plan is not None and target_plan is None:
        raise TypeError("model must be an HNDL GraphModule/Network with a .plan when source_plan is provided")

    target_node_ids: set[str] | None = (
        {n.id for n in target_plan.nodes} if target_plan is not None else None
    )
    target_tied_paths: set[tuple[str, str]] = set()
    target_tied_wildcards: list[tuple[str, str]] = []
    if target_plan is not None:
        for node in target_plan.nodes:
            for target_p in node.parameter_ties:
                if target_p == "*" or target_p.endswith(".*"):
                    target_tied_wildcards.append((node.id, "" if target_p == "*" else target_p[:-1]))
                else:
                    target_tied_paths.add((node.id, target_p))

    def _is_target_tied(nid: str | None, sub: str) -> bool:
        if nid is None:
            return False
        if (nid, sub) in target_tied_paths:
            return True
        return any(w_nid == nid and (w_pfx == "" or sub.startswith(w_pfx)) for w_nid, w_pfx in target_tied_wildcards)

    # Collect unique canonical target parameters (respecting parameter ties)
    target_params: list[tuple[str, nn.Parameter, str | None, str]] = []
    seen_param_ids: set[int] = set()
    for t_key, t_param in model.named_parameters(remove_duplicate=False):
        t_nid, t_sub = _parse_node_subpath(t_key, target_node_ids)
        if id(t_param) in seen_param_ids or _is_target_tied(t_nid, t_sub):
            continue
        seen_param_ids.add(id(t_param))
        target_params.append((t_key, t_param, t_nid, t_sub))

    # Collect unique target buffers
    target_bufs: list[tuple[str, torch.Tensor, str | None, str]] = []
    seen_buf_ids: set[int] = set()
    for b_key, b_tensor in model.named_buffers(remove_duplicate=False):
        if b_tensor is None or id(b_tensor) in seen_buf_ids:
            continue
        # Derived geometry and scratch buffers belong to the target architecture.
        path, _, name = b_key.rpartition(".")
        if name in model.get_submodule(path)._non_persistent_buffers_set:
            continue
        seen_buf_ids.add(id(b_tensor))
        b_nid, b_sub = _parse_node_subpath(b_key, target_node_ids)
        target_bufs.append((b_key, b_tensor, b_nid, b_sub))

    # Filter state_dict & source_buffers to Tensor values deterministically
    src_tensors: dict[str, torch.Tensor] = {
        k: v for k, v in state_dict.items() if isinstance(v, torch.Tensor)
    }
    src_buf_tensors: dict[str, torch.Tensor] = (
        {k: v for k, v in source_buffers.items() if isinstance(v, torch.Tensor)}
        if source_buffers is not None
        else {}
    )

    matched: list[KeyMatch] = []
    unmatched_target: list[str] = []
    buffers_loaded: list[str] = []
    buffers_unmatched_target: list[str] = []
    param_copy_ops: list[tuple[torch.Tensor, torch.Tensor]] = []
    buf_copy_ops: list[tuple[torch.Tensor, torch.Tensor]] = []
    consumed_source_keys: set[str] = set()
    consumed_storage_keys: set[tuple[Any, ...]] = set()
    matched_param_count = 0
    total_target_param_count = sum(p.numel() for _, p, _, _ in target_params)
    new_param_count = 0

    alignment_dict: dict[str, Any] | None = None
    ambiguous: tuple[dict[str, Any], ...] = ()
    source_tied_paths: set[tuple[str, str]] = set()

    if source_plan is not None:
        plan_alignment = align_plans(
            source_plan,
            target_plan,
            min_similarity=min_similarity,
            strict_ambiguous=strict_ambiguous,
        )
        alignment_dict = plan_alignment.to_dict()
        ambiguous = plan_alignment.ambiguous
        target_to_source = plan_alignment.target_to_source()

        source_node_ids = {n.id for n in source_plan.nodes}
        source_tie_owner: dict[tuple[str, str], tuple[str, str]] = {}
        source_tie_wildcards: list[tuple[str, str, str, str]] = []
        for s_node in source_plan.nodes:
            for tp, ref in s_node.parameter_ties.items():
                if "." in ref:
                    owner_nid, owner_sub = ref.split(".", 1)
                    if tp == "*" or tp.endswith(".*"):
                        tp_pfx = "" if tp == "*" else tp[:-1]
                        sp_pfx = "" if owner_sub == "*" else owner_sub[:-1]
                        source_tie_wildcards.append((s_node.id, tp_pfx, owner_nid, sp_pfx))
                    else:
                        source_tied_paths.add((s_node.id, tp))
                        source_tie_owner[(s_node.id, tp)] = (owner_nid, owner_sub)

        def _is_source_tied(s_nid: str | None, s_sub: str) -> bool:
            if s_nid is None:
                return False
            if (s_nid, s_sub) in source_tied_paths:
                return True
            return any(wn == s_nid and (wp == "" or s_sub.startswith(wp)) for wn, wp, _, _ in source_tie_wildcards)

        src_by_pair: dict[tuple[str, str], tuple[str, torch.Tensor]] = {}
        for s_key, s_val in src_tensors.items():
            s_nid, s_sub = _parse_node_subpath(s_key, source_node_ids)
            if s_nid is not None and (s_nid, s_sub) not in src_by_pair:
                src_by_pair[(s_nid, s_sub)] = (s_key, s_val)

        src_buf_by_pair: dict[tuple[str, str], tuple[str, torch.Tensor, bool]] = {}
        for s_key, s_val in src_buf_tensors.items():
            s_nid, s_sub = _parse_node_subpath(s_key, source_node_ids)
            if s_nid is not None and (s_nid, s_sub) not in src_buf_by_pair:
                src_buf_by_pair[(s_nid, s_sub)] = (s_key, s_val, False)
        for s_key, s_val in src_tensors.items():
            s_nid, s_sub = _parse_node_subpath(s_key, source_node_ids)
            if s_nid is not None and (s_nid, s_sub) not in src_buf_by_pair:
                src_buf_by_pair[(s_nid, s_sub)] = (s_key, s_val, True)

        def _lookup_source_param(src_nid: str, subpath: str) -> tuple[str, torch.Tensor] | None:
            hit = src_by_pair.get((src_nid, subpath))
            if hit is not None:
                return hit
            owner = source_tie_owner.get((src_nid, subpath))
            if owner is not None:
                return src_by_pair.get(owner)
            for wn, wp, owner_nid, sp_pfx in source_tie_wildcards:
                if wn == src_nid and (wp == "" or subpath.startswith(wp)):
                    mapped_sub = sp_pfx + subpath[len(wp):]
                    return src_by_pair.get((owner_nid, mapped_sub))
            return None

        # Match parameters via aligned nodes
        for t_key, t_param, t_nid, t_sub in target_params:
            node_match = target_to_source.get(t_nid) if t_nid is not None else None
            hit = _lookup_source_param(node_match.source_node, t_sub) if node_match is not None else None
            if (
                hit is not None
                and tuple(hit[1].shape) == tuple(t_param.shape)
                and _dtype_compatible(hit[1], t_param)
            ):
                orig_s_key, s_tensor = hit
                matched.append(
                    KeyMatch(
                        source_key=orig_s_key,
                        target_key=t_key,
                        source_node=node_match.source_node,
                        target_node=t_nid,
                        tier=node_match.tier,
                        score=node_match.score,
                        shape=tuple(t_param.shape),
                    )
                )
                param_copy_ops.append((t_param, s_tensor))
                consumed_source_keys.add(orig_s_key)
                s_storage = _tensor_storage_key(s_tensor)
                if s_storage is not None:
                    consumed_storage_keys.add(s_storage)
                matched_param_count += t_param.numel()
            else:
                unmatched_target.append(t_key)
                new_param_count += t_param.numel()

        # Match buffers via aligned nodes
        for b_key, b_tensor, b_nid, b_sub in target_bufs:
            node_match = target_to_source.get(b_nid) if b_nid is not None else None
            hit_buf = src_buf_by_pair.get((node_match.source_node, b_sub)) if node_match is not None else None
            compatible = (
                hit_buf is not None
                and tuple(hit_buf[1].shape) == tuple(b_tensor.shape)
                and _dtype_compatible(hit_buf[1], b_tensor)
            )
            if compatible and hit_buf is not None:
                orig_s_key, s_buf, from_state_dict = hit_buf
                if from_state_dict:
                    consumed_source_keys.add(orig_s_key)
                if copy_buffers:
                    buffers_loaded.append(b_key)
                    buf_copy_ops.append((b_tensor, s_buf))
                else:
                    buffers_unmatched_target.append(b_key)
            else:
                buffers_unmatched_target.append(b_key)

        # Compute unmatched_source & dropped_source_param_count (excluding tied aliases)
        unmatched_source_list: list[str] = []
        dropped_source_param_count = 0
        seen_dropped_storage: set[tuple[Any, ...]] = set()
        for s_key, s_val in src_tensors.items():
            if s_key in consumed_source_keys:
                continue
            s_nid, s_sub = _parse_node_subpath(s_key, source_node_ids)
            if _is_source_tied(s_nid, s_sub):
                continue
            s_storage = _tensor_storage_key(s_val)
            if s_storage is not None and s_storage in consumed_storage_keys:
                continue
            unmatched_source_list.append(s_key)
            if s_storage is None or s_storage not in seen_dropped_storage:
                dropped_source_param_count += s_val.numel()
                if s_storage is not None:
                    seen_dropped_storage.add(s_storage)
    else:
        # Tier 4 fallback: state-dict-only matching (no source_plan)
        target_param_keys = {t_key for t_key, _, _, _ in target_params}
        target_buf_keys = {b_key for b_key, _, _, _ in target_bufs}
        all_target_keys = target_param_keys | target_buf_keys

        # Pass 4a: Exact key match (with prefix normalization) + shape & dtype gate
        norm_to_src: dict[str, tuple[str, torch.Tensor]] = {}
        for s_key, s_val in src_tensors.items():
            norm_k = _normalize_to_target_key(s_key, all_target_keys)
            if norm_k not in norm_to_src:
                norm_to_src[norm_k] = (s_key, s_val)

        matched_by_tkey: dict[str, tuple[KeyMatch, torch.Tensor, torch.Tensor]] = {}
        rem_target_params: list[tuple[str, nn.Parameter, str | None, str]] = []

        for t_key, t_param, t_nid, t_sub in target_params:
            hit = norm_to_src.get(t_key)
            if (
                hit is not None
                and hit[0] not in consumed_source_keys
                and tuple(hit[1].shape) == tuple(t_param.shape)
                and _dtype_compatible(hit[1], t_param)
            ):
                orig_s_key, s_tensor = hit
                s_nid, _ = _parse_node_subpath(orig_s_key, None)
                km = KeyMatch(
                    source_key=orig_s_key,
                    target_key=t_key,
                    source_node=s_nid,
                    target_node=t_nid,
                    tier=4,
                    score=1.0,
                    shape=tuple(t_param.shape),
                )
                matched_by_tkey[t_key] = (km, t_param, s_tensor)
                consumed_source_keys.add(orig_s_key)
                s_storage = _tensor_storage_key(s_tensor)
                if s_storage is not None:
                    consumed_storage_keys.add(s_storage)
            else:
                rem_target_params.append((t_key, t_param, t_nid, t_sub))

        # Pass 4b: Unique stripped-auto-ID key match + shape & dtype gate
        if rem_target_params:
            src_stripped: dict[tuple[str, str, tuple[int, ...]], list[tuple[str, torch.Tensor, str | None]]] = {}
            for s_key, s_val in src_tensors.items():
                if s_key in consumed_source_keys:
                    continue
                s_nid, s_sub = _parse_node_subpath(s_key, None)
                if s_nid is None:
                    continue
                strip_key = (_strip_auto_id(s_nid), s_sub, tuple(s_val.shape))
                src_stripped.setdefault(strip_key, []).append((s_key, s_val, s_nid))

            tgt_stripped: dict[tuple[str, str, tuple[int, ...]], list[tuple[str, nn.Parameter, str | None]]] = {}
            for t_key, t_param, t_nid, t_sub in rem_target_params:
                if t_nid is None:
                    continue
                strip_key = (_strip_auto_id(t_nid), t_sub, tuple(t_param.shape))
                tgt_stripped.setdefault(strip_key, []).append((t_key, t_param, t_nid))

            for strip_key, t_items in tgt_stripped.items():
                if len(t_items) != 1:
                    continue
                s_items = src_stripped.get(strip_key)
                if not s_items or len(s_items) != 1:
                    continue
                t_key, t_param, t_nid = t_items[0]
                orig_s_key, s_tensor, s_nid = s_items[0]
                if orig_s_key in consumed_source_keys or not _dtype_compatible(s_tensor, t_param):
                    continue
                km = KeyMatch(
                    source_key=orig_s_key,
                    target_key=t_key,
                    source_node=s_nid,
                    target_node=t_nid,
                    tier=4,
                    score=0.8,
                    shape=tuple(t_param.shape),
                )
                matched_by_tkey[t_key] = (km, t_param, s_tensor)
                consumed_source_keys.add(orig_s_key)
                s_storage = _tensor_storage_key(s_tensor)
                if s_storage is not None:
                    consumed_storage_keys.add(s_storage)

        for t_key, t_param, _, _ in target_params:
            entry = matched_by_tkey.get(t_key)
            if entry is not None:
                km, tp, st = entry
                matched.append(km)
                param_copy_ops.append((tp, st))
                matched_param_count += tp.numel()
            else:
                unmatched_target.append(t_key)
                new_param_count += t_param.numel()

        # Buffers under Tier 4: exact normalized match, then unique stripped-auto-ID match
        norm_buf_src: dict[str, tuple[str, torch.Tensor, bool]] = {}
        for s_key, s_val in src_buf_tensors.items():
            norm_k = _normalize_to_target_key(s_key, target_buf_keys)
            if norm_k not in norm_buf_src:
                norm_buf_src[norm_k] = (s_key, s_val, False)
        for s_key, s_val in src_tensors.items():
            if s_key in consumed_source_keys:
                continue
            norm_k = _normalize_to_target_key(s_key, target_buf_keys)
            if norm_k not in norm_buf_src:
                norm_buf_src[norm_k] = (s_key, s_val, True)

        buf_matched_map: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        rem_target_bufs: list[tuple[str, torch.Tensor, str | None, str]] = []
        used_buf_keys: set[tuple[bool, str]] = set()

        for b_key, b_tensor, b_nid, b_sub in target_bufs:
            hit_buf = norm_buf_src.get(b_key)
            if (
                hit_buf is not None
                and tuple(hit_buf[1].shape) == tuple(b_tensor.shape)
                and _dtype_compatible(hit_buf[1], b_tensor)
            ):
                orig_s_key, s_buf, from_sd = hit_buf
                if from_sd:
                    consumed_source_keys.add(orig_s_key)
                used_buf_keys.add((from_sd, orig_s_key))
                buf_matched_map[b_key] = (b_tensor, s_buf)
            else:
                rem_target_bufs.append((b_key, b_tensor, b_nid, b_sub))

        if rem_target_bufs:
            src_buf_stripped: dict[tuple[str, str, tuple[int, ...]], list[tuple[str, torch.Tensor, bool]]] = {}
            for from_sd, pool in ((False, src_buf_tensors), (True, src_tensors)):
                for s_key, s_val in pool.items():
                    if (from_sd and s_key in consumed_source_keys) or (from_sd, s_key) in used_buf_keys:
                        continue
                    s_nid, s_sub = _parse_node_subpath(s_key, None)
                    if s_nid is None:
                        continue
                    sk = (_strip_auto_id(s_nid), s_sub, tuple(s_val.shape))
                    src_buf_stripped.setdefault(sk, []).append((s_key, s_val, from_sd))

            tgt_buf_stripped: dict[tuple[str, str, tuple[int, ...]], list[tuple[str, torch.Tensor]]] = {}
            for b_key, b_tensor, b_nid, b_sub in rem_target_bufs:
                if b_nid is None:
                    continue
                sk = (_strip_auto_id(b_nid), b_sub, tuple(b_tensor.shape))
                tgt_buf_stripped.setdefault(sk, []).append((b_key, b_tensor))

            for sk, t_items in tgt_buf_stripped.items():
                if len(t_items) != 1:
                    continue
                s_items = src_buf_stripped.get(sk)
                if not s_items or len(s_items) != 1:
                    continue
                b_key, b_tensor = t_items[0]
                orig_s_key, s_buf, from_sd = s_items[0]
                if not _dtype_compatible(s_buf, b_tensor):
                    continue
                if from_sd:
                    consumed_source_keys.add(orig_s_key)
                buf_matched_map[b_key] = (b_tensor, s_buf)

        for b_key, _, _, _ in target_bufs:
            if b_key in buf_matched_map and copy_buffers:
                buffers_loaded.append(b_key)
                buf_copy_ops.append(buf_matched_map[b_key])
            else:
                buffers_unmatched_target.append(b_key)

        unmatched_source_list = []
        dropped_source_param_count = 0
        seen_dropped_storage = set()
        for s_key, s_val in src_tensors.items():
            if s_key in consumed_source_keys:
                continue
            s_storage = _tensor_storage_key(s_val)
            if s_storage is not None and s_storage in consumed_storage_keys:
                continue
            unmatched_source_list.append(s_key)
            if s_storage is None or s_storage not in seen_dropped_storage:
                dropped_source_param_count += s_val.numel()
                if s_storage is not None:
                    seen_dropped_storage.add(s_storage)

    receipt = WeightMatchReceipt(
        matched=tuple(matched),
        unmatched_target=tuple(unmatched_target),
        unmatched_source=tuple(unmatched_source_list),
        ambiguous=ambiguous,
        buffers_loaded=tuple(buffers_loaded),
        buffers_unmatched_target=tuple(buffers_unmatched_target),
        matched_param_count=matched_param_count,
        total_target_param_count=total_target_param_count,
        new_param_count=new_param_count,
        dropped_source_param_count=dropped_source_param_count,
        alignment=alignment_dict,
    )
    return receipt, param_copy_ops, buf_copy_ops


def _refresh_after_inplace_weight_load(model: nn.Module) -> None:
    """Invalidate derived operator caches and GraphModule watch/validation state after in-place copies."""
    for sub in model.modules():
        if getattr(sub, "_weight_absorption", False) and hasattr(sub, "absorb_weights"):
            sub.absorb_weights()
        if getattr(sub, "_hndl_packing", False):
            from .operators._packing import clear_packed_cache

            clear_packed_cache(sub)
        freq_cache = getattr(sub, "_freq_cache", None)
        if isinstance(freq_cache, dict):
            freq_cache.clear()
    if isinstance(model, GraphModule):
        global _watch_generation
        _watch_generation = next(_ticks)
        model.rebind_state()


def match_state_dict(
    model: GraphModule | Network,
    state_dict: Mapping[str, torch.Tensor],
    *,
    source_plan: ResolvedPlan | None = None,
    source_buffers: Mapping[str, torch.Tensor] | None = None,
    min_similarity: float = 0.45,
    strict_ambiguous: bool = False,
) -> WeightMatchReceipt:
    """Compute a deterministic weight-matching plan without mutating ``model``."""
    receipt, _, _ = _plan_state_dict_match(
        model,
        state_dict,
        source_plan=source_plan,
        source_buffers=source_buffers,
        min_similarity=min_similarity,
        strict_ambiguous=strict_ambiguous,
        copy_buffers=True,
    )
    return receipt


def load_matched_state_dict(
    model: GraphModule | Network,
    state_dict: Mapping[str, torch.Tensor],
    *,
    source_plan: ResolvedPlan | None = None,
    source_buffers: Mapping[str, torch.Tensor] | None = None,
    min_similarity: float = 0.45,
    strict_ambiguous: bool = False,
    copy_buffers: bool = True,
) -> WeightMatchReceipt:
    """Transfer matching weights (and optionally buffers) into ``model`` strictly in-place.

    Every matched tensor is copied with ``target.copy_(src.detach().to(...))``
    under ``torch.no_grad()``, preserving every live parameter object's ``id(p)``
    and optimizer/wrapper references.
    """
    receipt, param_copy_ops, buf_copy_ops = _plan_state_dict_match(
        model,
        state_dict,
        source_plan=source_plan,
        source_buffers=source_buffers,
        min_similarity=min_similarity,
        strict_ambiguous=strict_ambiguous,
        copy_buffers=copy_buffers,
    )
    with torch.no_grad():
        for target_param, src_tensor in param_copy_ops:
            target_param.copy_(src_tensor.detach().to(device=target_param.device, dtype=target_param.dtype))
        if copy_buffers:
            for target_buf, src_buf in buf_copy_ops:
                target_buf.copy_(src_buf.detach().to(device=target_buf.device, dtype=target_buf.dtype))
    _refresh_after_inplace_weight_load(model)
    return receipt


def _find_flow_inverse_plan(plan: ResolvedPlan, *, input_name: str = "x"):
    """Analyze a plan for an invertible chain of flow_block@1 layers.

    Returns ``(x_port, other_inputs, cond_nodes, steps)`` where ``cond_nodes``
    are the ``x``-independent conditioning nodes needed in forward order and
    ``steps`` is a list of ``(kind, node, extra)`` tuples in reverse topological
    order from latent ``z`` back to data ``x``.
    """
    if input_name in plan.inputs:
        x_port = input_name
    elif input_name == "x" and len(plan.inputs) == 1:
        x_port = next(iter(plan.inputs))
    else:
        raise HNDLError(
            "E_BINDING",
            f"invert_flow input_name={input_name!r} is not an external input of the plan; "
            f"available inputs are {tuple(plan.inputs)}",
        )
    other_inputs = tuple(p for p in plan.inputs if p != x_port)
    x_ref = f"input:{x_port}"
    nodes_by_id = {node.id: node for node in plan.nodes}

    x_dependent_refs = {x_ref}
    cond_nodes_all = []
    for node in plan.nodes:
        if any(ref in x_dependent_refs for ref in node.inputs.values()):
            for port in node.outputs:
                x_dependent_refs.add(f"node:{node.id}/{port}")
        else:
            cond_nodes_all.append(node)

    if "z" in plan.outputs:
        z_out_ref = plan.outputs["z"]["ref"]
    elif len(plan.outputs) == 1:
        z_out_ref = next(iter(plan.outputs.values()))["ref"]
    else:
        flow_z_candidates = []
        for out_name, entry in plan.outputs.items():
            ref = entry["ref"]
            if ref.startswith("node:") and ref.endswith("/z"):
                nid = ref.removeprefix("node:").split("/", 1)[0]
                if nid in nodes_by_id and nodes_by_id[nid].op == FLOW_BLOCK_OP:
                    flow_z_candidates.append(ref)
        if len(flow_z_candidates) == 1:
            z_out_ref = flow_z_candidates[0]
        else:
            rank3_candidates = [
                entry["ref"]
                for out_name, entry in plan.outputs.items()
                if out_name != "log_det" and entry["ref"] in x_dependent_refs and len(entry["shape"]) == 3
            ]
            if len(rank3_candidates) == 1:
                z_out_ref = rank3_candidates[0]
            else:
                raise HNDLError(
                    "E_UNSUPPORTED",
                    "invert_flow could not uniquely identify the latent output port; name it 'z' or return a single latent output",
                )

    steps = []
    needed_cond_refs: set[str] = set()
    cur_ref = z_out_ref
    seen_refs: set[str] = set()
    flow_count = 0
    while cur_ref != x_ref:
        if cur_ref in seen_refs:
            raise HNDLError("E_UNSUPPORTED", "invert_flow encountered a cycle while tracing the latent path")
        seen_refs.add(cur_ref)
        if not cur_ref.startswith("node:") or "/" not in cur_ref:
            raise HNDLError(
                "E_UNSUPPORTED",
                f"invert_flow latent path reached {cur_ref!r} instead of input {x_ref!r}",
            )
        nid, port = cur_ref.removeprefix("node:").split("/", 1)
        node = nodes_by_id.get(nid)
        if node is None:
            raise HNDLError("E_UNSUPPORTED", f"invert_flow could not find node {nid!r}")
        if node.op == FLOW_BLOCK_OP and port == "z":
            for c in node.args["const_ports"]:
                c_ref = node.inputs[c]
                if c_ref in x_dependent_refs:
                    raise HNDLError(
                        "E_UNSUPPORTED",
                        f"invert_flow cannot invert flow_block {node.id!r} whose const port {c!r} depends on {x_port!r}",
                        node=node.id,
                    )
                needed_cond_refs.add(c_ref)
            steps.append(("flow", node, None))
            flow_count += 1
            cur_ref = node.inputs["x"]
        elif node.op == "identity@1":
            cur_ref = node.inputs["x"]
        elif node.op == "flip@1":
            steps.append(("flip", node, int(node.args["dim"])))
            cur_ref = node.inputs["x"]
        elif node.op == "scale@1" and float(node.args["factor"]) != 0.0:
            steps.append(("scale", node, float(node.args["factor"])))
            cur_ref = node.inputs["x"]
        elif node.op == "add@1":
            a_ref, b_ref = node.inputs["a"], node.inputs["b"]
            if a_ref in x_dependent_refs and b_ref not in x_dependent_refs:
                steps.append(("add_const", node, b_ref))
                needed_cond_refs.add(b_ref)
                cur_ref = a_ref
            elif b_ref in x_dependent_refs and a_ref not in x_dependent_refs:
                steps.append(("add_const", node, a_ref))
                needed_cond_refs.add(a_ref)
                cur_ref = b_ref
            else:
                raise HNDLError(
                    "E_UNSUPPORTED",
                    f"invert_flow cannot invert add node {node.id!r} on the latent path",
                    node=node.id,
                )
        elif node.op == "sub@1":
            a_ref, b_ref = node.inputs["a"], node.inputs["b"]
            if a_ref in x_dependent_refs and b_ref not in x_dependent_refs:
                steps.append(("sub_const", node, b_ref))
                needed_cond_refs.add(b_ref)
                cur_ref = a_ref
            else:
                raise HNDLError(
                    "E_UNSUPPORTED",
                    f"invert_flow cannot invert sub node {node.id!r} on the latent path",
                    node=node.id,
                )
        else:
            raise HNDLError(
                "E_UNSUPPORTED",
                f"invert_flow cannot invert node {node.id!r} ({node.op}) on the latent path",
                node=node.id,
            )

    if flow_count == 0:
        raise HNDLError("E_UNSUPPORTED", "invert_flow requires at least one flow_block@1 node on the latent path")

    # Keep only the x-independent conditioning nodes transitively needed by steps.
    needed_ids: set[str] = set()
    stack = list(needed_cond_refs)
    while stack:
        ref = stack.pop()
        if ref.startswith("node:") and "/" in ref:
            nid = ref.removeprefix("node:").split("/", 1)[0]
            if nid not in needed_ids and nid in nodes_by_id:
                needed_ids.add(nid)
                stack.extend(nodes_by_id[nid].inputs.values())
    needed_cond_nodes = tuple(node for node in cond_nodes_all if node.id in needed_ids)
    return x_port, other_inputs, needed_cond_nodes, tuple(steps)


def _node_port_order(plan: ResolvedPlan, node) -> tuple[str, ...]:
    if node.op == LOOP_OP:
        return tuple(node.args["state_ports"]) + tuple(node.args["const_ports"])
    if node.op == MOE_BLOCK_OP:
        return ("x", *tuple(node.args["const_ports"]))
    if node.op == ROUTE_BLOCK_OP:
        return ("x", "route_ids", *tuple(node.args["const_ports"]))
    if node.op == TTT_BLOCK_OP:
        return tuple(p for p in ("q", "k", "v", "lr", "decay", "momentum") if p in node.inputs)
    if node.op == FLOW_BLOCK_OP:
        return ("x", *tuple(node.args["const_ports"]))
    if node.op == GRAD_BLOCK_OP:
        return ("x", *tuple(node.args["const_ports"]))
    if node.op == JVP_BLOCK_OP:
        num_p = int(node.args["num_primals"])
        return (*jvp_primal_ports(num_p), *jvp_tangent_ports(num_p), *tuple(node.args["const_ports"]))
    registry = plan.registry
    if registry is None:
        from .registry import Registry
        registry = Registry.builtins()
    return registry.by_identity(node.op).input_ports_for(node.args, node.inputs)


def invert_flow(
    model: nn.Module,
    z: torch.Tensor,
    *,
    input_name: str = "x",
    use_cache: bool | None = None,
    **extra_inputs: torch.Tensor,
) -> torch.Tensor:
    """Invert a single ``FlowBlockModule`` or a multi-block flow ``GraphModule`` from latent ``z`` to data ``x``.

    Walks the chain of ``flow_block@1`` layers in reverse topological order,
    evaluating any ``x``-independent conditioning stem on ``extra_inputs`` first
    and passing each flow block's ``const`` tensors into ``block.inverse(...)``.
    Accepts ``FlowBlockModule``, ``GraphModule``/``Network``, ``PreparedNetwork``,
    and ``ExportModule``.
    """
    if isinstance(model, FlowBlockModule):
        return model.inverse(z, use_cache=use_cache, **extra_inputs)
    if hasattr(model, "source") and isinstance(model.source, GraphModule):
        model = model.source
    if not hasattr(model, "plan") or not hasattr(model, "nodes"):
        raise HNDLError(
            "E_ARGUMENT",
            f"invert_flow expects a FlowBlockModule, GraphModule, Network, PreparedNetwork, or ExportModule; got {type(model).__name__}",
        )
    plan = model.plan
    _, other_inputs, cond_nodes, steps = _find_flow_inverse_plan(plan, input_name=input_name)

    extra_set = set(extra_inputs)
    expected_set = set(other_inputs)
    if extra_set != expected_set:
        missing = sorted(expected_set - extra_set)
        unexpected = sorted(extra_set - expected_set)
        parts = []
        if missing:
            parts.append("missing " + ", ".join(missing))
        if unexpected:
            parts.append("unexpected " + ", ".join(unexpected))
        raise HNDLError("E_BINDING", f"invert_flow conditioning inputs mismatch: {'; '.join(parts)}")

    values: dict[str, torch.Tensor] = {f"input:{name}": extra_inputs[name] for name in other_inputs}
    port_orders = getattr(model, "_port_orders", None)
    for node in cond_nodes:
        layer = model.nodes[f"n_{node.id}"]
        order = port_orders[node.id] if port_orders is not None else _node_port_order(plan, node)
        bound = tuple(values[node.inputs[p]] for p in order)
        result = layer(*bound)
        if len(node.outputs) == 1:
            if isinstance(result, Mapping):
                values[f"node:{node.id}/{node.outputs[0]}"] = result[node.outputs[0]]
            elif isinstance(result, (tuple, list)):
                values[f"node:{node.id}/{node.outputs[0]}"] = result[0]
            else:
                values[f"node:{node.id}/{node.outputs[0]}"] = result
        else:
            if isinstance(result, Mapping):
                for port in node.outputs:
                    values[f"node:{node.id}/{port}"] = result[port]
            else:
                for port, val in zip(node.outputs, result):
                    values[f"node:{node.id}/{port}"] = val

    cur = z
    for kind, node, extra in steps:
        if kind == "flow":
            layer = model.nodes[f"n_{node.id}"]
            const_vals = {c: values[node.inputs[c]] for c in node.args["const_ports"]}
            cur = layer.inverse(cur, const=const_vals if const_vals else None, use_cache=use_cache)
        elif kind == "flip":
            cur = cur.flip(dims=(extra,))
        elif kind == "scale":
            cur = cur / extra
        elif kind == "add_const":
            cur = cur - values[extra]
        elif kind == "sub_const":
            cur = cur + values[extra]
    return cur


from .export import ExportModule, prepare_for_export  # noqa: E402


