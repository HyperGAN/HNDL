"""Bounded, monotone tensor-shape resolution without importing torch."""

from __future__ import annotations

from dataclasses import replace
from collections.abc import Mapping
import heapq
import keyword
import math
from math import prod
import re
import warnings

from .errors import HNDLError, source_location
from .operator import (COMPUTE_DTYPES, ELLIPSIS, INDEX_DTYPES, MAX_DIMENSION_LITERAL,
                       MAX_INTEGER_ARGUMENT, NodeView, SUPPORTED_RANKS, Sym)
from .registry import Registry, normalize_arguments
from .settings import (DEFAULT_INITIALIZATION, DEFAULT_TRAINABILITY, SCHEME_NAMES,
                      validate_initialization, validate_trainability)
from .types import (BATCH, EXTERNAL_INPUT, EXTERNAL_OUTPUT, FLOW_BLOCK_OP, GRAD_BLOCK_OP, JVP_BLOCK_OP, LOOP_OP,
                    MAX_EXTERNAL_PORTS, MAX_JVP_PRIMALS, MOE_BLOCK_OP, ROUTE_BLOCK_OP, STRUCTURED_OPS, TTT_BLOCK_OP,
                    Graph, Node, ResolvedNode, ResolvedPlan, _has_structured_node, _validate_port_name,
                    batch_multiple, format_shape, jvp_primal_ports, jvp_tangent_ports)


# Each default stops a real failure: an unbounded graph or port count, a typo
# that asks for a huge tensor or model (checked on the meta device before any
# allocation), or a relation that never settles. They are not budgets for
# legitimate networks; pass ``limits=`` to raise one.
DEFAULT_LIMITS = {
    "max_nodes": 4096, "max_edges": 16_384, "max_dimension": 1_048_576,
    "max_elements": 268_435_456, "max_state_bytes": 64 * 2**30,
    "max_iterations": 256,
}
_ID = re.compile(r"[a-z][a-z0-9_]*\Z")
_MAX_LOOP_DEPTH = 8
_LOOP_ARG_DEFAULTS = {
    "const_ports": (),
    "step_input": None,
    "step_dtype": "int64",
    "backprop_steps": None,
    "halt_port": None,
    "halt_mode": "ponder",
    "halt_threshold": 0.99,
    "kv_mode": "per_iteration",
}
_LOOP_ARG_KEYS = frozenset({"steps", "state_ports", *_LOOP_ARG_DEFAULTS})
_MOE_BLOCK_ARG_DEFAULTS = {
    "top_k": 2,
    "granularity": "sample",
    "scoring": "softmax",
    "routed_scaling_factor": 1.0,
    "router_bias": False,
    "const_ports": (),
}
_MOE_BLOCK_ARG_KEYS = frozenset({"experts", *_MOE_BLOCK_ARG_DEFAULTS})
_ROUTE_BLOCK_ARG_DEFAULTS = {
    "granularity": "token",
    "const_ports": (),
}
_ROUTE_BLOCK_ARG_KEYS = frozenset(_ROUTE_BLOCK_ARG_DEFAULTS)
_TTT_BLOCK_ARG_DEFAULTS = {
    "chunk_size": 16,
    "loss": "l2",
    "huber_delta": 1.0,
    "grad_clip": None,
    "default_lr": 0.1,
    "default_decay": 0.0,
    "default_momentum": 0.0,
}
_TTT_BLOCK_ARG_KEYS = frozenset(_TTT_BLOCK_ARG_DEFAULTS)
_TTT_REQUIRED_PORTS = ("q", "k", "v")
_TTT_OPTIONAL_PORTS = ("lr", "decay", "momentum")
_TTT_ALLOWED_PORTS = frozenset((*_TTT_REQUIRED_PORTS, *_TTT_OPTIONAL_PORTS))
_TTT_FORBIDDEN_BODY_ALIASES = frozenset({"batch_norm", "dropout", "drop_path", "moe", "pretrained"})
_FLOW_BLOCK_ARG_DEFAULTS = {
    "reverse": False,
    "scale_clamp": 5.0,
    "const_ports": (),
}
_FLOW_BLOCK_ARG_KEYS = frozenset(_FLOW_BLOCK_ARG_DEFAULTS)
_GRAD_BLOCK_ARG_DEFAULTS = {
    "create_graph": "auto",
    "const_ports": (),
}
_GRAD_BLOCK_ARG_KEYS = frozenset(_GRAD_BLOCK_ARG_DEFAULTS)
_GRAD_CREATE_GRAPH_CHOICES = ("auto", "always", "never")
_JVP_BLOCK_ARG_DEFAULTS = {
    "num_primals": 1,
    "stop_tangent_grad": False,
    "const_ports": (),
}
_JVP_BLOCK_ARG_KEYS = frozenset(_JVP_BLOCK_ARG_DEFAULTS)


def _branch_out_port(node_outputs: tuple[str, ...], branch_outputs: Mapping[str, object], port: str) -> str:
    if port in branch_outputs:
        return port
    if node_outputs == ("out",) and EXTERNAL_OUTPUT in branch_outputs:
        return EXTERNAL_OUTPUT
    return port


def _limits(overrides):
    result = dict(DEFAULT_LIMITS)
    if overrides is not None:
        if not isinstance(overrides, dict) or set(overrides) - result.keys():
            raise HNDLError("E_RESOURCE", f"Unknown resource limits; expected {', '.join(result)}")
        result.update(overrides)
    if any(type(value) is not int or value <= 0 for value in result.values()):
        raise HNDLError("E_RESOURCE", "All resource limits must be positive integers")
    return result


def _validate_port_reservations(ports, registry):
    ports = set(ports)
    keywords = sorted(name for name in ports if keyword.iskeyword(name))
    if keywords:
        raise HNDLError("E_SCHEMA", f"External port names must not be Python keywords: {', '.join(keywords)}")
    if "range" in ports:
        raise HNDLError("E_NAME", "External port names collide with reserved loop iterator: range")
    if "loop" in ports:
        raise HNDLError("E_NAME", "External port names collide with reserved construct: loop")
    if "route" in ports:
        raise HNDLError("E_NAME", "External port names collide with reserved construct: route")
    if "ttt_memory" in ports:
        raise HNDLError("E_NAME", "External port names collide with reserved construct: ttt_memory")
    if "affine_flow" in ports:
        raise HNDLError("E_NAME", "External port names collide with reserved construct: affine_flow")
    if "input_grad" in ports:
        raise HNDLError("E_NAME", "External port names collide with reserved construct: input_grad")
    if "jvp" in ports:
        raise HNDLError("E_NAME", "External port names collide with reserved construct: jvp")
    schemes = sorted(ports & SCHEME_NAMES)
    if schemes:
        raise HNDLError("E_NAME", f"External port names collide with initializer schemes: {', '.join(schemes)}")
    aliases = sorted(ports & set(registry.aliases))
    if aliases:
        raise HNDLError("E_NAME", f"External port names collide with operator aliases: {', '.join(aliases)}")


def _contract(shape, label, limits, *, multiples=False):
    """Validate one shape tuple. ``multiples`` admits a ``"k*B"`` batch entry.

    External contracts stay one plan batch (``"B"``, or a fixed positive
    integer); only the internal port contracts a batch-axis join or split
    produces may carry a multiple of it.
    """
    if not isinstance(shape, (tuple, list)) or len(shape) not in SUPPORTED_RANKS:
        ranks = ", ".join(map(str, SUPPORTED_RANKS))
        raise HNDLError("E_SCHEMA", f"{label} must include batch and have a supported rank ({ranks})")
    for axis, value in enumerate(shape):
        if axis == 0 and (value == BATCH or (multiples and batch_multiple(value) is not None)):
            continue
        if type(value) is not int or value <= 0:
            allowed = "'B' or 'k*B'" if axis == 0 and multiples else "'B'"
            raise HNDLError("E_SCHEMA", f"{label}[{axis}] must be positive, with only batch allowed to be {allowed}")
        if value > limits["max_dimension"]:
            raise HNDLError("E_RESOURCE", f"{label}[{axis}] exceeds max_dimension")
    if prod(shape[1:]) > limits["max_elements"]:
        raise HNDLError("E_RESOURCE", f"{label} per-example element count exceeds max_elements")
    return tuple(shape)


def _scope_prefixes(scope: str) -> list[str]:
    parts = scope.split("_")
    return ["_".join(parts[:i]) for i in range(len(parts), 0, -1)]


def _node_macro_scope(node: Node) -> str | None:
    if not isinstance(node.source, Mapping):
        return None
    macros = node.source.get("macros")
    if not macros:
        return None
    scopes = [entry["scope"] for entry in macros if isinstance(entry, Mapping) and isinstance(entry.get("scope"), str)]
    return "_".join(scopes) if scopes else None


def _validate_tie_pair(target_p: str, source_ref: str, node_id: str) -> tuple[str, str]:
    if not isinstance(target_p, str) or not isinstance(source_ref, str) or not target_p or "." not in source_ref:
        raise HNDLError("E_SCHEMA", f"Invalid tie reference {source_ref!r}", node=node_id)
    source_node_id, param = source_ref.split(".", 1)
    if not source_node_id or not param or "*" in source_node_id:
        raise HNDLError("E_SCHEMA", f"Invalid tie reference {source_ref!r}", node=node_id)
    tp_wild = target_p == "*" or target_p.endswith(".*")
    sp_wild = param == "*" or param.endswith(".*")
    if ("*" in target_p and not tp_wild) or ("*" in param and not sp_wild):
        raise HNDLError("E_SCHEMA", f"Wildcard ties only support '*' or 'prefix.*'; got {target_p!r} -> {source_ref!r}", node=node_id)
    if tp_wild != sp_wild:
        raise HNDLError("E_SCHEMA", f"Wildcard tie target and source must both use '*' or 'prefix.*'; got {target_p!r} -> {source_ref!r}", node=node_id)
    if tp_wild and target_p != "*":
        tp_pfx = target_p[:-2]
        if not tp_pfx or "*" in tp_pfx or tp_pfx.startswith(".") or tp_pfx.endswith(".") or ".." in tp_pfx:
            raise HNDLError("E_SCHEMA", f"Invalid wildcard tie target prefix {target_p!r}", node=node_id)
    if sp_wild and param != "*":
        sp_pfx = param[:-2]
        if not sp_pfx or "*" in sp_pfx or sp_pfx.startswith(".") or sp_pfx.endswith(".") or ".." in sp_pfx:
            raise HNDLError("E_SCHEMA", f"Invalid wildcard tie source prefix {param!r}", node=node_id)
    return source_node_id, param


def _resolve_node_ties(source, node_id, tie_scope, nodes_by_id, nodes_by_binding, binding_entries):
    tie = source["tie"]
    if isinstance(tie, str):
        if not tie or not tie.isidentifier() or tie.startswith("__"):
            raise HNDLError("E_SCHEMA", f"Invalid tie reference {tie!r}", node=node_id)
        tie = {"*": f"{tie}.*"}
    if not isinstance(tie, Mapping):
        raise HNDLError("E_SCHEMA", "tie must be a mapping", node=node_id)
    normalized_tie = {}
    for target_p, source_ref in tie.items():
        source_node_id, param = _validate_tie_pair(target_p, source_ref, node_id)
        matching = None
        if isinstance(tie_scope, str) and tie_scope:
            for pfx in _scope_prefixes(tie_scope):
                matching = nodes_by_id.get(f"{pfx}_{source_node_id}")
                if matching is not None:
                    break
        if matching is None:
            matching = nodes_by_id.get(source_node_id)
        if matching is None and isinstance(tie_scope, str) and tie_scope:
            candidates = binding_entries.get(source_node_id, ())
            for pfx in _scope_prefixes(tie_scope):
                exact = [n for _, n, ms in candidates if ms == pfx]
                if exact:
                    matching = exact[0]
                    break
                prefixed = [n for _, n, _ in candidates if n.id.startswith(f"{pfx}_")]
                if prefixed:
                    matching = prefixed[0]
                    break
        if matching is None:
            matching = nodes_by_binding.get(source_node_id)
        if matching is None:
            raise HNDLError("E_BINDING", f"Tied source node {source_node_id!r} not found", node=node_id)
        normalized_tie[target_p] = f"{matching.id}.{param}"
    source["tie"] = normalized_tie


def _normalize_moe_block_node(
    node: Node,
    graph: Graph,
    registry: Registry,
    limits: dict[str, int],
    depth: int,
    nodes_by_id,
    nodes_by_binding,
    binding_entries,
):
    if depth >= _MAX_LOOP_DEPTH:
        raise HNDLError("E_RESOURCE", f"Nested structured block depth exceeds limit ({_MAX_LOOP_DEPTH})", node=node.id)
    if not isinstance(node.body, Graph):
        raise HNDLError("E_SCHEMA", "MoE block node requires a Graph body", node=node.id)
    if not node.body.nodes:
        raise HNDLError("E_SCHEMA", "MoE expert body must contain at least one node", node=node.id)
    if node.body.dtype != graph.dtype:
        raise HNDLError(
            "E_DTYPE",
            f"MoE expert body dtype {node.body.dtype!r} must match plan dtype {graph.dtype!r}",
            node=node.id,
        )
    raw_args = dict(node.args)
    unknown = sorted(set(raw_args) - _MOE_BLOCK_ARG_KEYS)
    if unknown:
        raise HNDLError("E_ARGUMENT", f"Unknown moe_block arguments: {', '.join(unknown)}", node=node.id)
    if "experts" not in raw_args:
        raise HNDLError("E_ARGUMENT", "MoE block node requires experts", node=node.id)
    args = {**_MOE_BLOCK_ARG_DEFAULTS, **raw_args}
    experts = args["experts"]
    if type(experts) is not int or experts < 1 or experts > MAX_DIMENSION_LITERAL:
        raise HNDLError("E_ARGUMENT", f"MoE experts must be a positive integer, got {experts!r}", node=node.id)
    if experts > limits["max_dimension"]:
        raise HNDLError("E_RESOURCE", f"MoE experts={experts} exceeds max_dimension", node=node.id)
    top_k = args["top_k"]
    if type(top_k) is not int or top_k < 1 or top_k > experts:
        raise HNDLError("E_ARGUMENT", f"top_k={top_k!r} must be an integer in [1, {experts}]", node=node.id)
    granularity = args["granularity"]
    if granularity not in ("sample", "token"):
        raise HNDLError("E_ARGUMENT", f"MoE granularity must be 'sample' or 'token', got {granularity!r}", node=node.id)
    scoring = args["scoring"]
    if scoring not in ("softmax", "sigmoid"):
        raise HNDLError("E_ARGUMENT", f"MoE scoring must be 'softmax' or 'sigmoid', got {scoring!r}", node=node.id)
    routed_scaling_factor = args["routed_scaling_factor"]
    if (type(routed_scaling_factor) not in (int, float) or isinstance(routed_scaling_factor, bool)
            or not math.isfinite(routed_scaling_factor) or float(routed_scaling_factor) <= 0.0):
        raise HNDLError(
            "E_ARGUMENT",
            f"MoE routed_scaling_factor must be a positive finite number, got {routed_scaling_factor!r}",
            node=node.id,
        )
    routed_scaling_factor = float(routed_scaling_factor)
    router_bias = args["router_bias"]
    if type(router_bias) is not bool:
        raise HNDLError("E_ARGUMENT", f"MoE router_bias must be a bool, got {router_bias!r}", node=node.id)
    raw_const = args["const_ports"]
    if isinstance(raw_const, str) or not isinstance(raw_const, (tuple, list)):
        raise HNDLError("E_SCHEMA", "MoE const_ports must be a sequence of port names", node=node.id)
    const_ports = tuple(raw_const)
    for port in const_ports:
        _validate_port_name(port, "moe_block const port")
        if port == EXTERNAL_INPUT:
            raise HNDLError("E_BINDING", "MoE const_ports cannot contain 'x'", node=node.id)
    if len(set(const_ports)) != len(const_ports):
        raise HNDLError("E_SCHEMA", "MoE const_ports must be distinct", node=node.id)
    if const_ports:
        _validate_port_reservations(set(const_ports), registry)

    expected_inputs = (EXTERNAL_INPUT, *const_ports)
    if set(node.inputs) != set(expected_inputs):
        raise HNDLError(
            "E_BINDING",
            f"MoE block {node.id!r} inputs must be {expected_inputs}, got {tuple(node.inputs)}",
            node=node.id,
        )
    if tuple(node.outputs) != ("out",):
        raise HNDLError(
            "E_BINDING",
            f"MoE block {node.id!r} outputs must be ('out',), got {tuple(node.outputs)}",
            node=node.id,
        )
    if set(node.body.inputs) != set(expected_inputs):
        raise HNDLError(
            "E_BINDING",
            f"MoE block {node.id!r} body inputs must be {expected_inputs}, got {tuple(node.body.inputs)}",
            node=node.id,
        )
    if tuple(node.body.outputs) != (EXTERNAL_OUTPUT,):
        raise HNDLError(
            "E_BINDING",
            f"MoE block {node.id!r} body outputs must be ({EXTERNAL_OUTPUT!r},), got {tuple(node.body.outputs)}",
            node=node.id,
        )

    args["const_ports"] = const_ports
    args["routed_scaling_factor"] = routed_scaling_factor
    source = dict(node.source or {})
    tie_scope = source.pop("tie_scope", None)
    if "tie" in source:
        _resolve_node_ties(source, node.id, tie_scope, nodes_by_id, nodes_by_binding, binding_entries)
    origins = {key: "explicit" if key in raw_args else "operator default" for key in args}
    origins.update(source.get("argument_origins", {}))
    source["argument_origins"] = origins
    return replace(node, args=args, source=source)


def _normalize_route_block_node(
    node: Node,
    graph: Graph,
    registry: Registry,
    limits: dict[str, int],
    depth: int,
    nodes_by_id,
    nodes_by_binding,
    binding_entries,
):
    if depth >= _MAX_LOOP_DEPTH:
        raise HNDLError("E_RESOURCE", f"Nested structured block depth exceeds limit ({_MAX_LOOP_DEPTH})", node=node.id)
    if node.body is not None:
        raise HNDLError("E_SCHEMA", "Route block node must not specify body; use branches", node=node.id)
    if not node.branches or not all(isinstance(branch, Graph) for branch in node.branches):
        raise HNDLError("E_SCHEMA", "Route block node requires a non-empty tuple of Graph branches", node=node.id)
    if len(node.branches) > limits["max_dimension"]:
        raise HNDLError("E_RESOURCE", f"Route block branch count {len(node.branches)} exceeds max_dimension", node=node.id)
    for idx, branch in enumerate(node.branches):
        if not branch.nodes:
            raise HNDLError("E_SCHEMA", f"Route block branch[{idx}] must contain at least one node", node=node.id)
        if branch.dtype != graph.dtype:
            raise HNDLError(
                "E_DTYPE",
                f"Route block branch[{idx}] dtype {branch.dtype!r} must match plan dtype {graph.dtype!r}",
                node=node.id,
            )
    raw_args = dict(node.args)
    unknown = sorted(set(raw_args) - _ROUTE_BLOCK_ARG_KEYS)
    if unknown:
        raise HNDLError("E_ARGUMENT", f"Unknown route_block arguments: {', '.join(unknown)}", node=node.id)
    args = {**_ROUTE_BLOCK_ARG_DEFAULTS, **raw_args}
    granularity = args["granularity"]
    if granularity not in ("sample", "token"):
        raise HNDLError("E_ARGUMENT", f"Route granularity must be 'token' or 'sample', got {granularity!r}", node=node.id)
    raw_const = args["const_ports"]
    if isinstance(raw_const, str) or not isinstance(raw_const, (tuple, list)):
        raise HNDLError("E_SCHEMA", "Route const_ports must be a sequence of port names", node=node.id)
    const_ports = tuple(raw_const)
    for port in const_ports:
        _validate_port_name(port, "route_block const port")
        if port in (EXTERNAL_INPUT, "route_ids"):
            raise HNDLError("E_BINDING", f"Route const_ports cannot contain {port!r}", node=node.id)
    if len(set(const_ports)) != len(const_ports):
        raise HNDLError("E_SCHEMA", "Route const_ports must be distinct", node=node.id)
    if const_ports:
        _validate_port_reservations(set(const_ports), registry)

    expected_inputs = (EXTERNAL_INPUT, "route_ids", *const_ports)
    if set(node.inputs) != set(expected_inputs):
        raise HNDLError(
            "E_BINDING",
            f"Route block {node.id!r} inputs must be {expected_inputs}, got {tuple(node.inputs)}",
            node=node.id,
        )
    if not node.outputs or len(node.outputs) > MAX_EXTERNAL_PORTS:
        raise HNDLError(
            "E_BINDING",
            f"Route block {node.id!r} must declare 1 to {MAX_EXTERNAL_PORTS} output ports",
            node=node.id,
        )
    for port in node.outputs:
        _validate_port_name(port, "route_block output port")
    if len(set(node.outputs)) != len(node.outputs):
        raise HNDLError("E_BINDING", f"Route block {node.id!r} output ports must be distinct", node=node.id)

    expected_branch_inputs = (EXTERNAL_INPUT, *const_ports)
    single_default_out = (tuple(node.outputs) == ("out",))
    for idx, branch in enumerate(node.branches):
        if set(branch.inputs) != set(expected_branch_inputs):
            raise HNDLError(
                "E_BINDING",
                f"Route block {node.id!r} branch[{idx}] inputs must be {expected_branch_inputs}, got {tuple(branch.inputs)}",
                node=node.id,
            )
        b_outs = tuple(branch.outputs)
        if single_default_out and b_outs == (EXTERNAL_OUTPUT,):
            continue
        if b_outs != tuple(node.outputs):
            raise HNDLError(
                "E_BINDING",
                f"Route block {node.id!r} branch[{idx}] outputs {b_outs} do not match node outputs {tuple(node.outputs)}",
                node=node.id,
            )

    args["const_ports"] = const_ports
    source = dict(node.source or {})
    tie_scope = source.pop("tie_scope", None)
    if "tie" in source:
        _resolve_node_ties(source, node.id, tie_scope, nodes_by_id, nodes_by_binding, binding_entries)
    origins = {key: "explicit" if key in raw_args else "operator default" for key in args}
    origins.update(source.get("argument_origins", {}))
    source["argument_origins"] = origins
    return replace(node, args=args, source=source)


def _normalize_ttt_block_node(
    node: Node,
    graph: Graph,
    registry: Registry,
    limits: dict[str, int],
    depth: int,
    nodes_by_id,
    nodes_by_binding,
    binding_entries,
):
    if depth >= _MAX_LOOP_DEPTH:
        raise HNDLError("E_RESOURCE", f"Nested structured block depth exceeds limit ({_MAX_LOOP_DEPTH})", node=node.id)
    if node.branches is not None:
        raise HNDLError("E_SCHEMA", "TTT block node must not specify branches; use body", node=node.id)
    if not isinstance(node.body, Graph):
        raise HNDLError("E_SCHEMA", "TTT block node requires a Graph body", node=node.id)
    if not node.body.nodes:
        raise HNDLError("E_SCHEMA", "TTT block body must contain at least one node", node=node.id)
    if node.body.dtype != graph.dtype:
        raise HNDLError(
            "E_DTYPE",
            f"TTT block body dtype {node.body.dtype!r} must match plan dtype {graph.dtype!r}",
            node=node.id,
        )
    raw_args = dict(node.args)
    unknown = sorted(set(raw_args) - _TTT_BLOCK_ARG_KEYS)
    if unknown:
        raise HNDLError("E_ARGUMENT", f"Unknown ttt_block arguments: {', '.join(unknown)}", node=node.id)
    args = {**_TTT_BLOCK_ARG_DEFAULTS, **raw_args}
    chunk_size = args["chunk_size"]
    if type(chunk_size) is not int or chunk_size < 1 or chunk_size > MAX_INTEGER_ARGUMENT:
        raise HNDLError("E_ARGUMENT", f"TTT chunk_size must be a positive integer, got {chunk_size!r}", node=node.id)
    loss = args["loss"]
    if loss not in ("l2", "huber"):
        raise HNDLError("E_ARGUMENT", f"TTT loss must be 'l2' or 'huber', got {loss!r}", node=node.id)
    huber_delta = args["huber_delta"]
    if (type(huber_delta) not in (int, float) or isinstance(huber_delta, bool)
            or not math.isfinite(huber_delta) or float(huber_delta) <= 0.0):
        raise HNDLError("E_ARGUMENT", f"TTT huber_delta must be a positive finite number, got {huber_delta!r}", node=node.id)
    huber_delta = float(huber_delta)
    grad_clip = args["grad_clip"]
    if grad_clip is not None:
        if (type(grad_clip) not in (int, float) or isinstance(grad_clip, bool)
                or not math.isfinite(grad_clip) or float(grad_clip) <= 0.0):
            raise HNDLError("E_ARGUMENT", f"TTT grad_clip must be a positive finite number or None, got {grad_clip!r}", node=node.id)
        grad_clip = float(grad_clip)
    default_lr = args["default_lr"]
    if (type(default_lr) not in (int, float) or isinstance(default_lr, bool)
            or not math.isfinite(default_lr) or float(default_lr) < 0.0):
        raise HNDLError("E_ARGUMENT", f"TTT default_lr must be a non-negative finite number, got {default_lr!r}", node=node.id)
    default_lr = float(default_lr)
    default_decay = args["default_decay"]
    if (type(default_decay) not in (int, float) or isinstance(default_decay, bool)
            or not math.isfinite(default_decay) or not (0.0 <= float(default_decay) <= 1.0)):
        raise HNDLError("E_ARGUMENT", f"TTT default_decay must be in [0, 1], got {default_decay!r}", node=node.id)
    default_decay = float(default_decay)
    default_momentum = args["default_momentum"]
    if (type(default_momentum) not in (int, float) or isinstance(default_momentum, bool)
            or not math.isfinite(default_momentum) or not (0.0 <= float(default_momentum) <= 1.0)):
        raise HNDLError("E_ARGUMENT", f"TTT default_momentum must be in [0, 1], got {default_momentum!r}", node=node.id)
    default_momentum = float(default_momentum)

    bound = set(node.inputs)
    extra = sorted(bound - _TTT_ALLOWED_PORTS)
    if extra:
        raise HNDLError(
            "E_BINDING",
            f"TTT block {node.id!r} received unknown input port(s) {tuple(extra)}; "
            f"allowed ports are {(*_TTT_REQUIRED_PORTS, *_TTT_OPTIONAL_PORTS)}",
            node=node.id,
        )
    missing = [p for p in _TTT_REQUIRED_PORTS if p not in bound]
    if missing:
        raise HNDLError(
            "E_BINDING",
            f"TTT block {node.id!r} requires input ports {_TTT_REQUIRED_PORTS}, missing {tuple(missing)}",
            node=node.id,
        )
    if tuple(node.outputs) != ("out",):
        raise HNDLError(
            "E_BINDING",
            f"TTT block {node.id!r} outputs must be ('out',), got {tuple(node.outputs)}",
            node=node.id,
        )
    if tuple(node.body.inputs) != (EXTERNAL_INPUT,):
        raise HNDLError(
            "E_BINDING",
            f"TTT block {node.id!r} body inputs must be ({EXTERNAL_INPUT!r},), got {tuple(node.body.inputs)}",
            node=node.id,
        )
    if tuple(node.body.outputs) != (EXTERNAL_OUTPUT,):
        raise HNDLError(
            "E_BINDING",
            f"TTT block {node.id!r} body outputs must be ({EXTERNAL_OUTPUT!r},), got {tuple(node.body.outputs)}",
            node=node.id,
        )

    args["huber_delta"] = huber_delta
    args["grad_clip"] = grad_clip
    args["default_lr"] = default_lr
    args["default_decay"] = default_decay
    args["default_momentum"] = default_momentum
    source = dict(node.source or {})
    tie_scope = source.pop("tie_scope", None)
    if "tie" in source:
        _resolve_node_ties(source, node.id, tie_scope, nodes_by_id, nodes_by_binding, binding_entries)
    origins = {key: "explicit" if key in raw_args else "operator default" for key in args}
    origins.update(source.get("argument_origins", {}))
    source["argument_origins"] = origins
    return replace(node, args=args, source=source)


def _normalize_flow_block_node(
    node: Node,
    graph: Graph,
    registry: Registry,
    limits: dict[str, int],
    depth: int,
    nodes_by_id,
    nodes_by_binding,
    binding_entries,
):
    if depth >= _MAX_LOOP_DEPTH:
        raise HNDLError("E_RESOURCE", f"Nested structured block depth exceeds limit ({_MAX_LOOP_DEPTH})", node=node.id)
    if node.branches is not None:
        raise HNDLError("E_SCHEMA", "Flow block node must not specify branches; use body", node=node.id)
    if not isinstance(node.body, Graph):
        raise HNDLError("E_SCHEMA", "Flow block node requires a Graph body", node=node.id)
    if not node.body.nodes:
        raise HNDLError("E_SCHEMA", "Flow block conditioner body must contain at least one node", node=node.id)
    if node.body.dtype != graph.dtype:
        raise HNDLError(
            "E_DTYPE",
            f"Flow block conditioner body dtype {node.body.dtype!r} must match plan dtype {graph.dtype!r}",
            node=node.id,
        )
    raw_args = dict(node.args)
    unknown = sorted(set(raw_args) - _FLOW_BLOCK_ARG_KEYS)
    if unknown:
        raise HNDLError("E_ARGUMENT", f"Unknown flow_block arguments: {', '.join(unknown)}", node=node.id)
    args = {**_FLOW_BLOCK_ARG_DEFAULTS, **raw_args}
    reverse = args["reverse"]
    if type(reverse) is not bool:
        raise HNDLError("E_ARGUMENT", f"Flow block reverse must be a bool, got {reverse!r}", node=node.id)
    scale_clamp = args["scale_clamp"]
    if scale_clamp is not None:
        if (type(scale_clamp) not in (int, float) or isinstance(scale_clamp, bool)
                or not math.isfinite(scale_clamp) or float(scale_clamp) <= 0.0):
            raise HNDLError(
                "E_ARGUMENT",
                f"Flow block scale_clamp must be None or a positive finite number, got {scale_clamp!r}",
                node=node.id,
            )
        scale_clamp = float(scale_clamp)
    raw_const = args["const_ports"]
    if isinstance(raw_const, str) or not isinstance(raw_const, (tuple, list)):
        raise HNDLError("E_SCHEMA", "Flow block const_ports must be a sequence of port names", node=node.id)
    const_ports = tuple(raw_const)
    for port in const_ports:
        _validate_port_name(port, "flow_block const port")
        if port == EXTERNAL_INPUT:
            raise HNDLError("E_BINDING", "Flow block const_ports cannot contain 'x'", node=node.id)
    if len(set(const_ports)) != len(const_ports):
        raise HNDLError("E_SCHEMA", "Flow block const_ports must be distinct", node=node.id)
    if const_ports:
        _validate_port_reservations(set(const_ports), registry)

    expected_inputs = (EXTERNAL_INPUT, *const_ports)
    if set(node.inputs) != set(expected_inputs):
        raise HNDLError(
            "E_BINDING",
            f"Flow block {node.id!r} inputs must be {expected_inputs}, got {tuple(node.inputs)}",
            node=node.id,
        )
    if tuple(node.outputs) != ("z", "log_det"):
        raise HNDLError(
            "E_BINDING",
            f"Flow block {node.id!r} outputs must be ('z', 'log_det'), got {tuple(node.outputs)}",
            node=node.id,
        )
    if set(node.body.inputs) != set(expected_inputs):
        raise HNDLError(
            "E_BINDING",
            f"Flow block {node.id!r} conditioner inputs must be {expected_inputs}, got {tuple(node.body.inputs)}",
            node=node.id,
        )
    body_outs = tuple(node.body.outputs)
    if body_outs not in ((EXTERNAL_OUTPUT,), ("mu", "log_scale")):
        raise HNDLError(
            "E_BINDING",
            f"Flow block {node.id!r} conditioner outputs must be ({EXTERNAL_OUTPUT!r},) or ('mu', 'log_scale'), got {body_outs}",
            node=node.id,
        )

    args["scale_clamp"] = scale_clamp
    args["const_ports"] = const_ports
    source = dict(node.source or {})
    tie_scope = source.pop("tie_scope", None)
    if "tie" in source:
        _resolve_node_ties(source, node.id, tie_scope, nodes_by_id, nodes_by_binding, binding_entries)
    origins = {key: "explicit" if key in raw_args else "operator default" for key in args}
    origins.update(source.get("argument_origins", {}))
    source["argument_origins"] = origins
    return replace(node, args=args, source=source)


def _normalize_grad_block_node(
    node: Node,
    graph: Graph,
    registry: Registry,
    limits: dict[str, int],
    depth: int,
    nodes_by_id,
    nodes_by_binding,
    binding_entries,
):
    if depth >= _MAX_LOOP_DEPTH:
        raise HNDLError("E_RESOURCE", f"Nested structured block depth exceeds limit ({_MAX_LOOP_DEPTH})", node=node.id)
    if node.branches is not None:
        raise HNDLError("E_SCHEMA", "Grad block node must not specify branches; use body", node=node.id)
    if not isinstance(node.body, Graph):
        raise HNDLError("E_SCHEMA", "Grad block node requires a Graph body", node=node.id)
    if not node.body.nodes:
        raise HNDLError("E_SCHEMA", "Grad block body must contain at least one node", node=node.id)
    if node.body.dtype != graph.dtype:
        raise HNDLError(
            "E_DTYPE",
            f"Grad block body dtype {node.body.dtype!r} must match plan dtype {graph.dtype!r}",
            node=node.id,
        )
    raw_args = dict(node.args)
    unknown = sorted(set(raw_args) - _GRAD_BLOCK_ARG_KEYS)
    if unknown:
        raise HNDLError("E_ARGUMENT", f"Unknown grad_block arguments: {', '.join(unknown)}", node=node.id)
    args = {**_GRAD_BLOCK_ARG_DEFAULTS, **raw_args}
    create_graph = args["create_graph"]
    if type(create_graph) is not str or create_graph not in _GRAD_CREATE_GRAPH_CHOICES:
        raise HNDLError(
            "E_ARGUMENT",
            f"Grad block create_graph must be 'auto', 'always', or 'never', got {create_graph!r}",
            node=node.id,
        )
    raw_const = args["const_ports"]
    if isinstance(raw_const, str) or not isinstance(raw_const, (tuple, list)):
        raise HNDLError("E_SCHEMA", "Grad block const_ports must be a sequence of port names", node=node.id)
    const_ports = tuple(raw_const)
    for port in const_ports:
        _validate_port_name(port, "grad_block const port")
        if port == EXTERNAL_INPUT:
            raise HNDLError("E_BINDING", "Grad block const_ports cannot contain 'x'", node=node.id)
    if len(set(const_ports)) != len(const_ports):
        raise HNDLError("E_SCHEMA", "Grad block const_ports must be distinct", node=node.id)
    if const_ports:
        _validate_port_reservations(set(const_ports), registry)

    expected_inputs = (EXTERNAL_INPUT, *const_ports)
    if set(node.inputs) != set(expected_inputs):
        raise HNDLError(
            "E_BINDING",
            f"Grad block {node.id!r} inputs must be {expected_inputs}, got {tuple(node.inputs)}",
            node=node.id,
        )
    if tuple(node.outputs) != ("out", "grad_x"):
        raise HNDLError(
            "E_BINDING",
            f"Grad block {node.id!r} outputs must be ('out', 'grad_x'), got {tuple(node.outputs)}",
            node=node.id,
        )
    if set(node.body.inputs) != set(expected_inputs):
        raise HNDLError(
            "E_BINDING",
            f"Grad block {node.id!r} body inputs must be {expected_inputs}, got {tuple(node.body.inputs)}",
            node=node.id,
        )
    body_outs = tuple(node.body.outputs)
    if body_outs != (EXTERNAL_OUTPUT,):
        raise HNDLError(
            "E_BINDING",
            f"Grad block {node.id!r} body outputs must be ({EXTERNAL_OUTPUT!r},), got {body_outs}",
            node=node.id,
        )

    args["create_graph"] = create_graph
    args["const_ports"] = const_ports
    source = dict(node.source or {})
    tie_scope = source.pop("tie_scope", None)
    if "tie" in source:
        _resolve_node_ties(source, node.id, tie_scope, nodes_by_id, nodes_by_binding, binding_entries)
    origins = {key: "explicit" if key in raw_args else "operator default" for key in args}
    origins.update(source.get("argument_origins", {}))
    source["argument_origins"] = origins
    return replace(node, args=args, source=source)


def _normalize_jvp_block_node(
    node: Node,
    graph: Graph,
    registry: Registry,
    limits: dict[str, int],
    depth: int,
    nodes_by_id,
    nodes_by_binding,
    binding_entries,
):
    if depth >= _MAX_LOOP_DEPTH:
        raise HNDLError("E_RESOURCE", f"Nested structured block depth exceeds limit ({_MAX_LOOP_DEPTH})", node=node.id)
    if node.branches is not None:
        raise HNDLError("E_SCHEMA", "JVP block node must not specify branches; use body", node=node.id)
    if not isinstance(node.body, Graph):
        raise HNDLError("E_SCHEMA", "JVP block node requires a Graph body", node=node.id)
    if not node.body.nodes:
        raise HNDLError("E_SCHEMA", "JVP block body must contain at least one node", node=node.id)
    if node.body.dtype != graph.dtype:
        raise HNDLError(
            "E_DTYPE",
            f"JVP block body dtype {node.body.dtype!r} must match plan dtype {graph.dtype!r}",
            node=node.id,
        )
    raw_args = dict(node.args)
    unknown = sorted(set(raw_args) - _JVP_BLOCK_ARG_KEYS)
    if unknown:
        raise HNDLError("E_ARGUMENT", f"Unknown jvp_block arguments: {', '.join(unknown)}", node=node.id)
    args = {**_JVP_BLOCK_ARG_DEFAULTS, **raw_args}
    num_primals = args["num_primals"]
    if type(num_primals) is not int or not (1 <= num_primals <= MAX_JVP_PRIMALS):
        raise HNDLError(
            "E_ARGUMENT",
            f"JVP block num_primals must be an integer in 1..{MAX_JVP_PRIMALS}, got {num_primals!r}",
            node=node.id,
        )
    stop_tangent_grad = args["stop_tangent_grad"]
    if type(stop_tangent_grad) is not bool:
        raise HNDLError(
            "E_ARGUMENT",
            f"JVP block stop_tangent_grad must be a bool, got {stop_tangent_grad!r}",
            node=node.id,
        )
    primal_ports = jvp_primal_ports(num_primals)
    tangent_ports = jvp_tangent_ports(num_primals)
    reserved_jvp_ports = set(primal_ports) | set(tangent_ports)

    raw_const = args["const_ports"]
    if isinstance(raw_const, str) or not isinstance(raw_const, (tuple, list)):
        raise HNDLError("E_SCHEMA", "JVP block const_ports must be a sequence of port names", node=node.id)
    const_ports = tuple(raw_const)
    for port in const_ports:
        _validate_port_name(port, "jvp_block const port")
        if port in reserved_jvp_ports:
            raise HNDLError(
                "E_BINDING",
                f"JVP block const_ports cannot collide with primal/tangent port {port!r}",
                node=node.id,
            )
    if len(set(const_ports)) != len(const_ports):
        raise HNDLError("E_SCHEMA", "JVP block const_ports must be distinct", node=node.id)
    if const_ports:
        _validate_port_reservations(set(const_ports), registry)

    expected_inputs = (*primal_ports, *tangent_ports, *const_ports)
    if set(node.inputs) != set(expected_inputs):
        raise HNDLError(
            "E_BINDING",
            f"JVP block {node.id!r} inputs must be {expected_inputs}, got {tuple(node.inputs)}",
            node=node.id,
        )
    if tuple(node.outputs) != ("out", "dout"):
        raise HNDLError(
            "E_BINDING",
            f"JVP block {node.id!r} outputs must be ('out', 'dout'), got {tuple(node.outputs)}",
            node=node.id,
        )
    expected_body_inputs = (*primal_ports, *const_ports)
    if set(node.body.inputs) != set(expected_body_inputs):
        raise HNDLError(
            "E_BINDING",
            f"JVP block {node.id!r} body inputs must be {expected_body_inputs}, got {tuple(node.body.inputs)}",
            node=node.id,
        )
    body_outs = tuple(node.body.outputs)
    if body_outs != (EXTERNAL_OUTPUT,):
        raise HNDLError(
            "E_BINDING",
            f"JVP block {node.id!r} body outputs must be ({EXTERNAL_OUTPUT!r},), got {body_outs}",
            node=node.id,
        )

    args["num_primals"] = num_primals
    args["stop_tangent_grad"] = stop_tangent_grad
    args["const_ports"] = const_ports
    source = dict(node.source or {})
    tie_scope = source.pop("tie_scope", None)
    if "tie" in source:
        _resolve_node_ties(source, node.id, tie_scope, nodes_by_id, nodes_by_binding, binding_entries)
    origins = {key: "explicit" if key in raw_args else "operator default" for key in args}
    origins.update(source.get("argument_origins", {}))
    source["argument_origins"] = origins
    return replace(node, args=args, source=source)


def _normalize_loop_node(node: Node, graph: Graph, registry: Registry, limits: dict[str, int], depth: int):
    if depth >= _MAX_LOOP_DEPTH:
        raise HNDLError("E_RESOURCE", f"Nested loop depth exceeds limit ({_MAX_LOOP_DEPTH})", node=node.id)
    if not isinstance(node.body, Graph):
        raise HNDLError("E_SCHEMA", "Loop node requires a Graph body", node=node.id)
    if not node.body.nodes:
        raise HNDLError("E_SCHEMA", "Loop body must contain at least one node", node=node.id)
    if node.body.dtype != graph.dtype:
        raise HNDLError("E_DTYPE", f"Loop body dtype {node.body.dtype!r} must match plan dtype {graph.dtype!r}", node=node.id)
    if node.initialization != DEFAULT_INITIALIZATION or node.trainability != DEFAULT_TRAINABILITY:
        raise HNDLError("E_ARGUMENT", "Loop nodes do not accept init or trainable overrides; place them on body nodes", node=node.id)
    raw_args = dict(node.args)
    unknown = sorted(set(raw_args) - _LOOP_ARG_KEYS)
    if unknown:
        raise HNDLError("E_ARGUMENT", f"Unknown loop arguments: {', '.join(unknown)}", node=node.id)
    if "steps" not in raw_args or "state_ports" not in raw_args:
        raise HNDLError("E_ARGUMENT", "Loop node requires steps and state_ports", node=node.id)
    args = {**_LOOP_ARG_DEFAULTS, **raw_args}
    steps = args["steps"]
    if type(steps) is not int or steps < 1 or steps > MAX_INTEGER_ARGUMENT:
        raise HNDLError("E_ARGUMENT", f"Loop steps must be a positive integer, got {steps!r}", node=node.id)
    raw_state = args["state_ports"]
    if isinstance(raw_state, str) or not isinstance(raw_state, (tuple, list)) or not raw_state:
        raise HNDLError("E_SCHEMA", "Loop state_ports must be a non-empty sequence of port names", node=node.id)
    state_ports = tuple(raw_state)
    for port in state_ports:
        _validate_port_name(port, "loop state port")
    if len(set(state_ports)) != len(state_ports):
        raise HNDLError("E_SCHEMA", "Loop state_ports must be distinct", node=node.id)
    raw_const = args["const_ports"]
    if isinstance(raw_const, str) or not isinstance(raw_const, (tuple, list)):
        raise HNDLError("E_SCHEMA", "Loop const_ports must be a sequence of port names", node=node.id)
    const_ports = tuple(raw_const)
    for port in const_ports:
        _validate_port_name(port, "loop const port")
    if len(set(const_ports)) != len(const_ports):
        raise HNDLError("E_SCHEMA", "Loop const_ports must be distinct", node=node.id)
    if set(state_ports) & set(const_ports):
        raise HNDLError("E_BINDING", "Loop state_ports and const_ports must be disjoint", node=node.id)
    step_input = args["step_input"]
    if step_input is not None:
        _validate_port_name(step_input, "loop step_input")
        if step_input in state_ports or step_input in const_ports:
            raise HNDLError("E_BINDING", "Loop step_input must not collide with state or const ports", node=node.id)
    step_dtype = args["step_dtype"]
    if step_dtype not in ("int64", "compute"):
        raise HNDLError("E_ARGUMENT", f"Loop step_dtype must be 'int64' or 'compute', got {step_dtype!r}", node=node.id)
    if step_input is None and step_dtype != "int64":
        raise HNDLError("E_ARGUMENT", "Loop step_dtype requires step_input to be set", node=node.id)
    backprop_steps = args["backprop_steps"]
    if backprop_steps is not None and (type(backprop_steps) is not int or backprop_steps < 1 or backprop_steps > MAX_INTEGER_ARGUMENT):
        raise HNDLError("E_ARGUMENT", f"Loop backprop_steps must be a positive integer or None, got {backprop_steps!r}", node=node.id)
    halt_port = args["halt_port"]
    if halt_port is not None:
        _validate_port_name(halt_port, "loop halt_port")
        if halt_port in state_ports:
            raise HNDLError("E_BINDING", "Loop halt_port must not collide with state ports", node=node.id)
    halt_mode = args["halt_mode"]
    if halt_mode not in ("ponder", "early_exit"):
        raise HNDLError("E_ARGUMENT", f"Loop halt_mode must be 'ponder' or 'early_exit', got {halt_mode!r}", node=node.id)
    if halt_port is None and halt_mode != "ponder":
        raise HNDLError("E_ARGUMENT", "Loop halt_mode requires halt_port to be set", node=node.id)
    halt_threshold = args["halt_threshold"]
    if (type(halt_threshold) not in (int, float) or isinstance(halt_threshold, bool)
            or not math.isfinite(halt_threshold) or not (0.0 < float(halt_threshold) <= 1.0)):
        raise HNDLError("E_ARGUMENT", f"Loop halt_threshold must be in (0, 1], got {halt_threshold!r}", node=node.id)
    halt_threshold = float(halt_threshold)
    if halt_port is None and halt_threshold != 0.99:
        raise HNDLError("E_ARGUMENT", "Loop halt_threshold requires halt_port to be set", node=node.id)
    kv_mode = args["kv_mode"]
    if kv_mode not in ("per_iteration", "reuse_first"):
        raise HNDLError("E_ARGUMENT", f"Loop kv_mode must be 'per_iteration' or 'reuse_first', got {kv_mode!r}", node=node.id)

    expected_inputs = (*state_ports, *const_ports)
    if set(node.inputs) != set(expected_inputs):
        raise HNDLError("E_BINDING", f"Loop {node.id!r} inputs must be {expected_inputs}, got {tuple(node.inputs)}", node=node.id)
    if tuple(node.outputs) != state_ports:
        raise HNDLError("E_BINDING", f"Loop {node.id!r} outputs must be {state_ports}, got {tuple(node.outputs)}", node=node.id)
    expected_body_in = (*state_ports, *const_ports, *((step_input,) if step_input is not None else ()))
    if set(node.body.inputs) != set(expected_body_in):
        raise HNDLError("E_BINDING", f"Loop {node.id!r} body inputs must be {expected_body_in}, got {tuple(node.body.inputs)}", node=node.id)
    expected_body_out = (*state_ports, *((halt_port,) if halt_port is not None else ()))
    if set(node.body.outputs) != set(expected_body_out):
        raise HNDLError("E_BINDING", f"Loop {node.id!r} body outputs must be {expected_body_out}, got {tuple(node.body.outputs)}", node=node.id)
    _validate_port_reservations(set(expected_body_in) | set(expected_body_out), registry)

    args["state_ports"] = state_ports
    args["const_ports"] = const_ports
    args["halt_threshold"] = halt_threshold
    source = dict(node.source or {})
    if "tie" in source:
        raise HNDLError("E_ARGUMENT", "Loop nodes do not accept tie; place tie on body nodes", node=node.id)
    source.pop("tie_scope", None)
    origins = {key: "explicit" if key in raw_args else "operator default" for key in args}
    origins.update(source.get("argument_origins", {}))
    source["argument_origins"] = origins
    return replace(node, args=args, source=source)


def _normalize_graph_nodes(graph, registry, limits, *, depth=0, node_budget=None):
    if node_budget is None:
        node_budget = [0]
    node_budget[0] += len(graph.nodes)
    if len(graph.nodes) > limits["max_nodes"] or node_budget[0] > limits["max_nodes"]:
        raise HNDLError("E_RESOURCE", "Graph exceeds max_nodes")
    lookup = {}
    specs = {}
    declarations = {}
    nodes_by_id = {}
    nodes_by_binding = {}
    binding_entries: dict[str, list[tuple[int, Node, str | None]]] = {}
    for idx, n in enumerate(graph.nodes):
        if isinstance(n, Node):
            if isinstance(n.id, str) and n.id not in nodes_by_id:
                nodes_by_id[n.id] = n
            if isinstance(n.source, Mapping):
                binding = n.source.get("binding")
                if isinstance(binding, str):
                    if binding not in nodes_by_binding:
                        nodes_by_binding[binding] = n
                    binding_entries.setdefault(binding, []).append((idx, n, _node_macro_scope(n)))
    edge_count = 0
    for index, node in enumerate(graph.nodes):
        if not isinstance(node, Node) or not isinstance(node.id, str) or not _ID.fullmatch(node.id):
            raise HNDLError("E_SCHEMA", "Nodes must have IDs matching [a-z][a-z0-9_]*")
        if node.id in lookup:
            raise HNDLError("E_BINDING", f"Duplicate node ID {node.id}")
        edge_count += len(node.inputs)
        if edge_count > limits["max_edges"]:
            raise HNDLError("E_RESOURCE", "Graph exceeds max_edges")
        if node.source is not None and not isinstance(node.source, Mapping):
            raise HNDLError("E_SCHEMA", "Node source metadata must be a mapping", node=node.id)
        if node.op == LOOP_OP:
            normalized_node = _normalize_loop_node(node, graph, registry, limits, depth)
            lookup[node.id] = normalized_node
            specs[node.id] = None
            declarations[node.id] = index
            continue
        if node.op == MOE_BLOCK_OP:
            normalized_node = _normalize_moe_block_node(
                node, graph, registry, limits, depth, nodes_by_id, nodes_by_binding, binding_entries,
            )
            lookup[node.id] = normalized_node
            specs[node.id] = None
            declarations[node.id] = index
            continue
        if node.op == ROUTE_BLOCK_OP:
            normalized_node = _normalize_route_block_node(
                node, graph, registry, limits, depth, nodes_by_id, nodes_by_binding, binding_entries,
            )
            lookup[node.id] = normalized_node
            specs[node.id] = None
            declarations[node.id] = index
            continue
        if node.op == TTT_BLOCK_OP:
            normalized_node = _normalize_ttt_block_node(
                node, graph, registry, limits, depth, nodes_by_id, nodes_by_binding, binding_entries,
            )
            lookup[node.id] = normalized_node
            specs[node.id] = None
            declarations[node.id] = index
            continue
        if node.op == FLOW_BLOCK_OP:
            normalized_node = _normalize_flow_block_node(
                node, graph, registry, limits, depth, nodes_by_id, nodes_by_binding, binding_entries,
            )
            lookup[node.id] = normalized_node
            specs[node.id] = None
            declarations[node.id] = index
            continue
        if node.op == GRAD_BLOCK_OP:
            normalized_node = _normalize_grad_block_node(
                node, graph, registry, limits, depth, nodes_by_id, nodes_by_binding, binding_entries,
            )
            lookup[node.id] = normalized_node
            specs[node.id] = None
            declarations[node.id] = index
            continue
        if node.op == JVP_BLOCK_OP:
            normalized_node = _normalize_jvp_block_node(
                node, graph, registry, limits, depth, nodes_by_id, nodes_by_binding, binding_entries,
            )
            lookup[node.id] = normalized_node
            specs[node.id] = None
            declarations[node.id] = index
            continue
        spec = registry.by_identity(node.op)
        args = normalize_arguments(spec, (), node.args)
        # A variadic output operator derives its ports from its own arguments.
        output_ports = spec.output_ports_for(args)
        if tuple(node.outputs) != output_ports:
            raise HNDLError("E_BINDING", f"{node.id} output ports must be {output_ports}", node=node.id)
        if spec.variadic is not None and args["input_count"] > limits["max_edges"]:
            raise HNDLError("E_RESOURCE", f"{spec.alias} input_count exceeds max_edges", node=node.id)
        source = dict(node.source or {})
        tie_scope = source.pop("tie_scope", None)
        origins = {key: "explicit" if key in node.args else "operator default" for key in args}
        if "policy" in node.args:
            policy = spec.policies[node.args["policy"]]
            source["policy"] = policy.identity
            for key in policy.requires:
                if key not in node.args:
                    origins[key] = "policy-selected"
        origins.update(source.get("argument_origins", {}))
        source["argument_origins"] = origins
        if spec.optional_input_ports:
            bound_ports = set(node.inputs)
            required_ports = set(spec.required_input_ports)
            allowed_ports = set(spec.input_ports)
            extra = tuple(port for port in node.inputs if port not in allowed_ports)
            if extra:
                raise HNDLError(
                    "E_BINDING",
                    f"Unknown input port(s) {extra}; allowed input ports are {spec.input_ports}",
                    node=node.id,
                )
            if not (required_ports <= bound_ports):
                raise HNDLError(
                    "E_BINDING",
                    f"Required input ports are {spec.required_input_ports}, got {tuple(node.inputs)}",
                    node=node.id,
                )
        else:
            ports = spec.input_ports_for(args)
            if set(node.inputs) != set(ports):
                raise HNDLError("E_BINDING", f"Required input ports are {ports}, got {tuple(node.inputs)}", node=node.id)
        if "tie" in source:
            _resolve_node_ties(source, node.id, tie_scope, nodes_by_id, nodes_by_binding, binding_entries)
        lookup[node.id] = replace(node, args=args, source=source)
        specs[node.id] = spec
        declarations[node.id] = index
    return lookup, specs, declarations


def _topological_sort(graph, lookup, declarations):
    external = {f"input:{name}" for name in graph.inputs}
    refs = set(external)
    refs.update(f"node:{node.id}/{port}" for node in lookup.values() for port in node.outputs)
    for entry in graph.outputs.values():
        if not isinstance(entry["ref"], str) or entry["ref"] not in refs:
            raise HNDLError("E_BINDING", f"Unknown public output reference {entry['ref']!r}")
    dependencies = {}
    consumers = {node_id: [] for node_id in lookup}
    for node in lookup.values():
        deps = set()
        for ref in node.inputs.values():
            if not isinstance(ref, str) or ref not in refs:
                raise HNDLError("E_BINDING", f"Unknown input reference {ref!r}", node=node.id)
            if ref not in external:
                deps.add(ref[5:].split("/", 1)[0])
        if node.source and "tie" in node.source:
            for _, source_ref in node.source["tie"].items():
                source_node_id = source_ref.split(".", 1)[0]
                if source_node_id in lookup:
                    deps.add(source_node_id)
        dependencies[node.id] = deps
        for dep in deps:
            consumers[dep].append(node.id)
    in_degrees = {k: len(deps) for k, deps in dependencies.items()}
    heap = [(declarations[k], k) for k, deg in in_degrees.items() if deg == 0]
    heapq.heapify(heap)
    ordered = []
    while heap:
        _, key = heapq.heappop(heap)
        ordered.append(lookup[key])
        for consumer in consumers[key]:
            in_degrees[consumer] -= 1
            if in_degrees[consumer] == 0:
                heapq.heappush(heap, (declarations[consumer], consumer))
    if len(ordered) != len(lookup):
        raise HNDLError("E_BINDING", "Graph contains a cycle")
    return ordered, dependencies, external


def _validate_reachability(graph, lookup, dependencies, external):
    reachable = set()
    queue = [entry["ref"][5:].split("/", 1)[0] for entry in graph.outputs.values()
             if entry["ref"] not in external]
    while queue:
        key = queue.pop()
        if key not in reachable:
            reachable.add(key)
            queue.extend(dependencies[key])
    dead = set(lookup) - reachable
    if dead:
        raise HNDLError("E_BINDING", f"Nodes do not reach the selected output: {', '.join(sorted(dead))}")
    # Every declared input must reach the graph; a silently ignored contract is
    # an author error, not an implicit optional input.
    used = {ref for node_id in reachable for ref in lookup[node_id].inputs.values()}
    used.update(entry["ref"] for entry in graph.outputs.values())
    unused = [name for name in graph.inputs if f"input:{name}" not in used]
    if unused:
        raise HNDLError("E_BINDING", f"Declared inputs are never used: {', '.join(unused)}")


def _propagate_dtypes(
    graph,
    ordered,
    specs,
    *,
    registry=None,
    limits=None,
    input_dtypes=None,
    loop_bodies=None,
    depth=0,
    node_budget=None,
):
    # Port dtypes are static per operator; check every edge once.
    if input_dtypes is None:
        dtypes = {f"input:{name}": entry["dtype"] for name, entry in graph.inputs.items()}
    else:
        dtypes = {f"input:{name}": dtype for name, dtype in input_dtypes.items()}
    for node in ordered:
        if node.op == LOOP_OP:
            state_ports = node.args["state_ports"]
            const_ports = node.args["const_ports"]
            step_input = node.args.get("step_input")
            step_dtype = node.args.get("step_dtype", "int64")
            halt_port = node.args.get("halt_port")
            body_in_dtypes = {port: dtypes[node.inputs[port]] for port in (*state_ports, *const_ports)}
            if step_input is not None:
                body_in_dtypes[step_input] = "int64" if step_dtype == "int64" else graph.dtype
            if registry is not None and limits is not None:
                body_ordered, body_specs, body_dtypes, body_sub_loops = _ordered_nodes(
                    node.body,
                    registry,
                    limits,
                    input_dtypes=body_in_dtypes,
                    depth=depth + 1,
                    node_budget=node_budget,
                )
                if loop_bodies is not None:
                    loop_bodies[node.id] = (node.body, body_ordered, body_specs, body_dtypes, body_in_dtypes, body_sub_loops)
                for s in state_ports:
                    out_dt = body_dtypes[node.body.outputs[s]["ref"]]
                    if out_dt != body_in_dtypes[s]:
                        raise HNDLError(
                            "E_DTYPE",
                            f"Loop state port {s!r} input dtype {body_in_dtypes[s]} does not match body output dtype {out_dt}",
                            node=node.id,
                            **source_location(node.source),
                        )
                if halt_port is not None:
                    halt_dt = body_dtypes[node.body.outputs[halt_port]["ref"]]
                    if halt_dt != graph.dtype:
                        raise HNDLError(
                            "E_DTYPE",
                            f"Loop halt port {halt_port!r} must carry compute dtype {graph.dtype}, got {halt_dt}",
                            node=node.id,
                            **source_location(node.source),
                        )
            for s in state_ports:
                dtypes[f"node:{node.id}/{s}"] = body_in_dtypes[s]
            continue
        if node.op == MOE_BLOCK_OP:
            x_dt = dtypes[node.inputs[EXTERNAL_INPUT]]
            if x_dt != graph.dtype:
                raise HNDLError(
                    "E_DTYPE",
                    f"MoE block input 'x' expects compute dtype {graph.dtype} but {node.inputs[EXTERNAL_INPUT]} carries {x_dt}",
                    node=node.id,
                    **source_location(node.source),
                )
            const_ports = node.args["const_ports"]
            body_in_dtypes = {port: dtypes[node.inputs[port]] for port in (EXTERNAL_INPUT, *const_ports)}
            if registry is not None and limits is not None:
                body_ordered, body_specs, body_dtypes, body_sub_loops = _ordered_nodes(
                    node.body,
                    registry,
                    limits,
                    input_dtypes=body_in_dtypes,
                    depth=depth + 1,
                    node_budget=node_budget,
                )
                if loop_bodies is not None:
                    loop_bodies[node.id] = (node.body, body_ordered, body_specs, body_dtypes, body_in_dtypes, body_sub_loops)
                out_dt = body_dtypes[node.body.outputs[EXTERNAL_OUTPUT]["ref"]]
                if out_dt != graph.dtype:
                    raise HNDLError(
                        "E_DTYPE",
                        f"MoE block expert output must carry compute dtype {graph.dtype}, got {out_dt}",
                        node=node.id,
                        **source_location(node.source),
                    )
            dtypes[f"node:{node.id}/out"] = graph.dtype
            continue
        if node.op == ROUTE_BLOCK_OP:
            ids_ref = node.inputs["route_ids"]
            ids_dt = dtypes[ids_ref]
            if ids_dt not in INDEX_DTYPES:
                raise HNDLError(
                    "E_DTYPE",
                    f"Route block input 'route_ids' expects int64 or int32 but {ids_ref} carries {ids_dt}",
                    node=node.id,
                    **source_location(node.source),
                )
            const_ports = node.args["const_ports"]
            body_in_dtypes = {port: dtypes[node.inputs[port]] for port in (EXTERNAL_INPUT, *const_ports)}
            if registry is not None and limits is not None:
                branch_entries = []
                agreed_out_dtypes: dict[str, str] = {}
                for idx, branch in enumerate(node.branches):
                    b_ordered, b_specs, b_dtypes, b_sub_loops = _ordered_nodes(
                        branch,
                        registry,
                        limits,
                        input_dtypes=body_in_dtypes,
                        depth=depth + 1,
                        node_budget=node_budget,
                    )
                    branch_entries.append((branch, b_ordered, b_specs, b_dtypes, body_in_dtypes, b_sub_loops))
                    for port in node.outputs:
                        b_port = _branch_out_port(node.outputs, branch.outputs, port)
                        out_dt = b_dtypes[branch.outputs[b_port]["ref"]]
                        if idx == 0:
                            agreed_out_dtypes[port] = out_dt
                        elif out_dt != agreed_out_dtypes[port]:
                            raise HNDLError(
                                "E_DTYPE",
                                f"Route block branch[{idx}] output {port!r} carries {out_dt}, "
                                f"conflicting with branch[0] dtype {agreed_out_dtypes[port]}",
                                node=node.id,
                                **source_location(node.source),
                            )
                if loop_bodies is not None:
                    loop_bodies[node.id] = branch_entries
                for port in node.outputs:
                    dtypes[f"node:{node.id}/{port}"] = agreed_out_dtypes[port]
            else:
                branch0 = node.branches[0]
                eff_reg = getattr(branch0, "registry", None) or getattr(graph, "registry", None)
                if eff_reg is not None:
                    b0_specs = {
                        bn.id: (None if bn.op in STRUCTURED_OPS else eff_reg.by_identity(bn.op))
                        for bn in branch0.nodes
                    }
                    b0_dtypes = _propagate_dtypes(branch0, branch0.nodes, b0_specs, input_dtypes=body_in_dtypes)
                    for port in node.outputs:
                        b_port = _branch_out_port(node.outputs, branch0.outputs, port)
                        dtypes[f"node:{node.id}/{port}"] = b0_dtypes[branch0.outputs[b_port]["ref"]]
                else:
                    for port in node.outputs:
                        dtypes[f"node:{node.id}/{port}"] = graph.dtype
            continue
        if node.op == TTT_BLOCK_OP:
            for port, ref in node.inputs.items():
                port_dt = dtypes[ref]
                if port_dt != graph.dtype:
                    raise HNDLError(
                        "E_DTYPE",
                        f"TTT block input {port!r} expects compute dtype {graph.dtype} but {ref} carries {port_dt}",
                        node=node.id,
                        **source_location(node.source),
                    )
            body_in_dtypes = {EXTERNAL_INPUT: graph.dtype}
            if registry is not None and limits is not None:
                from .matching import _ALWAYS_STATELESS_OPS

                body_ordered, body_specs, body_dtypes, body_sub_loops = _ordered_nodes(
                    node.body,
                    registry,
                    limits,
                    input_dtypes=body_in_dtypes,
                    depth=depth + 1,
                    node_budget=node_budget,
                )
                for sub_node in body_ordered:
                    if sub_node.op in STRUCTURED_OPS:
                        raise HNDLError(
                            "E_UNSUPPORTED",
                            f"TTT block {node.id!r} memory subgraph cannot nest structured node {sub_node.op!r}",
                            node=node.id,
                            **source_location(node.source),
                        )
                    sub_spec = body_specs[sub_node.id]
                    if sub_spec.alias in _TTT_FORBIDDEN_BODY_ALIASES:
                        raise HNDLError(
                            "E_UNSUPPORTED",
                            f"TTT block {node.id!r} memory subgraph cannot contain stateful or non-functional op {sub_spec.alias!r}",
                            node=node.id,
                            **source_location(node.source),
                        )
                    if getattr(sub_spec.module, "_supports_inference_cache", False):
                        raise HNDLError(
                            "E_UNSUPPORTED",
                            f"TTT block {node.id!r} memory subgraph cannot contain stateful op {sub_spec.alias!r}",
                            node=node.id,
                            **source_location(node.source),
                        )
                    if sub_node.args.get("spectral_norm") is True:
                        raise HNDLError(
                            "E_UNSUPPORTED",
                            f"TTT block {node.id!r} memory subgraph does not support spectral_norm=True under torch.func.vmap",
                            node=node.id,
                            **source_location(node.source),
                        )
                if all(sub_node.op in _ALWAYS_STATELESS_OPS for sub_node in body_ordered):
                    raise HNDLError(
                        "E_CONSTRAINT",
                        f"TTT block {node.id!r} memory subgraph must contain at least one parameterized operation",
                        node=node.id,
                        **source_location(node.source),
                    )
                if loop_bodies is not None:
                    loop_bodies[node.id] = (node.body, body_ordered, body_specs, body_dtypes, body_in_dtypes, body_sub_loops)
                out_dt = body_dtypes[node.body.outputs[EXTERNAL_OUTPUT]["ref"]]
                if out_dt != graph.dtype:
                    raise HNDLError(
                        "E_DTYPE",
                        f"TTT block memory output must carry compute dtype {graph.dtype}, got {out_dt}",
                        node=node.id,
                        **source_location(node.source),
                    )
            dtypes[f"node:{node.id}/out"] = graph.dtype
            continue
        if node.op == FLOW_BLOCK_OP:
            x_dt = dtypes[node.inputs[EXTERNAL_INPUT]]
            if x_dt != graph.dtype:
                raise HNDLError(
                    "E_DTYPE",
                    f"Flow block input 'x' expects compute dtype {graph.dtype} but {node.inputs[EXTERNAL_INPUT]} carries {x_dt}",
                    node=node.id,
                    **source_location(node.source),
                )
            const_ports = node.args["const_ports"]
            body_in_dtypes = {port: dtypes[node.inputs[port]] for port in (EXTERNAL_INPUT, *const_ports)}
            if registry is not None and limits is not None:
                body_ordered, body_specs, body_dtypes, body_sub_loops = _ordered_nodes(
                    node.body,
                    registry,
                    limits,
                    input_dtypes=body_in_dtypes,
                    depth=depth + 1,
                    node_budget=node_budget,
                )
                if loop_bodies is not None:
                    loop_bodies[node.id] = (node.body, body_ordered, body_specs, body_dtypes, body_in_dtypes, body_sub_loops)
                for b_port, b_entry in node.body.outputs.items():
                    out_dt = body_dtypes[b_entry["ref"]]
                    if out_dt != graph.dtype:
                        raise HNDLError(
                            "E_DTYPE",
                            f"Flow block conditioner output {b_port!r} must carry compute dtype {graph.dtype}, got {out_dt}",
                            node=node.id,
                            **source_location(node.source),
                        )
            dtypes[f"node:{node.id}/z"] = graph.dtype
            dtypes[f"node:{node.id}/log_det"] = graph.dtype
            continue
        if node.op == GRAD_BLOCK_OP:
            x_dt = dtypes[node.inputs[EXTERNAL_INPUT]]
            if x_dt != graph.dtype:
                raise HNDLError(
                    "E_DTYPE",
                    f"Grad block input 'x' expects compute dtype {graph.dtype} but {node.inputs[EXTERNAL_INPUT]} carries {x_dt}",
                    node=node.id,
                    **source_location(node.source),
                )
            const_ports = node.args["const_ports"]
            body_in_dtypes = {port: dtypes[node.inputs[port]] for port in (EXTERNAL_INPUT, *const_ports)}
            if registry is not None and limits is not None:
                body_ordered, body_specs, body_dtypes, body_sub_loops = _ordered_nodes(
                    node.body,
                    registry,
                    limits,
                    input_dtypes=body_in_dtypes,
                    depth=depth + 1,
                    node_budget=node_budget,
                )
                if loop_bodies is not None:
                    loop_bodies[node.id] = (node.body, body_ordered, body_specs, body_dtypes, body_in_dtypes, body_sub_loops)
                out_ref = node.body.outputs[EXTERNAL_OUTPUT]["ref"]
                out_dt = body_dtypes[out_ref]
                if out_dt != graph.dtype:
                    raise HNDLError(
                        "E_DTYPE",
                        f"Grad block body output must carry compute dtype {graph.dtype}, got {out_dt}",
                        node=node.id,
                        **source_location(node.source),
                    )
            dtypes[f"node:{node.id}/out"] = graph.dtype
            dtypes[f"node:{node.id}/grad_x"] = graph.dtype
            continue
        if node.op == JVP_BLOCK_OP:
            num_primals = int(node.args["num_primals"])
            primal_ports = jvp_primal_ports(num_primals)
            tangent_ports = jvp_tangent_ports(num_primals)
            for p_port in primal_ports:
                p_dt = dtypes[node.inputs[p_port]]
                if p_dt != graph.dtype:
                    raise HNDLError(
                        "E_DTYPE",
                        f"JVP block primal input {p_port!r} expects compute dtype {graph.dtype} but "
                        f"{node.inputs[p_port]} carries {p_dt}",
                        node=node.id,
                        **source_location(node.source),
                    )
            for t_port in tangent_ports:
                t_dt = dtypes[node.inputs[t_port]]
                if t_dt != graph.dtype:
                    raise HNDLError(
                        "E_DTYPE",
                        f"JVP block tangent input {t_port!r} expects compute dtype {graph.dtype} but "
                        f"{node.inputs[t_port]} carries {t_dt}",
                        node=node.id,
                        **source_location(node.source),
                    )
            const_ports = node.args["const_ports"]
            body_in_dtypes = {port: dtypes[node.inputs[port]] for port in (*primal_ports, *const_ports)}
            if registry is not None and limits is not None:
                body_ordered, body_specs, body_dtypes, body_sub_loops = _ordered_nodes(
                    node.body,
                    registry,
                    limits,
                    input_dtypes=body_in_dtypes,
                    depth=depth + 1,
                    node_budget=node_budget,
                )
                if loop_bodies is not None:
                    loop_bodies[node.id] = (node.body, body_ordered, body_specs, body_dtypes, body_in_dtypes, body_sub_loops)
                out_ref = node.body.outputs[EXTERNAL_OUTPUT]["ref"]
                out_dt = body_dtypes[out_ref]
                if out_dt != graph.dtype:
                    raise HNDLError(
                        "E_DTYPE",
                        f"JVP block body output must carry compute dtype {graph.dtype}, got {out_dt}",
                        node=node.id,
                        **source_location(node.source),
                    )
            dtypes[f"node:{node.id}/out"] = graph.dtype
            dtypes[f"node:{node.id}/dout"] = graph.dtype
            continue
        spec = specs[node.id]
        for port, ref in node.inputs.items():
            expected = spec.port_dtype(port, graph.dtype)
            if expected != "any" and dtypes[ref] != expected:
                raise HNDLError("E_DTYPE", f"Port {port} expects {expected} but {ref} carries {dtypes[ref]}",
                                node=node.id, **source_location(node.source))
        for port in node.outputs:
            if spec.identity == "cast" and "dtype" in node.args:
                target_dtype = node.args["dtype"]
                dtypes[f"node:{node.id}/{port}"] = graph.dtype if target_dtype == "compute" else target_dtype
            else:
                declared = spec.port_dtype(port, graph.dtype)
                dtypes[f"node:{node.id}/{port}"] = graph.dtype if declared == "any" else declared
    return dtypes


def _ordered_nodes(graph, registry, limits, *, input_dtypes=None, depth=0, node_budget=None):
    lookup, specs, declarations = _normalize_graph_nodes(graph, registry, limits, depth=depth, node_budget=node_budget)
    ordered, dependencies, external = _topological_sort(graph, lookup, declarations)
    _validate_reachability(graph, lookup, dependencies, external)
    loop_bodies = {}
    dtypes = _propagate_dtypes(
        graph,
        ordered,
        specs,
        registry=registry,
        limits=limits,
        input_dtypes=input_dtypes,
        loop_bodies=loop_bodies,
        depth=depth,
        node_budget=node_budget,
    )
    return ordered, specs, dtypes, loop_bodies


def _canonical_arguments(spec, args, source):
    """Drop arguments added after release (``Arg(since=...)``) that hold their default.

    Such a node means exactly what it meant before the argument existed, so it
    keeps that release's args, argument origins and therefore digests. Saved
    plans without the argument load because resolution fills the default and
    drops it again; module construction fills it back in.
    """
    omitted = {name for name, value in args.items() if name in spec.args and spec.args[name].omitted(value)}
    if not omitted:
        return args, source
    args = {name: value for name, value in args.items() if name not in omitted}
    if source and "argument_origins" in source:
        source = dict(source)
        source["argument_origins"] = {name: origin for name, origin in source["argument_origins"].items()
                                      if name not in omitted}
    return args, source


def _node_alias(specs, node_id, aliases=None):
    if aliases is not None and node_id in aliases:
        return aliases[node_id]
    spec = specs.get(node_id)
    return spec.alias if spec is not None else "loop"


class _Solver:
    def __init__(
        self,
        graph,
        nodes,
        specs,
        limits,
        dtypes=None,
        *,
        loop_bodies=None,
        registry=None,
        batch_override=None,
        allow_open_contracts=False,
    ):
        self.graph, self.nodes, self.specs, self.limits = graph, nodes, specs, limits
        self.dtypes = {} if dtypes is None else dtypes
        self.registry = registry
        self.batch = batch_override if batch_override is not None else graph.input_shape[0]
        # The batch entry every port of the node being solved shares, unless the
        # operator declares that it moves tensors across the batch axis itself.
        self.node_batch = None
        self.origins = {}
        self.shapes = {}
        for name, entry in graph.inputs.items():
            if allow_open_contracts and not entry["shape"]:
                continue
            for axis in range(len(entry["shape"])):
                self.origins[(f"input:{name}", axis)] = f"external input contract '{name}'"
            self.shapes[f"input:{name}"] = list(entry["shape"])
        self.args = {node.id: dict(node.args) for node in nodes}
        self.changed = False
        self.node = None
        self.intervals = {}
        for name, entry in graph.outputs.items():
            if allow_open_contracts and not entry["shape"]:
                continue
            for axis in range(len(entry["shape"])):
                self.origins[(entry["ref"], axis)] = f"external output contract '{name}'"
            self.set_shape(entry["ref"], entry["shape"])
        self.views = {
            node.id: (None if node.op in STRUCTURED_OPS else NodeView(self, node, specs[node.id]))
            for node in nodes
        }
        self.node_aliases = {
            node.id: (
                "loop" if node.op == LOOP_OP
                else "moe_block" if node.op == MOE_BLOCK_OP
                else "route_block" if node.op == ROUTE_BLOCK_OP
                else "ttt_block" if node.op == TTT_BLOCK_OP
                else "flow_block" if node.op == FLOW_BLOCK_OP
                else "grad_block" if node.op == GRAD_BLOCK_OP
                else "jvp_block" if node.op == JVP_BLOCK_OP
                else specs[node.id].alias
            )
            for node in nodes
        }
        self.node_refs = {
            node.id: (
                self.port_refs(node)
                if node.op in STRUCTURED_OPS
                else (None if specs[node.id].batch == "relation" else self.port_refs(node))
            )
            for node in nodes
        }
        self.loop_solvers = {}
        self.moe_solvers = {}
        self.route_solvers = {}
        self.ttt_solvers = {}
        self.flow_solvers = {}
        self.grad_solvers = {}
        self.jvp_solvers = {}
        loop_bodies = loop_bodies or {}
        for node in nodes:
            if node.op == LOOP_OP:
                body_graph, body_ordered, body_specs, body_dtypes, body_in_dtypes, body_sub_loops = loop_bodies[node.id]
                inner = _Solver(
                    body_graph,
                    body_ordered,
                    body_specs,
                    limits,
                    body_dtypes,
                    loop_bodies=body_sub_loops,
                    registry=registry,
                    batch_override=self.batch,
                    allow_open_contracts=True,
                )
                self.loop_solvers[node.id] = (inner, body_graph, body_in_dtypes)
            elif node.op == MOE_BLOCK_OP:
                body_graph, body_ordered, body_specs, body_dtypes, body_in_dtypes, body_sub_loops = loop_bodies[node.id]
                # Expert subgraphs always receive variable routed batch sizes N_e <= B (or N_e <= B*T),
                # so the expert body contract always carries symbolic batch 'B'.
                inner = _Solver(
                    body_graph,
                    body_ordered,
                    body_specs,
                    limits,
                    body_dtypes,
                    loop_bodies=body_sub_loops,
                    registry=registry,
                    batch_override=BATCH,
                    allow_open_contracts=True,
                )
                self.moe_solvers[node.id] = (inner, body_graph, body_in_dtypes)
            elif node.op == ROUTE_BLOCK_OP:
                branch_solvers = []
                for body_graph, body_ordered, body_specs, body_dtypes, body_in_dtypes, body_sub_loops in loop_bodies[node.id]:
                    inner = _Solver(
                        body_graph,
                        body_ordered,
                        body_specs,
                        limits,
                        body_dtypes,
                        loop_bodies=body_sub_loops,
                        registry=registry,
                        batch_override=BATCH,
                        allow_open_contracts=True,
                    )
                    branch_solvers.append((inner, body_graph, body_in_dtypes))
                self.route_solvers[node.id] = branch_solvers
            elif node.op == TTT_BLOCK_OP:
                body_graph, body_ordered, body_specs, body_dtypes, body_in_dtypes, body_sub_loops = loop_bodies[node.id]
                # Memory subgraphs act per-chunk [C, D_k] -> [C, D_v], so the body carries symbolic batch 'B'.
                inner = _Solver(
                    body_graph,
                    body_ordered,
                    body_specs,
                    limits,
                    body_dtypes,
                    loop_bodies=body_sub_loops,
                    registry=registry,
                    batch_override=BATCH,
                    allow_open_contracts=True,
                )
                self.ttt_solvers[node.id] = (inner, body_graph, body_in_dtypes)
            elif node.op == FLOW_BLOCK_OP:
                body_graph, body_ordered, body_specs, body_dtypes, body_in_dtypes, body_sub_loops = loop_bodies[node.id]
                inner = _Solver(
                    body_graph,
                    body_ordered,
                    body_specs,
                    limits,
                    body_dtypes,
                    loop_bodies=body_sub_loops,
                    registry=registry,
                    batch_override=self.batch,
                    allow_open_contracts=True,
                )
                self.flow_solvers[node.id] = (inner, body_graph, body_in_dtypes)
            elif node.op == GRAD_BLOCK_OP:
                body_graph, body_ordered, body_specs, body_dtypes, body_in_dtypes, body_sub_loops = loop_bodies[node.id]
                inner = _Solver(
                    body_graph,
                    body_ordered,
                    body_specs,
                    limits,
                    body_dtypes,
                    loop_bodies=body_sub_loops,
                    registry=registry,
                    batch_override=self.batch,
                    allow_open_contracts=True,
                )
                self.grad_solvers[node.id] = (inner, body_graph, body_in_dtypes)
            elif node.op == JVP_BLOCK_OP:
                body_graph, body_ordered, body_specs, body_dtypes, body_in_dtypes, body_sub_loops = loop_bodies[node.id]
                inner = _Solver(
                    body_graph,
                    body_ordered,
                    body_specs,
                    limits,
                    body_dtypes,
                    loop_bodies=body_sub_loops,
                    registry=registry,
                    batch_override=self.batch,
                    allow_open_contracts=True,
                )
                self.jvp_solvers[node.id] = (inner, body_graph, body_in_dtypes)

    def error(self, code, message):
        source = self.node.source if self.node and self.node.source else {}
        raise HNDLError(code, message, node=self.node.id if self.node else None, **source_location(source))

    def set_shape(self, ref, values, code="E_CONSTRAINT"):
        values = list(values)
        if len(values) not in SUPPORTED_RANKS:
            self.error(code, f"Unsupported tensor rank {len(values)} at {ref}")
        for axis, value in enumerate(values):
            if value is None:
                continue
            if axis == 0:
                if not self.valid_batch(value):
                    self.error(code, f"Batch contract {value!r} conflicts with {self.batch!r} at {ref}")
                continue
            if type(value) is not int or value <= 0:
                self.error(code, f"Dimension {axis} at {ref} must be positive, got {value}")
            if value > self.limits["max_dimension"]:
                self.error("E_RESOURCE", f"Dimension {axis} at {ref} exceeds max_dimension")
        known = [value for value in values[1:] if value is not None]
        if prod(known) > self.limits["max_elements"]:
            self.error("E_RESOURCE", f"Tensor {ref} exceeds max_elements per example")
        old = self.shapes.get(ref)
        if old is None:
            self.shapes[ref] = values
            origin = f"node '{self.node.id}' ({_node_alias(self.specs, self.node.id, self.node_aliases)})" if self.node else "contract"
            for axis, val in enumerate(values):
                if val is not None and (ref, axis) not in self.origins:
                    self.origins[(ref, axis)] = origin
            self.changed = True
            return
        if len(old) != len(values):
            old_orig = self.origins.get((ref, 0), "existing contract")
            new_orig = f"node '{self.node.id}' ({_node_alias(self.specs, self.node.id, self.node_aliases)})" if self.node else "incoming contract"
            self.error(code, f"Rank conflict for {ref}: {len(old)} (established by {old_orig}) versus {len(values)} (required by {new_orig}); full shapes: {format_shape(old)} vs {format_shape(values)}")
        for index, value in enumerate(values):
            if value is None:
                continue
            if old[index] is None:
                old[index] = value
                self.origins[(ref, index)] = (
                    f"node '{self.node.id}' ({_node_alias(self.specs, self.node.id, self.node_aliases)})" if self.node else "contract"
                )
                self.changed = True
            elif old[index] != value:
                old_orig = self.origins.get((ref, index), "existing contract")
                new_orig = f"node '{self.node.id}' ({_node_alias(self.specs, self.node.id, self.node_aliases)})" if self.node else "incoming contract"
                if index == 0:
                    self.error(code, f"Batch {old[index]!r} (established by {old_orig}) at {ref} conflicts with required {value!r} (required by {new_orig}); full shapes: {format_shape(old)} vs {format_shape(values)}")
                else:
                    self.error(code, f"Dimension {index} at {ref}: {old[index]} (established by {old_orig}) conflicts with required {value} (required by {new_orig}); full shapes: {format_shape(old)} vs {format_shape(values)}")
        merged_known = [v for v in old[1:] if v is not None]
        if prod(merged_known) > self.limits["max_elements"]:
            self.error("E_RESOURCE", f"Tensor {ref} exceeds max_elements per example")

    def valid_batch(self, value):
        """Whether a batch entry is admissible for this plan.

        A plan whose contracts fix a concrete batch keeps integer batches; a
        symbolic plan carries ``"B"`` or a multiple of it, which only a
        batch-axis join or split introduces.
        """
        if type(self.batch) is int:
            return type(value) is int and value > 0
        return batch_multiple(value) is not None

    def share_batch(self, refs):
        """Batch passes through unchanged, so one node's ports agree on it.

        The entry may be ``"B"`` or a multiple such as ``"2*B"``; an operator
        that moves tensors across the batch axis declares ``batch="relation"``
        and is excluded here, setting axis 0 on each port itself.
        """
        known = None
        for ref in refs:
            shape = self.shapes.get(ref)
            if shape is None or shape[0] is None:
                continue
            if known is not None and shape[0] != known:
                self.error("E_CONSTRAINT", f"Batch {shape[0]!r} at {ref} conflicts with {known!r} on the same node")
            known = shape[0]
        self.node_batch = known
        if known is None:
            return
        for ref in refs:
            shape = self.shapes.get(ref)
            if shape is not None and shape[0] is None:
                shape[0] = known
                self.changed = True

    def rank(self, ref, rank):
        shape = self.shapes.get(ref)
        if shape is not None and len(shape) == rank:
            if shape[0] is None and self.node_batch is not None:
                shape[0] = self.node_batch
                self.changed = True
            return shape
        batch = self.node_batch if shape is None else shape[0]
        self.set_shape(ref, [batch] + [None] * (rank - 1))
        return self.shapes[ref]

    def axis(self, ref, axis, value, code="E_CONSTRAINT"):
        shape = self.shapes.get(ref)
        if shape is None or value is None or not (0 <= axis < len(shape)):
            return
        if shape[axis] == value:
            return
        updated = [None] * len(shape)
        updated[0] = shape[0]
        updated[axis] = value
        self.set_shape(ref, updated, code)

    def equal(self, left, right):
        a, b = self.shapes.get(left), self.shapes.get(right)
        if a is not None:
            self.set_shape(right, a)
        if b is not None:
            self.set_shape(left, b)

    def argument(self, args, name, value):
        if value is None:
            return
        if name not in args:
            args[name] = value
            self.changed = True
        elif args[name] != value:
            self.error("E_CONSTRAINT", f"Explicit {name}={args[name]} conflicts with required {value}")

    def product(self, left, right):
        a, b = self.shapes.get(left), self.shapes.get(right)
        if a is None or b is None:
            return
        for source, target, ref in ((a, b, right), (b, a, left)):
            if any(value is None for value in source[1:]):
                continue
            total = prod(source[1:])
            missing = [i for i in range(1, len(target)) if target[i] is None]
            known = prod(value for value in target[1:] if value is not None)
            if not missing:
                if known != total:
                    self.error("E_RESHAPE", f"Element count {total} cannot satisfy reshape count {known}; preserve explicit dimensions")
            elif len(missing) == 1:
                if total % known or total // known <= 0:
                    self.error("E_RESHAPE", f"Element count {total} is not divisible by known reshape product {known}")
                self.axis(ref, missing[0], total // known, "E_RESHAPE")

    def interval(self, ref, axis, lower, upper):
        """Intersect a bounded inverse interval, fixing the axis when it collapses."""
        if axis < 0:
            return
        previous = self.intervals.get((ref, axis))
        if previous:
            lower, upper = max(lower, previous[0]), min(upper, previous[1])
        if lower > upper:
            self.error("E_CONSTRAINT", "Convolution inverse intervals are incompatible")
        self.intervals[ref, axis] = (lower, upper)
        shape = self.shapes.get(ref)
        known = shape[axis] if shape is not None and 0 <= axis < len(shape) else None
        if known is not None and not lower <= known <= upper:
            self.error("E_CONSTRAINT", f"Input extent {known} lies outside required [{lower}, {upper}]")
        if lower == upper:
            self.axis(ref, axis, lower)

    def port_refs(self, node):
        return list(node.inputs.values()) + [f"node:{node.id}/{port}" for port in node.outputs]

    def _apply_loop(self, node):
        self.node = node
        inner, body_graph, _ = self.loop_solvers[node.id]
        state_ports = node.args["state_ports"]
        const_ports = node.args["const_ports"]
        step_input = node.args.get("step_input")
        refs = self.node_refs[node.id]
        self.node_batch = None
        self.share_batch(refs)

        for s in state_ports:
            self.equal(node.inputs[s], f"node:{node.id}/{s}")
        self.share_batch(refs)

        # The body binds its own B to the rows received on each invocation.
        # A multiple such as 2*B belongs only to the enclosing graph.
        body_batch = self.node_batch if type(self.batch) is int else BATCH
        if step_input is not None:
            inner.set_shape(f"input:{step_input}", [body_batch, 1])
        for s in state_ports:
            shape = self.shapes.get(node.inputs[s])
            if shape is not None:
                shape = [body_batch, *shape[1:]]
                inner.set_shape(f"input:{s}", shape)
                inner.set_shape(body_graph.outputs[s]["ref"], shape)
        for c in const_ports:
            shape = self.shapes.get(node.inputs[c])
            if shape is not None:
                inner.set_shape(f"input:{c}", [body_batch, *shape[1:]])

        for inner_iter in range(self.limits["max_iterations"]):
            inner.changed = False
            for s in state_ports:
                inner.equal(f"input:{s}", body_graph.outputs[s]["ref"])
            for sub_node in inner.nodes:
                inner.apply(sub_node)
            if inner_iter > 0 and not inner.changed:
                break
            inner.changed = False
            for s in state_ports:
                inner.equal(f"input:{s}", body_graph.outputs[s]["ref"])
            for sub_node in reversed(inner.nodes):
                inner.apply(sub_node)
            if not inner.changed:
                break
        else:
            self.error("E_RESOURCE", "Shape rules inside loop body exceeded max_iterations")

        for s in state_ports:
            for ref_in_body in (f"input:{s}", body_graph.outputs[s]["ref"]):
                shape = inner.shapes.get(ref_in_body)
                if shape is not None:
                    shape = [self.node_batch, *shape[1:]]
                    self.set_shape(node.inputs[s], shape)
                    self.set_shape(f"node:{node.id}/{s}", shape)
        for c in const_ports:
            shape = inner.shapes.get(f"input:{c}")
            if shape is not None:
                self.set_shape(node.inputs[c], [self.node_batch, *shape[1:]])
        self.share_batch(refs)

    def _apply_moe_block(self, node):
        self.node = node
        inner, body_graph, _ = self.moe_solvers[node.id]
        granularity = node.args["granularity"]
        const_ports = node.args["const_ports"]
        refs = self.node_refs[node.id]
        x_ref = node.inputs[EXTERNAL_INPUT]
        out_ref = f"node:{node.id}/out"
        body_out_ref = body_graph.outputs[EXTERNAL_OUTPUT]["ref"]

        self.node_batch = None
        self.share_batch(refs)
        effective_batch = self.node_batch if self.node_batch is not None else self.batch

        if granularity == "sample":
            x_shape = self.shapes.get(x_ref)
            if x_shape is not None:
                inner.set_shape(f"input:{EXTERNAL_INPUT}", [BATCH, *x_shape[1:]])
            out_shape = self.shapes.get(out_ref)
            if out_shape is not None:
                inner.set_shape(body_out_ref, [BATCH, *out_shape[1:]])
            for c in const_ports:
                c_shape = self.shapes.get(node.inputs[c])
                if c_shape is not None:
                    inner.set_shape(f"input:{c}", [BATCH, *c_shape[1:]])
        else:
            x_shape = self.shapes.get(x_ref)
            out_shape = self.shapes.get(out_ref)
            if x_shape is not None and len(x_shape) not in (2, 3):
                self.error(
                    "E_CONSTRAINT",
                    f"MoE granularity='token' requires rank-2 [B, D] or rank-3 [B, T, D] input, got rank {len(x_shape)}",
                )
            if out_shape is not None and len(out_shape) not in (2, 3):
                self.error(
                    "E_CONSTRAINT",
                    f"MoE granularity='token' requires rank-2 [B, D] or rank-3 [B, T, D] output, got rank {len(out_shape)}",
                )
            if x_shape is not None:
                self.rank(out_ref, len(x_shape))
                if len(x_shape) == 3 and x_shape[1] is not None:
                    self.axis(out_ref, 1, x_shape[1])
            out_shape = self.shapes.get(out_ref)
            if out_shape is not None:
                self.rank(x_ref, len(out_shape))
                if len(out_shape) == 3 and out_shape[1] is not None:
                    self.axis(x_ref, 1, out_shape[1])
            x_shape = self.shapes.get(x_ref)
            out_shape = self.shapes.get(out_ref)
            if x_shape is not None:
                inner.set_shape(f"input:{EXTERNAL_INPUT}", [BATCH, x_shape[-1]])
            if out_shape is not None:
                inner.set_shape(body_out_ref, [BATCH, out_shape[-1]])
            for c in const_ports:
                c_shape = self.shapes.get(node.inputs[c])
                if c_shape is None:
                    continue
                if x_shape is not None and len(x_shape) == 3:
                    if len(c_shape) == 2:
                        inner.set_shape(f"input:{c}", [BATCH, c_shape[1]])
                    elif len(c_shape) == 3:
                        if x_shape[1] is not None:
                            self.axis(node.inputs[c], 1, x_shape[1])
                        elif c_shape[1] is not None:
                            self.axis(x_ref, 1, c_shape[1])
                            self.axis(out_ref, 1, c_shape[1])
                        inner.set_shape(f"input:{c}", [BATCH, c_shape[2]])
                    else:
                        self.error(
                            "E_CONSTRAINT",
                            f"MoE granularity='token' const port {c!r} must be rank 2 or 3 for rank-3 input, got rank {len(c_shape)}",
                        )
                elif x_shape is not None and len(x_shape) == 2:
                    inner.set_shape(f"input:{c}", [BATCH, *c_shape[1:]])

        for inner_iter in range(self.limits["max_iterations"]):
            inner.changed = False
            for sub_node in inner.nodes:
                inner.apply(sub_node)
            if inner_iter > 0 and not inner.changed:
                break
            inner.changed = False
            for sub_node in reversed(inner.nodes):
                inner.apply(sub_node)
            if not inner.changed:
                break
        else:
            self.error("E_RESOURCE", "Shape rules inside MoE expert body exceeded max_iterations")

        self.share_batch(refs)
        effective_batch = self.node_batch if self.node_batch is not None else self.batch
        if granularity == "sample":
            bx = inner.shapes.get(f"input:{EXTERNAL_INPUT}")
            if bx is not None:
                self.set_shape(x_ref, [effective_batch, *bx[1:]])
            bo = inner.shapes.get(body_out_ref)
            if bo is not None:
                self.set_shape(out_ref, [effective_batch, *bo[1:]])
            for c in const_ports:
                bc = inner.shapes.get(f"input:{c}")
                if bc is not None:
                    self.set_shape(node.inputs[c], [effective_batch, *bc[1:]])
        else:
            x_shape = self.shapes.get(x_ref)
            out_shape = self.shapes.get(out_ref)
            bx = inner.shapes.get(f"input:{EXTERNAL_INPUT}")
            if bx is not None:
                if len(bx) != 2:
                    self.error(
                        "E_CONSTRAINT",
                        f"MoE granularity='token' expert body input must be rank 2 [B, D], got rank {len(bx)}",
                    )
                if x_shape is not None and bx[1] is not None:
                    self.axis(x_ref, len(x_shape) - 1, bx[1])
            bo = inner.shapes.get(body_out_ref)
            if bo is not None:
                if len(bo) != 2:
                    self.error(
                        "E_CONSTRAINT",
                        f"MoE granularity='token' expert body output must be rank 2 [B, D], got rank {len(bo)}",
                    )
                if out_shape is not None and bo[1] is not None:
                    self.axis(out_ref, len(out_shape) - 1, bo[1])
            for c in const_ports:
                c_shape = self.shapes.get(node.inputs[c])
                bc = inner.shapes.get(f"input:{c}")
                if c_shape is not None and bc is not None:
                    if x_shape is not None and len(x_shape) == 3:
                        if len(bc) != 2:
                            self.error(
                                "E_CONSTRAINT",
                                f"MoE granularity='token' const port {c!r} body shape must be rank 2, got rank {len(bc)}",
                            )
                        if bc[1] is not None:
                            self.axis(node.inputs[c], len(c_shape) - 1, bc[1])
                    elif x_shape is not None and len(x_shape) == 2:
                        self.set_shape(node.inputs[c], [effective_batch, *bc[1:]])
        self.share_batch(refs)

    def _apply_route_block(self, node):
        self.node = node
        branch_solvers = self.route_solvers[node.id]
        granularity = node.args["granularity"]
        const_ports = node.args["const_ports"]
        refs = self.node_refs[node.id]
        x_ref = node.inputs[EXTERNAL_INPUT]
        ids_ref = node.inputs["route_ids"]
        out_ports = tuple(node.outputs)
        out_refs = tuple(f"node:{node.id}/{port}" for port in out_ports)

        self.node_batch = None
        self.share_batch(refs)
        effective_batch = self.node_batch if self.node_batch is not None else self.batch

        if granularity == "sample":
            self.set_shape(ids_ref, [effective_batch, 1])
            x_shape = self.shapes.get(x_ref)
            for inner, branch_graph, _ in branch_solvers:
                if x_shape is not None:
                    inner.set_shape(f"input:{EXTERNAL_INPUT}", [BATCH, *x_shape[1:]])
                for port, out_ref in zip(out_ports, out_refs):
                    out_shape = self.shapes.get(out_ref)
                    if out_shape is not None:
                        b_port = _branch_out_port(out_ports, branch_graph.outputs, port)
                        inner.set_shape(branch_graph.outputs[b_port]["ref"], [BATCH, *out_shape[1:]])
                for c in const_ports:
                    c_shape = self.shapes.get(node.inputs[c])
                    if c_shape is not None:
                        inner.set_shape(f"input:{c}", [BATCH, *c_shape[1:]])
        else:
            self.rank(ids_ref, 2)
            ids_shape = self.shapes.get(ids_ref)
            x_shape = self.shapes.get(x_ref)
            if x_shape is not None and len(x_shape) not in (2, 3):
                self.error(
                    "E_CONSTRAINT",
                    f"Route granularity='token' requires rank-2 [B, D] or rank-3 [B, T, D] input, got rank {len(x_shape)}",
                )
            for out_ref in out_refs:
                out_shape = self.shapes.get(out_ref)
                if out_shape is not None and len(out_shape) not in (2, 3):
                    self.error(
                        "E_CONSTRAINT",
                        f"Route granularity='token' requires rank-2 [B, D] or rank-3 [B, T, D] output, got rank {len(out_shape)}",
                    )
            known_rank = len(x_shape) if x_shape is not None else None
            if known_rank is None:
                for out_ref in out_refs:
                    os = self.shapes.get(out_ref)
                    if os is not None:
                        known_rank = len(os)
                        break
            if known_rank is None and ids_shape is not None and ids_shape[1] is not None and ids_shape[1] > 1:
                known_rank = 3
            if known_rank is not None:
                self.rank(x_ref, known_rank)
                for out_ref in out_refs:
                    self.rank(out_ref, known_rank)
                if known_rank == 2:
                    self.axis(ids_ref, 1, 1)
                else:
                    seq_len = None
                    x_s = self.shapes.get(x_ref)
                    if x_s is not None and x_s[1] is not None:
                        seq_len = x_s[1]
                    if seq_len is None and ids_shape is not None and ids_shape[1] is not None:
                        seq_len = ids_shape[1]
                    if seq_len is None:
                        for out_ref in out_refs:
                            os = self.shapes.get(out_ref)
                            if os is not None and os[1] is not None:
                                seq_len = os[1]
                                break
                    if seq_len is not None:
                        self.axis(x_ref, 1, seq_len)
                        self.axis(ids_ref, 1, seq_len)
                        for out_ref in out_refs:
                            self.axis(out_ref, 1, seq_len)
            x_shape = self.shapes.get(x_ref)
            for inner, branch_graph, _ in branch_solvers:
                if x_shape is not None:
                    inner.set_shape(f"input:{EXTERNAL_INPUT}", [BATCH, x_shape[-1]])
                for port, out_ref in zip(out_ports, out_refs):
                    out_shape = self.shapes.get(out_ref)
                    if out_shape is not None:
                        b_port = _branch_out_port(out_ports, branch_graph.outputs, port)
                        inner.set_shape(branch_graph.outputs[b_port]["ref"], [BATCH, out_shape[-1]])
                for c in const_ports:
                    c_shape = self.shapes.get(node.inputs[c])
                    if c_shape is None:
                        continue
                    if x_shape is not None and len(x_shape) == 3:
                        if len(c_shape) == 2:
                            inner.set_shape(f"input:{c}", [BATCH, c_shape[1]])
                        elif len(c_shape) == 3:
                            if x_shape[1] is not None:
                                self.axis(node.inputs[c], 1, x_shape[1])
                            elif c_shape[1] is not None:
                                self.axis(x_ref, 1, c_shape[1])
                                self.axis(ids_ref, 1, c_shape[1])
                                for out_ref in out_refs:
                                    self.axis(out_ref, 1, c_shape[1])
                            inner.set_shape(f"input:{c}", [BATCH, c_shape[2]])
                        else:
                            self.error(
                                "E_CONSTRAINT",
                                f"Route granularity='token' const port {c!r} must be rank 2 or 3 for rank-3 input, got rank {len(c_shape)}",
                            )
                    elif x_shape is not None and len(x_shape) == 2:
                        inner.set_shape(f"input:{c}", [BATCH, *c_shape[1:]])

        for idx, (inner, _, _) in enumerate(branch_solvers):
            for inner_iter in range(self.limits["max_iterations"]):
                inner.changed = False
                for sub_node in inner.nodes:
                    inner.apply(sub_node)
                if inner_iter > 0 and not inner.changed:
                    break
                inner.changed = False
                for sub_node in reversed(inner.nodes):
                    inner.apply(sub_node)
                if not inner.changed:
                    break
            else:
                self.error("E_RESOURCE", f"Shape rules inside route branch[{idx}] exceeded max_iterations")

        self.share_batch(refs)
        effective_batch = self.node_batch if self.node_batch is not None else self.batch
        if granularity == "sample":
            for inner, branch_graph, _ in branch_solvers:
                bx = inner.shapes.get(f"input:{EXTERNAL_INPUT}")
                if bx is not None:
                    self.set_shape(x_ref, [effective_batch, *bx[1:]])
                for port, out_ref in zip(out_ports, out_refs):
                    b_port = _branch_out_port(out_ports, branch_graph.outputs, port)
                    bo = inner.shapes.get(branch_graph.outputs[b_port]["ref"])
                    if bo is not None:
                        self.set_shape(out_ref, [effective_batch, *bo[1:]])
                for c in const_ports:
                    bc = inner.shapes.get(f"input:{c}")
                    if bc is not None:
                        self.set_shape(node.inputs[c], [effective_batch, *bc[1:]])
        else:
            x_shape = self.shapes.get(x_ref)
            for idx, (inner, branch_graph, _) in enumerate(branch_solvers):
                bx = inner.shapes.get(f"input:{EXTERNAL_INPUT}")
                if bx is not None:
                    if len(bx) != 2:
                        self.error(
                            "E_CONSTRAINT",
                            f"Route granularity='token' branch[{idx}] input must be rank 2 [B, D], got rank {len(bx)}",
                        )
                    if x_shape is not None and bx[1] is not None:
                        self.axis(x_ref, len(x_shape) - 1, bx[1])
                for port, out_ref in zip(out_ports, out_refs):
                    b_port = _branch_out_port(out_ports, branch_graph.outputs, port)
                    bo = inner.shapes.get(branch_graph.outputs[b_port]["ref"])
                    out_shape = self.shapes.get(out_ref)
                    if bo is not None:
                        if len(bo) != 2:
                            self.error(
                                "E_CONSTRAINT",
                                f"Route granularity='token' branch[{idx}] output {port!r} must be rank 2 [B, D], got rank {len(bo)}",
                            )
                        if out_shape is not None and bo[1] is not None:
                            self.axis(out_ref, len(out_shape) - 1, bo[1])
                for c in const_ports:
                    c_shape = self.shapes.get(node.inputs[c])
                    bc = inner.shapes.get(f"input:{c}")
                    if c_shape is not None and bc is not None:
                        if x_shape is not None and len(x_shape) == 3:
                            if len(bc) != 2:
                                self.error(
                                    "E_CONSTRAINT",
                                    f"Route granularity='token' const port {c!r} branch[{idx}] shape must be rank 2, got rank {len(bc)}",
                                )
                            if bc[1] is not None:
                                self.axis(node.inputs[c], len(c_shape) - 1, bc[1])
                        elif x_shape is not None and len(x_shape) == 2:
                            self.set_shape(node.inputs[c], [effective_batch, *bc[1:]])
        self.share_batch(refs)

    def _apply_ttt_block(self, node):
        self.node = node
        inner, body_graph, _ = self.ttt_solvers[node.id]
        refs = self.node_refs[node.id]
        q_ref = node.inputs["q"]
        k_ref = node.inputs["k"]
        v_ref = node.inputs["v"]
        out_ref = f"node:{node.id}/out"
        body_out_ref = body_graph.outputs[EXTERNAL_OUTPUT]["ref"]
        gate_refs = tuple(node.inputs[p] for p in _TTT_OPTIONAL_PORTS if p in node.inputs)

        self.node_batch = None
        self.share_batch(refs)

        for ref in (q_ref, k_ref, v_ref, out_ref, *gate_refs):
            self.rank(ref, 3)
        for g_ref in gate_refs:
            self.axis(g_ref, 2, 1)

        seq_len = None
        for ref in (q_ref, k_ref, v_ref, out_ref, *gate_refs):
            sh = self.shapes.get(ref)
            if sh is not None and sh[1] is not None:
                seq_len = sh[1]
                break
        if seq_len is not None:
            for ref in (q_ref, k_ref, v_ref, out_ref, *gate_refs):
                self.axis(ref, 1, seq_len)

        d_k = None
        for ref in (q_ref, k_ref):
            sh = self.shapes.get(ref)
            if sh is not None and sh[2] is not None:
                d_k = sh[2]
                break
        if d_k is not None:
            self.axis(q_ref, 2, d_k)
            self.axis(k_ref, 2, d_k)
            inner.set_shape(f"input:{EXTERNAL_INPUT}", [BATCH, d_k])
        else:
            inner.rank(f"input:{EXTERNAL_INPUT}", 2)

        d_v = None
        for ref in (v_ref, out_ref):
            sh = self.shapes.get(ref)
            if sh is not None and sh[2] is not None:
                d_v = sh[2]
                break
        if d_v is not None:
            self.axis(v_ref, 2, d_v)
            self.axis(out_ref, 2, d_v)
            inner.set_shape(body_out_ref, [BATCH, d_v])
        else:
            inner.rank(body_out_ref, 2)

        for inner_iter in range(self.limits["max_iterations"]):
            inner.changed = False
            for sub_node in inner.nodes:
                inner.apply(sub_node)
            if inner_iter > 0 and not inner.changed:
                break
            inner.changed = False
            for sub_node in reversed(inner.nodes):
                inner.apply(sub_node)
            if not inner.changed:
                break
        else:
            self.error("E_RESOURCE", "Shape rules inside ttt_memory body exceeded max_iterations")

        bx = inner.shapes.get(f"input:{EXTERNAL_INPUT}")
        if bx is not None:
            if len(bx) != 2:
                self.error("E_CONSTRAINT", f"TTT memory body input must be rank 2 [B, D_k], got rank {len(bx)}")
            if bx[1] is not None:
                self.axis(q_ref, 2, bx[1])
                self.axis(k_ref, 2, bx[1])
        bo = inner.shapes.get(body_out_ref)
        if bo is not None:
            if len(bo) != 2:
                self.error("E_CONSTRAINT", f"TTT memory body output must be rank 2 [B, D_v], got rank {len(bo)}")
            if bo[1] is not None:
                self.axis(v_ref, 2, bo[1])
                self.axis(out_ref, 2, bo[1])
        self.share_batch(refs)

    def _apply_flow_block(self, node):
        self.node = node
        inner, body_graph, _ = self.flow_solvers[node.id]
        const_ports = node.args["const_ports"]
        refs = self.node_refs[node.id]
        x_ref = node.inputs[EXTERNAL_INPUT]
        z_ref = f"node:{node.id}/z"
        log_det_ref = f"node:{node.id}/log_det"
        single_out = tuple(body_graph.outputs) == (EXTERNAL_OUTPUT,)

        self.node_batch = None
        self.share_batch(refs)
        effective_batch = self.node_batch if self.node_batch is not None else self.batch
        body_batch = self.node_batch if type(self.batch) is int else BATCH

        self.rank(x_ref, 3)
        self.rank(z_ref, 3)
        self.equal(x_ref, z_ref)
        self.set_shape(log_det_ref, [effective_batch, 1])
        self.share_batch(refs)
        effective_batch = self.node_batch if self.node_batch is not None else self.batch
        body_batch = self.node_batch if type(self.batch) is int else BATCH

        x_shape = self.shapes.get(x_ref)
        if x_shape is not None:
            inner.set_shape(f"input:{EXTERNAL_INPUT}", [body_batch, x_shape[1], x_shape[2]])
            if single_out:
                out_ref = body_graph.outputs[EXTERNAL_OUTPUT]["ref"]
                inner.rank(out_ref, 3)
                if x_shape[1] is not None:
                    inner.axis(out_ref, 1, x_shape[1])
                if x_shape[2] is not None:
                    inner.axis(out_ref, 2, 2 * x_shape[2])
            else:
                mu_ref = body_graph.outputs["mu"]["ref"]
                ls_ref = body_graph.outputs["log_scale"]["ref"]
                inner.set_shape(mu_ref, [body_batch, x_shape[1], x_shape[2]])
                inner.set_shape(ls_ref, [body_batch, x_shape[1], x_shape[2]])
        for c in const_ports:
            c_shape = self.shapes.get(node.inputs[c])
            if c_shape is not None:
                inner.set_shape(f"input:{c}", [body_batch, *c_shape[1:]])

        for inner_iter in range(self.limits["max_iterations"]):
            inner.changed = False
            if not single_out:
                inner.equal(body_graph.outputs["mu"]["ref"], body_graph.outputs["log_scale"]["ref"])
            for sub_node in inner.nodes:
                inner.apply(sub_node)
            if inner_iter > 0 and not inner.changed:
                break
            inner.changed = False
            if not single_out:
                inner.equal(body_graph.outputs["mu"]["ref"], body_graph.outputs["log_scale"]["ref"])
            for sub_node in reversed(inner.nodes):
                inner.apply(sub_node)
            if not inner.changed:
                break
        else:
            self.error("E_RESOURCE", "Shape rules inside flow_block conditioner exceeded max_iterations")

        self.share_batch(refs)
        effective_batch = self.node_batch if self.node_batch is not None else self.batch
        bx = inner.shapes.get(f"input:{EXTERNAL_INPUT}")
        if bx is not None:
            if len(bx) != 3:
                self.error(
                    "E_CONSTRAINT",
                    f"Flow block conditioner input 'x' must be rank 3 [B, T, D], got rank {len(bx)}",
                )
            self.set_shape(x_ref, [effective_batch, bx[1], bx[2]])
            self.set_shape(z_ref, [effective_batch, bx[1], bx[2]])
        if single_out:
            bo = inner.shapes.get(body_graph.outputs[EXTERNAL_OUTPUT]["ref"])
            if bo is not None:
                if len(bo) != 3:
                    self.error(
                        "E_CONSTRAINT",
                        f"Flow block single-output conditioner must return rank 3 [B, T, 2*D], got rank {len(bo)}",
                    )
                if bo[1] is not None:
                    self.axis(x_ref, 1, bo[1])
                    self.axis(z_ref, 1, bo[1])
                if bo[2] is not None:
                    if bo[2] % 2 != 0:
                        self.error(
                            "E_CONSTRAINT",
                            f"Flow block single-output conditioner width must be even (2*D), got {bo[2]}",
                        )
                    self.axis(x_ref, 2, bo[2] // 2)
                    self.axis(z_ref, 2, bo[2] // 2)
        else:
            for port_name in ("mu", "log_scale"):
                bo = inner.shapes.get(body_graph.outputs[port_name]["ref"])
                if bo is not None:
                    if len(bo) != 3:
                        self.error(
                            "E_CONSTRAINT",
                            f"Flow block conditioner output {port_name!r} must be rank 3 [B, T, D], got rank {len(bo)}",
                        )
                    self.set_shape(x_ref, [effective_batch, bo[1], bo[2]])
                    self.set_shape(z_ref, [effective_batch, bo[1], bo[2]])
        for c in const_ports:
            bc = inner.shapes.get(f"input:{c}")
            if bc is not None:
                self.set_shape(node.inputs[c], [effective_batch, *bc[1:]])
        self.equal(x_ref, z_ref)
        self.share_batch(refs)

    def _apply_grad_block(self, node):
        self.node = node
        inner, body_graph, _ = self.grad_solvers[node.id]
        const_ports = node.args["const_ports"]
        refs = self.node_refs[node.id]
        x_ref = node.inputs[EXTERNAL_INPUT]
        out_ref = f"node:{node.id}/out"
        grad_x_ref = f"node:{node.id}/grad_x"
        body_out_ref = body_graph.outputs[EXTERNAL_OUTPUT]["ref"]

        self.node_batch = None
        self.equal(x_ref, grad_x_ref)
        self.share_batch(refs)
        effective_batch = self.node_batch if self.node_batch is not None else self.batch
        body_batch = self.node_batch if type(self.batch) is int else BATCH

        x_shape = self.shapes.get(x_ref)
        if x_shape is not None:
            inner.set_shape(f"input:{EXTERNAL_INPUT}", [body_batch, *x_shape[1:]])
        out_shape = self.shapes.get(out_ref)
        if out_shape is not None:
            inner.set_shape(body_out_ref, [body_batch, *out_shape[1:]])
        for c in const_ports:
            c_shape = self.shapes.get(node.inputs[c])
            if c_shape is not None:
                inner.set_shape(f"input:{c}", [body_batch, *c_shape[1:]])

        for inner_iter in range(self.limits["max_iterations"]):
            inner.changed = False
            for sub_node in inner.nodes:
                inner.apply(sub_node)
            if inner_iter > 0 and not inner.changed:
                break
            inner.changed = False
            for sub_node in reversed(inner.nodes):
                inner.apply(sub_node)
            if not inner.changed:
                break
        else:
            self.error("E_RESOURCE", "Shape rules inside grad_block body exceeded max_iterations")

        self.share_batch(refs)
        effective_batch = self.node_batch if self.node_batch is not None else self.batch
        bx = inner.shapes.get(f"input:{EXTERNAL_INPUT}")
        if bx is not None:
            if len(bx) not in SUPPORTED_RANKS:
                self.error(
                    "E_CONSTRAINT",
                    f"Grad block body input 'x' must have rank in {SUPPORTED_RANKS}, got rank {len(bx)}",
                )
            self.set_shape(x_ref, [effective_batch, *bx[1:]])
            self.set_shape(grad_x_ref, [effective_batch, *bx[1:]])
        bo = inner.shapes.get(body_out_ref)
        if bo is not None:
            if len(bo) not in SUPPORTED_RANKS:
                self.error(
                    "E_CONSTRAINT",
                    f"Grad block body output must have rank in {SUPPORTED_RANKS}, got rank {len(bo)}",
                )
            self.set_shape(out_ref, [effective_batch, *bo[1:]])
        for c in const_ports:
            bc = inner.shapes.get(f"input:{c}")
            if bc is not None:
                self.set_shape(node.inputs[c], [effective_batch, *bc[1:]])
        self.equal(x_ref, grad_x_ref)
        self.share_batch(refs)

    def _apply_jvp_block(self, node):
        self.node = node
        inner, body_graph, _ = self.jvp_solvers[node.id]
        num_primals = int(node.args["num_primals"])
        primal_ports = jvp_primal_ports(num_primals)
        tangent_ports = jvp_tangent_ports(num_primals)
        const_ports = node.args["const_ports"]
        refs = self.node_refs[node.id]
        out_ref = f"node:{node.id}/out"
        dout_ref = f"node:{node.id}/dout"
        body_out_ref = body_graph.outputs[EXTERNAL_OUTPUT]["ref"]

        self.node_batch = None
        for p_port, t_port in zip(primal_ports, tangent_ports):
            self.equal(node.inputs[p_port], node.inputs[t_port])
        self.equal(out_ref, dout_ref)
        self.share_batch(refs)
        effective_batch = self.node_batch if self.node_batch is not None else self.batch
        body_batch = self.node_batch if type(self.batch) is int else BATCH

        for p_port in primal_ports:
            p_shape = self.shapes.get(node.inputs[p_port])
            if p_shape is not None:
                inner.set_shape(f"input:{p_port}", [body_batch, *p_shape[1:]])
        out_shape = self.shapes.get(out_ref)
        if out_shape is not None:
            inner.set_shape(body_out_ref, [body_batch, *out_shape[1:]])
        for c in const_ports:
            c_shape = self.shapes.get(node.inputs[c])
            if c_shape is not None:
                inner.set_shape(f"input:{c}", [body_batch, *c_shape[1:]])

        for inner_iter in range(self.limits["max_iterations"]):
            inner.changed = False
            for sub_node in inner.nodes:
                inner.apply(sub_node)
            if inner_iter > 0 and not inner.changed:
                break
            inner.changed = False
            for sub_node in reversed(inner.nodes):
                inner.apply(sub_node)
            if not inner.changed:
                break
        else:
            self.error("E_RESOURCE", "Shape rules inside jvp_block body exceeded max_iterations")

        self.share_batch(refs)
        effective_batch = self.node_batch if self.node_batch is not None else self.batch
        for p_port, t_port in zip(primal_ports, tangent_ports):
            bp = inner.shapes.get(f"input:{p_port}")
            if bp is not None:
                if len(bp) not in SUPPORTED_RANKS:
                    self.error(
                        "E_CONSTRAINT",
                        f"JVP block body primal input {p_port!r} must have rank in {SUPPORTED_RANKS}, got rank {len(bp)}",
                    )
                self.set_shape(node.inputs[p_port], [effective_batch, *bp[1:]])
                self.set_shape(node.inputs[t_port], [effective_batch, *bp[1:]])
        bo = inner.shapes.get(body_out_ref)
        if bo is not None:
            if len(bo) not in SUPPORTED_RANKS:
                self.error(
                    "E_CONSTRAINT",
                    f"JVP block body output must have rank in {SUPPORTED_RANKS}, got rank {len(bo)}",
                )
            self.set_shape(out_ref, [effective_batch, *bo[1:]])
            self.set_shape(dout_ref, [effective_batch, *bo[1:]])
        for c in const_ports:
            bc = inner.shapes.get(f"input:{c}")
            if bc is not None:
                self.set_shape(node.inputs[c], [effective_batch, *bc[1:]])
        for p_port, t_port in zip(primal_ports, tangent_ports):
            self.equal(node.inputs[p_port], node.inputs[t_port])
        self.equal(out_ref, dout_ref)
        self.share_batch(refs)

    def apply(self, node):
        if node.op == LOOP_OP:
            self._apply_loop(node)
            return
        if node.op == MOE_BLOCK_OP:
            self._apply_moe_block(node)
            return
        if node.op == ROUTE_BLOCK_OP:
            self._apply_route_block(node)
            return
        if node.op == TTT_BLOCK_OP:
            self._apply_ttt_block(node)
            return
        if node.op == FLOW_BLOCK_OP:
            self._apply_flow_block(node)
            return
        if node.op == GRAD_BLOCK_OP:
            self._apply_grad_block(node)
            return
        if node.op == JVP_BLOCK_OP:
            self._apply_jvp_block(node)
            return
        self.node = node
        spec = self.specs[node.id]
        view = self.views[node.id]
        refs = self.node_refs[node.id]
        self.node_batch = None
        if refs is not None:
            self.share_batch(refs)
        self.patterns(spec, view)
        if spec.relation is not None:
            spec.relation(view)
        # A relation may have created ports after the first pass; give the
        # shared batch to those too rather than waiting for another sweep.
        if refs is not None:
            self.share_batch(refs)

    def patterns(self, spec, view):
        """Refine shared positive symbols from the declared shape patterns.

        Symbols live only in this node invocation. Input and output facts
        participate equally; every shared occurrence is an equation. An
        ellipsis stands for the same run of middle axes on every port using it.
        """
        entries = tuple((name, pattern) for name, pattern in spec._pattern_entries if name in view._refs)
        if not entries:
            return
        args = view.args
        bound = spec._dim_bound_args
        # Determine the shared ellipsis length from any port with a known rank.
        ellipsis_length = None
        for name, pattern in entries:
            if ELLIPSIS in pattern:
                shape = view.shape(name)
                if shape is not None:
                    length = len(shape) - (len(pattern) - 1)
                    if length < 0:
                        self.error("E_CONSTRAINT", f"Rank of {name} is below the declared pattern rank")
                    ellipsis_length = length
                    break
        expanded = []
        for name, pattern in entries:
            if ELLIPSIS in pattern:
                if ellipsis_length is None:
                    continue
                index = pattern.index(ELLIPSIS)
                pattern = pattern[:index] + tuple(Sym(f"...{i}") for i in range(ellipsis_length)) + pattern[index + 1:]
            expanded.append((name, pattern))
        values = {}
        origins = {}
        for symbol, arg_name in bound.items():
            if arg_name in args:
                values[symbol] = args[arg_name]
                origins[symbol] = f"node '{self.node.id}' argument '{arg_name}'" if self.node else f"argument '{arg_name}'"
        for name, pattern in expanded:
            shape = view.rank(name, len(pattern))
            for axis, dimension in enumerate(pattern):
                if axis == 0:
                    continue
                if type(dimension) is int:
                    view.axis(name, axis, dimension)
                    continue
                extent = shape[axis]
                if extent is None:
                    continue
                if extent % dimension.scale:
                    self.error("E_CONSTRAINT", f"Extent {extent} at {name}[{axis}] is not divisible by scale {dimension.scale} of {dimension.name}")
                value = extent // dimension.scale
                ref = view._ref(name)
                origin = self.origins.get((ref, axis))
                if origin is None:
                    if ref.startswith("node:"):
                        node_id = ref.split("/")[0].split(":")[1]
                        origin = f"node '{node_id}' ({_node_alias(self.specs, node_id, self.node_aliases)})" if node_id in self.specs else f"node '{node_id}'"
                    elif ref.startswith("input:"):
                        origin = f"external input contract '{ref.split(':', 1)[1]}'"
                    elif ref.startswith("output:"):
                        origin = f"external output contract '{ref.split(':', 1)[1]}'"
                    else:
                        origin = f"port '{name}' of node '{self.node.id}'" if self.node else f"port '{name}'"
                if dimension.name in values and values[dimension.name] != value:
                    old_orig = origins.get(dimension.name, "existing contract")
                    new_orig = origin
                    self.error(
                        "E_CONSTRAINT",
                        f"Shared dimension {dimension.name} requires incompatible values "
                        f"{values[dimension.name]} (established by {old_orig}) and {value} (required by {new_orig})"
                    )
                if dimension.name not in values:
                    values[dimension.name] = value
                    origins[dimension.name] = origin
        for name, pattern in expanded:
            for axis, dimension in enumerate(pattern):
                if axis and isinstance(dimension, Sym) and dimension.name in values:
                    view.axis(name, axis, dimension.scale * values[dimension.name])
        for symbol, arg_name in bound.items():
            if symbol in values:
                view.arg(arg_name, values[symbol])

    def _finalize_nodes(self):
        resolved = []
        for node in self.nodes:
            self.node = node
            args = self.args[node.id]
            for port, ref in list(node.inputs.items()) + [(port, f"node:{node.id}/{port}") for port in node.outputs]:
                shape = self.shapes.get(ref)
                if shape is None or any(value is None for value in shape):
                    interval = next((bounds for (r, ax), bounds in self.intervals.items()
                                     if r == ref and bounds[0] < bounds[1]
                                     and (shape is None or (ax < len(shape) and shape[ax] is None))), None)
                    detail = f"; inverse allows {interval}" if interval else ""
                    self.error("E_AMBIGUOUS", f"Shape for {port} ({ref}) remains ambiguous{detail}; supply a dimension or a policy")
            input_shapes = {key: tuple(self.shapes[ref]) for key, ref in node.inputs.items()}
            output_shapes = {key: tuple(self.shapes[f"node:{node.id}/{key}"]) for key in node.outputs}
            if node.op == LOOP_OP:
                inner, body_graph, body_in_dtypes = self.loop_solvers[node.id]
                body_resolved = inner._finalize_nodes()
                state_ports = args["state_ports"]
                const_ports = args["const_ports"]
                step_input = args.get("step_input")
                halt_port = args.get("halt_port")
                body_inputs = {}
                for port in body_graph.inputs:
                    b_shape = inner.shapes.get(f"input:{port}")
                    if b_shape is None or any(v is None for v in b_shape):
                        self.error("E_AMBIGUOUS", f"Loop body input {port!r} shape remains ambiguous")
                    body_inputs[port] = {
                        "shape": _contract(tuple(b_shape), f"{node.id} body input[{port}]", self.limits, multiples=True),
                        "dtype": body_in_dtypes[port],
                    }
                body_outputs = {}
                for port, entry in body_graph.outputs.items():
                    b_shape = inner.shapes.get(entry["ref"])
                    if b_shape is None or any(v is None for v in b_shape):
                        self.error("E_AMBIGUOUS", f"Loop body output {port!r} shape remains ambiguous")
                    body_outputs[port] = {
                        "ref": entry["ref"],
                        "shape": _contract(tuple(b_shape), f"{node.id} body output[{port}]", self.limits, multiples=True),
                    }
                effective_batch = input_shapes[state_ports[0]][0] if type(self.batch) is int else BATCH
                for s in state_ports:
                    local_shape = (effective_batch, *input_shapes[s][1:])
                    if (body_inputs[s]["shape"] != local_shape or body_outputs[s]["shape"] != local_shape
                            or input_shapes[s] != output_shapes[s]):
                        self.error("E_CONSTRAINT", f"Loop state port {s!r} input/output shapes must match across loop boundary")
                for c in const_ports:
                    if body_inputs[c]["shape"] != (effective_batch, *input_shapes[c][1:]):
                        self.error("E_CONSTRAINT", f"Loop const port {c!r} shape must match outer input shape")
                if step_input is not None and body_inputs[step_input]["shape"] != (effective_batch, 1):
                    self.error("E_CONSTRAINT", f"Loop step_input {step_input!r} must have shape [{effective_batch}, 1], got {format_shape(body_inputs[step_input]['shape'])}")
                if halt_port is not None:
                    halt_shape = body_outputs[halt_port]["shape"]
                    if len(halt_shape) not in (2, 3) or halt_shape[0] != effective_batch or halt_shape[-1] != 1:
                        self.error("E_CONSTRAINT", f"Loop halt_port {halt_port!r} must have shape [{effective_batch}, 1] or [{effective_batch}, T, 1], got {format_shape(halt_shape)}")
                    for s in state_ports:
                        st_shape = output_shapes[s]
                        if len(halt_shape) == 3 and (len(st_shape) < 3 or st_shape[1] != halt_shape[1]):
                            self.error("E_CONSTRAINT", f"Loop halt_port {halt_port!r} shape {format_shape(halt_shape)} is incompatible with state {s!r} shape {format_shape(st_shape)}")
                leading_in = next(iter(body_inputs.values()))
                leading_out = next(iter(body_outputs.values()))
                body_plan = ResolvedPlan(
                    body_resolved,
                    leading_in["shape"],
                    leading_out["shape"],
                    leading_out["ref"],
                    body_graph.dtype,
                    body_graph.frontend,
                    self.registry,
                    schema_version=2 if _has_structured_node(body_resolved) else 1,
                    input_dtype=leading_in["dtype"],
                    named_inputs=body_inputs,
                    named_outputs=body_outputs,
                )
                object.__setattr__(body_plan, "_validated_stamp", (id(self.registry), tuple(sorted(self.limits.items()))))
                source = node.source
                source_origins = source.get("argument_origins", {}) if source else {}
                origins = {name: source_origins.get(name, "explicit" if name in node.args else "operator default") for name in args}
                resolved.append(ResolvedNode(
                    id=node.id, op=node.op, args=args, inputs=node.inputs, outputs=node.outputs, source=source,
                    input_shapes=input_shapes, output_shapes=output_shapes, provenance=origins,
                    initialization=node.initialization, trainability=node.trainability,
                    body=body_plan,
                ))
                continue
            if node.op == MOE_BLOCK_OP:
                inner, body_graph, body_in_dtypes = self.moe_solvers[node.id]
                body_resolved = inner._finalize_nodes()
                granularity = args["granularity"]
                const_ports = args["const_ports"]
                body_inputs = {}
                for port in body_graph.inputs:
                    b_shape = inner.shapes.get(f"input:{port}")
                    if b_shape is None or any(v is None for v in b_shape):
                        self.error("E_AMBIGUOUS", f"MoE expert body input {port!r} shape remains ambiguous")
                    body_inputs[port] = {
                        "shape": _contract(tuple(b_shape), f"{node.id} body input[{port}]", self.limits, multiples=True),
                        "dtype": body_in_dtypes[port],
                    }
                body_outputs = {}
                for port, entry in body_graph.outputs.items():
                    b_shape = inner.shapes.get(entry["ref"])
                    if b_shape is None or any(v is None for v in b_shape):
                        self.error("E_AMBIGUOUS", f"MoE expert body output {port!r} shape remains ambiguous")
                    body_outputs[port] = {
                        "ref": entry["ref"],
                        "shape": _contract(tuple(b_shape), f"{node.id} body output[{port}]", self.limits, multiples=True),
                    }
                x_s = input_shapes[EXTERNAL_INPUT]
                out_s = output_shapes["out"]
                bx_s = body_inputs[EXTERNAL_INPUT]["shape"]
                bo_s = body_outputs[EXTERNAL_OUTPUT]["shape"]
                if granularity == "sample":
                    if bx_s != (BATCH, *x_s[1:]):
                        self.error(
                            "E_CONSTRAINT",
                            f"MoE body input 'x' shape {format_shape(bx_s)} conflicts with outer {format_shape(x_s)}",
                        )
                    if bo_s != (BATCH, *out_s[1:]):
                        self.error(
                            "E_CONSTRAINT",
                            f"MoE body output shape {format_shape(bo_s)} conflicts with outer {format_shape(out_s)}",
                        )
                    for c in const_ports:
                        if body_inputs[c]["shape"] != (BATCH, *input_shapes[c][1:]):
                            self.error(
                                "E_CONSTRAINT",
                                f"MoE const port {c!r} body shape must match outer input shape",
                            )
                else:
                    if len(x_s) not in (2, 3) or len(out_s) != len(x_s):
                        self.error(
                            "E_CONSTRAINT",
                            f"MoE granularity='token' requires matching rank-2 or rank-3 shapes, got {format_shape(x_s)} -> {format_shape(out_s)}",
                        )
                    if len(x_s) == 3 and out_s[1] != x_s[1]:
                        self.error(
                            "E_CONSTRAINT",
                            f"MoE granularity='token' must preserve sequence length {x_s[1]}, got {out_s[1]}",
                        )
                    if bx_s != (BATCH, x_s[-1]) or bo_s != (BATCH, out_s[-1]):
                        self.error(
                            "E_CONSTRAINT",
                            f"MoE granularity='token' body shapes {format_shape(bx_s)} -> {format_shape(bo_s)} conflict with outer {format_shape(x_s)} -> {format_shape(out_s)}",
                        )
                    for c in const_ports:
                        cs = input_shapes[c]
                        bcs = body_inputs[c]["shape"]
                        if len(x_s) == 3:
                            ok = (len(cs) == 2 and bcs == (BATCH, cs[1])) or (
                                len(cs) == 3 and cs[1] == x_s[1] and bcs == (BATCH, cs[2])
                            )
                            if not ok:
                                self.error(
                                    "E_CONSTRAINT",
                                    f"MoE granularity='token' const port {c!r} shape {format_shape(cs)} conflicts with body {format_shape(bcs)}",
                                )
                        elif bcs != (BATCH, *cs[1:]):
                            self.error(
                                "E_CONSTRAINT",
                                f"MoE const port {c!r} body shape must match outer input shape",
                            )
                leading_in = next(iter(body_inputs.values()))
                leading_out = next(iter(body_outputs.values()))
                body_plan = ResolvedPlan(
                    body_resolved,
                    leading_in["shape"],
                    leading_out["shape"],
                    leading_out["ref"],
                    body_graph.dtype,
                    body_graph.frontend,
                    self.registry,
                    schema_version=2 if _has_structured_node(body_resolved) else 1,
                    input_dtype=leading_in["dtype"],
                    named_inputs=body_inputs if const_ports else None,
                    named_outputs=None,
                )
                object.__setattr__(body_plan, "_validated_stamp", (id(self.registry), tuple(sorted(self.limits.items()))))
                source = node.source
                source_origins = source.get("argument_origins", {}) if source else {}
                origins = {name: source_origins.get(name, "explicit" if name in node.args else "operator default") for name in args}
                resolved.append(ResolvedNode(
                    id=node.id, op=node.op, args=args, inputs=node.inputs, outputs=node.outputs, source=source,
                    input_shapes=input_shapes, output_shapes=output_shapes, provenance=origins,
                    initialization=node.initialization, trainability=node.trainability,
                    body=body_plan,
                ))
                continue
            if node.op == ROUTE_BLOCK_OP:
                branch_solvers = self.route_solvers[node.id]
                granularity = args["granularity"]
                const_ports = args["const_ports"]
                out_ports = tuple(node.outputs)
                x_s = input_shapes[EXTERNAL_INPUT]
                ids_s = input_shapes["route_ids"]
                if granularity == "sample":
                    if ids_s != (x_s[0], 1):
                        self.error(
                            "E_CONSTRAINT",
                            f"Route granularity='sample' requires route_ids shape [{x_s[0]}, 1], got {format_shape(ids_s)}",
                        )
                else:
                    if len(x_s) not in (2, 3):
                        self.error(
                            "E_CONSTRAINT",
                            f"Route granularity='token' requires rank-2 or rank-3 input, got {format_shape(x_s)}",
                        )
                    expected_ids = (x_s[0], x_s[1]) if len(x_s) == 3 else (x_s[0], 1)
                    if ids_s != expected_ids:
                        self.error(
                            "E_CONSTRAINT",
                            f"Route granularity='token' requires route_ids shape {format_shape(expected_ids)}, got {format_shape(ids_s)}",
                        )
                    for port in out_ports:
                        out_s = output_shapes[port]
                        if len(out_s) != len(x_s):
                            self.error(
                                "E_CONSTRAINT",
                                f"Route granularity='token' output {port!r} rank conflicts with input {format_shape(x_s)} -> {format_shape(out_s)}",
                            )
                        if len(x_s) == 3 and out_s[1] != x_s[1]:
                            self.error(
                                "E_CONSTRAINT",
                                f"Route granularity='token' output {port!r} must preserve sequence length {x_s[1]}, got {out_s[1]}",
                            )
                branch_plans: list[ResolvedPlan] = []
                for idx, (inner, branch_graph, body_in_dtypes) in enumerate(branch_solvers):
                    b_resolved = inner._finalize_nodes()
                    b_inputs = {}
                    for port in branch_graph.inputs:
                        b_shape = inner.shapes.get(f"input:{port}")
                        if b_shape is None or any(v is None for v in b_shape):
                            self.error("E_AMBIGUOUS", f"Route branch[{idx}] input {port!r} shape remains ambiguous")
                        b_inputs[port] = {
                            "shape": _contract(tuple(b_shape), f"{node.id} branch[{idx}] input[{port}]", self.limits, multiples=True),
                            "dtype": body_in_dtypes[port],
                        }
                    b_outputs = {}
                    for port, entry in branch_graph.outputs.items():
                        b_shape = inner.shapes.get(entry["ref"])
                        if b_shape is None or any(v is None for v in b_shape):
                            self.error("E_AMBIGUOUS", f"Route branch[{idx}] output {port!r} shape remains ambiguous")
                        b_outputs[port] = {
                            "ref": entry["ref"],
                            "shape": _contract(tuple(b_shape), f"{node.id} branch[{idx}] output[{port}]", self.limits, multiples=True),
                        }
                    bx_s = b_inputs[EXTERNAL_INPUT]["shape"]
                    if granularity == "sample":
                        if bx_s != (BATCH, *x_s[1:]):
                            self.error(
                                "E_CONSTRAINT",
                                f"Route branch[{idx}] input 'x' shape {format_shape(bx_s)} conflicts with outer {format_shape(x_s)}",
                            )
                        for port in out_ports:
                            b_port = _branch_out_port(out_ports, branch_graph.outputs, port)
                            bo_s = b_outputs[b_port]["shape"]
                            out_s = output_shapes[port]
                            if bo_s != (BATCH, *out_s[1:]):
                                self.error(
                                    "E_CONSTRAINT",
                                    f"Route branch[{idx}] output {port!r} shape {format_shape(bo_s)} conflicts with outer {format_shape(out_s)}",
                                )
                        for c in const_ports:
                            if b_inputs[c]["shape"] != (BATCH, *input_shapes[c][1:]):
                                self.error(
                                    "E_CONSTRAINT",
                                    f"Route branch[{idx}] const port {c!r} shape must match outer input shape",
                                )
                    else:
                        if bx_s != (BATCH, x_s[-1]):
                            self.error(
                                "E_CONSTRAINT",
                                f"Route granularity='token' branch[{idx}] input shape {format_shape(bx_s)} conflicts with outer {format_shape(x_s)}",
                            )
                        for port in out_ports:
                            b_port = _branch_out_port(out_ports, branch_graph.outputs, port)
                            bo_s = b_outputs[b_port]["shape"]
                            out_s = output_shapes[port]
                            if bo_s != (BATCH, out_s[-1]):
                                self.error(
                                    "E_CONSTRAINT",
                                    f"Route granularity='token' branch[{idx}] output {port!r} shape {format_shape(bo_s)} conflicts with outer {format_shape(out_s)}",
                                )
                        for c in const_ports:
                            cs = input_shapes[c]
                            bcs = b_inputs[c]["shape"]
                            if len(x_s) == 3:
                                ok = (len(cs) == 2 and bcs == (BATCH, cs[1])) or (
                                    len(cs) == 3 and cs[1] == x_s[1] and bcs == (BATCH, cs[2])
                                )
                                if not ok:
                                    self.error(
                                        "E_CONSTRAINT",
                                        f"Route granularity='token' branch[{idx}] const port {c!r} shape {format_shape(cs)} conflicts with body {format_shape(bcs)}",
                                    )
                            elif bcs != (BATCH, *cs[1:]):
                                self.error(
                                    "E_CONSTRAINT",
                                    f"Route branch[{idx}] const port {c!r} shape must match outer input shape",
                                )
                    leading_in = next(iter(b_inputs.values()))
                    leading_out = next(iter(b_outputs.values()))
                    b_named_out = None if tuple(b_outputs) == (EXTERNAL_OUTPUT,) else b_outputs
                    b_plan = ResolvedPlan(
                        b_resolved,
                        leading_in["shape"],
                        leading_out["shape"],
                        leading_out["ref"],
                        branch_graph.dtype,
                        branch_graph.frontend,
                        self.registry,
                        schema_version=2 if _has_structured_node(b_resolved) else 1,
                        input_dtype=leading_in["dtype"],
                        named_inputs=b_inputs if const_ports else None,
                        named_outputs=b_named_out,
                    )
                    object.__setattr__(b_plan, "_validated_stamp", (id(self.registry), tuple(sorted(self.limits.items()))))
                    branch_plans.append(b_plan)
                source = node.source
                source_origins = source.get("argument_origins", {}) if source else {}
                origins = {name: source_origins.get(name, "explicit" if name in node.args else "operator default") for name in args}
                resolved.append(ResolvedNode(
                    id=node.id, op=node.op, args=args, inputs=node.inputs, outputs=node.outputs, source=source,
                    input_shapes=input_shapes, output_shapes=output_shapes, provenance=origins,
                    initialization=node.initialization, trainability=node.trainability,
                    branches=tuple(branch_plans),
                ))
                continue
            if node.op == TTT_BLOCK_OP:
                inner, body_graph, body_in_dtypes = self.ttt_solvers[node.id]
                body_resolved = inner._finalize_nodes()
                bx_shape = inner.shapes.get(f"input:{EXTERNAL_INPUT}")
                if bx_shape is None or any(v is None for v in bx_shape):
                    self.error("E_AMBIGUOUS", "TTT memory body input 'x' shape remains ambiguous")
                bo_ref = body_graph.outputs[EXTERNAL_OUTPUT]["ref"]
                bo_shape = inner.shapes.get(bo_ref)
                if bo_shape is None or any(v is None for v in bo_shape):
                    self.error("E_AMBIGUOUS", "TTT memory body output shape remains ambiguous")
                bx_s = _contract(tuple(bx_shape), f"{node.id} body input[x]", self.limits, multiples=True)
                bo_s = _contract(tuple(bo_shape), f"{node.id} body output[output]", self.limits, multiples=True)
                q_s = input_shapes["q"]
                k_s = input_shapes["k"]
                v_s = input_shapes["v"]
                out_s = output_shapes["out"]
                if len(q_s) != 3 or len(k_s) != 3 or len(v_s) != 3 or len(out_s) != 3:
                    self.error("E_CONSTRAINT", "TTT block q, k, v, and out must be rank-3 [B, T, D] tensors")
                if k_s != q_s:
                    self.error("E_CONSTRAINT", f"TTT block k shape {format_shape(k_s)} must match q shape {format_shape(q_s)}")
                if v_s[:2] != q_s[:2]:
                    self.error("E_CONSTRAINT", f"TTT block v shape {format_shape(v_s)} must match q batch/sequence {format_shape(q_s)}")
                if out_s != v_s:
                    self.error("E_CONSTRAINT", f"TTT block out shape {format_shape(out_s)} must match v shape {format_shape(v_s)}")
                for g_port in _TTT_OPTIONAL_PORTS:
                    if g_port in input_shapes:
                        gs = input_shapes[g_port]
                        if gs != (q_s[0], q_s[1], 1):
                            self.error(
                                "E_CONSTRAINT",
                                f"TTT block optional port {g_port!r} must have shape [{q_s[0]}, {q_s[1]}, 1], got {format_shape(gs)}",
                            )
                if bx_s != (BATCH, q_s[2]) or bo_s != (BATCH, v_s[2]):
                    self.error(
                        "E_CONSTRAINT",
                        f"TTT memory body shapes {format_shape(bx_s)} -> {format_shape(bo_s)} conflict with "
                        f"q/k {format_shape(q_s)} and v/out {format_shape(v_s)}",
                    )
                body_plan = ResolvedPlan(
                    body_resolved,
                    bx_s,
                    bo_s,
                    bo_ref,
                    body_graph.dtype,
                    body_graph.frontend,
                    self.registry,
                    schema_version=2 if _has_structured_node(body_resolved) else 1,
                    input_dtype=body_in_dtypes[EXTERNAL_INPUT],
                    named_inputs=None,
                    named_outputs=None,
                )
                object.__setattr__(body_plan, "_validated_stamp", (id(self.registry), tuple(sorted(self.limits.items()))))
                source = node.source
                source_origins = source.get("argument_origins", {}) if source else {}
                origins = {name: source_origins.get(name, "explicit" if name in node.args else "operator default") for name in args}
                resolved.append(ResolvedNode(
                    id=node.id, op=node.op, args=args, inputs=node.inputs, outputs=node.outputs, source=source,
                    input_shapes=input_shapes, output_shapes=output_shapes, provenance=origins,
                    initialization=node.initialization, trainability=node.trainability,
                    body=body_plan,
                ))
                continue
            if node.op == FLOW_BLOCK_OP:
                inner, body_graph, body_in_dtypes = self.flow_solvers[node.id]
                body_resolved = inner._finalize_nodes()
                const_ports = args["const_ports"]
                single_out = tuple(body_graph.outputs) == (EXTERNAL_OUTPUT,)
                x_s = input_shapes[EXTERNAL_INPUT]
                z_s = output_shapes["z"]
                ld_s = output_shapes["log_det"]
                if len(x_s) != 3:
                    self.error("E_CONSTRAINT", f"Flow block input 'x' must be rank 3 [B, T, D], got {format_shape(x_s)}")
                if z_s != x_s:
                    self.error("E_CONSTRAINT", f"Flow block output 'z' shape {format_shape(z_s)} must match input 'x' {format_shape(x_s)}")
                if ld_s != (x_s[0], 1):
                    self.error("E_CONSTRAINT", f"Flow block output 'log_det' shape {format_shape(ld_s)} must be [{x_s[0]}, 1]")
                body_batch = x_s[0] if type(self.batch) is int else BATCH
                body_inputs = {}
                for port in body_graph.inputs:
                    b_shape = inner.shapes.get(f"input:{port}")
                    if b_shape is None or any(v is None for v in b_shape):
                        self.error("E_AMBIGUOUS", f"Flow block conditioner input {port!r} shape remains ambiguous")
                    body_inputs[port] = {
                        "shape": _contract(tuple(b_shape), f"{node.id} body input[{port}]", self.limits, multiples=True),
                        "dtype": body_in_dtypes[port],
                    }
                body_outputs = {}
                for port, entry in body_graph.outputs.items():
                    b_shape = inner.shapes.get(entry["ref"])
                    if b_shape is None or any(v is None for v in b_shape):
                        self.error("E_AMBIGUOUS", f"Flow block conditioner output {port!r} shape remains ambiguous")
                    body_outputs[port] = {
                        "ref": entry["ref"],
                        "shape": _contract(tuple(b_shape), f"{node.id} body output[{port}]", self.limits, multiples=True),
                    }
                bx_s = body_inputs[EXTERNAL_INPUT]["shape"]
                if bx_s != (body_batch, x_s[1], x_s[2]):
                    self.error(
                        "E_CONSTRAINT",
                        f"Flow block conditioner input 'x' shape {format_shape(bx_s)} conflicts with outer {format_shape(x_s)}",
                    )
                if single_out:
                    bo_s = body_outputs[EXTERNAL_OUTPUT]["shape"]
                    expected_bo = (body_batch, x_s[1], 2 * x_s[2])
                    if bo_s != expected_bo:
                        self.error(
                            "E_CONSTRAINT",
                            f"Flow block single-output conditioner shape {format_shape(bo_s)} must be {format_shape(expected_bo)}",
                        )
                else:
                    expected_bo = (body_batch, x_s[1], x_s[2])
                    for port_name in ("mu", "log_scale"):
                        bo_s = body_outputs[port_name]["shape"]
                        if bo_s != expected_bo:
                            self.error(
                                "E_CONSTRAINT",
                                f"Flow block conditioner output {port_name!r} shape {format_shape(bo_s)} must be {format_shape(expected_bo)}",
                            )
                for c in const_ports:
                    expected_c = (body_batch, *input_shapes[c][1:])
                    if body_inputs[c]["shape"] != expected_c:
                        self.error(
                            "E_CONSTRAINT",
                            f"Flow block const port {c!r} body shape {format_shape(body_inputs[c]['shape'])} must match {format_shape(expected_c)}",
                        )
                leading_in = next(iter(body_inputs.values()))
                leading_out = next(iter(body_outputs.values()))
                body_plan = ResolvedPlan(
                    body_resolved,
                    leading_in["shape"],
                    leading_out["shape"],
                    leading_out["ref"],
                    body_graph.dtype,
                    body_graph.frontend,
                    self.registry,
                    schema_version=2 if _has_structured_node(body_resolved) else 1,
                    input_dtype=leading_in["dtype"],
                    named_inputs=body_inputs if const_ports else None,
                    named_outputs=None if single_out else body_outputs,
                )
                object.__setattr__(body_plan, "_validated_stamp", (id(self.registry), tuple(sorted(self.limits.items()))))
                source = node.source
                source_origins = source.get("argument_origins", {}) if source else {}
                origins = {name: source_origins.get(name, "explicit" if name in node.args else "operator default") for name in args}
                resolved.append(ResolvedNode(
                    id=node.id, op=node.op, args=args, inputs=node.inputs, outputs=node.outputs, source=source,
                    input_shapes=input_shapes, output_shapes=output_shapes, provenance=origins,
                    initialization=node.initialization, trainability=node.trainability,
                    body=body_plan,
                ))
                continue
            if node.op == GRAD_BLOCK_OP:
                inner, body_graph, body_in_dtypes = self.grad_solvers[node.id]
                body_resolved = inner._finalize_nodes()
                const_ports = args["const_ports"]
                x_s = input_shapes[EXTERNAL_INPUT]
                out_s = output_shapes["out"]
                grad_x_s = output_shapes["grad_x"]
                if len(x_s) not in SUPPORTED_RANKS:
                    self.error("E_CONSTRAINT", f"Grad block input 'x' must have rank in {SUPPORTED_RANKS}, got {format_shape(x_s)}")
                if len(out_s) not in SUPPORTED_RANKS:
                    self.error("E_CONSTRAINT", f"Grad block output 'out' must have rank in {SUPPORTED_RANKS}, got {format_shape(out_s)}")
                if grad_x_s != x_s:
                    self.error(
                        "E_CONSTRAINT",
                        f"Grad block output 'grad_x' shape {format_shape(grad_x_s)} must match input 'x' {format_shape(x_s)}",
                    )
                body_batch = x_s[0] if type(self.batch) is int else BATCH
                body_inputs = {}
                for port in body_graph.inputs:
                    b_shape = inner.shapes.get(f"input:{port}")
                    if b_shape is None or any(v is None for v in b_shape):
                        self.error("E_AMBIGUOUS", f"Grad block body input {port!r} shape remains ambiguous")
                    body_inputs[port] = {
                        "shape": _contract(tuple(b_shape), f"{node.id} body input[{port}]", self.limits, multiples=True),
                        "dtype": body_in_dtypes[port],
                    }
                bo_ref = body_graph.outputs[EXTERNAL_OUTPUT]["ref"]
                bo_shape = inner.shapes.get(bo_ref)
                if bo_shape is None or any(v is None for v in bo_shape):
                    self.error("E_AMBIGUOUS", "Grad block body output shape remains ambiguous")
                bo_s = _contract(tuple(bo_shape), f"{node.id} body output[output]", self.limits, multiples=True)
                bx_s = body_inputs[EXTERNAL_INPUT]["shape"]
                if bx_s != (body_batch, *x_s[1:]):
                    self.error(
                        "E_CONSTRAINT",
                        f"Grad block body input 'x' shape {format_shape(bx_s)} conflicts with outer {format_shape(x_s)}",
                    )
                if bo_s != (body_batch, *out_s[1:]):
                    self.error(
                        "E_CONSTRAINT",
                        f"Grad block body output shape {format_shape(bo_s)} conflicts with outer {format_shape(out_s)}",
                    )
                for c in const_ports:
                    expected_c = (body_batch, *input_shapes[c][1:])
                    if body_inputs[c]["shape"] != expected_c:
                        self.error(
                            "E_CONSTRAINT",
                            f"Grad block const port {c!r} body shape {format_shape(body_inputs[c]['shape'])} must match {format_shape(expected_c)}",
                        )
                leading_in = next(iter(body_inputs.values()))
                body_plan = ResolvedPlan(
                    body_resolved,
                    leading_in["shape"],
                    bo_s,
                    bo_ref,
                    body_graph.dtype,
                    body_graph.frontend,
                    self.registry,
                    schema_version=2 if _has_structured_node(body_resolved) else 1,
                    input_dtype=leading_in["dtype"],
                    named_inputs=body_inputs if const_ports else None,
                    named_outputs=None,
                )
                object.__setattr__(body_plan, "_validated_stamp", (id(self.registry), tuple(sorted(self.limits.items()))))
                source = node.source
                source_origins = source.get("argument_origins", {}) if source else {}
                origins = {name: source_origins.get(name, "explicit" if name in node.args else "operator default") for name in args}
                resolved.append(ResolvedNode(
                    id=node.id, op=node.op, args=args, inputs=node.inputs, outputs=node.outputs, source=source,
                    input_shapes=input_shapes, output_shapes=output_shapes, provenance=origins,
                    initialization=node.initialization, trainability=node.trainability,
                    body=body_plan,
                ))
                continue
            if node.op == JVP_BLOCK_OP:
                inner, body_graph, body_in_dtypes = self.jvp_solvers[node.id]
                body_resolved = inner._finalize_nodes()
                num_primals = int(args["num_primals"])
                primal_ports = jvp_primal_ports(num_primals)
                tangent_ports = jvp_tangent_ports(num_primals)
                const_ports = args["const_ports"]
                out_s = output_shapes["out"]
                dout_s = output_shapes["dout"]
                if len(out_s) not in SUPPORTED_RANKS:
                    self.error("E_CONSTRAINT", f"JVP block output 'out' must have rank in {SUPPORTED_RANKS}, got {format_shape(out_s)}")
                if dout_s != out_s:
                    self.error(
                        "E_CONSTRAINT",
                        f"JVP block output 'dout' shape {format_shape(dout_s)} must match 'out' {format_shape(out_s)}",
                    )
                for p_port, t_port in zip(primal_ports, tangent_ports):
                    p_s = input_shapes[p_port]
                    t_s = input_shapes[t_port]
                    if len(p_s) not in SUPPORTED_RANKS:
                        self.error(
                            "E_CONSTRAINT",
                            f"JVP block primal input {p_port!r} must have rank in {SUPPORTED_RANKS}, got {format_shape(p_s)}",
                        )
                    if t_s != p_s:
                        self.error(
                            "E_CONSTRAINT",
                            f"JVP block tangent input {t_port!r} shape {format_shape(t_s)} must match primal {p_port!r} {format_shape(p_s)}",
                        )
                first_primal_s = input_shapes[primal_ports[0]]
                body_batch = first_primal_s[0] if type(self.batch) is int else BATCH
                body_inputs = {}
                for port in (*primal_ports, *const_ports):
                    b_shape = inner.shapes.get(f"input:{port}")
                    if b_shape is None or any(v is None for v in b_shape):
                        self.error("E_AMBIGUOUS", f"JVP block body input {port!r} shape remains ambiguous")
                    body_inputs[port] = {
                        "shape": _contract(tuple(b_shape), f"{node.id} body input[{port}]", self.limits, multiples=True),
                        "dtype": body_in_dtypes[port],
                    }
                bo_ref = body_graph.outputs[EXTERNAL_OUTPUT]["ref"]
                bo_shape = inner.shapes.get(bo_ref)
                if bo_shape is None or any(v is None for v in bo_shape):
                    self.error("E_AMBIGUOUS", "JVP block body output shape remains ambiguous")
                bo_s = _contract(tuple(bo_shape), f"{node.id} body output[output]", self.limits, multiples=True)
                for p_port in primal_ports:
                    expected_p = (body_batch, *input_shapes[p_port][1:])
                    if body_inputs[p_port]["shape"] != expected_p:
                        self.error(
                            "E_CONSTRAINT",
                            f"JVP block body primal input {p_port!r} shape {format_shape(body_inputs[p_port]['shape'])} "
                            f"conflicts with outer {format_shape(expected_p)}",
                        )
                if bo_s != (body_batch, *out_s[1:]):
                    self.error(
                        "E_CONSTRAINT",
                        f"JVP block body output shape {format_shape(bo_s)} conflicts with outer {format_shape(out_s)}",
                    )
                for c in const_ports:
                    expected_c = (body_batch, *input_shapes[c][1:])
                    if body_inputs[c]["shape"] != expected_c:
                        self.error(
                            "E_CONSTRAINT",
                            f"JVP block const port {c!r} body shape {format_shape(body_inputs[c]['shape'])} "
                            f"must match {format_shape(expected_c)}",
                        )
                leading_in = next(iter(body_inputs.values()))
                body_plan = ResolvedPlan(
                    body_resolved,
                    leading_in["shape"],
                    bo_s,
                    bo_ref,
                    body_graph.dtype,
                    body_graph.frontend,
                    self.registry,
                    schema_version=2 if _has_structured_node(body_resolved) else 1,
                    input_dtype=leading_in["dtype"],
                    named_inputs=body_inputs if (num_primals > 1 or const_ports) else None,
                    named_outputs=None,
                )
                object.__setattr__(body_plan, "_validated_stamp", (id(self.registry), tuple(sorted(self.limits.items()))))
                source = node.source
                source_origins = source.get("argument_origins", {}) if source else {}
                origins = {name: source_origins.get(name, "explicit" if name in node.args else "operator default") for name in args}
                resolved.append(ResolvedNode(
                    id=node.id, op=node.op, args=args, inputs=node.inputs, outputs=node.outputs, source=source,
                    input_shapes=input_shapes, output_shapes=output_shapes, provenance=origins,
                    initialization=node.initialization, trainability=node.trainability,
                    body=body_plan,
                ))
                continue
            spec = self.specs[node.id]
            missing = [name for name, arg in spec.args.items() if arg.inferable and name not in args]
            if missing:
                self.error("E_UNRESOLVED", f"{spec.alias} could not infer {', '.join(missing)}")
            if spec.finalize is not None:
                args = dict(spec.finalize(dict(args), input_shapes, output_shapes))
            args, source = _canonical_arguments(spec, args, node.source)
            origins = {}
            source_origins = source.get("argument_origins", {}) if source else {}
            for name in args:
                origins[name] = source_origins.get(name, "explicit" if name in node.args else "inferred")
            resolved.append(ResolvedNode(
                id=node.id, op=node.op, args=args, inputs=node.inputs, outputs=node.outputs, source=source,
                input_shapes=input_shapes, output_shapes=output_shapes, provenance=origins,
                initialization=node.initialization, trainability=node.trainability,
            ))
        return tuple(resolved)

    def run(self):
        for iteration in range(self.limits["max_iterations"]):
            self.changed = False
            for node in self.nodes:
                self.apply(node)
            if iteration > 0 and not self.changed:
                break
            self.changed = False
            for node in reversed(self.nodes):
                self.apply(node)
            if not self.changed:
                break
        else:
            self.error("E_RESOURCE", "Shape rules exceeded max_iterations")
        return self._finalize_nodes()


def resolve_graph(
    graph: Graph,
    registry: Registry | None = None,
    limits: Mapping[str, int] | None = None,
) -> ResolvedPlan:
    if not isinstance(graph, Graph):
        raise HNDLError("E_SCHEMA", "resolve_graph requires a captured Graph")
    registry = Registry.builtins() if registry is None else registry
    if not isinstance(registry, Registry):
        raise HNDLError("E_REGISTRY", "registry must be an explicit Registry")
    _validate_port_reservations(set(graph.inputs) | set(graph.outputs), registry)
    limits = _limits(limits)
    if graph.dtype not in COMPUTE_DTYPES:
        raise HNDLError("E_SCHEMA", f"dtype must be one of {', '.join(COMPUTE_DTYPES)}")
    if not isinstance(graph.frontend, str) or len(graph.frontend) > 256:
        raise HNDLError("E_SCHEMA", "Frontend provenance must be a bounded string")
    single_input = tuple(graph.inputs) == (EXTERNAL_INPUT,)
    inputs = {}
    for name, entry in graph.inputs.items():
        label = "input_shape" if single_input else f"input_shape[{name}]"
        dtype_label = "input_dtype" if single_input else f"input_dtype[{name}]"
        if entry["dtype"] not in COMPUTE_DTYPES + INDEX_DTYPES:
            raise HNDLError("E_SCHEMA", f"{dtype_label} must be one of {', '.join(COMPUTE_DTYPES + INDEX_DTYPES)}")
        if entry["dtype"] in COMPUTE_DTYPES and entry["dtype"] != graph.dtype:
            raise HNDLError("E_SCHEMA", "A floating-point input_dtype must equal the plan dtype")
        inputs[name] = {"shape": _contract(entry["shape"], label, limits), "dtype": entry["dtype"]}
    single_output = tuple(graph.outputs) == (EXTERNAL_OUTPUT,)
    outputs = {}
    for name, entry in graph.outputs.items():
        label = "output_shape" if single_output else f"output_shape[{name}]"
        outputs[name] = {"ref": entry["ref"], "shape": _contract(entry["shape"], label, limits)}
    # One shared batch symbol ties every external contract together.
    batches = {entry["shape"][0] for entry in (*inputs.values(), *outputs.values())}
    if len(batches) > 1:
        raise HNDLError("E_CONSTRAINT", "Input and output must declare the same batch dimension")
    nodes, specs, dtypes, loop_bodies = _ordered_nodes(graph, registry, limits)
    solver = _Solver(graph, nodes, specs, limits, dtypes, loop_bodies=loop_bodies, registry=registry)
    # Relations that look up host-registered providers see this registry, never a global.
    with registry.activated():
        resolved = solver.run()
    leading_input = next(iter(inputs.values()))
    leading_output = next(iter(outputs.values()))
    plan = ResolvedPlan(resolved, leading_input["shape"], leading_output["shape"], leading_output["ref"],
                        graph.dtype, graph.frontend, registry,
                        schema_version=2 if _has_structured_node(resolved) else 1,
                        input_dtype=leading_input["dtype"],
                        named_inputs=inputs, named_outputs=outputs)
    object.__setattr__(plan, "_validated_stamp", (id(registry), tuple(sorted(limits.items()))))
    return plan


_shape_text = format_shape


def _plan_to_graph(plan: ResolvedPlan) -> Graph:
    return Graph(
        tuple(
            Node(
                node.id, node.op, node.args, node.inputs, node.outputs, node.source,
                initialization=node.initialization, trainability=node.trainability,
                body=_plan_to_graph(node.body) if node.body is not None else None,
                branches=(tuple(_plan_to_graph(b) for b in node.branches) if node.branches is not None else None),
            )
            for node in plan.nodes
        ),
        plan.input_shape, plan.output_shape, plan.output_ref, plan.dtype, plan.frontend,
        input_dtype=plan.input_dtype, named_inputs=plan.named_inputs,
        named_outputs=plan.named_outputs,
    )


def _plan_differences(plan, verified, registry):
    """Compare a saved plan with its re-resolution, node by node.

    Returns ``(benign, conflicts)`` as readable lines. A difference is benign
    when the missing value is fully determined by what the saved plan already
    fixes: an operator's declared default, or an argument bound to a dimension
    symbol whose extent is read off a saved (and verified) port shape. Anything
    else --- a port shape that does not satisfy the equations, a saved value
    the equations change, or an argument only a policy or relation search
    would choose --- is a conflict, because accepting it would silently change
    the network the plan and its checkpoint describe.
    """
    benign, conflicts = [], []
    resolved = {node.id: node for node in verified.nodes}
    for saved in plan.nodes:
        node = resolved[saved.id]
        for kind, saved_ports, ports in (("input", saved.input_shapes, node.input_shapes),
                                         ("output", saved.output_shapes, node.output_shapes)):
            for port, shape in saved_ports.items():
                if tuple(ports[port]) != tuple(shape):
                    conflicts.append(f"node {saved.id}: {kind} {port} is saved as {_shape_text(shape)} "
                                     f"but the equations give {_shape_text(ports[port])}")
        if saved.op in STRUCTURED_OPS:
            for name in sorted(set(saved.args) | set(node.args)):
                if saved.args.get(name) != node.args.get(name):
                    conflicts.append(f"node {saved.id}: {name} is saved as {saved.args.get(name)!r} "
                                     f"but the equations give {node.args.get(name)!r}")
            if saved.body is not None and node.body is not None:
                sub_benign, sub_conflicts = _plan_differences(saved.body, node.body, registry)
                benign.extend(f"node {saved.id} body: {msg}" for msg in sub_benign)
                conflicts.extend(f"node {saved.id} body: {msg}" for msg in sub_conflicts)
            if saved.branches is not None and node.branches is not None:
                if len(saved.branches) != len(node.branches):
                    conflicts.append(
                        f"node {saved.id}: branch count is saved as {len(saved.branches)} "
                        f"but the equations give {len(node.branches)}"
                    )
                else:
                    for idx, (sb, nb) in enumerate(zip(saved.branches, node.branches)):
                        sub_benign, sub_conflicts = _plan_differences(sb, nb, registry)
                        benign.extend(f"node {saved.id} branch[{idx}]: {msg}" for msg in sub_benign)
                        conflicts.extend(f"node {saved.id} branch[{idx}]: {msg}" for msg in sub_conflicts)
            continue
        spec = registry.by_identity(saved.op)
        for name in sorted(set(saved.args) | set(node.args)):
            if name in saved.args and name in node.args:
                if saved.args[name] != node.args[name]:
                    conflicts.append(f"node {saved.id}: {name} is saved as {saved.args[name]!r} "
                                     f"but the equations give {node.args[name]!r}")
            elif name in saved.args:
                arg = spec.args.get(name)
                if arg is not None and arg.omitted(saved.args[name]):
                    benign.append(f"node {saved.id}: dropped {name}={saved.args[name]!r} (default of an added argument)")
                else:
                    conflicts.append(f"node {saved.id}: {name}={saved.args[name]!r} is saved but the "
                                     "equations drop it")
            else:
                origin = node.provenance.get(name)
                value = node.args[name]
                arg = spec.args.get(name)
                if origin == "operator default":
                    benign.append(f"node {saved.id}: filled {name}={value!r} (operator default)")
                elif origin == "inferred" and arg is not None and arg.dim is not None:
                    benign.append(f"node {saved.id}: filled {name}={value!r} (dimension {arg.dim} of a saved port)")
                else:
                    conflicts.append(f"node {saved.id}: {name} is missing and would be chosen again as "
                                     f"{value!r} ({origin}); a saved plan never re-runs that choice")
    return benign, conflicts


def _completed(plan, verified, registry):
    """The saved plan with the arguments re-resolution filled or dropped.

    Saved source and provenance are kept; only the changed arguments take
    their origin from the re-resolution.
    """
    resolved = {node.id: node for node in verified.nodes}
    nodes = []
    for saved in plan.nodes:
        node = resolved[saved.id]
        if saved.op in STRUCTURED_OPS:
            body = _completed(saved.body, node.body, registry) if saved.body is not None and node.body is not None else saved.body
            branches = (
                tuple(_completed(sb, nb, registry) for sb, nb in zip(saved.branches, node.branches))
                if saved.branches is not None and node.branches is not None
                else saved.branches
            )
            nodes.append(replace(saved, body=body, branches=branches))
            continue
        changed = set(saved.args) ^ set(node.args)
        provenance = {name: saved.provenance.get(name, node.provenance.get(name)) for name in node.args}
        source = saved.source
        if source and "argument_origins" in source:
            origins = {name: origin for name, origin in source["argument_origins"].items() if name not in changed}
            origins.update({name: origin for name, origin in node.source["argument_origins"].items()
                            if name in changed and name in node.args})
            source = {**source, "argument_origins": origins}
        nodes.append(replace(saved, args=node.args, provenance=provenance, source=source))
    return replace(plan, nodes=tuple(nodes), registry=registry)


def validate_concrete_plan(
    plan: ResolvedPlan,
    *,
    registry: Registry | None = None,
    limits: Mapping[str, int] | None = None,
) -> ResolvedPlan:
    """Verify saved concrete equations, never re-run source/callable/policy choice.

    The saved arguments are resolved again as explicit values against the
    saved external contracts. A plan whose re-resolution matches it exactly is
    returned unchanged. One that differs only by values the saved plan already
    determines (see ``_plan_differences``) --- typically a plan written before
    an operator gained a defaulted argument --- is returned completed, with a
    warning naming what was filled and the new semantic digest. Any other
    difference fails with ``E_INTEGRITY`` and lists every mismatch.
    """
    if not isinstance(plan, ResolvedPlan):
        raise HNDLError("E_SCHEMA", "Expected an immutable ResolvedPlan")
    registry = registry or plan.registry or Registry.builtins()
    bounds = _limits(limits)
    stamp = (id(registry), tuple(sorted(bounds.items())))
    expected_schema = 2 if _has_structured_node(plan.nodes) else 1
    if (type(plan.schema_version) is not int or plan.schema_version != expected_schema
            or type(plan.resolution_version) is not int or plan.resolution_version != 1):
        if expected_schema == 1:
            raise HNDLError("E_STATE_VERSION", "Expected plan schema 1 and resolution version 1")
        raise HNDLError(
            "E_STATE_VERSION",
            "Expected plan schema 2 for plans containing structured (loop/moe_block/route_block/ttt_block/flow_block/grad_block/jvp_block) nodes and resolution version 1",
        )
    for node in plan.nodes:
        if node.op == ROUTE_BLOCK_OP:
            if not node.branches or not all(isinstance(b, ResolvedPlan) for b in node.branches):
                raise HNDLError("E_SCHEMA", "Route block node requires resolved branch plans", node=node.id)
            for branch in node.branches:
                validate_concrete_plan(branch, registry=registry, limits=bounds)
        elif node.op in STRUCTURED_OPS:
            if not isinstance(node.body, ResolvedPlan):
                raise HNDLError("E_SCHEMA", "Structured node requires a resolved body plan", node=node.id)
            validate_concrete_plan(node.body, registry=registry, limits=bounds)
        else:
            registry.by_identity(node.op)
        if set(node.input_shapes) != set(node.inputs) or set(node.output_shapes) != set(node.outputs):
            raise HNDLError("E_SCHEMA", "Saved port contracts are incomplete", node=node.id)
        for shape in (*node.input_shapes.values(), *node.output_shapes.values()):
            _contract(shape, f"{node.id} port", bounds, multiples=True)
        if node.initialization is not DEFAULT_INITIALIZATION:
            validate_initialization(node.initialization)
        if node.trainability is not DEFAULT_TRAINABILITY:
            validate_trainability(node.trainability)
    if getattr(plan, "_validated_stamp", None) == stamp:
        return plan
    graph = _plan_to_graph(plan)
    verified = resolve_graph(graph, registry, bounds)
    if plan.semantic_digest == verified.semantic_digest:
        if plan.registry is registry:
            object.__setattr__(plan, "_validated_stamp", stamp)
            return plan
        res = replace(plan, registry=registry)
        object.__setattr__(res, "_validated_stamp", stamp)
        return res
    benign, conflicts = _plan_differences(plan, verified, registry)
    if conflicts or not benign:
        details = conflicts or ["the re-resolved plan differs in a field outside node arguments and port shapes"]
        raise HNDLError("E_INTEGRITY", "Saved plan does not satisfy its operators' equations:\n  "
                        + "\n  ".join(details)
                        + "\nRe-resolve it from its source with this release.")
    warnings.warn("Saved plan lacks arguments this release declares; completed it from values the plan "
                  "already determines:\n  " + "\n  ".join(benign)
                  + f"\nIts semantic digest changes from {plan.semantic_digest} to {verified.semantic_digest}; "
                  "save it again to keep the completed form.", stacklevel=2)
    completed = _completed(plan, verified, registry)
    object.__setattr__(completed, "_validated_stamp", stamp)
    return completed
