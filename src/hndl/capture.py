"""Torch-free symbolic graph capture for trusted authoring functions."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
import inspect
import math
import re
import sys
from typing import TYPE_CHECKING, Any

from .errors import HNDLError, source_location
from .operator import MAX_DIMENSION_LITERAL, MAX_INTEGER_ARGUMENT
from .registry import Registry, normalize_arguments
from .resolver import _limits, _validate_port_reservations
from .settings import normalize_settings
from .types import (EXTERNAL_INPUT, EXTERNAL_OUTPUT, FLOW_BLOCK_OP, GRAD_BLOCK_OP, JVP_BLOCK_OP, LOOP_OP,
                    MAX_EXTERNAL_PORTS, MAX_JVP_PRIMALS, MOE_BLOCK_OP, ROUTE_BLOCK_OP, TTT_BLOCK_OP, Graph, Node,
                    _validate_port_name, jvp_primal_ports, jvp_tangent_ports, named_contracts, named_dtypes)

if TYPE_CHECKING:
    from .operator import Operator
    from .types import ResolvedPlan


_ACTIVE: ContextVar[Capture | None] = ContextVar("hndl_capture", default=None)
_SCOPE_PREFIX: ContextVar[str] = ContextVar("hndl_scope_prefix", default="")
_DEFAULT = object()
_NODE_ID = re.compile(r"[a-z][a-z0-9_]*\Z")
_AUTO_NODE_ID = re.compile(r"n[0-9]+\Z")
_SCOPED_AUTO_ID = re.compile(r".+_n[0-9]+\Z")


@contextmanager
def scope(prefix: str):
    """Context manager scoping node names in symbolic graph capture."""
    if not isinstance(prefix, str) or not _NODE_ID.fullmatch(prefix):
        raise HNDLError("E_NAME", "Scope prefix must match [a-z][a-z0-9_]*")
    curr = _SCOPE_PREFIX.get()
    new_prefix = f"{curr}_{prefix}" if curr else prefix
    token = _SCOPE_PREFIX.set(new_prefix)
    try:
        yield
    finally:
        _SCOPE_PREFIX.reset(token)


class Symbol:
    """An edge in one capture; never an eager tensor or a tensor value."""

    __slots__ = ("_owner", "ref")

    def __init__(self, owner: Capture, ref: str):
        self._owner = owner
        self.ref = ref

    def __repr__(self):
        return f"Symbol({self.ref!r})"

    def _unsupported(self, *args, **kwargs):
        raise HNDLError("E_CAPTURE", "Symbolic tensors cannot be evaluated as Python or eager tensor values")

    __bool__ = __int__ = __float__ = __index__ = __iter__ = __len__ = _unsupported
    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = _unsupported
    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = _unsupported
    __truediv__ = __rtruediv__ = __matmul__ = __rmatmul__ = _unsupported
    __getitem__ = __neg__ = __pos__ = _unsupported

    @classmethod
    def __torch_function__(cls, *args, **kwargs):
        raise HNDLError("E_CAPTURE", "Use registered symbolic operators instead of eager torch operations")


def _error(code, message, source=None, node=None):
    return HNDLError(code, message, node=node, **source_location(source))


def _validate_tie_entry(tp: Any, sp: Any, source=None, node=None) -> None:
    if not isinstance(tp, str) or not isinstance(sp, str) or not tp or "." not in sp:
        raise _error("E_SCHEMA", f"Invalid tie reference {sp!r} for {tp!r}; expected 'source_node.param'", source, node=node)
    src_node, src_path = sp.split(".", 1)
    if not src_node or not src_path or "*" in src_node:
        raise _error("E_SCHEMA", f"Invalid tie reference {sp!r} for {tp!r}; expected 'source_node.param'", source, node=node)
    tp_wild = tp == "*" or tp.endswith(".*")
    sp_wild = src_path == "*" or src_path.endswith(".*")
    if ("*" in tp and not tp_wild) or ("*" in src_path and not sp_wild):
        raise _error("E_SCHEMA", f"Wildcard ties only support '*' or 'prefix.*'; got {tp!r} -> {sp!r}", source, node=node)
    if tp_wild != sp_wild:
        raise _error("E_SCHEMA", f"Wildcard tie target and source must both use '*' or 'prefix.*'; got {tp!r} -> {sp!r}", source, node=node)
    if tp_wild and tp != "*":
        tp_pfx = tp[:-2]
        if not tp_pfx or "*" in tp_pfx or tp_pfx.startswith(".") or tp_pfx.endswith(".") or ".." in tp_pfx:
            raise _error("E_SCHEMA", f"Invalid wildcard tie target prefix {tp!r}", source, node=node)
    if sp_wild and src_path != "*":
        sp_pfx = src_path[:-2]
        if not sp_pfx or "*" in sp_pfx or sp_pfx.startswith(".") or sp_pfx.endswith(".") or ".." in sp_pfx:
            raise _error("E_SCHEMA", f"Invalid wildcard tie source prefix {sp!r}", source, node=node)


def _normalize_tie(tie: Any, source=None, node=None) -> dict[str, str]:
    if isinstance(tie, str):
        if not tie or not tie.isidentifier() or tie.startswith("__"):
            raise _error("E_SCHEMA", f"Invalid shorthand tie target {tie!r}; expected a node name or binding", source, node=node)
        return {"*": f"{tie}.*"}
    if not isinstance(tie, Mapping):
        raise _error("E_SCHEMA", "tie must be a source node name or mapping of target parameter to source parameter path", source, node=node)
    result = {}
    for tp, sp in tie.items():
        _validate_tie_entry(tp, sp, source=source, node=node)
        result[tp] = sp
    return result


def _rethrow_with_source(exc, source, node_context):
    if source is not None and exc.line is None:
        raise _error(exc.code, exc.message, source, node=exc.node or node_context) from None
    raise HNDLError(exc.code, exc.message, node=exc.node or node_context, **source_location(source)) from None


def _foreign_operator(registry, op):
    if op.key in registry._identities:
        problem = "declares that identity with a different implementation"
    else:
        problem = "does not hold it"
    hint = "pass the registry that declares it to resolve_callable or network_from_callable"
    local = registry._aliases.get(op.alias)
    if local is not None and local.key == op.key:
        hint += f", or call ops.{op.alias} to use the capture's own binding"
    elif local is not None:
        hint += f" (ops.{op.alias} in this capture binds {local.key}, a different operator)"
    return (f"{op.alias} was taken from another registry's ops and binds {op.key}, but this "
            f"capture's registry {problem}; {hint}")


class Capture:
    """One scoped authoring transaction, shared by the two frontends."""

    def __init__(
        self,
        *,
        input_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
        output_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
        dtype: str = "float32",
        registry: Registry | None = None,
        frontend: str = "python_callable@1",
        limits: Mapping[str, int] | None = None,
        input_dtype: str | Mapping[str, str] | None = None,
    ) -> None:
        self.registry = Registry.builtins() if registry is None else registry
        shapes, self.named_inputs = named_contracts(input_shape, "input_shape", EXTERNAL_INPUT)
        dtypes = named_dtypes(input_dtype, tuple(shapes))
        self.input_contracts = {name: {"shape": shape, "dtype": dtype if dtypes[name] is None else dtypes[name]}
                                for name, shape in shapes.items()}
        self.output_contracts, self.named_outputs = named_contracts(output_shape, "output_shape", EXTERNAL_OUTPUT)
        _validate_port_reservations(set(self.input_contracts) | set(self.output_contracts), self.registry)
        self.input_shape = next(iter(self.input_contracts.values()))["shape"]
        self.output_shape = next(iter(self.output_contracts.values()))
        self.dtype = dtype
        self.input_dtype = input_dtype
        self.frontend = frontend
        self.nodes: list[Node] = []
        self._ids: set[str] = set()
        self.inputs = {name: Symbol(self, f"input:{name}") for name in self.input_contracts}
        self.input = next(iter(self.inputs.values()))
        self.current: Symbol | None = self.input
        self.max_nodes = _limits(limits)["max_nodes"]
        self._token = None

    def __enter__(self) -> Capture:
        self._token = _ACTIVE.set(self)
        return self

    def __exit__(self, *exc: Any) -> None:
        _ACTIVE.reset(self._token)
        self._token = None

    def _symbol(self, value, source=None, node=None):
        if not isinstance(value, Symbol) or value._owner is not self:
            raise _error("E_CAPTURE", "Input must be a symbolic tensor from this capture", source, node=node)
        return value

    def _bind_inputs(
        self,
        op: Operator,
        args: list[Any],
        kwargs: dict[str, Any],
        source: Mapping[str, Any] | None,
        node_context: str | None,
    ) -> dict[str, Symbol]:
        bindings = {}

        if op.variadic is not None:
            prefix = op.variadic
            count = 0
            while args and isinstance(args[0], Symbol):
                bindings[f"{prefix}{count}"] = self._symbol(args.pop(0), source, node=node_context)
                count += 1
            for key in tuple(kwargs):
                if op._variadic_member(prefix, key):
                    if key in bindings:
                        raise _error("E_BINDING", f"Duplicate input binding {key}", source, node=node_context)
                    bindings[key] = self._symbol(kwargs.pop(key), source, node=node_context)
            if len(bindings) < 2 or set(bindings) != {f"{prefix}{i}" for i in range(len(bindings))}:
                raise _error("E_BINDING", f"Variadic inputs require contiguous {prefix}0...{prefix}N bindings with at least two tensors", source, node=node_context)
            if "input_count" in kwargs and (type(kwargs["input_count"]) is not int
                                             or kwargs["input_count"] != len(bindings)):
                raise _error("E_BINDING", "input_count does not match supplied tensors", source, node=node_context)
            kwargs["input_count"] = len(bindings)
        elif len(op.required_input_ports) == 1:
            req_port = op.required_input_ports[0]
            if args and isinstance(args[0], Symbol):
                bindings[req_port] = self._symbol(args.pop(0), source, node=node_context)
            if req_port in kwargs:
                if req_port in bindings:
                    raise _error("E_BINDING", f"Duplicate input binding {req_port}", source, node=node_context)
                bindings[req_port] = self._symbol(kwargs.pop(req_port), source, node=node_context)
            if req_port not in bindings:
                if self.current is None:
                    raise _error("E_CURRENT", "No current tensor; supply an explicit input after a multi-output operation", source, node=node_context)
                bindings[req_port] = self.current
            for port_obj in op.inputs:
                if not port_obj.optional:
                    continue
                port = port_obj.name
                if args and isinstance(args[0], Symbol):
                    bindings[port] = self._symbol(args.pop(0), source, node=node_context)
                if port in kwargs:
                    if port in bindings:
                        raise _error("E_BINDING", f"Duplicate input binding {port}", source, node=node_context)
                    value = kwargs.pop(port)
                    if value is None:
                        continue
                    bindings[port] = self._symbol(value, source, node=node_context)
        else:
            for port_obj in op.inputs:
                port = port_obj.name
                if args and isinstance(args[0], Symbol):
                    bindings[port] = self._symbol(args.pop(0), source, node=node_context)
                if port in kwargs:
                    if port in bindings:
                        raise _error("E_BINDING", f"Duplicate input binding {port}", source, node=node_context)
                    value = kwargs.pop(port)
                    if port_obj.optional and value is None:
                        continue
                    bindings[port] = self._symbol(value, source, node=node_context)
                if port not in bindings and not port_obj.optional:
                    raise _error("E_BINDING", f"Multi-input operation requires explicit port {port}", source, node=node_context)

        return bindings

    def emit(
        self,
        op: Operator,
        positional: Sequence[Any],
        keyword: Mapping[str, Any],
        *,
        source: Mapping[str, Any] | None = None,
    ) -> Symbol | tuple[Symbol, ...]:
        # Factories carry exact identities, never whichever alias is newest.
        # ``registry.ops`` binds a declaration when the attribute is read; it
        # may run in any capture whose registry holds that very declaration,
        # as every registry built from ``Registry.builtins()`` does for the
        # built-ins, and nowhere else.
        args = list(positional)
        kwargs = dict(keyword)
        raw_name = kwargs.pop("name", _DEFAULT)
        name = raw_name
        tie = kwargs.pop("tie", _DEFAULT)
        normalized_tie = _normalize_tie(tie, source=source) if tie is not _DEFAULT else None

        curr_scope = _SCOPE_PREFIX.get()
        node_context = (
            f"{curr_scope}_{name}" if curr_scope else name
        ) if (name is not _DEFAULT and isinstance(name, str) and _NODE_ID.fullmatch(name)) else None

        if self.registry._identities.get(op.key) is not op:
            raise HNDLError("E_CAPTURE", _foreign_operator(self.registry, op))
        policy = kwargs.pop("policy", _DEFAULT)
        construction = {key: kwargs.pop(key) for key in ("init", "trainable") if key in kwargs}
        try:
            initialization, trainability = normalize_settings(**construction)
        except HNDLError as exc:
            _rethrow_with_source(exc, source, node_context)
        if policy is not _DEFAULT and type(policy) is not str:
            raise _error("E_ARGUMENT", "policy must be a registered policy name", source, node=node_context)
        policy = None if policy is _DEFAULT else policy
        bindings = self._bind_inputs(op, args, kwargs, source, node_context)

        if name is _DEFAULT:
            name = f"{curr_scope}_n{len(self.nodes)}" if curr_scope else f"n{len(self.nodes)}"
        else:
            if type(name) is not str or _NODE_ID.fullmatch(name) is None:
                raise _error("E_NAME", "Node names must match [a-z][a-z0-9_]*", source)
            if curr_scope:
                name = f"{curr_scope}_{name}"
        if type(name) is not str or _NODE_ID.fullmatch(name) is None:
            raise _error("E_NAME", "Node names must match [a-z][a-z0-9_]*", source)
        if name in self._ids:
            raise _error("E_NAME", f"Duplicate node name {name!r}", source, node=name)
        if len(self.nodes) >= self.max_nodes:
            raise _error("E_RESOURCE", "Graph exceeds max_nodes", source, node=name)

        explicit = set(kwargs)
        if args:
            explicit.update((op.positional_rest,) if op.positional_rest is not None else op.positional_names[:len(args)])
        try:
            normalized = normalize_arguments(op, tuple(args), kwargs, policy=policy)
        except HNDLError as exc:
            _rethrow_with_source(exc, source, node_context)
        profile = op.policies[policy] if policy else None
        policy_fields = set(profile.requires) if profile else set()
        metadata = dict(source or {})
        metadata["argument_origins"] = {
            key: "explicit" if key in explicit else "policy-selected" if key in policy_fields else "operator default"
            for key in normalized
        }
        if profile:
            metadata["policy"] = profile.identity
        if normalized_tie is not None:
            metadata["tie"] = normalized_tie
            if curr_scope:
                metadata["tie_scope"] = curr_scope
        # Digest-neutral capture hints for name-then-structure weight matching.
        # Omitted for plain top-level non-ambiguous names to preserve exact
        # byte-for-byte JSON compatibility with saved 0.6.0 plans.
        if "explicit_name" not in metadata:
            if curr_scope:
                metadata["explicit_name"] = raw_name is not _DEFAULT
                metadata["local_name"] = raw_name if isinstance(raw_name, str) else None
            elif isinstance(raw_name, str) and (
                _AUTO_NODE_ID.fullmatch(raw_name) is not None
                or _SCOPED_AUTO_ID.fullmatch(raw_name) is not None
            ):
                metadata["explicit_name"] = True
                metadata["local_name"] = raw_name
        # A variadic output operator fixes its port count from its own
        # arguments, so the ports come from the normalized call, not the
        # declaration alone.
        output_ports = op.output_ports_for(normalized)
        node = Node(id=name, op=op.key, args=normalized,
                    inputs={port: symbol.ref for port, symbol in bindings.items()},
                    outputs=output_ports, source=metadata,
                    initialization=initialization, trainability=trainability)
        self.nodes.append(node)
        self._ids.add(name)
        outputs = tuple(Symbol(self, f"node:{name}/{port}") for port in output_ports)
        if op.returns_tuple(normalized):
            self.current = None
            return outputs
        self.current = outputs[0]
        return outputs[0]

    def emit_loop(
        self,
        body_fn: Callable[..., Any] | None,
        state: Symbol | Mapping[str, Symbol],
        *,
        const: Mapping[str, Symbol] | None = None,
        steps: Any,
        step_input: str | None = None,
        step_dtype: str = "int64",
        backprop_steps: int | None = None,
        halt_port: str | None = None,
        halt_mode: str = "ponder",
        halt_threshold: float = 0.99,
        kv_mode: str = "per_iteration",
        name: Any = _DEFAULT,
        source: Mapping[str, Any] | None = None,
        _body_builder: Callable[..., Any] | None = None,
        _body_params: Sequence[str] | None = None,
    ) -> Symbol | tuple[Symbol, ...]:
        curr_scope = _SCOPE_PREFIX.get()
        raw_name = _DEFAULT if name is None else name
        node_context = (
            f"{curr_scope}_{raw_name}" if curr_scope else raw_name
        ) if (raw_name is not _DEFAULT and isinstance(raw_name, str) and _NODE_ID.fullmatch(raw_name)) else None

        if _body_builder is None and not callable(body_fn):
            raise _error("E_ARGUMENT", "loop() first argument must be a callable", source, node=node_context)
        if type(steps) is not int or steps < 1 or steps > MAX_INTEGER_ARGUMENT:
            raise _error("E_ARGUMENT", f"loop() steps must be a positive integer, got {steps!r}", source, node=node_context)
        if step_input is not None:
            try:
                _validate_port_name(step_input, "step_input")
            except HNDLError as exc:
                _rethrow_with_source(exc, source, node_context)
        if step_dtype not in ("int64", "compute"):
            raise _error("E_ARGUMENT", f"loop() step_dtype must be 'int64' or 'compute', got {step_dtype!r}", source, node=node_context)
        if step_input is None and step_dtype != "int64":
            raise _error("E_ARGUMENT", "loop() step_dtype requires step_input to be set", source, node=node_context)
        if backprop_steps is not None and (type(backprop_steps) is not int or backprop_steps < 1 or backprop_steps > MAX_INTEGER_ARGUMENT):
            raise _error("E_ARGUMENT", f"loop() backprop_steps must be a positive integer or None, got {backprop_steps!r}", source, node=node_context)
        if halt_port is not None:
            try:
                _validate_port_name(halt_port, "halt_port")
            except HNDLError as exc:
                _rethrow_with_source(exc, source, node_context)
        if halt_mode not in ("ponder", "early_exit"):
            raise _error("E_ARGUMENT", f"loop() halt_mode must be 'ponder' or 'early_exit', got {halt_mode!r}", source, node=node_context)
        if halt_port is None and halt_mode != "ponder":
            raise _error("E_ARGUMENT", "loop() halt_mode requires halt_port to be set", source, node=node_context)
        if (type(halt_threshold) not in (int, float) or isinstance(halt_threshold, bool)
                or not math.isfinite(halt_threshold) or not (0.0 < float(halt_threshold) <= 1.0)):
            raise _error("E_ARGUMENT", f"loop() halt_threshold must be in (0, 1], got {halt_threshold!r}", source, node=node_context)
        halt_threshold = float(halt_threshold)
        if halt_port is None and halt_threshold != 0.99:
            raise _error("E_ARGUMENT", "loop() halt_threshold requires halt_port to be set", source, node=node_context)
        if kv_mode not in ("per_iteration", "reuse_first"):
            raise _error("E_ARGUMENT", f"loop() kv_mode must be 'per_iteration' or 'reuse_first', got {kv_mode!r}", source, node=node_context)

        const_map: dict[str, Symbol] = {}
        if const is not None:
            if not isinstance(const, Mapping):
                raise _error("E_ARGUMENT", "loop() const must be a mapping of port name to symbolic tensor", source, node=node_context)
            for key, val in const.items():
                try:
                    _validate_port_name(key, "const port")
                except HNDLError as exc:
                    _rethrow_with_source(exc, source, node_context)
                const_map[key] = self._symbol(val, source, node=node_context)

        excluded = set(const_map) | ({step_input} if step_input is not None else set())
        if isinstance(state, Symbol):
            state_sym = self._symbol(state, source, node=node_context)
            chosen_port = None
            candidate_names: list[str] = []
            if _body_params is not None:
                candidate_names.extend(_body_params)
            elif callable(body_fn):
                try:
                    sig = inspect.signature(body_fn)
                except (TypeError, ValueError):
                    sig = None
                if sig is not None:
                    for pname, param in sig.parameters.items():
                        if param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                            candidate_names.append(pname)
            for pname in candidate_names:
                if pname not in excluded and _NODE_ID.fullmatch(pname):
                    try:
                        _validate_port_reservations({pname}, self.registry)
                        chosen_port = pname
                        break
                    except HNDLError:
                        continue
            if chosen_port is None:
                for fallback in ("state", "h", "x"):
                    if fallback not in excluded:
                        try:
                            _validate_port_reservations({fallback}, self.registry)
                            chosen_port = fallback
                            break
                        except HNDLError:
                            continue
            if chosen_port is None:
                raise _error("E_BINDING", "Could not choose a non-colliding loop state port name", source, node=node_context)
            state_ports = (chosen_port,)
            state_map = {chosen_port: state_sym}
            single_state = True
        elif isinstance(state, Mapping):
            if not state:
                raise _error("E_ARGUMENT", "loop() state mapping must not be empty", source, node=node_context)
            state_map = {}
            for key, val in state.items():
                try:
                    _validate_port_name(key, "state port")
                except HNDLError as exc:
                    _rethrow_with_source(exc, source, node_context)
                state_map[key] = self._symbol(val, source, node=node_context)
            state_ports = tuple(state_map.keys())
            single_state = False
        else:
            raise _error("E_CAPTURE", "loop() state must be a symbolic tensor or mapping of state tensors", source, node=node_context)

        const_ports = tuple(const_map.keys())
        if set(state_ports) & set(const_ports):
            raise _error("E_BINDING", "loop() state and const port names must be disjoint", source, node=node_context)
        if step_input is not None and (step_input in state_map or step_input in const_map):
            raise _error("E_BINDING", "loop() step_input must not collide with state or const ports", source, node=node_context)
        if halt_port is not None and halt_port in state_map:
            raise _error("E_BINDING", "loop() halt_port must not collide with state ports", source, node=node_context)
        all_ports = set(state_ports) | set(const_ports)
        if step_input is not None:
            all_ports.add(step_input)
        if halt_port is not None:
            all_ports.add(halt_port)
        try:
            _validate_port_reservations(all_ports, self.registry)
        except HNDLError as exc:
            _rethrow_with_source(exc, source, node_context)

        if raw_name is _DEFAULT:
            node_name = f"{curr_scope}_n{len(self.nodes)}" if curr_scope else f"n{len(self.nodes)}"
        else:
            if type(raw_name) is not str or _NODE_ID.fullmatch(raw_name) is None:
                raise _error("E_NAME", "Node names must match [a-z][a-z0-9_]*", source)
            node_name = f"{curr_scope}_{raw_name}" if curr_scope else raw_name
        if node_name in self._ids:
            raise _error("E_NAME", f"Duplicate node name {node_name!r}", source, node=node_name)
        if len(self.nodes) >= self.max_nodes:
            raise _error("E_RESOURCE", "Graph exceeds max_nodes", source, node=node_name)

        body_in_ports = (*state_ports, *const_ports, *((step_input,) if step_input is not None else ()))
        body_out_ports = (*state_ports, *((halt_port,) if halt_port is not None else ()))
        body_input_shapes = {p: () for p in body_in_ports}
        body_input_dtypes = {p: self.dtype for p in body_in_ports}
        if step_input is not None:
            body_input_dtypes[step_input] = "int64" if step_dtype == "int64" else self.dtype
        body_output_shapes = {p: () for p in body_out_ports}

        body_capture = Capture(
            input_shape=body_input_shapes,
            output_shape=body_output_shapes,
            dtype=self.dtype,
            registry=self.registry,
            frontend=self.frontend,
            limits={"max_nodes": self.max_nodes},
            input_dtype=body_input_dtypes,
        )
        scope_token = _SCOPE_PREFIX.set("")
        try:
            with body_capture:
                if _body_builder is not None:
                    raw_out = _body_builder(body_capture, state_ports, const_ports)
                else:
                    raw_out = self._invoke_loop_callable(body_fn, body_capture, state_ports, const_ports, step_input, single_state, source, node_name)
                if raw_out is None:
                    if len(body_out_ports) == 1 and body_capture.current is not None:
                        selected = {body_out_ports[0]: body_capture.current}
                    else:
                        raise _error("E_OUTPUT", f"Loop body must return outputs for {body_out_ports}", source, node=node_name)
                elif isinstance(raw_out, Symbol):
                    if len(body_out_ports) != 1:
                        raise _error("E_OUTPUT", f"Loop body must return outputs for {body_out_ports}, got one tensor", source, node=node_name)
                    selected = {body_out_ports[0]: raw_out}
                elif isinstance(raw_out, Mapping):
                    selected = dict(raw_out)
                elif isinstance(raw_out, tuple):
                    if len(raw_out) != len(body_out_ports):
                        raise _error("E_OUTPUT", f"Loop body returned {len(raw_out)} values; expected {len(body_out_ports)} for {body_out_ports}", source, node=node_name)
                    selected = dict(zip(body_out_ports, raw_out))
                else:
                    raise _error("E_OUTPUT", "Loop body must return a symbolic tensor, tuple of symbolic tensors, or dict of named symbolic tensors", source, node=node_name)
                if not body_capture.nodes:
                    raise _error("E_SCHEMA", "Loop body must contain at least one operation", source, node=node_name)
                body_graph = (
                    body_capture.finish(selected)
                    if body_capture.named_outputs
                    else body_capture.finish(selected[body_out_ports[0]])
                )
        finally:
            _SCOPE_PREFIX.reset(scope_token)

        loop_args = {
            "steps": steps,
            "state_ports": state_ports,
            "const_ports": const_ports,
            "step_input": step_input,
            "step_dtype": step_dtype,
            "backprop_steps": backprop_steps,
            "halt_port": halt_port,
            "halt_mode": halt_mode,
            "halt_threshold": halt_threshold,
            "kv_mode": kv_mode,
        }
        metadata = dict(source or {})
        metadata["argument_origins"] = {
            "steps": "explicit",
            "state_ports": "explicit",
            "const_ports": "explicit" if const_ports else "operator default",
            "step_input": "explicit" if step_input is not None else "operator default",
            "step_dtype": "explicit" if step_dtype != "int64" else "operator default",
            "backprop_steps": "explicit" if backprop_steps is not None else "operator default",
            "halt_port": "explicit" if halt_port is not None else "operator default",
            "halt_mode": "explicit" if halt_mode != "ponder" else "operator default",
            "halt_threshold": "explicit" if halt_threshold != 0.99 else "operator default",
            "kv_mode": "explicit" if kv_mode != "per_iteration" else "operator default",
        }
        if "explicit_name" not in metadata:
            if curr_scope:
                metadata["explicit_name"] = raw_name is not _DEFAULT
                metadata["local_name"] = raw_name if isinstance(raw_name, str) else None
            elif isinstance(raw_name, str) and (
                _AUTO_NODE_ID.fullmatch(raw_name) is not None
                or _SCOPED_AUTO_ID.fullmatch(raw_name) is not None
            ):
                metadata["explicit_name"] = True
                metadata["local_name"] = raw_name

        outer_inputs = {port: sym.ref for port, sym in (*state_map.items(), *const_map.items())}
        node = Node(
            id=node_name,
            op=LOOP_OP,
            args=loop_args,
            inputs=outer_inputs,
            outputs=state_ports,
            source=metadata,
            body=body_graph,
        )
        self.nodes.append(node)
        self._ids.add(node_name)
        outputs = tuple(Symbol(self, f"node:{node_name}/{port}") for port in state_ports)
        if len(outputs) == 1:
            self.current = outputs[0]
            return outputs[0]
        self.current = None
        return outputs

    @staticmethod
    def _invoke_loop_callable(body_fn, body_capture, state_ports, const_ports, step_input, single_state, source, node_name):
        body_inputs = body_capture.inputs
        try:
            sig = inspect.signature(body_fn)
        except (TypeError, ValueError):
            sig = None
        if sig is not None:
            params = sig.parameters
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            kw_names = {
                pname for pname, p in params.items()
                if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            }
            if has_varkw or set(body_inputs) <= kw_names:
                return body_fn(**body_inputs)
            if single_state:
                other_keys = (*const_ports, *((step_input,) if step_input is not None else ()))
                if not other_keys:
                    return body_fn(body_inputs[state_ports[0]])
                if set(other_keys) <= kw_names:
                    return body_fn(body_inputs[state_ports[0]], **{k: body_inputs[k] for k in other_keys})
        try:
            return body_fn(**body_inputs)
        except TypeError as exc:
            raise _error("E_ARGUMENT", f"Failed to invoke loop body callable: {exc}", source, node=node_name) from None

    def emit_moe(
        self,
        body_fn: Callable[..., Any] | None,
        x: Any = _DEFAULT,
        *,
        experts: Any = _DEFAULT,
        top_k: Any = 2,
        granularity: str = "sample",
        scoring: str = "softmax",
        routed_scaling_factor: Any = 1.0,
        router_bias: Any = False,
        const: Mapping[str, Symbol] | None = None,
        name: Any = _DEFAULT,
        init: Any = _DEFAULT,
        trainable: Any = _DEFAULT,
        tie: Any = _DEFAULT,
        source: Mapping[str, Any] | None = None,
        _body_builder: Callable[..., Any] | None = None,
    ) -> Symbol:
        curr_scope = _SCOPE_PREFIX.get()
        raw_name = _DEFAULT if name is None else name
        node_context = (
            f"{curr_scope}_{raw_name}" if curr_scope else raw_name
        ) if (raw_name is not _DEFAULT and isinstance(raw_name, str) and _NODE_ID.fullmatch(raw_name)) else None

        if _body_builder is None and not callable(body_fn):
            raise _error("E_ARGUMENT", "moe() expert body must be a callable", source, node=node_context)
        normalized_tie = _normalize_tie(tie, source=source, node=node_context) if tie is not _DEFAULT else None
        construction = {}
        if init is not _DEFAULT:
            construction["init"] = init
        if trainable is not _DEFAULT:
            construction["trainable"] = trainable
        try:
            initialization, trainability = normalize_settings(**construction)
        except HNDLError as exc:
            _rethrow_with_source(exc, source, node_context)

        if x is _DEFAULT or x is None:
            if self.current is None:
                raise _error(
                    "E_CURRENT",
                    "No current tensor; supply an explicit input after a multi-output operation",
                    source,
                    node=node_context,
                )
            x_sym = self.current
        else:
            x_sym = self._symbol(x, source, node=node_context)

        if experts is _DEFAULT:
            raise _error("E_ARGUMENT", "moe() requires experts (positive integer)", source, node=node_context)
        if type(experts) is not int or experts < 1 or experts > MAX_DIMENSION_LITERAL:
            raise _error("E_ARGUMENT", f"moe() experts must be a positive integer, got {experts!r}", source, node=node_context)
        if type(top_k) is not int or top_k < 1 or top_k > experts:
            raise _error("E_ARGUMENT", f"top_k={top_k!r} must be an integer in [1, {experts}]", source, node=node_context)
        if granularity not in ("sample", "token"):
            raise _error("E_ARGUMENT", f"moe() granularity must be 'sample' or 'token', got {granularity!r}", source, node=node_context)
        if scoring not in ("softmax", "sigmoid"):
            raise _error("E_ARGUMENT", f"moe() scoring must be 'softmax' or 'sigmoid', got {scoring!r}", source, node=node_context)
        if (type(routed_scaling_factor) not in (int, float) or isinstance(routed_scaling_factor, bool)
                or not math.isfinite(routed_scaling_factor) or float(routed_scaling_factor) <= 0.0):
            raise _error(
                "E_ARGUMENT",
                f"moe() routed_scaling_factor must be a positive finite number, got {routed_scaling_factor!r}",
                source,
                node=node_context,
            )
        routed_scaling_factor = float(routed_scaling_factor)
        if type(router_bias) is not bool:
            raise _error("E_ARGUMENT", f"moe() router_bias must be a bool, got {router_bias!r}", source, node=node_context)

        const_map: dict[str, Symbol] = {}
        if const is not None:
            if not isinstance(const, Mapping):
                raise _error("E_ARGUMENT", "moe() const must be a mapping of port name to symbolic tensor", source, node=node_context)
            for key, val in const.items():
                try:
                    _validate_port_name(key, "const port")
                except HNDLError as exc:
                    _rethrow_with_source(exc, source, node_context)
                if key == EXTERNAL_INPUT:
                    raise _error("E_BINDING", "moe() const port cannot be named 'x'", source, node=node_context)
                const_map[key] = self._symbol(val, source, node=node_context)
        const_ports = tuple(const_map.keys())
        if const_ports:
            try:
                _validate_port_reservations(set(const_ports), self.registry)
            except HNDLError as exc:
                _rethrow_with_source(exc, source, node_context)

        if raw_name is _DEFAULT:
            node_name = f"{curr_scope}_n{len(self.nodes)}" if curr_scope else f"n{len(self.nodes)}"
        else:
            if type(raw_name) is not str or _NODE_ID.fullmatch(raw_name) is None:
                raise _error("E_NAME", "Node names must match [a-z][a-z0-9_]*", source)
            node_name = f"{curr_scope}_{raw_name}" if curr_scope else raw_name
        if node_name in self._ids:
            raise _error("E_NAME", f"Duplicate node name {node_name!r}", source, node=node_name)
        if len(self.nodes) >= self.max_nodes:
            raise _error("E_RESOURCE", "Graph exceeds max_nodes", source, node=node_name)

        body_in_ports = (EXTERNAL_INPUT, *const_ports)
        body_input_shapes: tuple[Any, ...] | dict[str, tuple[Any, ...]] = (
            {p: () for p in body_in_ports} if const_ports else ()
        )
        body_input_dtypes: str | dict[str, str] = (
            {p: self.dtype for p in body_in_ports} if const_ports else self.dtype
        )
        body_capture = Capture(
            input_shape=body_input_shapes,
            output_shape=(),
            dtype=self.dtype,
            registry=self.registry,
            frontend=self.frontend,
            limits={"max_nodes": self.max_nodes},
            input_dtype=body_input_dtypes,
        )
        scope_token = _SCOPE_PREFIX.set("")
        try:
            with body_capture:
                if _body_builder is not None:
                    raw_out = _body_builder(body_capture, const_ports)
                else:
                    raw_out = self._invoke_moe_callable(body_fn, body_capture, const_ports, source, node_name)
                if raw_out is None:
                    if body_capture.current is not None:
                        selected = body_capture.current
                    else:
                        raise _error("E_OUTPUT", "MoE expert body must return a symbolic tensor", source, node=node_name)
                elif isinstance(raw_out, Symbol):
                    selected = raw_out
                else:
                    raise _error("E_OUTPUT", "MoE expert body must return a single symbolic tensor", source, node=node_name)
                if not body_capture.nodes:
                    raise _error("E_SCHEMA", "MoE expert body must contain at least one operation", source, node=node_name)
                body_graph = body_capture.finish(selected)
        finally:
            _SCOPE_PREFIX.reset(scope_token)

        moe_args = {
            "experts": experts,
            "top_k": top_k,
            "granularity": granularity,
            "scoring": scoring,
            "routed_scaling_factor": routed_scaling_factor,
            "router_bias": router_bias,
            "const_ports": const_ports,
        }
        metadata = dict(source or {})
        metadata["argument_origins"] = {
            "experts": "explicit",
            "top_k": "explicit" if top_k != 2 else "operator default",
            "granularity": "explicit" if granularity != "sample" else "operator default",
            "scoring": "explicit" if scoring != "softmax" else "operator default",
            "routed_scaling_factor": "explicit" if routed_scaling_factor != 1.0 else "operator default",
            "router_bias": "explicit" if router_bias is not False else "operator default",
            "const_ports": "explicit" if const_ports else "operator default",
        }
        if normalized_tie is not None:
            metadata["tie"] = normalized_tie
            if curr_scope:
                metadata["tie_scope"] = curr_scope
        if "explicit_name" not in metadata:
            if curr_scope:
                metadata["explicit_name"] = raw_name is not _DEFAULT
                metadata["local_name"] = raw_name if isinstance(raw_name, str) else None
            elif isinstance(raw_name, str) and (
                _AUTO_NODE_ID.fullmatch(raw_name) is not None
                or _SCOPED_AUTO_ID.fullmatch(raw_name) is not None
            ):
                metadata["explicit_name"] = True
                metadata["local_name"] = raw_name

        outer_inputs = {EXTERNAL_INPUT: x_sym.ref, **{port: sym.ref for port, sym in const_map.items()}}
        node = Node(
            id=node_name,
            op=MOE_BLOCK_OP,
            args=moe_args,
            inputs=outer_inputs,
            outputs=("out",),
            source=metadata,
            initialization=initialization,
            trainability=trainability,
            body=body_graph,
        )
        self.nodes.append(node)
        self._ids.add(node_name)
        out_sym = Symbol(self, f"node:{node_name}/out")
        self.current = out_sym
        return out_sym

    @staticmethod
    def _invoke_moe_callable(body_fn, body_capture, const_ports, source, node_name):
        x_sym = body_capture.inputs[EXTERNAL_INPUT]
        const_kwargs = {c: body_capture.inputs[c] for c in const_ports}
        try:
            sig = inspect.signature(body_fn)
        except (TypeError, ValueError):
            sig = None
        if not const_ports:
            if sig is not None:
                params = list(sig.parameters.values())
                positional = [
                    p for p in params
                    if p.kind in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        inspect.Parameter.VAR_POSITIONAL,
                    )
                ]
                if not positional:
                    return body_fn()
            try:
                return body_fn(x_sym)
            except TypeError as exc:
                raise _error("E_ARGUMENT", f"Failed to invoke MoE expert callable: {exc}", source, node=node_name) from None
        if sig is not None:
            params = list(sig.parameters.values())
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
            kw_names = {
                p.name for p in params
                if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            }
            if has_varkw or set(body_capture.inputs) <= kw_names:
                return body_fn(**body_capture.inputs)
            pos_params = [
                p for p in params
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            if pos_params and pos_params[0].name in const_kwargs:
                non_const = [p.name for p in params if p.name not in const_kwargs and p.name in kw_names]
                if non_const:
                    return body_fn(**{non_const[0]: x_sym, **const_kwargs})
            try:
                return body_fn(x_sym, **const_kwargs)
            except TypeError as exc:
                raise _error("E_ARGUMENT", f"Failed to invoke MoE expert callable: {exc}", source, node=node_name) from None
        try:
            return body_fn(x_sym, **const_kwargs)
        except TypeError as exc:
            raise _error("E_ARGUMENT", f"Failed to invoke MoE expert callable: {exc}", source, node=node_name) from None

    def emit_route(
        self,
        branches: Sequence[Callable[..., Any]] | None,
        x: Any = _DEFAULT,
        route_ids: Any = _DEFAULT,
        *,
        granularity: str = "token",
        const: Mapping[str, Symbol] | None = None,
        name: Any = _DEFAULT,
        init: Any = _DEFAULT,
        trainable: Any = _DEFAULT,
        tie: Any = _DEFAULT,
        source: Mapping[str, Any] | None = None,
        _branch_builders: Sequence[Callable[..., Any]] | None = None,
    ) -> Symbol | tuple[Symbol, ...]:
        curr_scope = _SCOPE_PREFIX.get()
        raw_name = _DEFAULT if name is None else name
        node_context = (
            f"{curr_scope}_{raw_name}" if curr_scope else raw_name
        ) if (raw_name is not _DEFAULT and isinstance(raw_name, str) and _NODE_ID.fullmatch(raw_name)) else None

        if _branch_builders is None:
            if isinstance(branches, (str, bytes, Mapping)) or not isinstance(branches, (tuple, list)):
                raise _error(
                    "E_ARGUMENT",
                    "route() branches must be a non-empty tuple or list of callables",
                    source,
                    node=node_context,
                )
            if not branches:
                raise _error("E_ARGUMENT", "route() requires at least one branch", source, node=node_context)
            if len(branches) > MAX_DIMENSION_LITERAL:
                raise _error(
                    "E_ARGUMENT",
                    f"route() branch count {len(branches)} exceeds limit",
                    source,
                    node=node_context,
                )
            for idx, fn in enumerate(branches):
                if not callable(fn):
                    raise _error("E_ARGUMENT", f"route() branch[{idx}] must be callable", source, node=node_context)
            branch_count = len(branches)
        else:
            if not _branch_builders:
                raise _error("E_ARGUMENT", "route() requires at least one branch", source, node=node_context)
            branch_count = len(_branch_builders)

        normalized_tie = _normalize_tie(tie, source=source, node=node_context) if tie is not _DEFAULT else None
        construction = {}
        if init is not _DEFAULT:
            construction["init"] = init
        if trainable is not _DEFAULT:
            construction["trainable"] = trainable
        try:
            initialization, trainability = normalize_settings(**construction)
        except HNDLError as exc:
            _rethrow_with_source(exc, source, node_context)

        if x is _DEFAULT or x is None:
            if self.current is None:
                raise _error(
                    "E_CURRENT",
                    "No current tensor; supply an explicit input after a multi-output operation",
                    source,
                    node=node_context,
                )
            x_sym = self.current
        else:
            x_sym = self._symbol(x, source, node=node_context)

        if route_ids is _DEFAULT or route_ids is None:
            raise _error("E_ARGUMENT", "route() requires route_ids", source, node=node_context)
        route_ids_sym = self._symbol(route_ids, source, node=node_context)

        if granularity not in ("sample", "token"):
            raise _error(
                "E_ARGUMENT",
                f"route() granularity must be 'token' or 'sample', got {granularity!r}",
                source,
                node=node_context,
            )

        const_map: dict[str, Symbol] = {}
        if const is not None:
            if not isinstance(const, Mapping):
                raise _error(
                    "E_ARGUMENT",
                    "route() const must be a mapping of port name to symbolic tensor",
                    source,
                    node=node_context,
                )
            for key, val in const.items():
                try:
                    _validate_port_name(key, "const port")
                except HNDLError as exc:
                    _rethrow_with_source(exc, source, node=node_context)
                if key in (EXTERNAL_INPUT, "route_ids"):
                    raise _error(
                        "E_BINDING",
                        f"route() const port cannot be named {key!r}",
                        source,
                        node=node_context,
                    )
                const_map[key] = self._symbol(val, source, node=node_context)
        const_ports = tuple(const_map.keys())
        if const_ports:
            try:
                _validate_port_reservations(set(const_ports), self.registry)
            except HNDLError as exc:
                _rethrow_with_source(exc, source, node=node_context)

        if raw_name is _DEFAULT:
            node_name = f"{curr_scope}_n{len(self.nodes)}" if curr_scope else f"n{len(self.nodes)}"
        else:
            if type(raw_name) is not str or _NODE_ID.fullmatch(raw_name) is None:
                raise _error("E_NAME", "Node names must match [a-z][a-z0-9_]*", source)
            node_name = f"{curr_scope}_{raw_name}" if curr_scope else raw_name
        if node_name in self._ids:
            raise _error("E_NAME", f"Duplicate node name {node_name!r}", source, node=node_name)
        if len(self.nodes) >= self.max_nodes:
            raise _error("E_RESOURCE", "Graph exceeds max_nodes", source, node=node_name)

        body_in_ports = (EXTERNAL_INPUT, *const_ports)
        body_input_shapes: tuple[Any, ...] | dict[str, tuple[Any, ...]] = (
            {p: () for p in body_in_ports} if const_ports else ()
        )
        body_input_dtypes: str | dict[str, str] = (
            {p: self.dtype for p in body_in_ports} if const_ports else self.dtype
        )

        branch_graphs: list[Graph] = []
        output_mode: str | None = None
        output_ports: tuple[str, ...] | None = None

        scope_token = _SCOPE_PREFIX.set("")
        try:
            for idx in range(branch_count):
                branch_capture = Capture(
                    input_shape=body_input_shapes,
                    output_shape=(),
                    dtype=self.dtype,
                    registry=self.registry,
                    frontend=self.frontend,
                    limits={"max_nodes": self.max_nodes},
                    input_dtype=body_input_dtypes,
                )
                with branch_capture:
                    if _branch_builders is not None:
                        raw_out = _branch_builders[idx](branch_capture, const_ports)
                    else:
                        raw_out = self._invoke_moe_callable(
                            branches[idx], branch_capture, const_ports, source, node_name
                        )
                    if not branch_capture.nodes:
                        raise _error(
                            "E_SCHEMA",
                            f"route() branch[{idx}] must contain at least one operation",
                            source,
                            node=node_name,
                        )
                    if raw_out is None:
                        if branch_capture.current is None:
                            raise _error(
                                "E_OUTPUT",
                                f"route() branch[{idx}] must return a symbolic tensor, tuple, or mapping of symbolic tensors",
                                source,
                                node=node_name,
                            )
                        b_mode = "single"
                        b_ports = ("out",)
                        b_selected = {EXTERNAL_OUTPUT: branch_capture._symbol(branch_capture.current, source, node=node_name)}
                    elif isinstance(raw_out, Symbol):
                        b_mode = "single"
                        b_ports = ("out",)
                        b_selected = {EXTERNAL_OUTPUT: branch_capture._symbol(raw_out, source, node=node_name)}
                    elif isinstance(raw_out, tuple):
                        if not raw_out or not all(isinstance(item, Symbol) for item in raw_out):
                            raise _error(
                                "E_OUTPUT",
                                f"route() branch[{idx}] tuple return must be a non-empty tuple of symbolic tensors",
                                source,
                                node=node_name,
                            )
                        if len(raw_out) > MAX_EXTERNAL_PORTS:
                            raise _error(
                                "E_SCHEMA",
                                f"route() branch[{idx}] exceeds max output ports ({MAX_EXTERNAL_PORTS})",
                                source,
                                node=node_name,
                            )
                        if len(raw_out) == 1:
                            b_mode = "single"
                            b_ports = ("out",)
                            b_selected = {EXTERNAL_OUTPUT: branch_capture._symbol(raw_out[0], source, node=node_name)}
                        else:
                            b_mode = "tuple"
                            b_ports = tuple(f"out{k}" for k in range(len(raw_out)))
                            b_selected = {
                                p: branch_capture._symbol(sym, source, node=node_name)
                                for p, sym in zip(b_ports, raw_out)
                            }
                    elif isinstance(raw_out, Mapping):
                        if not raw_out or len(raw_out) > MAX_EXTERNAL_PORTS:
                            raise _error(
                                "E_OUTPUT",
                                f"route() branch[{idx}] dict return must name 1 to {MAX_EXTERNAL_PORTS} symbolic tensors",
                                source,
                                node=node_name,
                            )
                        b_mode = "dict"
                        b_ports = tuple(raw_out.keys())
                        b_selected = {}
                        for p, sym in raw_out.items():
                            try:
                                _validate_port_name(p, "route output port")
                            except HNDLError as exc:
                                _rethrow_with_source(exc, source, node_name)
                            if not isinstance(sym, Symbol):
                                raise _error(
                                    "E_OUTPUT",
                                    f"route() branch[{idx}] output {p!r} must be a symbolic tensor",
                                    source,
                                    node=node_name,
                                )
                            b_selected[p] = branch_capture._symbol(sym, source, node=node_name)
                    else:
                        raise _error(
                            "E_OUTPUT",
                            f"route() branch[{idx}] must return a symbolic tensor, tuple, or mapping of symbolic tensors",
                            source,
                            node=node_name,
                        )

                    if output_mode is None:
                        output_mode = b_mode
                        output_ports = b_ports
                    else:
                        if b_mode == "dict" and output_mode == "dict":
                            if set(b_ports) != set(output_ports):
                                raise _error(
                                    "E_OUTPUT",
                                    f"route() branch[{idx}] output keys {b_ports} do not match branch[0] keys {output_ports}",
                                    source,
                                    node=node_name,
                                )
                            b_selected = {p: b_selected[p] for p in output_ports}
                        elif b_mode != output_mode or b_ports != output_ports:
                            raise _error(
                                "E_OUTPUT",
                                f"route() branch[{idx}] outputs {b_ports} do not match branch[0] outputs {output_ports}",
                                source,
                                node=node_name,
                            )

                    if b_mode == "single":
                        branch_graph = branch_capture.finish(b_selected[EXTERNAL_OUTPUT])
                    else:
                        out_entries = {p: {"ref": sym.ref, "shape": ()} for p, sym in b_selected.items()}
                        leading_out = next(iter(out_entries.values()))
                        branch_graph = Graph(
                            nodes=tuple(branch_capture.nodes),
                            input_shape=branch_capture.input_shape,
                            output_shape=leading_out["shape"],
                            output_ref=leading_out["ref"],
                            dtype=branch_capture.dtype,
                            frontend=branch_capture.frontend,
                            input_dtype=next(iter(branch_capture.input_contracts.values()))["dtype"],
                            named_inputs=branch_capture.input_contracts,
                            named_outputs=out_entries,
                        )
                    branch_graphs.append(branch_graph)
        finally:
            _SCOPE_PREFIX.reset(scope_token)

        assert output_ports is not None
        route_args = {
            "granularity": granularity,
            "const_ports": const_ports,
        }
        metadata = dict(source or {})
        metadata["argument_origins"] = {
            "granularity": "explicit" if granularity != "token" else "operator default",
            "const_ports": "explicit" if const_ports else "operator default",
        }
        if normalized_tie is not None:
            metadata["tie"] = normalized_tie
            if curr_scope:
                metadata["tie_scope"] = curr_scope
        if "explicit_name" not in metadata:
            if curr_scope:
                metadata["explicit_name"] = raw_name is not _DEFAULT
                metadata["local_name"] = raw_name if isinstance(raw_name, str) else None
            elif isinstance(raw_name, str) and (
                _AUTO_NODE_ID.fullmatch(raw_name) is not None
                or _SCOPED_AUTO_ID.fullmatch(raw_name) is not None
            ):
                metadata["explicit_name"] = True
                metadata["local_name"] = raw_name

        outer_inputs = {
            EXTERNAL_INPUT: x_sym.ref,
            "route_ids": route_ids_sym.ref,
            **{port: sym.ref for port, sym in const_map.items()},
        }
        node = Node(
            id=node_name,
            op=ROUTE_BLOCK_OP,
            args=route_args,
            inputs=outer_inputs,
            outputs=output_ports,
            source=metadata,
            initialization=initialization,
            trainability=trainability,
            branches=tuple(branch_graphs),
        )
        self.nodes.append(node)
        self._ids.add(node_name)
        outputs = tuple(Symbol(self, f"node:{node_name}/{port}") for port in output_ports)
        if len(outputs) == 1:
            self.current = outputs[0]
            return outputs[0]
        self.current = None
        return outputs

    def emit_ttt_memory(
        self,
        body_fn: Callable[..., Any] | None,
        q: Any = _DEFAULT,
        k: Any = _DEFAULT,
        v: Any = _DEFAULT,
        *,
        lr: Any = None,
        decay: Any = None,
        momentum: Any = None,
        chunk_size: Any = 16,
        loss: str = "l2",
        huber_delta: Any = 1.0,
        grad_clip: Any = None,
        default_lr: Any = 0.1,
        default_decay: Any = 0.0,
        default_momentum: Any = 0.0,
        name: Any = _DEFAULT,
        init: Any = _DEFAULT,
        trainable: Any = _DEFAULT,
        tie: Any = _DEFAULT,
        source: Mapping[str, Any] | None = None,
        _body_builder: Callable[..., Any] | None = None,
    ) -> Symbol:
        curr_scope = _SCOPE_PREFIX.get()
        raw_name = _DEFAULT if name is None else name
        node_context = (
            f"{curr_scope}_{raw_name}" if curr_scope else raw_name
        ) if (raw_name is not _DEFAULT and isinstance(raw_name, str) and _NODE_ID.fullmatch(raw_name)) else None

        if _body_builder is None and not callable(body_fn):
            raise _error("E_ARGUMENT", "ttt_memory() memory body must be a callable", source, node=node_context)

        normalized_tie = _normalize_tie(tie, source=source, node=node_context) if tie is not _DEFAULT else None
        construction = {}
        if init is not _DEFAULT:
            construction["init"] = init
        if trainable is not _DEFAULT:
            construction["trainable"] = trainable
        try:
            initialization, trainability = normalize_settings(**construction)
        except HNDLError as exc:
            _rethrow_with_source(exc, source, node_context)

        for port_name, val in (("q", q), ("k", k), ("v", v)):
            if val is _DEFAULT or val is None:
                raise _error("E_ARGUMENT", f"ttt_memory() requires {port_name}", source, node=node_context)
        q_sym = self._symbol(q, source, node=node_context)
        k_sym = self._symbol(k, source, node=node_context)
        v_sym = self._symbol(v, source, node=node_context)

        optional_syms: dict[str, Symbol] = {}
        for port_name, val in (("lr", lr), ("decay", decay), ("momentum", momentum)):
            if val is not None and val is not _DEFAULT:
                optional_syms[port_name] = self._symbol(val, source, node=node_context)

        if type(chunk_size) is not int or chunk_size < 1 or chunk_size > MAX_INTEGER_ARGUMENT:
            raise _error(
                "E_ARGUMENT",
                f"ttt_memory() chunk_size must be a positive integer, got {chunk_size!r}",
                source,
                node=node_context,
            )
        if loss not in ("l2", "huber"):
            raise _error(
                "E_ARGUMENT",
                f"ttt_memory() loss must be 'l2' or 'huber', got {loss!r}",
                source,
                node=node_context,
            )
        if (type(huber_delta) not in (int, float) or isinstance(huber_delta, bool)
                or not math.isfinite(huber_delta) or float(huber_delta) <= 0.0):
            raise _error(
                "E_ARGUMENT",
                f"ttt_memory() huber_delta must be a positive finite number, got {huber_delta!r}",
                source,
                node=node_context,
            )
        huber_delta = float(huber_delta)
        if grad_clip is not None:
            if (type(grad_clip) not in (int, float) or isinstance(grad_clip, bool)
                    or not math.isfinite(grad_clip) or float(grad_clip) <= 0.0):
                raise _error(
                    "E_ARGUMENT",
                    f"ttt_memory() grad_clip must be a positive finite number or None, got {grad_clip!r}",
                    source,
                    node=node_context,
                )
            grad_clip = float(grad_clip)
        if (type(default_lr) not in (int, float) or isinstance(default_lr, bool)
                or not math.isfinite(default_lr) or float(default_lr) < 0.0):
            raise _error(
                "E_ARGUMENT",
                f"ttt_memory() default_lr must be a non-negative finite number, got {default_lr!r}",
                source,
                node=node_context,
            )
        default_lr = float(default_lr)
        if (type(default_decay) not in (int, float) or isinstance(default_decay, bool)
                or not math.isfinite(default_decay) or not (0.0 <= float(default_decay) <= 1.0)):
            raise _error(
                "E_ARGUMENT",
                f"ttt_memory() default_decay must be a finite number in [0, 1], got {default_decay!r}",
                source,
                node=node_context,
            )
        default_decay = float(default_decay)
        if (type(default_momentum) not in (int, float) or isinstance(default_momentum, bool)
                or not math.isfinite(default_momentum) or not (0.0 <= float(default_momentum) <= 1.0)):
            raise _error(
                "E_ARGUMENT",
                f"ttt_memory() default_momentum must be a finite number in [0, 1], got {default_momentum!r}",
                source,
                node=node_context,
            )
        default_momentum = float(default_momentum)

        if raw_name is _DEFAULT:
            node_name = f"{curr_scope}_n{len(self.nodes)}" if curr_scope else f"n{len(self.nodes)}"
        else:
            if type(raw_name) is not str or _NODE_ID.fullmatch(raw_name) is None:
                raise _error("E_NAME", "Node names must match [a-z][a-z0-9_]*", source)
            node_name = f"{curr_scope}_{raw_name}" if curr_scope else raw_name
        if node_name in self._ids:
            raise _error("E_NAME", f"Duplicate node name {node_name!r}", source, node=node_name)
        if len(self.nodes) >= self.max_nodes:
            raise _error("E_RESOURCE", "Graph exceeds max_nodes", source, node=node_name)

        body_capture = Capture(
            input_shape=(),
            output_shape=(),
            dtype=self.dtype,
            registry=self.registry,
            frontend=self.frontend,
            limits={"max_nodes": self.max_nodes},
            input_dtype=self.dtype,
        )
        scope_token = _SCOPE_PREFIX.set("")
        try:
            with body_capture:
                if _body_builder is not None:
                    raw_out = _body_builder(body_capture)
                else:
                    raw_out = self._invoke_ttt_callable(body_fn, body_capture, source, node_name)
                if raw_out is None:
                    if body_capture.current is not None:
                        selected = body_capture.current
                    else:
                        raise _error("E_OUTPUT", "ttt_memory() body must return a symbolic tensor", source, node=node_name)
                elif isinstance(raw_out, Symbol):
                    selected = raw_out
                else:
                    raise _error("E_OUTPUT", "ttt_memory() body must return a single symbolic tensor", source, node=node_name)
                if not body_capture.nodes:
                    raise _error("E_SCHEMA", "ttt_memory() body must contain at least one operation", source, node=node_name)
                body_graph = body_capture.finish(selected)
        finally:
            _SCOPE_PREFIX.reset(scope_token)

        ttt_args = {
            "chunk_size": chunk_size,
            "loss": loss,
            "huber_delta": huber_delta,
            "grad_clip": grad_clip,
            "default_lr": default_lr,
            "default_decay": default_decay,
            "default_momentum": default_momentum,
        }
        metadata = dict(source or {})
        metadata["argument_origins"] = {
            "chunk_size": "explicit" if chunk_size != 16 else "operator default",
            "loss": "explicit" if loss != "l2" else "operator default",
            "huber_delta": "explicit" if huber_delta != 1.0 else "operator default",
            "grad_clip": "explicit" if grad_clip is not None else "operator default",
            "default_lr": "explicit" if default_lr != 0.1 else "operator default",
            "default_decay": "explicit" if default_decay != 0.0 else "operator default",
            "default_momentum": "explicit" if default_momentum != 0.0 else "operator default",
        }
        if normalized_tie is not None:
            metadata["tie"] = normalized_tie
            if curr_scope:
                metadata["tie_scope"] = curr_scope
        if "explicit_name" not in metadata:
            if curr_scope:
                metadata["explicit_name"] = raw_name is not _DEFAULT
                metadata["local_name"] = raw_name if isinstance(raw_name, str) else None
            elif isinstance(raw_name, str) and (
                _AUTO_NODE_ID.fullmatch(raw_name) is not None
                or _SCOPED_AUTO_ID.fullmatch(raw_name) is not None
            ):
                metadata["explicit_name"] = True
                metadata["local_name"] = raw_name

        outer_inputs = {"q": q_sym.ref, "k": k_sym.ref, "v": v_sym.ref}
        for port_name in ("lr", "decay", "momentum"):
            if port_name in optional_syms:
                outer_inputs[port_name] = optional_syms[port_name].ref

        node = Node(
            id=node_name,
            op=TTT_BLOCK_OP,
            args=ttt_args,
            inputs=outer_inputs,
            outputs=("out",),
            source=metadata,
            initialization=initialization,
            trainability=trainability,
            body=body_graph,
        )
        self.nodes.append(node)
        self._ids.add(node_name)
        out_sym = Symbol(self, f"node:{node_name}/out")
        self.current = out_sym
        return out_sym

    @staticmethod
    def _invoke_ttt_callable(body_fn, body_capture, source, node_name):
        x_sym = body_capture.inputs[EXTERNAL_INPUT]
        try:
            sig = inspect.signature(body_fn)
        except (TypeError, ValueError):
            sig = None
        if sig is not None:
            params = list(sig.parameters.values())
            positional = [
                p for p in params
                if p.kind in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.VAR_POSITIONAL,
                )
            ]
            if not positional:
                return body_fn()
        try:
            return body_fn(x_sym)
        except TypeError as exc:
            raise _error("E_ARGUMENT", f"Failed to invoke ttt_memory callable: {exc}", source, node=node_name) from None

    def emit_affine_flow(
        self,
        cond_fn: Callable[..., Any] | None,
        x: Any = _DEFAULT,
        *,
        reverse: Any = False,
        scale_clamp: Any = 5.0,
        const: Mapping[str, Symbol] | None = None,
        name: Any = _DEFAULT,
        init: Any = _DEFAULT,
        trainable: Any = _DEFAULT,
        tie: Any = _DEFAULT,
        source: Mapping[str, Any] | None = None,
        _body_builder: Callable[..., Any] | None = None,
    ) -> tuple[Symbol, Symbol]:
        curr_scope = _SCOPE_PREFIX.get()
        raw_name = _DEFAULT if name is None else name
        node_context = (
            f"{curr_scope}_{raw_name}" if curr_scope else raw_name
        ) if (raw_name is not _DEFAULT and isinstance(raw_name, str) and _NODE_ID.fullmatch(raw_name)) else None

        if _body_builder is None and not callable(cond_fn):
            raise _error("E_ARGUMENT", "affine_flow() conditioner must be a callable", source, node=node_context)
        normalized_tie = _normalize_tie(tie, source=source, node=node_context) if tie is not _DEFAULT else None
        construction = {}
        if init is not _DEFAULT:
            construction["init"] = init
        if trainable is not _DEFAULT:
            construction["trainable"] = trainable
        try:
            initialization, trainability = normalize_settings(**construction)
        except HNDLError as exc:
            _rethrow_with_source(exc, source, node_context)

        if x is _DEFAULT or x is None:
            if self.current is None:
                raise _error(
                    "E_CURRENT",
                    "No current tensor; supply an explicit input after a multi-output operation",
                    source,
                    node=node_context,
                )
            x_sym = self.current
        else:
            x_sym = self._symbol(x, source, node=node_context)

        if type(reverse) is not bool:
            raise _error("E_ARGUMENT", f"affine_flow() reverse must be a bool, got {reverse!r}", source, node=node_context)
        if scale_clamp is not None:
            if (type(scale_clamp) not in (int, float) or isinstance(scale_clamp, bool)
                    or not math.isfinite(scale_clamp) or float(scale_clamp) <= 0.0):
                raise _error(
                    "E_ARGUMENT",
                    f"affine_flow() scale_clamp must be None or a positive finite number, got {scale_clamp!r}",
                    source,
                    node=node_context,
                )
            scale_clamp = float(scale_clamp)

        const_map: dict[str, Symbol] = {}
        if const is not None:
            if not isinstance(const, Mapping):
                raise _error(
                    "E_ARGUMENT",
                    "affine_flow() const must be a mapping of port name to symbolic tensor",
                    source,
                    node=node_context,
                )
            for key, val in const.items():
                try:
                    _validate_port_name(key, "const port")
                except HNDLError as exc:
                    _rethrow_with_source(exc, source, node_context)
                if key == EXTERNAL_INPUT:
                    raise _error("E_BINDING", "affine_flow() const port cannot be named 'x'", source, node=node_context)
                const_map[key] = self._symbol(val, source, node=node_context)
        const_ports = tuple(const_map.keys())
        if const_ports:
            try:
                _validate_port_reservations(set(const_ports), self.registry)
            except HNDLError as exc:
                _rethrow_with_source(exc, source, node=node_context)

        if raw_name is _DEFAULT:
            node_name = f"{curr_scope}_n{len(self.nodes)}" if curr_scope else f"n{len(self.nodes)}"
        else:
            if type(raw_name) is not str or _NODE_ID.fullmatch(raw_name) is None:
                raise _error("E_NAME", "Node names must match [a-z][a-z0-9_]*", source)
            node_name = f"{curr_scope}_{raw_name}" if curr_scope else raw_name
        if node_name in self._ids:
            raise _error("E_NAME", f"Duplicate node name {node_name!r}", source, node=node_name)
        if len(self.nodes) >= self.max_nodes:
            raise _error("E_RESOURCE", "Graph exceeds max_nodes", source, node=node_name)

        body_in_ports = (EXTERNAL_INPUT, *const_ports)
        body_input_shapes: tuple[Any, ...] | dict[str, tuple[Any, ...]] = (
            {p: () for p in body_in_ports} if const_ports else ()
        )
        body_input_dtypes: str | dict[str, str] = (
            {p: self.dtype for p in body_in_ports} if const_ports else self.dtype
        )
        body_capture = Capture(
            input_shape=body_input_shapes,
            output_shape=(),
            dtype=self.dtype,
            registry=self.registry,
            frontend=self.frontend,
            limits={"max_nodes": self.max_nodes},
            input_dtype=body_input_dtypes,
        )
        scope_token = _SCOPE_PREFIX.set("")
        try:
            with body_capture:
                if _body_builder is not None:
                    raw_out = _body_builder(body_capture, const_ports)
                else:
                    raw_out = self._invoke_moe_callable(cond_fn, body_capture, const_ports, source, node_name)
                if not body_capture.nodes:
                    raise _error(
                        "E_SCHEMA",
                        "affine_flow() conditioner body must contain at least one operation",
                        source,
                        node=node_name,
                    )
                if raw_out is None:
                    if body_capture.current is None:
                        raise _error(
                            "E_OUTPUT",
                            "affine_flow() conditioner must return a tensor [B, T, 2*D] or a 2-output (mu, log_scale)",
                            source,
                            node=node_name,
                        )
                    body_graph = body_capture.finish(body_capture._symbol(body_capture.current, source, node=node_name))
                elif isinstance(raw_out, Symbol):
                    body_graph = body_capture.finish(body_capture._symbol(raw_out, source, node=node_name))
                elif isinstance(raw_out, tuple):
                    if len(raw_out) == 1 and isinstance(raw_out[0], Symbol):
                        body_graph = body_capture.finish(body_capture._symbol(raw_out[0], source, node=node_name))
                    elif len(raw_out) == 2 and all(isinstance(item, Symbol) for item in raw_out):
                        mu_sym = body_capture._symbol(raw_out[0], source, node=node_name)
                        ls_sym = body_capture._symbol(raw_out[1], source, node=node_name)
                        out_entries = {
                            "mu": {"ref": mu_sym.ref, "shape": ()},
                            "log_scale": {"ref": ls_sym.ref, "shape": ()},
                        }
                        body_graph = Graph(
                            nodes=tuple(body_capture.nodes),
                            input_shape=body_capture.input_shape,
                            output_shape=(),
                            output_ref=mu_sym.ref,
                            dtype=body_capture.dtype,
                            frontend=body_capture.frontend,
                            input_dtype=next(iter(body_capture.input_contracts.values()))["dtype"],
                            named_inputs=body_capture.input_contracts,
                            named_outputs=out_entries,
                        )
                    else:
                        raise _error(
                            "E_OUTPUT",
                            "affine_flow() conditioner tuple return must be a single tensor or a 2-tuple (mu, log_scale)",
                            source,
                            node=node_name,
                        )
                elif isinstance(raw_out, Mapping):
                    keys = set(raw_out.keys())
                    if keys == {"mu", "log_scale"}:
                        mu_raw, ls_raw = raw_out["mu"], raw_out["log_scale"]
                    elif keys == {"mu", "raw_log_scale"}:
                        mu_raw, ls_raw = raw_out["mu"], raw_out["raw_log_scale"]
                    else:
                        raise _error(
                            "E_OUTPUT",
                            "affine_flow() conditioner dict return must have keys ('mu', 'log_scale') or ('mu', 'raw_log_scale')",
                            source,
                            node=node_name,
                        )
                    if not isinstance(mu_raw, Symbol) or not isinstance(ls_raw, Symbol):
                        raise _error(
                            "E_OUTPUT",
                            "affine_flow() conditioner dict outputs must be symbolic tensors",
                            source,
                            node=node_name,
                        )
                    mu_sym = body_capture._symbol(mu_raw, source, node=node_name)
                    ls_sym = body_capture._symbol(ls_raw, source, node=node_name)
                    out_entries = {
                        "mu": {"ref": mu_sym.ref, "shape": ()},
                        "log_scale": {"ref": ls_sym.ref, "shape": ()},
                    }
                    body_graph = Graph(
                        nodes=tuple(body_capture.nodes),
                        input_shape=body_capture.input_shape,
                        output_shape=(),
                        output_ref=mu_sym.ref,
                        dtype=body_capture.dtype,
                        frontend=body_capture.frontend,
                        input_dtype=next(iter(body_capture.input_contracts.values()))["dtype"],
                        named_inputs=body_capture.input_contracts,
                        named_outputs=out_entries,
                    )
                else:
                    raise _error(
                        "E_OUTPUT",
                        "affine_flow() conditioner must return a tensor [B, T, 2*D] or a 2-output (mu, log_scale)",
                        source,
                        node=node_name,
                    )
        finally:
            _SCOPE_PREFIX.reset(scope_token)

        flow_args = {
            "reverse": reverse,
            "scale_clamp": scale_clamp,
            "const_ports": const_ports,
        }
        metadata = dict(source or {})
        metadata["argument_origins"] = {
            "reverse": "explicit" if reverse is not False else "operator default",
            "scale_clamp": "explicit" if scale_clamp != 5.0 else "operator default",
            "const_ports": "explicit" if const_ports else "operator default",
        }
        if normalized_tie is not None:
            metadata["tie"] = normalized_tie
            if curr_scope:
                metadata["tie_scope"] = curr_scope
        if "explicit_name" not in metadata:
            if curr_scope:
                metadata["explicit_name"] = raw_name is not _DEFAULT
                metadata["local_name"] = raw_name if isinstance(raw_name, str) else None
            elif isinstance(raw_name, str) and (
                _AUTO_NODE_ID.fullmatch(raw_name) is not None
                or _SCOPED_AUTO_ID.fullmatch(raw_name) is not None
            ):
                metadata["explicit_name"] = True
                metadata["local_name"] = raw_name

        outer_inputs = {EXTERNAL_INPUT: x_sym.ref, **{port: sym.ref for port, sym in const_map.items()}}
        node = Node(
            id=node_name,
            op=FLOW_BLOCK_OP,
            args=flow_args,
            inputs=outer_inputs,
            outputs=("z", "log_det"),
            source=metadata,
            initialization=initialization,
            trainability=trainability,
            body=body_graph,
        )
        self.nodes.append(node)
        self._ids.add(node_name)
        z_sym = Symbol(self, f"node:{node_name}/z")
        ld_sym = Symbol(self, f"node:{node_name}/log_det")
        self.current = None
        return z_sym, ld_sym

    @staticmethod
    def _invoke_grad_callable(fn, body_capture, const_ports, single_const, source, node_name):
        x_sym = body_capture.inputs[EXTERNAL_INPUT]
        if single_const:
            const_sym = body_capture.inputs[const_ports[0]]
            try:
                return fn(x_sym, const_sym)
            except TypeError as exc:
                raise _error("E_ARGUMENT", f"Failed to invoke input_grad callable: {exc}", source, node=node_name) from None
        const_kwargs = {c: body_capture.inputs[c] for c in const_ports}
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            sig = None
        if not const_ports:
            if sig is not None:
                params = list(sig.parameters.values())
                positional = [
                    p for p in params
                    if p.kind in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        inspect.Parameter.VAR_POSITIONAL,
                    )
                ]
                if not positional:
                    return fn()
            try:
                return fn(x_sym)
            except TypeError as exc:
                raise _error("E_ARGUMENT", f"Failed to invoke input_grad callable: {exc}", source, node=node_name) from None
        if sig is not None:
            params = list(sig.parameters.values())
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
            kw_names = {
                p.name for p in params
                if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            }
            if has_varkw or set(body_capture.inputs) <= kw_names:
                return fn(**body_capture.inputs)
            pos_params = [
                p for p in params
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            if pos_params and pos_params[0].name in const_kwargs:
                non_const = [p.name for p in params if p.name not in const_kwargs and p.name in kw_names]
                if non_const:
                    return fn(**{non_const[0]: x_sym, **const_kwargs})
            try:
                return fn(x_sym, **const_kwargs)
            except TypeError as exc:
                raise _error("E_ARGUMENT", f"Failed to invoke input_grad callable: {exc}", source, node=node_name) from None
        try:
            return fn(x_sym, **const_kwargs)
        except TypeError as exc:
            raise _error("E_ARGUMENT", f"Failed to invoke input_grad callable: {exc}", source, node=node_name) from None

    def emit_input_grad(
        self,
        fn: Callable[..., Any] | None,
        x: Any = _DEFAULT,
        const: Symbol | Mapping[str, Symbol] | None = None,
        *,
        create_graph: Any = "auto",
        name: Any = _DEFAULT,
        init: Any = _DEFAULT,
        trainable: Any = _DEFAULT,
        tie: Any = _DEFAULT,
        source: Mapping[str, Any] | None = None,
        _body_builder: Callable[..., Any] | None = None,
    ) -> tuple[Symbol, Symbol]:
        curr_scope = _SCOPE_PREFIX.get()
        raw_name = _DEFAULT if name is None else name
        node_context = (
            f"{curr_scope}_{raw_name}" if curr_scope else raw_name
        ) if (raw_name is not _DEFAULT and isinstance(raw_name, str) and _NODE_ID.fullmatch(raw_name)) else None

        if _body_builder is None and not callable(fn):
            raise _error("E_ARGUMENT", "input_grad() body must be a callable", source, node=node_context)
        normalized_tie = _normalize_tie(tie, source=source, node=node_context) if tie is not _DEFAULT else None
        construction = {}
        if init is not _DEFAULT:
            construction["init"] = init
        if trainable is not _DEFAULT:
            construction["trainable"] = trainable
        try:
            initialization, trainability = normalize_settings(**construction)
        except HNDLError as exc:
            _rethrow_with_source(exc, source, node_context)

        if x is _DEFAULT or x is None:
            if self.current is None:
                raise _error(
                    "E_CURRENT",
                    "No current tensor; supply an explicit input after a multi-output operation",
                    source,
                    node=node_context,
                )
            x_sym = self.current
        else:
            x_sym = self._symbol(x, source, node=node_context)

        if type(create_graph) is not str or create_graph not in ("auto", "always", "never"):
            raise _error(
                "E_ARGUMENT",
                f"input_grad() create_graph must be 'auto', 'always', or 'never', got {create_graph!r}",
                source,
                node=node_context,
            )

        const_map: dict[str, Symbol] = {}
        single_const = False
        if const is not None:
            if isinstance(const, Symbol):
                single_const = True
                const_map["const"] = self._symbol(const, source, node=node_context)
            elif isinstance(const, Mapping):
                for key, val in const.items():
                    try:
                        _validate_port_name(key, "const port")
                    except HNDLError as exc:
                        _rethrow_with_source(exc, source, node_context)
                    if key == EXTERNAL_INPUT:
                        raise _error("E_BINDING", "input_grad() const port cannot be named 'x'", source, node=node_context)
                    const_map[key] = self._symbol(val, source, node=node_context)
            else:
                raise _error(
                    "E_ARGUMENT",
                    "input_grad() const must be a symbolic tensor, a mapping of port names to symbolic tensors, or None",
                    source,
                    node=node_context,
                )
        const_ports = tuple(const_map.keys())
        if const_ports:
            try:
                _validate_port_reservations(set(const_ports), self.registry)
            except HNDLError as exc:
                _rethrow_with_source(exc, source, node=node_context)

        if raw_name is _DEFAULT:
            node_name = f"{curr_scope}_n{len(self.nodes)}" if curr_scope else f"n{len(self.nodes)}"
        else:
            if type(raw_name) is not str or _NODE_ID.fullmatch(raw_name) is None:
                raise _error("E_NAME", "Node names must match [a-z][a-z0-9_]*", source)
            node_name = f"{curr_scope}_{raw_name}" if curr_scope else raw_name
        if node_name in self._ids:
            raise _error("E_NAME", f"Duplicate node name {node_name!r}", source, node=node_name)
        if len(self.nodes) >= self.max_nodes:
            raise _error("E_RESOURCE", "Graph exceeds max_nodes", source, node=node_name)

        body_in_ports = (EXTERNAL_INPUT, *const_ports)
        body_input_shapes: tuple[Any, ...] | dict[str, tuple[Any, ...]] = (
            {p: () for p in body_in_ports} if const_ports else ()
        )
        body_input_dtypes: str | dict[str, str] = (
            {p: self.dtype for p in body_in_ports} if const_ports else self.dtype
        )
        body_capture = Capture(
            input_shape=body_input_shapes,
            output_shape=(),
            dtype=self.dtype,
            registry=self.registry,
            frontend=self.frontend,
            limits={"max_nodes": self.max_nodes},
            input_dtype=body_input_dtypes,
        )
        scope_token = _SCOPE_PREFIX.set("")
        try:
            with body_capture:
                if _body_builder is not None:
                    raw_out = _body_builder(body_capture, const_ports, single_const=single_const)
                else:
                    raw_out = self._invoke_grad_callable(
                        fn, body_capture, const_ports, single_const, source, node_name
                    )
                if not body_capture.nodes:
                    raise _error(
                        "E_SCHEMA",
                        "input_grad() body must contain at least one operation",
                        source,
                        node=node_name,
                    )
                if raw_out is None:
                    if body_capture.current is None:
                        raise _error(
                            "E_OUTPUT",
                            "input_grad() body must return a single symbolic tensor",
                            source,
                            node=node_name,
                        )
                    body_graph = body_capture.finish(body_capture._symbol(body_capture.current, source, node=node_name))
                elif isinstance(raw_out, Symbol):
                    body_graph = body_capture.finish(body_capture._symbol(raw_out, source, node=node_name))
                else:
                    raise _error(
                        "E_OUTPUT",
                        "input_grad() body must return a single symbolic tensor",
                        source,
                        node=node_name,
                    )
        finally:
            _SCOPE_PREFIX.reset(scope_token)

        grad_args = {
            "create_graph": create_graph,
            "const_ports": const_ports,
        }
        metadata = dict(source or {})
        metadata["argument_origins"] = {
            "create_graph": "explicit" if create_graph != "auto" else "operator default",
            "const_ports": "explicit" if const_ports else "operator default",
        }
        if normalized_tie is not None:
            metadata["tie"] = normalized_tie
            if curr_scope:
                metadata["tie_scope"] = curr_scope
        if "explicit_name" not in metadata:
            if curr_scope:
                metadata["explicit_name"] = raw_name is not _DEFAULT
                metadata["local_name"] = raw_name if isinstance(raw_name, str) else None
            elif isinstance(raw_name, str) and (
                _AUTO_NODE_ID.fullmatch(raw_name) is not None
                or _SCOPED_AUTO_ID.fullmatch(raw_name) is not None
            ):
                metadata["explicit_name"] = True
                metadata["local_name"] = raw_name

        outer_inputs = {EXTERNAL_INPUT: x_sym.ref, **{port: sym.ref for port, sym in const_map.items()}}
        node = Node(
            id=node_name,
            op=GRAD_BLOCK_OP,
            args=grad_args,
            inputs=outer_inputs,
            outputs=("out", "grad_x"),
            source=metadata,
            initialization=initialization,
            trainability=trainability,
            body=body_graph,
        )
        self.nodes.append(node)
        self._ids.add(node_name)
        out_sym = Symbol(self, f"node:{node_name}/out")
        grad_x_sym = Symbol(self, f"node:{node_name}/grad_x")
        self.current = None
        return out_sym, grad_x_sym

    @staticmethod
    def _invoke_jvp_callable(fn, body_capture, primal_ports, const_ports, single_const, source, node_name):
        primal_syms = tuple(body_capture.inputs[p] for p in primal_ports)
        if single_const:
            const_sym = body_capture.inputs[const_ports[0]]
            try:
                return fn(*primal_syms, const_sym)
            except TypeError as exc:
                raise _error("E_ARGUMENT", f"Failed to invoke jvp callable: {exc}", source, node=node_name) from None
        if not const_ports:
            try:
                return fn(*primal_syms)
            except TypeError as exc:
                raise _error("E_ARGUMENT", f"Failed to invoke jvp callable: {exc}", source, node=node_name) from None
        const_kwargs = {c: body_capture.inputs[c] for c in const_ports}
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            sig = None
        if sig is not None:
            params = list(sig.parameters.values())
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
            kw_names = {
                p.name for p in params
                if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
            }
            if has_varkw or set(body_capture.inputs) <= kw_names:
                return fn(**body_capture.inputs)
            pos_params = [
                p for p in params
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            if any(p.name in const_kwargs for p in pos_params[: len(primal_syms)]):
                non_const = [p.name for p in params if p.name not in const_kwargs and p.name in kw_names]
                if len(non_const) >= len(primal_syms):
                    bound = {non_const[i]: primal_syms[i] for i in range(len(primal_syms))}
                    return fn(**bound, **const_kwargs)
        try:
            return fn(*primal_syms, **const_kwargs)
        except TypeError as exc:
            raise _error("E_ARGUMENT", f"Failed to invoke jvp callable: {exc}", source, node=node_name) from None

    def _normalize_jvp_tensors(self, value: Any, role: str, source, node_context) -> tuple[Symbol, ...]:
        if isinstance(value, Symbol):
            return (self._symbol(value, source, node=node_context),)
        if isinstance(value, (tuple, list)):
            if not value:
                raise _error(
                    "E_ARGUMENT",
                    f"jvp() {role} must contain between 1 and {MAX_JVP_PRIMALS} symbolic tensors",
                    source,
                    node=node_context,
                )
            if len(value) > MAX_JVP_PRIMALS:
                raise _error(
                    "E_ARGUMENT",
                    f"jvp() supports at most {MAX_JVP_PRIMALS} {role}, got {len(value)}",
                    source,
                    node=node_context,
                )
            return tuple(self._symbol(item, source, node=node_context) for item in value)
        raise _error(
            "E_ARGUMENT",
            f"jvp() {role} must be a symbolic tensor or a tuple/list of 1-{MAX_JVP_PRIMALS} symbolic tensors",
            source,
            node=node_context,
        )

    def emit_jvp(
        self,
        fn: Callable[..., Any] | None,
        primals: Any,
        tangents: Any,
        const: Symbol | Mapping[str, Symbol] | None = None,
        *,
        stop_tangent_grad: Any = False,
        name: Any = _DEFAULT,
        init: Any = _DEFAULT,
        trainable: Any = _DEFAULT,
        tie: Any = _DEFAULT,
        source: Mapping[str, Any] | None = None,
        _body_builder: Callable[..., Any] | None = None,
    ) -> tuple[Symbol, Symbol]:
        curr_scope = _SCOPE_PREFIX.get()
        raw_name = _DEFAULT if name is None else name
        node_context = (
            f"{curr_scope}_{raw_name}" if curr_scope else raw_name
        ) if (raw_name is not _DEFAULT and isinstance(raw_name, str) and _NODE_ID.fullmatch(raw_name)) else None

        if _body_builder is None and not callable(fn):
            raise _error("E_ARGUMENT", "jvp() body must be a callable", source, node=node_context)
        normalized_tie = _normalize_tie(tie, source=source, node=node_context) if tie is not _DEFAULT else None
        construction = {}
        if init is not _DEFAULT:
            construction["init"] = init
        if trainable is not _DEFAULT:
            construction["trainable"] = trainable
        try:
            initialization, trainability = normalize_settings(**construction)
        except HNDLError as exc:
            _rethrow_with_source(exc, source, node_context)

        if type(stop_tangent_grad) is not bool:
            raise _error(
                "E_ARGUMENT",
                f"jvp() stop_tangent_grad must be a bool, got {stop_tangent_grad!r}",
                source,
                node=node_context,
            )

        primal_syms = self._normalize_jvp_tensors(primals, "primals", source, node_context)
        tangent_syms = self._normalize_jvp_tensors(tangents, "tangents", source, node_context)
        if len(primal_syms) != len(tangent_syms):
            raise _error(
                "E_ARGUMENT",
                f"jvp() primals ({len(primal_syms)}) and tangents ({len(tangent_syms)}) must have matching arity",
                source,
                node=node_context,
            )
        num_primals = len(primal_syms)
        primal_ports = jvp_primal_ports(num_primals)
        tangent_ports = jvp_tangent_ports(num_primals)
        reserved_jvp_ports = set(primal_ports) | set(tangent_ports)

        const_map: dict[str, Symbol] = {}
        single_const = False
        if const is not None:
            if isinstance(const, Symbol):
                single_const = True
                const_map["const"] = self._symbol(const, source, node=node_context)
            elif isinstance(const, Mapping):
                for key, val in const.items():
                    try:
                        _validate_port_name(key, "const port")
                    except HNDLError as exc:
                        _rethrow_with_source(exc, source, node_context)
                    if key in reserved_jvp_ports:
                        raise _error(
                            "E_BINDING",
                            f"jvp() const port cannot collide with primal/tangent port {key!r}",
                            source,
                            node=node_context,
                        )
                    const_map[key] = self._symbol(val, source, node=node_context)
            else:
                raise _error(
                    "E_ARGUMENT",
                    "jvp() const must be a symbolic tensor, a mapping of port names to symbolic tensors, or None",
                    source,
                    node=node_context,
                )
        const_ports = tuple(const_map.keys())
        if const_ports:
            try:
                _validate_port_reservations(set(const_ports), self.registry)
            except HNDLError as exc:
                _rethrow_with_source(exc, source, node_context)

        if raw_name is _DEFAULT:
            node_name = f"{curr_scope}_n{len(self.nodes)}" if curr_scope else f"n{len(self.nodes)}"
        else:
            if type(raw_name) is not str or _NODE_ID.fullmatch(raw_name) is None:
                raise _error("E_NAME", "Node names must match [a-z][a-z0-9_]*", source)
            node_name = f"{curr_scope}_{raw_name}" if curr_scope else raw_name
        if node_name in self._ids:
            raise _error("E_NAME", f"Duplicate node name {node_name!r}", source, node=node_name)
        if len(self.nodes) >= self.max_nodes:
            raise _error("E_RESOURCE", "Graph exceeds max_nodes", source, node=node_name)

        body_in_ports = (*primal_ports, *const_ports)
        single_body_input = len(body_in_ports) == 1
        body_input_shapes: tuple[Any, ...] | dict[str, tuple[Any, ...]] = (
            () if single_body_input else {p: () for p in body_in_ports}
        )
        body_input_dtypes: str | dict[str, str] = (
            self.dtype if single_body_input else {p: self.dtype for p in body_in_ports}
        )
        body_capture = Capture(
            input_shape=body_input_shapes,
            output_shape=(),
            dtype=self.dtype,
            registry=self.registry,
            frontend=self.frontend,
            limits={"max_nodes": self.max_nodes},
            input_dtype=body_input_dtypes,
        )
        scope_token = _SCOPE_PREFIX.set("")
        try:
            with body_capture:
                if _body_builder is not None:
                    raw_out = _body_builder(body_capture, primal_ports, const_ports, single_const=single_const)
                else:
                    raw_out = self._invoke_jvp_callable(
                        fn, body_capture, primal_ports, const_ports, single_const, source, node_name
                    )
                if not body_capture.nodes:
                    raise _error(
                        "E_SCHEMA",
                        "jvp() body must contain at least one operation",
                        source,
                        node=node_name,
                    )
                if raw_out is None:
                    if body_capture.current is None:
                        raise _error(
                            "E_OUTPUT",
                            "jvp() body must return a single symbolic tensor",
                            source,
                            node=node_name,
                        )
                    body_graph = body_capture.finish(body_capture._symbol(body_capture.current, source, node=node_name))
                elif isinstance(raw_out, Symbol):
                    body_graph = body_capture.finish(body_capture._symbol(raw_out, source, node=node_name))
                else:
                    raise _error(
                        "E_OUTPUT",
                        "jvp() body must return a single symbolic tensor",
                        source,
                        node=node_name,
                    )
        finally:
            _SCOPE_PREFIX.reset(scope_token)

        jvp_args = {
            "num_primals": num_primals,
            "stop_tangent_grad": stop_tangent_grad,
            "const_ports": const_ports,
        }
        metadata = dict(source or {})
        metadata["argument_origins"] = {
            "num_primals": "explicit" if num_primals != 1 else "operator default",
            "stop_tangent_grad": "explicit" if stop_tangent_grad else "operator default",
            "const_ports": "explicit" if const_ports else "operator default",
        }
        if normalized_tie is not None:
            metadata["tie"] = normalized_tie
            if curr_scope:
                metadata["tie_scope"] = curr_scope
        if "explicit_name" not in metadata:
            if curr_scope:
                metadata["explicit_name"] = raw_name is not _DEFAULT
                metadata["local_name"] = raw_name if isinstance(raw_name, str) else None
            elif isinstance(raw_name, str) and (
                _AUTO_NODE_ID.fullmatch(raw_name) is not None
                or _SCOPED_AUTO_ID.fullmatch(raw_name) is not None
            ):
                metadata["explicit_name"] = True
                metadata["local_name"] = raw_name

        outer_inputs = {
            **{p: sym.ref for p, sym in zip(primal_ports, primal_syms)},
            **{t: sym.ref for t, sym in zip(tangent_ports, tangent_syms)},
            **{port: sym.ref for port, sym in const_map.items()},
        }
        node = Node(
            id=node_name,
            op=JVP_BLOCK_OP,
            args=jvp_args,
            inputs=outer_inputs,
            outputs=("out", "dout"),
            source=metadata,
            initialization=initialization,
            trainability=trainability,
            body=body_graph,
        )
        self.nodes.append(node)
        self._ids.add(node_name)
        out_sym = Symbol(self, f"node:{node_name}/out")
        dout_sym = Symbol(self, f"node:{node_name}/dout")
        self.current = None
        return out_sym, dout_sym

    def finish(self, selected: Any = _DEFAULT) -> Graph:
        if self.named_outputs:
            if not isinstance(selected, Mapping):
                raise HNDLError("E_OUTPUT", "Named outputs require one symbolic tensor per declared name: "
                                            + ", ".join(self.output_contracts))
            declared, supplied = set(self.output_contracts), set(selected)
            if declared != supplied:
                details = []
                if declared - supplied:
                    details.append("never selected: " + ", ".join(sorted(declared - supplied)))
                if supplied - declared:
                    details.append("undeclared: " + ", ".join(sorted(supplied - declared)))
                raise HNDLError("E_OUTPUT", f"Declared outputs are {', '.join(self.output_contracts)}; "
                                            + "; ".join(details))
            chosen = {}
            for name in self.output_contracts:
                value = selected[name]
                if not isinstance(value, Symbol):
                    raise HNDLError("E_OUTPUT", f"Output {name!r} must be one symbolic tensor")
                chosen[name] = self._symbol(value)
        else:
            if selected is _DEFAULT:
                if self.current is None:
                    raise HNDLError("E_CURRENT", "The final operation has no current tensor; select one output explicitly")
                selected = self.current
            if not isinstance(selected, Symbol):
                raise HNDLError("E_OUTPUT", "The selected output must be one symbolic tensor")
            chosen = {EXTERNAL_OUTPUT: self._symbol(selected)}
        outputs = {name: {"ref": symbol.ref, "shape": self.output_contracts[name]}
                   for name, symbol in chosen.items()}
        return Graph(nodes=tuple(self.nodes), input_shape=self.input_shape,
                     output_shape=next(iter(outputs.values()))["shape"],
                     output_ref=next(iter(outputs.values()))["ref"],
                     dtype=self.dtype, frontend=self.frontend,
                     input_dtype=next(iter(self.input_contracts.values()))["dtype"],
                     named_inputs=self.input_contracts, named_outputs=outputs)


def _map_arg_type(arg_type: Any) -> Any:
    from .operator import INTS, PAIR, STRS

    if arg_type is int:
        return int
    if arg_type is float:
        return float
    if arg_type is bool:
        return bool
    if arg_type is str:
        return str
    if arg_type is PAIR:
        return int | tuple[int, int]
    if arg_type is INTS:
        return int | Sequence[int]
    if arg_type is STRS:
        return str | Sequence[str]
    return Any


def build_operator_signature(op: Operator) -> inspect.Signature:
    params: list[inspect.Parameter] = []
    has_required_pos_arg = any(
        a.positional and not a.has_default and not a.inferable for a in op.args.values()
    )

    if len(op.required_input_ports) == 1 and not op.inputs[0].variadic and op.required_input_ports[0] == "x":
        def_val = inspect.Parameter.empty if has_required_pos_arg else None
        ann = Symbol if has_required_pos_arg else (Symbol | None)
        params.append(
            inspect.Parameter("x", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=def_val, annotation=ann)
        )
    elif op.inputs and op.inputs[0].variadic:
        params.append(
            inspect.Parameter("x", inspect.Parameter.VAR_POSITIONAL, annotation=Symbol)
        )
    else:
        for port in op.inputs:
            if not port.optional:
                params.append(
                    inspect.Parameter(port.name, inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=Symbol)
                )

    seen_default = False if has_required_pos_arg else True
    for name, arg in op.args.items():
        type_ann = _map_arg_type(arg.type)
        if arg.has_default:
            default_val = arg.default
            seen_default = True
        elif arg.inferable:
            default_val = None
            type_ann = type_ann | None
            seen_default = True
        else:
            default_val = inspect.Parameter.empty

        if arg.positional and not seen_default:
            kind = inspect.Parameter.POSITIONAL_OR_KEYWORD
        elif arg.positional and seen_default and default_val is not inspect.Parameter.empty:
            kind = inspect.Parameter.POSITIONAL_OR_KEYWORD
        else:
            kind = inspect.Parameter.KEYWORD_ONLY

        params.append(inspect.Parameter(name, kind, default=default_val, annotation=type_ann))

    for port in op.inputs:
        if port.optional:
            params.append(
                inspect.Parameter(port.name, inspect.Parameter.KEYWORD_ONLY, default=None, annotation=Symbol | None)
            )

    params.append(inspect.Parameter("name", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=str | None))
    params.append(inspect.Parameter("policy", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=str | None))
    params.append(inspect.Parameter("init", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=Mapping[str, Any] | None))
    params.append(inspect.Parameter("trainable", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=Mapping[str, bool] | bool | None))
    params.append(inspect.Parameter("tie", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=str | Mapping[str, str] | None))

    ret_type = (
        tuple[Symbol, ...]
        if (len(op.outputs) > 1 or op.outputs[0].variadic or op.outputs_from is not None)
        else Symbol
    )
    return inspect.Signature(parameters=params, return_annotation=ret_type)


class OperatorNamespace:
    """Attribute factories for symbolic operator calls.

    ``registry.ops`` is bound to that registry: each attribute is the exact
    declaration its alias names there. The global ``hndl.ops`` is unbound:
    inside a capture it resolves each alias against the registry the capture
    runs under, the one passed to ``resolve_callable`` or
    ``network_from_callable``, so operators registered on that registry need
    no separate namespace. Outside a capture it checks aliases against the
    built-in catalog, and calling a factory there fails with ``E_CAPTURE``.
    """

    def __init__(self, registry: Registry | None = None) -> None:
        self._registry = registry

    scope = staticmethod(scope)

    @staticmethod
    def loop(
        body: Callable[..., Any],
        state: Symbol | Mapping[str, Symbol] = _DEFAULT,
        steps: Any = _DEFAULT,
        *,
        const: Mapping[str, Symbol] | None = None,
        step_input: str | None = None,
        step_dtype: str = "int64",
        backprop_steps: int | None = None,
        halt_port: str | None = None,
        halt_mode: str = "ponder",
        halt_threshold: float = 0.99,
        kv_mode: str = "per_iteration",
        name: str | None = None,
    ) -> Symbol | tuple[Symbol, ...]:
        capture = _ACTIVE.get()
        if capture is None:
            raise HNDLError("E_CAPTURE", "Symbolic operations require an active authoring capture")
        if state is _DEFAULT:
            raise HNDLError("E_ARGUMENT", "loop() requires an initial state tensor or dict of state tensors")
        if steps is _DEFAULT:
            raise HNDLError("E_ARGUMENT", "loop() requires steps (positive integer)")
        lineno = sys._getframe(1).f_lineno
        return capture.emit_loop(
            body,
            state,
            const=const,
            steps=steps,
            step_input=step_input,
            step_dtype=step_dtype,
            backprop_steps=backprop_steps,
            halt_port=halt_port,
            halt_mode=halt_mode,
            halt_threshold=halt_threshold,
            kv_mode=kv_mode,
            name=_DEFAULT if name is None else name,
            source={"line": lineno},
        )

    @staticmethod
    def moe_block(
        body: Callable[..., Any],
        x: Symbol | None = None,
        *,
        experts: Any = _DEFAULT,
        top_k: int = 2,
        granularity: str = "sample",
        scoring: str = "softmax",
        routed_scaling_factor: float = 1.0,
        router_bias: bool = False,
        const: Mapping[str, Symbol] | None = None,
        name: str | None = None,
        init: Any = _DEFAULT,
        trainable: Any = _DEFAULT,
        tie: Any = _DEFAULT,
    ) -> Symbol:
        capture = _ACTIVE.get()
        if capture is None:
            raise HNDLError("E_CAPTURE", "Symbolic operations require an active authoring capture")
        lineno = sys._getframe(1).f_lineno
        return capture.emit_moe(
            body,
            _DEFAULT if x is None else x,
            experts=experts,
            top_k=top_k,
            granularity=granularity,
            scoring=scoring,
            routed_scaling_factor=routed_scaling_factor,
            router_bias=router_bias,
            const=const,
            name=_DEFAULT if name is None else name,
            init=init,
            trainable=trainable,
            tie=tie,
            source={"line": lineno},
        )

    @staticmethod
    def route(
        branches: Sequence[Callable[..., Any]],
        x: Symbol | None = None,
        route_ids: Symbol | None = None,
        *,
        granularity: str = "token",
        const: Mapping[str, Symbol] | None = None,
        name: str | None = None,
        init: Any = _DEFAULT,
        trainable: Any = _DEFAULT,
        tie: Any = _DEFAULT,
    ) -> Symbol | tuple[Symbol, ...]:
        capture = _ACTIVE.get()
        if capture is None:
            raise HNDLError("E_CAPTURE", "Symbolic operations require an active authoring capture")
        if route_ids is None:
            raise HNDLError("E_ARGUMENT", "route() requires route_ids")
        lineno = sys._getframe(1).f_lineno
        return capture.emit_route(
            branches,
            _DEFAULT if x is None else x,
            route_ids,
            granularity=granularity,
            const=const,
            name=_DEFAULT if name is None else name,
            init=init,
            trainable=trainable,
            tie=tie,
            source={"line": lineno},
        )

    @staticmethod
    def ttt_memory(
        body: Callable[..., Any],
        q: Symbol,
        k: Symbol,
        v: Symbol,
        *,
        lr: Symbol | None = None,
        decay: Symbol | None = None,
        momentum: Symbol | None = None,
        chunk_size: int = 16,
        loss: str = "l2",
        huber_delta: float = 1.0,
        grad_clip: float | None = None,
        default_lr: float = 0.1,
        default_decay: float = 0.0,
        default_momentum: float = 0.0,
        name: str | None = None,
        init: Any = _DEFAULT,
        trainable: Any = _DEFAULT,
        tie: Any = _DEFAULT,
    ) -> Symbol:
        capture = _ACTIVE.get()
        if capture is None:
            raise HNDLError("E_CAPTURE", "Symbolic operations require an active authoring capture")
        lineno = sys._getframe(1).f_lineno
        return capture.emit_ttt_memory(
            body,
            q,
            k,
            v,
            lr=lr,
            decay=decay,
            momentum=momentum,
            chunk_size=chunk_size,
            loss=loss,
            huber_delta=huber_delta,
            grad_clip=grad_clip,
            default_lr=default_lr,
            default_decay=default_decay,
            default_momentum=default_momentum,
            name=_DEFAULT if name is None else name,
            init=init,
            trainable=trainable,
            tie=tie,
            source={"line": lineno},
        )

    @staticmethod
    def affine_flow(
        cond_fn: Callable[..., Any],
        x: Symbol | None = None,
        *,
        reverse: bool = False,
        scale_clamp: float | None = 5.0,
        const: Mapping[str, Symbol] | None = None,
        name: str | None = None,
        init: Any = _DEFAULT,
        trainable: Any = _DEFAULT,
        tie: Any = _DEFAULT,
    ) -> tuple[Symbol, Symbol]:
        capture = _ACTIVE.get()
        if capture is None:
            raise HNDLError("E_CAPTURE", "Symbolic operations require an active authoring capture")
        lineno = sys._getframe(1).f_lineno
        return capture.emit_affine_flow(
            cond_fn,
            _DEFAULT if x is None else x,
            reverse=reverse,
            scale_clamp=scale_clamp,
            const=const,
            name=_DEFAULT if name is None else name,
            init=init,
            trainable=trainable,
            tie=tie,
            source={"line": lineno},
        )

    @staticmethod
    def input_grad(
        fn: Callable[..., Any],
        x: Symbol | None = None,
        const: Symbol | Mapping[str, Symbol] | None = None,
        *,
        create_graph: str = "auto",
        name: str | None = None,
        init: Any = _DEFAULT,
        trainable: Any = _DEFAULT,
        tie: Any = _DEFAULT,
    ) -> tuple[Symbol, Symbol]:
        capture = _ACTIVE.get()
        if capture is None:
            raise HNDLError("E_CAPTURE", "Symbolic operations require an active authoring capture")
        lineno = sys._getframe(1).f_lineno
        return capture.emit_input_grad(
            fn,
            _DEFAULT if x is None else x,
            const=const,
            create_graph=create_graph,
            name=_DEFAULT if name is None else name,
            init=init,
            trainable=trainable,
            tie=tie,
            source={"line": lineno},
        )

    @staticmethod
    def jvp(
        fn: Callable[..., Any],
        primals: Symbol | Sequence[Symbol],
        tangents: Symbol | Sequence[Symbol],
        const: Symbol | Mapping[str, Symbol] | None = None,
        *,
        stop_tangent_grad: bool = False,
        name: str | None = None,
        init: Any = _DEFAULT,
        trainable: Any = _DEFAULT,
        tie: Any = _DEFAULT,
    ) -> tuple[Symbol, Symbol]:
        capture = _ACTIVE.get()
        if capture is None:
            raise HNDLError("E_CAPTURE", "Symbolic operations require an active authoring capture")
        lineno = sys._getframe(1).f_lineno
        return capture.emit_jvp(
            fn,
            primals,
            tangents,
            const=const,
            stop_tangent_grad=stop_tangent_grad,
            name=_DEFAULT if name is None else name,
            init=init,
            trainable=trainable,
            tie=tie,
            source={"line": lineno},
        )

    @staticmethod
    def _dispatch_moe_callable(capture: Capture, args: tuple[Any, ...], kwargs: Mapping[str, Any], lineno: int) -> Symbol:
        allowed = {
            "x", "const", "experts", "top_k", "granularity", "scoring",
            "routed_scaling_factor", "router_bias", "name", "init", "trainable", "tie",
        }
        unknown = sorted(set(kwargs) - allowed)
        if unknown:
            raise HNDLError("E_ARGUMENT", f"Unknown moe(expert, ...) argument(s): {', '.join(unknown)}", line=lineno)
        body_fn = args[0]
        rest = list(args[1:])
        kw = dict(kwargs)
        x_val: Any = _DEFAULT
        if rest and isinstance(rest[0], Symbol):
            x_val = rest.pop(0)
        if "x" in kw:
            if x_val is not _DEFAULT:
                raise HNDLError("E_BINDING", "Duplicate input binding x", line=lineno)
            x_val = kw.pop("x")
        if len(rest) >= 1:
            if "experts" in kw:
                raise HNDLError("E_ARGUMENT", "moe() experts supplied positionally and by keyword", line=lineno)
            kw["experts"] = rest.pop(0)
        if len(rest) >= 1:
            if "top_k" in kw:
                raise HNDLError("E_ARGUMENT", "moe() top_k supplied positionally and by keyword", line=lineno)
            kw["top_k"] = rest.pop(0)
        if rest:
            raise HNDLError("E_ARGUMENT", "Too many positional arguments for moe(expert, ...)", line=lineno)
        if "name" in kw and kw["name"] is None:
            kw["name"] = _DEFAULT
        return capture.emit_moe(body_fn, x_val, source={"line": lineno}, **kw)

    def __repr__(self) -> str:
        return "hndl.ops" if self._registry is None else f"<operators of {self._registry!r}>"

    def __dir__(self) -> list[str]:
        if self._registry is not None:
            return sorted(self._registry._aliases.keys())
        capture = _ACTIVE.get()
        registry = Registry.builtins() if capture is None else capture.registry
        return sorted(registry._aliases.keys())

    def __getattr__(self, alias: str) -> Callable[..., Any]:
        if alias.startswith("_"):
            raise AttributeError(alias)
        if self._registry is not None:
            return self._bound(alias, self._registry.get(alias))
        capture = _ACTIVE.get()
        # Validate the alias now so a typo fails where it is written.
        (Registry.builtins() if capture is None else capture.registry).get(alias)
        return self._late(alias)

    @staticmethod
    def _bound(alias: str, op: Operator) -> Callable[..., Any]:
        def operation(*args: Any, **kwargs: Any) -> Any:
            capture = _ACTIVE.get()
            if capture is None:
                raise HNDLError("E_CAPTURE", "Symbolic operations require an active authoring capture")
            lineno = sys._getframe(1).f_lineno
            if alias == "moe" and args and callable(args[0]) and not isinstance(args[0], Symbol):
                return OperatorNamespace._dispatch_moe_callable(capture, args, kwargs, lineno)
            return capture.emit(op, args, kwargs, source={"line": lineno})

        operation.__name__ = alias
        operation.__doc__ = op.summary + ("\n\n" + op.doc.strip() if op.doc else "")
        operation.__signature__ = build_operator_signature(op)
        return operation

    @staticmethod
    def _late(alias: str) -> Callable[..., Any]:
        def operation(*args: Any, **kwargs: Any) -> Any:
            capture = _ACTIVE.get()
            if capture is None:
                raise HNDLError("E_CAPTURE", "Symbolic operations require an active authoring capture")
            lineno = sys._getframe(1).f_lineno
            if alias == "moe" and args and callable(args[0]) and not isinstance(args[0], Symbol):
                return OperatorNamespace._dispatch_moe_callable(capture, args, kwargs, lineno)
            op = capture.registry.get(alias)
            return capture.emit(op, args, kwargs, source={"line": lineno})

        operation.__name__ = alias
        capture = _ACTIVE.get()
        reg = Registry.builtins() if capture is None else capture.registry
        try:
            op = reg.get(alias)
            operation.__doc__ = op.summary + ("\n\n" + op.doc.strip() if op.doc else "")
            operation.__signature__ = build_operator_signature(op)
        except Exception:
            pass
        return operation


ops: OperatorNamespace = OperatorNamespace()


def capture_callable(
    fn: Callable[..., Any],
    *,
    input_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
    output_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
    dtype: str = "float32",
    registry: Registry | None = None,
    limits: Mapping[str, int] | None = None,
    input_dtype: str | Mapping[str, str] | None = None,
) -> Graph:
    """Invoke trusted Python exactly once and return its finite author graph."""
    if not callable(fn):
        raise TypeError("resolve_callable requires a callable, not source text")
    with Capture(input_shape=input_shape, output_shape=output_shape, dtype=dtype,
                 registry=registry, limits=limits, input_dtype=input_dtype) as capture:
        # A plain contract keeps the single positional symbol; named contracts
        # hand every input to its own keyword parameter.
        result = fn(**capture.inputs) if capture.named_inputs else fn(capture.input)
        if capture.named_outputs:
            return capture.finish(result)
        return capture.finish(_DEFAULT if result is None else result)


def resolve_callable(
    fn: Callable[..., Any],
    *,
    input_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
    output_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
    dtype: str = "float32",
    registry: Registry | None = None,
    limits: Mapping[str, int] | None = None,
    input_dtype: str | Mapping[str, str] | None = None,
) -> ResolvedPlan:
    from .resolver import resolve_graph

    registry = Registry.builtins() if registry is None else registry
    graph = capture_callable(fn, input_shape=input_shape, output_shape=output_shape,
                             dtype=dtype, registry=registry, limits=limits, input_dtype=input_dtype)
    return resolve_graph(graph, registry=registry, limits=limits)
