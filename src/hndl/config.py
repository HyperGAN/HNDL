"""Declarative configuration loading without Python execution.

:mod:`hndl._parser` validates the source's AST in process and turns it into
statement records; this module interprets those records against a capture.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import os
from typing import TYPE_CHECKING

from .capture import Capture, Symbol, _DEFAULT, _NODE_ID, _error, scope
from .errors import HNDLError
from .registry import Registry
from .settings import initializer
from ._parser import MAX_DEPTH, MAX_LOOP_DEPTH, MAX_SOURCE_BYTES, fold_scalar, parse as _parse

if TYPE_CHECKING:
    from .types import Graph, ResolvedPlan


class _Interpreter:
    """Evaluate validated statement records into one capture.

    Statements run in order against a local namespace in which every declared
    external input is prebound as a tensor variable. Each statement kind has
    one handler in ``STATEMENTS``; a nested body runs through :meth:`run`.

    A loop runs its body once per iteration, so it emits exactly the nodes the
    same statements written out by hand would. Inside a loop, every source
    location gains the ``iterations`` it ran in, and an explicit ``name=``
    gains the iteration indices as a suffix.
    """

    def __init__(self, capture):
        self.capture = capture
        self.locals = dict(capture.inputs)
        self.constants = {}
        self.macros = {}
        self.macro_call_counts = {}
        self.macro_stack = []
        self.macro_explicit_stack = []
        self.macro_body_counts = []
        self.scoped_loop_depth = 0
        # One [index, count] per enclosing loop, outermost first.
        self.iterations = []
        # Loop-suffixed node IDs, for a duplicate-name message that explains them.
        self.suffixed = {}
        # Explicit node names passed outside loops.
        self.explicit_names = set()

    def run(self, statements):
        for statement in statements:
            self.STATEMENTS[statement["kind"]](self, statement)

    def expr_statement(self, statement):
        self.evaluate(statement["value"])

    def assign_statement(self, statement):
        value = self.evaluate(statement["value"])
        names = statement["targets"]
        if statement["unpack"]:
            if type(value) is not tuple or len(names) != len(value) or not all(isinstance(item, Symbol) for item in value):
                raise _error("E_OUTPUT_ARITY", "Tuple unpacking must match the declared tensor outputs",
                             self.where(statement["source"]))
            for name, val in zip(names, value):
                if name != "_":
                    self.locals[name] = val
                    if isinstance(val, Symbol) and val.ref.startswith("node:"):
                        nid = val.ref[5:].split("/", 1)[0]
                        node_idx = next((i for i, n in enumerate(self.capture.nodes) if n.id == nid), None)
                        if node_idx is not None and "binding" not in self.capture.nodes[node_idx].source:
                            self.capture.nodes[node_idx] = replace(self.capture.nodes[node_idx],
                                source={**self.capture.nodes[node_idx].source, "binding": name})
        else:
            if names[0] != "_":
                self.locals[names[0]] = value
                if isinstance(value, Symbol) and value.ref.startswith("node:"):
                    nid = value.ref[5:].split("/", 1)[0]
                    node_idx = next((i for i, n in enumerate(self.capture.nodes) if n.id == nid), None)
                    if node_idx is not None and "binding" not in self.capture.nodes[node_idx].source:
                        self.capture.nodes[node_idx] = replace(self.capture.nodes[node_idx],
                            source={**self.capture.nodes[node_idx].source, "binding": names[0]})

    def constant_def_statement(self, statement):
        name = statement["name"]
        if name in self.constants:
            raise _error("E_BINDING", f"Constant '{name}' cannot be rebound", self.where(statement["source"]))
        val = statement["value"]
        value = val["value"] if "value" in val else self.evaluate(val)
        self.constants[name] = value

    def macro_def_statement(self, statement):
        name = statement["name"]
        if name in self.macros:
            raise _error("E_NAME", f"Duplicate macro name {name!r}", self.where(statement["source"]))
        self.macros[name] = statement

    def for_statement(self, statement):
        capture = self.capture
        count = statement["count"]
        if statement["count_name"] is not None:
            count = self.locals.get(statement["count_name"])
            if type(count) is not int or count <= 0:
                raise _error("E_ARGUMENT", "range() requires a positive integer", self.where(statement["source"]))
        if len(self.iterations) >= MAX_LOOP_DEPTH:
            raise _error("E_RESOURCE", "Expanded loops exceed the loop depth limit", self.where(statement["source"]))
        body = statement["body_nodes"]
        items = statement["items"]
        if len(capture.nodes) + count * body > capture.max_nodes:
            prefix = f"range({_amount(count)})" if items is None else f"tuple loop of {count} items"
            raise _error("E_RESOURCE", f"{prefix} repeats a body of {_amount(body)} node"
                         f"{'' if body == 1 else 's'}; unrolled, the graph would exceed max_nodes "
                         f"({capture.max_nodes})", self.where(statement["source"]))
        level = [0, count]
        self.iterations.append(level)
        targets = statement["targets"]
        saved = {key: self.locals[key] for key in targets if key in self.locals}
        try:
            for index in range(count):
                level[0] = index
                if items is not None:
                    self.locals.update(zip(targets, items[index]))
                self.run(statement["body"])
        finally:
            for key in targets:
                self.locals.pop(key, None)
            self.locals.update(saved)
            self.iterations.pop()

    STATEMENTS = {
        "expr": expr_statement,
        "assign": assign_statement,
        "for": for_statement,
        "constant_def": constant_def_statement,
        "macro_def": macro_def_statement,
    }

    def where(self, source):
        """``source`` plus the loop iterations it is running in, if any."""
        if self.macro_stack:
            source = {**source, "macros": list(self.macro_stack)}
        if self.iterations:
            source = {**source, "iterations": [list(level) for level in self.iterations]}
        return source

    def node_name(self, name, source):
        """Append the iteration suffix to an explicit name inside a loop.

        The suffix is each enclosing loop's index, outermost first, joined by
        underscores: ``block3`` in one loop, ``block1_3`` in two.
        """
        if type(name) is not str:
            return name
        iterations = self.iterations[self.scoped_loop_depth:]
        if self.macro_stack:
            # Capture checks the fully qualified ID after applying its scope.
            if not iterations:
                return name
            suffix = "_".join(str(index) for index, _ in iterations)
            return name + ("_" if name[-1:].isdigit() else "") + suffix
        earlier = self.suffixed.get(name)
        if not self.iterations:
            if earlier is not None:
                raise _error("E_NAME", f"Duplicate node name {name!r}: an earlier loop already gave that name to "
                                       f"name={earlier[0]!r} with iteration suffix {earlier[1]!r}", source)
            self.explicit_names.add(name)
            return name
        suffix = "_".join(str(index) for index, _ in self.iterations)
        separator = "_" if (name and name[-1].isdigit()) else ""
        node_id = f"{name}{separator}{suffix}"
        if node_id in self.capture._ids:
            earlier = self.suffixed.get(node_id)
            if earlier is not None:
                owner = f"name={earlier[0]!r} with iteration suffix {earlier[1]!r}"
            elif node_id in self.explicit_names:
                owner = f"an explicit name={node_id!r}"
            else:
                owner = f"an auto-generated ID {node_id!r}"
            raise _error("E_NAME", f"Duplicate node name {node_id!r}: name={name!r} in a loop gets the iteration "
                                   f"suffix {suffix!r}, but an earlier node already has that ID ({owner})", source)
        self.suffixed[node_id] = (name, suffix)
        return node_id

    def evaluate(self, expression):
        kind = expression["kind"]
        if kind == "constant":
            return expression.get("value", self.constants.get(expression["id"]))
        if kind == "name":
            name = expression["id"]
            if name in self.locals:
                return self.locals[name]
            if name in self.constants:
                return self.constants[name]
            import difflib
            candidates = list(self.locals.keys()) + list(self.constants.keys())
            matches = difflib.get_close_matches(name, candidates, n=1)
            suggestion = f". Did you mean {matches[0]!r}?" if matches else ""
            raise _error("E_NAME", f"Undefined tensor variable {name!r}{suggestion}", self.where(expression["source"]))
        if kind == "arithmetic":
            left = self.evaluate(expression["left"])
            right = self.evaluate(expression["right"])
            try:
                return fold_scalar(expression["operation"], left, right)
            except HNDLError as exc:
                raise _error(exc.code, exc.message, self.where(expression["source"])) from None
        if kind == "literal":
            return expression["value"]
        if kind in ("tuple", "list", "tensor_tuple"):
            values = [self.evaluate(item) for item in expression["items"]]
            if kind == "tensor_tuple" and not all(isinstance(item, Symbol) for item in values):
                raise _error("E_OUTPUT_ARITY", "A tensor tuple must contain only tensor symbols",
                             self.where(expression["source"]))
            return values if kind == "list" else tuple(values)
        if kind == "dict":
            return {key: self.evaluate(value) for key, value in expression["items"]}
        if kind == "tensor_dict":
            result = {}
            for key, value in expression["items"]:
                item = self.evaluate(value)
                if not isinstance(item, Symbol):
                    raise _error("E_OUTPUT_ARITY", f"Tensor dictionary entry {key!r} must be a tensor symbol",
                                 self.where(expression["source"]))
                result[key] = item
            return result
        if kind == "loop_call":
            macro_name = expression["macro"]
            macro = self.macros[macro_name]
            state_val = self.evaluate(expression["state"])
            kwargs = {name: self.evaluate(value) for name, value in expression["kwargs"]}
            source = self.where(expression["source"])
            if "steps" not in kwargs:
                raise _error("E_ARGUMENT", "loop() requires steps (positive integer)", source)
            raw_local_name = kwargs["name"] if "name" in kwargs and isinstance(kwargs["name"], str) else None
            if "name" in kwargs:
                kwargs["name"] = self.node_name(kwargs["name"], source)
            if self.macro_stack:
                body_index = self.macro_body_counts[-1]
                self.macro_body_counts[-1] = body_index + 1
                source = {
                    **source,
                    "explicit_name": (raw_local_name is not None) and all(self.macro_explicit_stack),
                    "local_name": raw_local_name,
                    "macro_body_index": body_index,
                }

            def _build_loop_body(body_capture, state_ports, const_ports):
                child = _Interpreter(body_capture)
                child.macros = dict(self.macros)
                child.constants = dict(self.constants)
                params = macro["params"]
                param_set = set(params)
                missing_in_macro = [p for p in body_capture.inputs if p not in param_set]
                if missing_in_macro:
                    raise _error(
                        "E_ARGUMENT",
                        f"Loop macro {macro_name!r} does not declare parameter(s): {', '.join(missing_in_macro)}",
                        source,
                    )
                for p in params:
                    if p not in body_capture.inputs:
                        if p in macro["defaults"]:
                            child.locals[p] = child.evaluate(macro["defaults"][p])
                        else:
                            raise _error(
                                "E_ARGUMENT",
                                f"Loop macro {macro_name!r} has unbound parameter {p!r}",
                                source,
                            )
                for stmt in macro["body"]:
                    if stmt["kind"] == "return":
                        return child.evaluate(stmt["value"]) if stmt["value"] else body_capture.current
                    child.STATEMENTS[stmt["kind"]](child, stmt)
                return body_capture.current

            return self.capture.emit_loop(
                None,
                state_val,
                source=source,
                _body_builder=_build_loop_body,
                _body_params=macro["params"],
                **kwargs,
            )
        if kind == "moe_block_call":
            macro_name = expression["macro"]
            macro = self.macros[macro_name]
            args = [self.evaluate(item) for item in expression["args"]]
            kwargs = {name: self.evaluate(value) for name, value in expression["kwargs"]}
            source = self.where(expression["source"])
            x_val = _DEFAULT
            if args and isinstance(args[0], Symbol):
                x_val = args.pop(0)
            if "x" in kwargs:
                if x_val is not _DEFAULT:
                    raise _error("E_BINDING", "Duplicate input binding x", source)
                x_val = kwargs.pop("x")
            if len(args) >= 1:
                if "experts" in kwargs:
                    raise _error("E_ARGUMENT", "moe() experts supplied positionally and by keyword", source)
                kwargs["experts"] = args.pop(0)
            if len(args) >= 1:
                if "top_k" in kwargs:
                    raise _error("E_ARGUMENT", "moe() top_k supplied positionally and by keyword", source)
                kwargs["top_k"] = args.pop(0)
            if args:
                raise _error("E_ARGUMENT", "Too many positional arguments for moe(macro, ...)", source)
            raw_local_name = kwargs["name"] if "name" in kwargs and isinstance(kwargs["name"], str) else None
            if "name" in kwargs:
                kwargs["name"] = self.node_name(kwargs["name"], source)
            if self.macro_stack:
                body_index = self.macro_body_counts[-1]
                self.macro_body_counts[-1] = body_index + 1
                source = {
                    **source,
                    "explicit_name": (raw_local_name is not None) and all(self.macro_explicit_stack),
                    "local_name": raw_local_name,
                    "macro_body_index": body_index,
                }

            def _build_moe_body(body_capture, const_ports):
                child = _Interpreter(body_capture)
                child.macros = dict(self.macros)
                child.constants = dict(self.constants)
                params = macro["params"]
                param_set = set(params)
                missing_const = [c for c in const_ports if c not in param_set]
                if missing_const:
                    raise _error(
                        "E_ARGUMENT",
                        f"MoE expert macro {macro_name!r} does not declare const parameter(s): {', '.join(missing_const)}",
                        source,
                    )
                const_set = set(const_ports)
                non_const = [p for p in params if p not in const_set]
                if non_const:
                    primary = non_const[0]
                    if primary != "x":
                        child.locals.pop("x", None)
                    child.locals[primary] = body_capture.inputs["x"]
                    for p in non_const[1:]:
                        if p in macro["defaults"]:
                            child.locals[p] = child.evaluate(macro["defaults"][p])
                        else:
                            raise _error(
                                "E_ARGUMENT",
                                f"MoE expert macro {macro_name!r} has unbound parameter {p!r}",
                                source,
                            )
                for c in const_ports:
                    child.locals[c] = body_capture.inputs[c]
                for stmt in macro["body"]:
                    if stmt["kind"] == "return":
                        return child.evaluate(stmt["value"]) if stmt["value"] else body_capture.current
                    child.STATEMENTS[stmt["kind"]](child, stmt)
                return body_capture.current

            return self.capture.emit_moe(
                None,
                x_val,
                source=source,
                _body_builder=_build_moe_body,
                **kwargs,
            )
        if kind == "route_block_call":
            macro_names = expression["macros"]
            macros = [self.macros[m] for m in macro_names]
            args = [self.evaluate(item) for item in expression["args"]]
            kwargs = {name: self.evaluate(value) for name, value in expression["kwargs"]}
            source = self.where(expression["source"])
            x_val = _DEFAULT
            route_ids_val = _DEFAULT
            if len(args) == 2:
                x_val, route_ids_val = args
                if "x" in kwargs:
                    raise _error("E_BINDING", "Duplicate input binding x", source)
                if "route_ids" in kwargs:
                    raise _error("E_BINDING", "Duplicate input binding route_ids", source)
            elif len(args) == 1:
                if "x" in kwargs:
                    raise _error("E_BINDING", "Duplicate input binding x", source)
                x_val = args[0]
                if "route_ids" in kwargs:
                    route_ids_val = kwargs.pop("route_ids")
            elif len(args) == 0:
                if "x" in kwargs:
                    x_val = kwargs.pop("x")
                if "route_ids" in kwargs:
                    route_ids_val = kwargs.pop("route_ids")
            else:
                raise _error("E_ARGUMENT", "Too many positional arguments for route(branches, x, route_ids, ...)", source)
            if route_ids_val is _DEFAULT:
                raise _error("E_ARGUMENT", "route() requires route_ids", source)
            raw_local_name = kwargs["name"] if "name" in kwargs and isinstance(kwargs["name"], str) else None
            if "name" in kwargs:
                kwargs["name"] = self.node_name(kwargs["name"], source)
            if self.macro_stack:
                body_index = self.macro_body_counts[-1]
                self.macro_body_counts[-1] = body_index + 1
                source = {
                    **source,
                    "explicit_name": (raw_local_name is not None) and all(self.macro_explicit_stack),
                    "local_name": raw_local_name,
                    "macro_body_index": body_index,
                }

            def _make_branch_builder(m_name, m_def):
                def _build_route_branch(body_capture, const_ports):
                    child = _Interpreter(body_capture)
                    child.macros = dict(self.macros)
                    child.constants = dict(self.constants)
                    params = m_def["params"]
                    param_set = set(params)
                    missing_const = [c for c in const_ports if c not in param_set]
                    if missing_const:
                        raise _error(
                            "E_ARGUMENT",
                            f"Route branch macro {m_name!r} does not declare const parameter(s): {', '.join(missing_const)}",
                            source,
                        )
                    const_set = set(const_ports)
                    non_const = [p for p in params if p not in const_set]
                    if non_const:
                        primary = non_const[0]
                        if primary != "x":
                            child.locals.pop("x", None)
                        child.locals[primary] = body_capture.inputs["x"]
                        for p in non_const[1:]:
                            if p in m_def["defaults"]:
                                child.locals[p] = child.evaluate(m_def["defaults"][p])
                            else:
                                raise _error(
                                    "E_ARGUMENT",
                                    f"Route branch macro {m_name!r} has unbound parameter {p!r}",
                                    source,
                                )
                    for c in const_ports:
                        child.locals[c] = body_capture.inputs[c]
                    for stmt in m_def["body"]:
                        if stmt["kind"] == "return":
                            return child.evaluate(stmt["value"]) if stmt["value"] else body_capture.current
                        child.STATEMENTS[stmt["kind"]](child, stmt)
                    return body_capture.current

                return _build_route_branch

            builders = tuple(_make_branch_builder(mn, md) for mn, md in zip(macro_names, macros))
            return self.capture.emit_route(
                None,
                x_val,
                route_ids_val,
                source=source,
                _branch_builders=builders,
                **kwargs,
            )
        if kind == "ttt_block_call":
            macro_name = expression["macro"]
            macro = self.macros[macro_name]
            args = [self.evaluate(item) for item in expression["args"]]
            kwargs = {name: self.evaluate(value) for name, value in expression["kwargs"]}
            source = self.where(expression["source"])
            q_val = _DEFAULT
            k_val = _DEFAULT
            v_val = _DEFAULT
            if len(args) > 3:
                raise _error("E_ARGUMENT", "Too many positional arguments for ttt_memory(memory, q, k, v, ...)", source)
            pos_names = ("q", "k", "v")
            bound_pos = {}
            for pname, pval in zip(pos_names, args):
                if pname in kwargs:
                    raise _error("E_BINDING", f"Duplicate input binding {pname}", source)
                bound_pos[pname] = pval
            q_val = bound_pos.get("q", kwargs.pop("q", _DEFAULT))
            k_val = bound_pos.get("k", kwargs.pop("k", _DEFAULT))
            v_val = bound_pos.get("v", kwargs.pop("v", _DEFAULT))
            for pname, pval in (("q", q_val), ("k", k_val), ("v", v_val)):
                if pval is _DEFAULT:
                    raise _error("E_ARGUMENT", f"ttt_memory() requires {pname}", source)
            raw_local_name = kwargs["name"] if "name" in kwargs and isinstance(kwargs["name"], str) else None
            if "name" in kwargs:
                kwargs["name"] = self.node_name(kwargs["name"], source)
            if self.macro_stack:
                body_index = self.macro_body_counts[-1]
                self.macro_body_counts[-1] = body_index + 1
                source = {
                    **source,
                    "explicit_name": (raw_local_name is not None) and all(self.macro_explicit_stack),
                    "local_name": raw_local_name,
                    "macro_body_index": body_index,
                }

            def _build_ttt_body(body_capture):
                child = _Interpreter(body_capture)
                child.macros = dict(self.macros)
                child.constants = dict(self.constants)
                params = macro["params"]
                if params:
                    primary = params[0]
                    if primary != "x":
                        child.locals.pop("x", None)
                    child.locals[primary] = body_capture.inputs["x"]
                    for p in params[1:]:
                        if p in macro["defaults"]:
                            child.locals[p] = child.evaluate(macro["defaults"][p])
                        else:
                            raise _error(
                                "E_ARGUMENT",
                                f"ttt_memory() macro {macro_name!r} has unbound parameter {p!r}",
                                source,
                            )
                for stmt in macro["body"]:
                    if stmt["kind"] == "return":
                        return child.evaluate(stmt["value"]) if stmt["value"] else body_capture.current
                    child.STATEMENTS[stmt["kind"]](child, stmt)
                return body_capture.current

            return self.capture.emit_ttt_memory(
                None,
                q_val,
                k_val,
                v_val,
                source=source,
                _body_builder=_build_ttt_body,
                **kwargs,
            )
        if kind == "flow_block_call":
            macro_name = expression["macro"]
            macro = self.macros[macro_name]
            args = [self.evaluate(item) for item in expression["args"]]
            kwargs = {name: self.evaluate(value) for name, value in expression["kwargs"]}
            source = self.where(expression["source"])
            x_val = _DEFAULT
            if len(args) == 1:
                x_val = args.pop(0)
            elif len(args) > 1:
                raise _error("E_ARGUMENT", "Too many positional arguments for affine_flow(cond_macro, x, ...)", source)
            if "x" in kwargs:
                if x_val is not _DEFAULT:
                    raise _error("E_BINDING", "Duplicate input binding x", source)
                x_val = kwargs.pop("x")
            raw_local_name = kwargs["name"] if "name" in kwargs and isinstance(kwargs["name"], str) else None
            if "name" in kwargs:
                kwargs["name"] = self.node_name(kwargs["name"], source)
            if self.macro_stack:
                body_index = self.macro_body_counts[-1]
                self.macro_body_counts[-1] = body_index + 1
                source = {
                    **source,
                    "explicit_name": (raw_local_name is not None) and all(self.macro_explicit_stack),
                    "local_name": raw_local_name,
                    "macro_body_index": body_index,
                }

            def _build_flow_body(body_capture, const_ports):
                child = _Interpreter(body_capture)
                child.macros = dict(self.macros)
                child.constants = dict(self.constants)
                params = macro["params"]
                param_set = set(params)
                missing_const = [c for c in const_ports if c not in param_set]
                if missing_const:
                    raise _error(
                        "E_ARGUMENT",
                        f"affine_flow conditioner macro {macro_name!r} does not declare const parameter(s): {', '.join(missing_const)}",
                        source,
                    )
                const_set = set(const_ports)
                non_const = [p for p in params if p not in const_set]
                if non_const:
                    primary = non_const[0]
                    if primary != "x":
                        child.locals.pop("x", None)
                    child.locals[primary] = body_capture.inputs["x"]
                    for p in non_const[1:]:
                        if p in macro["defaults"]:
                            child.locals[p] = child.evaluate(macro["defaults"][p])
                        else:
                            raise _error(
                                "E_ARGUMENT",
                                f"affine_flow conditioner macro {macro_name!r} has unbound parameter {p!r}",
                                source,
                            )
                for c in const_ports:
                    child.locals[c] = body_capture.inputs[c]
                for stmt in macro["body"]:
                    if stmt["kind"] == "return":
                        return child.evaluate(stmt["value"]) if stmt["value"] else body_capture.current
                    child.STATEMENTS[stmt["kind"]](child, stmt)
                return body_capture.current

            return self.capture.emit_affine_flow(
                None,
                x_val,
                source=source,
                _body_builder=_build_flow_body,
                **kwargs,
            )
        if kind == "grad_block_call":
            macro_name = expression["macro"]
            macro = self.macros[macro_name]
            args = [self.evaluate(item) for item in expression["args"]]
            kwargs = {name: self.evaluate(value) for name, value in expression["kwargs"]}
            source = self.where(expression["source"])
            x_val = _DEFAULT
            if len(args) == 2:
                x_val, const_pos = args
                if "const" in kwargs:
                    raise _error("E_BINDING", "Duplicate input binding const", source)
                kwargs["const"] = const_pos
            elif len(args) == 1:
                x_val = args[0]
            elif len(args) > 2:
                raise _error("E_ARGUMENT", "Too many positional arguments for input_grad(fn_macro, x, const, ...)", source)
            if "x" in kwargs:
                if x_val is not _DEFAULT:
                    raise _error("E_BINDING", "Duplicate input binding x", source)
                x_val = kwargs.pop("x")
            raw_local_name = kwargs["name"] if "name" in kwargs and isinstance(kwargs["name"], str) else None
            if "name" in kwargs:
                kwargs["name"] = self.node_name(kwargs["name"], source)
            if self.macro_stack:
                body_index = self.macro_body_counts[-1]
                self.macro_body_counts[-1] = body_index + 1
                source = {
                    **source,
                    "explicit_name": (raw_local_name is not None) and all(self.macro_explicit_stack),
                    "local_name": raw_local_name,
                    "macro_body_index": body_index,
                }

            def _build_grad_body(body_capture, const_ports, *, single_const=False):
                child = _Interpreter(body_capture)
                child.macros = dict(self.macros)
                child.constants = dict(self.constants)
                params = macro["params"]
                if single_const:
                    if len(params) < 2:
                        raise _error(
                            "E_ARGUMENT",
                            f"input_grad() macro {macro_name!r} must declare at least 2 parameters (x, const) when passed a single const tensor",
                            source,
                        )
                    child.locals.pop("x", None)
                    child.locals.pop(const_ports[0], None)
                    child.locals[params[0]] = body_capture.inputs["x"]
                    child.locals[params[1]] = body_capture.inputs[const_ports[0]]
                    for p in params[2:]:
                        if p in macro["defaults"]:
                            child.locals[p] = child.evaluate(macro["defaults"][p])
                        else:
                            raise _error(
                                "E_ARGUMENT",
                                f"input_grad() macro {macro_name!r} has unbound parameter {p!r}",
                                source,
                            )
                else:
                    param_set = set(params)
                    missing_const = [c for c in const_ports if c not in param_set]
                    if missing_const:
                        raise _error(
                            "E_ARGUMENT",
                            f"input_grad() macro {macro_name!r} does not declare const parameter(s): {', '.join(missing_const)}",
                            source,
                        )
                    const_set = set(const_ports)
                    non_const = [p for p in params if p not in const_set]
                    if non_const:
                        primary = non_const[0]
                        if primary != "x":
                            child.locals.pop("x", None)
                        child.locals[primary] = body_capture.inputs["x"]
                        for p in non_const[1:]:
                            if p in macro["defaults"]:
                                child.locals[p] = child.evaluate(macro["defaults"][p])
                            else:
                                raise _error(
                                    "E_ARGUMENT",
                                    f"input_grad() macro {macro_name!r} has unbound parameter {p!r}",
                                    source,
                                )
                    for c in const_ports:
                        child.locals[c] = body_capture.inputs[c]
                for stmt in macro["body"]:
                    if stmt["kind"] == "return":
                        return child.evaluate(stmt["value"]) if stmt["value"] else body_capture.current
                    child.STATEMENTS[stmt["kind"]](child, stmt)
                return body_capture.current

            return self.capture.emit_input_grad(
                None,
                x_val,
                source=source,
                _body_builder=_build_grad_body,
                **kwargs,
            )
        if kind == "jvp_block_call":
            macro_name = expression["macro"]
            macro = self.macros[macro_name]
            args = [self.evaluate(item) for item in expression["args"]]
            kwargs = {name: self.evaluate(value) for name, value in expression["kwargs"]}
            source = self.where(expression["source"])
            primals_val = _DEFAULT
            tangents_val = _DEFAULT
            if len(args) == 3:
                primals_val, tangents_val, const_pos = args
                if "const" in kwargs:
                    raise _error("E_BINDING", "Duplicate input binding const", source)
                kwargs["const"] = const_pos
            elif len(args) == 2:
                primals_val, tangents_val = args
            elif len(args) == 1:
                primals_val = args[0]
            elif len(args) > 3:
                raise _error(
                    "E_ARGUMENT",
                    "Too many positional arguments for jvp(fn_macro, primals, tangents, const, ...)",
                    source,
                )
            if "primals" in kwargs:
                if primals_val is not _DEFAULT:
                    raise _error("E_BINDING", "Duplicate input binding primals", source)
                primals_val = kwargs.pop("primals")
            if "tangents" in kwargs:
                if tangents_val is not _DEFAULT:
                    raise _error("E_BINDING", "Duplicate input binding tangents", source)
                tangents_val = kwargs.pop("tangents")
            if primals_val is _DEFAULT:
                raise _error("E_ARGUMENT", "jvp() requires primals (a tensor or tuple of tensors)", source)
            if tangents_val is _DEFAULT:
                raise _error("E_ARGUMENT", "jvp() requires tangents matching primals", source)
            raw_local_name = kwargs["name"] if "name" in kwargs and isinstance(kwargs["name"], str) else None
            if "name" in kwargs:
                kwargs["name"] = self.node_name(kwargs["name"], source)
            if self.macro_stack:
                body_index = self.macro_body_counts[-1]
                self.macro_body_counts[-1] = body_index + 1
                source = {
                    **source,
                    "explicit_name": (raw_local_name is not None) and all(self.macro_explicit_stack),
                    "local_name": raw_local_name,
                    "macro_body_index": body_index,
                }

            def _build_jvp_body(body_capture, primal_ports, const_ports, *, single_const=False):
                child = _Interpreter(body_capture)
                child.macros = dict(self.macros)
                child.constants = dict(self.constants)
                params = macro["params"]
                num_p = len(primal_ports)
                for p_port in (*primal_ports, *const_ports):
                    child.locals.pop(p_port, None)
                if single_const:
                    if len(params) < num_p + 1:
                        raise _error(
                            "E_ARGUMENT",
                            f"jvp() macro {macro_name!r} must declare at least {num_p + 1} parameters "
                            f"({num_p} primal(s) + const) when passed a single const tensor",
                            source,
                        )
                    for idx, p_port in enumerate(primal_ports):
                        child.locals[params[idx]] = body_capture.inputs[p_port]
                    child.locals[params[num_p]] = body_capture.inputs[const_ports[0]]
                    for p in params[num_p + 1 :]:
                        if p in macro["defaults"]:
                            child.locals[p] = child.evaluate(macro["defaults"][p])
                        else:
                            raise _error(
                                "E_ARGUMENT",
                                f"jvp() macro {macro_name!r} has unbound parameter {p!r}",
                                source,
                            )
                else:
                    param_set = set(params)
                    missing_const = [c for c in const_ports if c not in param_set]
                    if missing_const:
                        raise _error(
                            "E_ARGUMENT",
                            f"jvp() macro {macro_name!r} does not declare const parameter(s): {', '.join(missing_const)}",
                            source,
                        )
                    const_set = set(const_ports)
                    non_const = [p for p in params if p not in const_set]
                    if len(non_const) < num_p:
                        raise _error(
                            "E_ARGUMENT",
                            f"jvp() macro {macro_name!r} must declare at least {num_p} non-const primal parameter(s)",
                            source,
                        )
                    for idx, p_port in enumerate(primal_ports):
                        child.locals[non_const[idx]] = body_capture.inputs[p_port]
                    for p in non_const[num_p:]:
                        if p in macro["defaults"]:
                            child.locals[p] = child.evaluate(macro["defaults"][p])
                        else:
                            raise _error(
                                "E_ARGUMENT",
                                f"jvp() macro {macro_name!r} has unbound parameter {p!r}",
                                source,
                            )
                    for c in const_ports:
                        child.locals[c] = body_capture.inputs[c]
                for stmt in macro["body"]:
                    if stmt["kind"] == "return":
                        return child.evaluate(stmt["value"]) if stmt["value"] else body_capture.current
                    child.STATEMENTS[stmt["kind"]](child, stmt)
                return body_capture.current

            return self.capture.emit_jvp(
                None,
                primals_val,
                tangents_val,
                source=source,
                _body_builder=_build_jvp_body,
                **kwargs,
            )
        if kind == "init_call":
            # A scheme record is plain data: no registry lookup, no emitted node.
            arguments = {name: self.evaluate(value) for name, value in expression["kwargs"]}
            try:
                return initializer(expression["name"], arguments)
            except HNDLError as exc:
                raise _error(exc.code, exc.message, self.where(expression["source"])) from None
        if kind == "macro_call":
            macro_name = expression["name"]
            macro = self.macros[macro_name]
            call_idx = self.macro_call_counts.get(macro_name, 0)
            self.macro_call_counts[macro_name] = call_idx + 1
            scope_prefix = f"{macro_name}_{call_idx}"

            args = tuple(self.evaluate(item) for item in expression["args"])
            kwargs = {name: self.evaluate(value) for name, value in expression["kwargs"]}
            source = self.where(expression["source"])
            if len(self.macro_stack) >= MAX_DEPTH:
                raise _error("E_RESOURCE", "Macro expansion exceeds nesting limit", source)
            if len(self.capture.nodes) + macro["nodes"] > self.capture.max_nodes:
                raise _error("E_RESOURCE", f"Macro {macro_name} expansion exceeds max_nodes", source)
            depth = self.scoped_loop_depth
            macro_explicit = "name" in kwargs
            if macro_explicit:
                scope_prefix = kwargs.pop("name")
                if type(scope_prefix) is not str or not _NODE_ID.fullmatch(scope_prefix):
                    raise _error("E_NAME", "Macro name= must match [a-z][a-z0-9_]*", source)
                for index, _ in self.iterations[depth:]:
                    scope_prefix += f"_{index}"
                depth = len(self.iterations)
            params = macro["params"]
            if len(args) > len(params):
                raise _error("E_ARGUMENT", f"Macro {macro_name} accepts at most {len(params)} positional arguments, got {len(args)}", source)
            frame = dict(zip(params, args))
            for k, v in kwargs.items():
                if k in frame:
                    raise _error("E_ARGUMENT", f"Macro {macro_name} parameter {k!r} bound twice", source)
                if k not in params:
                    raise _error("E_ARGUMENT", f"Macro {macro_name} has no parameter {k!r}", source)
                frame[k] = v
            for param, value in macro["defaults"].items():
                if param not in frame:
                    frame[param] = self.evaluate(value)
            missing = [p for p in params if p not in frame]
            if missing:
                raise _error("E_ARGUMENT", f"Macro {macro_name} missing required argument(s): {', '.join(missing)}", source)

            saved_locals, saved_constants = self.locals, self.constants
            self.constants = saved_constants.copy()
            self.locals = {**self.locals, **frame}
            saved_depth = self.scoped_loop_depth
            self.scoped_loop_depth = depth
            self.macro_stack.append({"macro": macro_name, "scope": scope_prefix, **expression["source"]})
            self.macro_explicit_stack.append(macro_explicit)
            self.macro_body_counts.append(0)
            try:
                with scope(scope_prefix):
                    for stmt in macro["body"]:
                        if stmt["kind"] == "return":
                            return self.evaluate(stmt["value"]) if stmt["value"] else self.capture.current
                        self.STATEMENTS[stmt["kind"]](self, stmt)
                    return self.capture.current
            finally:
                self.locals, self.constants = saved_locals, saved_constants
                self.scoped_loop_depth = saved_depth
                self.macro_stack.pop()
                self.macro_explicit_stack.pop()
                self.macro_body_counts.pop()
        # All nested arguments run in Python order before current is bound.
        op = self.capture.registry.get(expression["alias"])
        args = tuple(self.evaluate(item) for item in expression["args"])
        kwargs = {name: self.evaluate(value) for name, value in expression["kwargs"]}
        source = self.where(expression["source"])
        raw_local_name = kwargs["name"] if "name" in kwargs and isinstance(kwargs["name"], str) else None
        if "name" in kwargs:
            kwargs["name"] = self.node_name(kwargs["name"], source)
        if self.macro_stack:
            body_index = self.macro_body_counts[-1]
            self.macro_body_counts[-1] = body_index + 1
            source = {
                **source,
                "explicit_name": (raw_local_name is not None) and all(self.macro_explicit_stack),
                "local_name": raw_local_name,
                "macro_body_index": body_index,
            }
        return self.capture.emit(op, args, kwargs, source=source)


def _amount(count):
    # A multiplied-out count can have thousands of digits; say so instead.
    return str(count) if count < 10**15 else "more than 10**15"


def _interpret(program, capture):
    interpreter = _Interpreter(capture)
    interpreter.run(program["statements"])
    locals_ = interpreter.locals
    if capture.named_outputs:
        # Named outputs are selected by binding each declared name as a local.
        selected = {name: locals_[name] for name in capture.output_contracts
                    if name in locals_}
        if "out" in capture.output_contracts and "out" not in selected and capture.current is not None:
            selected["out"] = capture.current
        return capture.finish(selected)
    return capture.finish(locals_.get("out", _DEFAULT))


def capture_config(
    source: str,
    *,
    input_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
    output_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
    dtype: str = "float32",
    registry: Registry | None = None,
    limits: Mapping[str, int] | None = None,
    input_dtype: str | Mapping[str, str] | None = None,
) -> Graph:
    registry = Registry.builtins() if registry is None else registry
    program = _parse(source, registry.aliases)
    with Capture(input_shape=input_shape, output_shape=output_shape, dtype=dtype,
                 registry=registry, frontend="python_config@1", limits=limits, input_dtype=input_dtype) as capture:
        return _interpret(program, capture)


def resolve(
    source: str,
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
    graph = capture_config(source, input_shape=input_shape, output_shape=output_shape,
                           dtype=dtype, registry=registry, limits=limits, input_dtype=input_dtype)
    return resolve_graph(graph, registry=registry, limits=limits)


def resolve_file(
    path: str | os.PathLike[str],
    *,
    input_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
    output_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]],
    dtype: str = "float32",
    registry: Registry | None = None,
    limits: Mapping[str, int] | None = None,
    input_dtype: str | Mapping[str, str] | None = None,
) -> ResolvedPlan:
    with open(path, "rb") as source_file:
        raw = source_file.read(MAX_SOURCE_BYTES + 1)
    if len(raw) > MAX_SOURCE_BYTES:
        raise HNDLError("E_RESOURCE", "Configuration file exceeds byte limit")
    try:
        source = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HNDLError("E_SYNTAX", "Configuration file is not valid UTF-8") from None
    return resolve(source, input_shape=input_shape, output_shape=output_shape,
                   dtype=dtype, registry=registry, limits=limits, input_dtype=input_dtype)
