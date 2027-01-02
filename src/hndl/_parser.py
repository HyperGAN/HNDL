"""Validate declarative config source into plain statement records.

Source is parsed with :func:`ast.parse` and is never compiled or executed. The
whole tree is checked against an allowlist before anything is looked up in a
registry: statements are expression calls and assignments, calls name a
registered operator alias directly, and arguments are literals, tensor names
or nested calls. Bounded loops and non-recursive macros expand into operator calls.
Allowlisted arithmetic folds scalar configuration values before capture.

Each accepted statement becomes a small record (``{"kind": "expr" | "assign" |
"for", ...}``) that :mod:`hndl.config` interprets. A new statement type is one handler
in ``Validator.STATEMENTS`` here and one in ``config._Interpreter.STATEMENTS``.
"""

from __future__ import annotations

import ast
import io
import keyword
import math
import operator
import textwrap
import tokenize
import warnings

from .errors import HNDLError
from .operator import MAX_INTEGER_ARGUMENT
from .settings import SCHEME_NAMES


MAX_SOURCE_BYTES = 65_536
# Parsing happens in the caller's thread. On CPython 3.11-3.13, ``ast.parse``
# of a few thousand chained operators (``-------1``, ``relu()()()...``,
# ``lambda: lambda: ...``) exhausts a small thread stack, 512 KiB for example,
# and the process dies with SIGSEGV instead of raising. Every level of AST
# nesting costs a bracket or an operator/keyword token, so ``_screen`` bounds
# both on the token stream, which the tokenizer produces iteratively, before
# ``ast.parse`` sees the source. Valid configs contain no counted token and
# rarely nest brackets past five. Within these bounds, every adversarial
# source tried at the size cap parses or fails with HNDLError in a 256 KiB
# thread on 3.11-3.14 (tests/test_config.py keeps a set of them).
MAX_DEPTH = 50
MAX_OPERATORS = 32
# Loops nest one indentation level each; the tokenizer caps indentation at 100
# levels, well past anything a network needs.
MAX_LOOP_DEPTH = 8
# The recursive validator's own backstop, in AST levels.
MAX_AST_DEPTH = 3 * MAX_DEPTH

_OPENERS, _CLOSERS = "([{", ")]}"
_SEPARATORS = frozenset({",", ";", "=", ":"})
# Keywords the grammar accepts. ``for`` and ``in`` open a loop, which nests by
# indentation rather than by AST expression depth; ``_screen`` bounds it.
_ACCEPTED_KEYWORDS = frozenset({"True", "False", "None", "for", "in", "def", "return"})
# The loop placeholder, iterator and structured loop construct: never values, never operator aliases.
LOOP_TARGET, LOOP_ITERATOR, LOOP_CONSTRUCT = "_", "range", "loop"
MOE_CONSTRUCT = "moe"
ROUTE_CONSTRUCT = "route"
TTT_CONSTRUCT = "ttt_memory"
AFFINE_FLOW_CONSTRUCT = "affine_flow"
INPUT_GRAD_CONSTRUCT = "input_grad"
JVP_CONSTRUCT = "jvp"
_LOOP_KWARGS = frozenset({
    "state", "const", "steps", "step_input", "step_dtype",
    "backprop_steps", "halt_port", "halt_mode", "halt_threshold",
    "kv_mode", "name",
})
_MOE_BLOCK_KWARGS = frozenset({
    "x", "const", "experts", "top_k", "granularity", "scoring",
    "routed_scaling_factor", "router_bias", "name", "init", "trainable", "tie",
})
_ROUTE_BLOCK_KWARGS = frozenset({
    "x", "route_ids", "const", "granularity", "name", "init", "trainable", "tie",
})
_TTT_BLOCK_KWARGS = frozenset({
    "q", "k", "v", "lr", "decay", "momentum",
    "chunk_size", "loss", "huber_delta", "grad_clip",
    "default_lr", "default_decay", "default_momentum",
    "name", "init", "trainable", "tie",
})
_FLOW_BLOCK_KWARGS = frozenset({
    "x", "const", "reverse", "scale_clamp", "name", "init", "trainable", "tie",
})
_GRAD_BLOCK_KWARGS = frozenset({
    "x", "const", "create_graph", "name", "init", "trainable", "tie",
})
_JVP_BLOCK_KWARGS = frozenset({
    "primals", "tangents", "const", "stop_tangent_grad", "name", "init", "trainable", "tie",
})
_LOOP_FORM = "`for _ in range(N):`"
_ESCAPE_HATCH = "use network_from_callable (native Python) for index-dependent logic"
_OPERANDS = (tokenize.NAME, tokenize.NUMBER, tokenize.STRING)
_LAYOUT = (tokenize.NL, tokenize.COMMENT)


_ARITHMETIC = {"Add": operator.add, "Sub": operator.sub, "Mult": operator.mul,
               "FloorDiv": operator.floordiv, "Div": operator.truediv}


def fold_scalar(operation, left, right):
    for value in (left, right):
        if type(value) not in (int, float):
            raise HNDLError("E_ARGUMENT", "Arithmetic operands must be scalar integers or floats")
        if type(value) is int and abs(value) > MAX_INTEGER_ARGUMENT:
            raise HNDLError("E_RESOURCE", "Integer arithmetic operand exceeds the integer limit")
    try:
        result = _ARITHMETIC[operation](left, right)
    except ZeroDivisionError:
        raise HNDLError("E_ARGUMENT", "Division by zero in scalar arithmetic") from None
    if type(result) is int and abs(result) > MAX_INTEGER_ARGUMENT:
        raise HNDLError("E_RESOURCE", "Integer arithmetic result exceeds the integer limit")
    if type(result) is float and not math.isfinite(result):
        raise HNDLError("E_ARGUMENT", "Scalar arithmetic result must be finite")
    return result


def _valid_name(name):
    return isinstance(name, str) and name.isidentifier() and not name.startswith("__")


def _source_text(source):
    if type(source) is not str:
        raise TypeError("Declarative source must be a string; use resolve_callable or resolve_file explicitly")
    try:
        encoded = source.encode("utf-8")
    except UnicodeEncodeError:
        raise HNDLError("E_SYNTAX", "Source must be valid UTF-8 text") from None
    if len(encoded) > MAX_SOURCE_BYTES:
        raise HNDLError("E_RESOURCE", f"Source exceeds {MAX_SOURCE_BYTES} UTF-8 bytes")
    return source.replace("\r\n", "\n").replace("\r", "\n")


def _counts(token, previous, following):
    """Whether ``token`` adds a level of nesting that is not a bracket."""
    if token.type == tokenize.NAME:
        return keyword.iskeyword(token.string) and token.string not in _ACCEPTED_KEYWORDS
    if token.type != tokenize.OP or token.string in _CLOSERS or token.string in _SEPARATORS:
        return False
    after_operand = previous is not None and (previous.type in _OPERANDS or previous.string in _CLOSERS)
    if token.string in _OPENERS:
        # A call on a name is the grammar's own; a bracket right after a
        # literal or a closing bracket calls or subscripts a result, and a
        # chain of those nests one level each.
        return previous is not None and (previous.type in (tokenize.NUMBER, tokenize.STRING)
                                         or previous.string in _CLOSERS)
    if token.string in "+-" and following is not None and following.type == tokenize.NUMBER:
        # A sign on a number is part of the literal, unless it follows an
        # operand (binary) or another operator (a chain of signs).
        return after_operand or (previous is not None and previous.type == tokenize.OP
                                 and previous.string not in _OPENERS and previous.string not in _SEPARATORS)
    return True


def _screen(source, offsets):
    """Bound bracket depth, loop depth and operator/keyword count before ``ast.parse``.

    A tokenizer error ends the screen early: ``ast.parse`` stops at the same
    token and reports it, so the unscreened rest is never parsed.
    """
    def fail(code, message, token):
        line, column = token.start
        offset = offsets[line - 1] if 1 <= line <= len(offsets) else 0
        raise HNDLError(code, message, line=line, column=column + 1 + offset)

    fstring_start = getattr(tokenize, "FSTRING_START", None)
    depth = operators = indent = 0
    previous = None
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    try:
        following = next(tokens, None)
        while following is not None:
            token, following = following, next(tokens, None)
            if (fstring_start is not None and token.type == fstring_start) or (
                token.type == tokenize.STRING and "f" in token.string.split("'", 1)[0].split('"', 1)[0].lower()
            ):
                fail("E_SYNTAX", "f-strings are not permitted in declarative configurations", token)
            if _counts(token, previous, following):
                operators += 1
                if operators > MAX_OPERATORS:
                    fail("E_SYNTAX", f"Source uses more than {MAX_OPERATORS} Python operators or keywords", token)
            if token.type == tokenize.OP and token.string in _OPENERS:
                depth += 1
                if depth > MAX_DEPTH:
                    fail("E_RESOURCE", f"Source nests brackets more than {MAX_DEPTH} levels deep", token)
            elif token.type == tokenize.OP and token.string in _CLOSERS:
                depth = max(0, depth - 1)
            elif token.type == tokenize.INDENT:
                # Only a loop body indents in an accepted config.
                indent += 1
                if indent > MAX_LOOP_DEPTH:
                    fail("E_RESOURCE", f"Source nests loops more than {MAX_LOOP_DEPTH} levels deep", token)
            elif token.type == tokenize.DEDENT:
                indent = max(0, indent - 1)
            if token.type in (tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
                previous = None
            elif token.type not in _LAYOUT:
                previous = token
    except HNDLError:  # a ValueError, like the tokenizer's null-byte error
        raise
    except (tokenize.TokenError, SyntaxError, ValueError):  # SyntaxError covers IndentationError
        return


class Validator:
    """Translate one parsed module into statement records, or raise HNDLError."""

    def __init__(self, aliases, offsets, lines):
        self.aliases = frozenset(aliases)
        self.offsets = offsets
        self.lines = lines
        self.loop_names = set()
        self.loops = 0
        self.constants = {}
        self.macros = {}
        self.in_macro = False
        self.macro_params = set()
        self.scalar_locals = set()

    @property
    def bound_values(self):
        return self.macro_params | self.loop_names | self.scalar_locals

    def location(self, node):
        # col_offset counts UTF-8 bytes of the dedented line; report characters
        # of the original line.
        line = getattr(node, "lineno", 1)
        col = getattr(node, "col_offset", 0)
        line_idx = line - 1
        if 0 <= line_idx < len(self.lines):
            line_str = self.lines[line_idx]
            offset = self.offsets[line_idx] if line_idx < len(self.offsets) else 0
            if line_str.isascii():
                return {"line": line, "column": col + 1 + offset}
            prefix = line_str.encode("utf-8")[:col].decode("utf-8", "ignore")
            return {"line": line, "column": len(prefix) + 1 + offset}
        return {"line": line, "column": col + 1}

    def _check_depth(self, node, depth):
        if depth > MAX_AST_DEPTH:
            raise HNDLError("E_RESOURCE", f"Source nests expressions more than {MAX_AST_DEPTH} levels deep",
                            line=getattr(node, "lineno", None))

    def reject(self, message, node, code="E_SYNTAX"):
        location = self.location(node)
        raise HNDLError(code, message, line=location["line"], column=location["column"])

    def _try_literal(self, node, depth=1):
        self._check_depth(node, depth)
        if isinstance(node, ast.Name) and node.id in self.constants:
            return {"kind": "literal", "value": self.constants[node.id]}
        if isinstance(node, ast.Constant):
            value = node.value
            if type(value) in (int, float, bool, str, type(None)):
                if type(value) is float and not math.isfinite(value):
                    return None
                return {"kind": "literal", "value": value}
            return None
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            if isinstance(node.operand, ast.Constant) and type(node.operand.value) in (int, float):
                return self.literal(node, depth=depth + 1)
        if isinstance(node, ast.BinOp):
            expr = self.arithmetic(node, depth)
            if expr["kind"] == "literal":
                return expr
        return None

    def arithmetic(self, node, depth):
        self._check_depth(node, depth)
        operation = type(node.op).__name__
        if operation not in _ARITHMETIC:
            self.reject("Scalar arithmetic permits only +, -, *, // and /", node)
        operands = []
        for arg in (node.left, node.right):
            if isinstance(arg, ast.BinOp):
                value = self.arithmetic(arg, depth + 1)
            elif isinstance(arg, ast.Name) and arg.id in self.bound_values:
                value = self.expression(arg, depth=depth + 1)
            else:
                value = self._try_literal(arg, depth + 1)
                if value is None or type(value["value"]) not in (int, float):
                    self.reject("Arithmetic operands must be scalar numbers, constants or bound parameters", arg)
            operands.append(value)
        left, right = operands
        if left["kind"] == right["kind"] == "literal":
            try:
                return {"kind": "literal", "value": fold_scalar(operation, left["value"], right["value"])}
            except HNDLError as exc:
                self.reject(exc.message, node, exc.code)
        return {"kind": "arithmetic", "operation": operation, "left": left, "right": right,
                "source": self.location(node)}

    # Statements -----------------------------------------------------------

    def statements(self, body, depth=1):
        return [self.statement(node, depth) for node in body]

    def statement(self, node, depth=1):
        self._check_depth(node, depth)
        handler = self.STATEMENTS.get(type(node))
        if handler is None:
            self.reject(self.REJECTED.get(type(node), "Statement is outside the declarative Python subset"), node)
        return handler(self, node, depth)

    def expr_statement(self, node, depth=1):
        if not isinstance(node.value, ast.Call):
            self.reject("Only registered calls may be expression statements", node)
        return {"kind": "expr", "value": self.expression(node.value, depth=depth + 1), "source": self.location(node)}

    def assign_statement(self, node, depth=1):
        if len(node.targets) != 1:
            self.reject("Chained assignment is not permitted", node)
        target = node.targets[0]
        unpack = isinstance(target, (ast.Tuple, ast.List))
        elements = target.elts if unpack else [target]
        if not elements or not all(isinstance(item, ast.Name) and _valid_name(item.id) for item in elements):
            self.reject("Assignment targets must be names or a flat tuple/list of names", node)
        names = [item.id for item in elements]
        non_discard = [name for name in names if name != LOOP_TARGET]
        if len(set(non_discard)) != len(non_discard):
            self.reject("Unpacking targets must be distinct", node)
        if any(name in self.aliases for name in names):
            self.reject("Registered operator aliases cannot be rebound", node, code="E_NAME")
        if LOOP_ITERATOR in names:
            self.reject(f"range cannot be rebound; it is only permitted as the loop iterator in {_LOOP_FORM}", node)
        if LOOP_CONSTRUCT in names:
            self.reject("loop cannot be rebound; it is reserved for structured recurrent loops", node)
        if ROUTE_CONSTRUCT in names:
            self.reject("route cannot be rebound; it is reserved for structured deterministic routing", node)
        if TTT_CONSTRUCT in names:
            self.reject("ttt_memory cannot be rebound; it is reserved for test-time training fast-weight memory", node)
        if AFFINE_FLOW_CONSTRUCT in names:
            self.reject("affine_flow cannot be rebound; it is reserved for structured invertible normalizing flows", node)
        if INPUT_GRAD_CONSTRUCT in names:
            self.reject("input_grad cannot be rebound; it is reserved for structured input-gradient blocks", node)
        if JVP_CONSTRUCT in names:
            self.reject("jvp cannot be rebound; it is reserved for structured forward-mode JVP blocks", node)
        matching_constants = [name for name in non_discard if name in self.constants]
        if matching_constants:
            self.reject(f"Constant '{matching_constants[0]}' cannot be rebound", node, code="E_BINDING")
        if any(name.isupper() and name in self.scalar_locals for name in non_discard):
            self.reject("A scalar constant cannot be rebound", node, code="E_BINDING")
        if not unpack and len(names) == 1:
            name = names[0]
            if name.isupper():
                lit = self._try_literal(node.value, depth=depth + 1)
                if lit is not None:
                    self.constants[name] = lit["value"]
                    return {"kind": "constant_def", "name": name, "value": lit, "source": self.location(node)}
        value = self.expression(node.value, assignment=True, depth=depth + 1)
        self.scalar_locals.difference_update(names)
        if not unpack and isinstance(node.value, ast.BinOp):
            self.scalar_locals.add(names[0])
        return {"kind": "assign", "targets": names, "unpack": unpack, "value": value, "source": self.location(node)}

    def def_statement(self, node, depth=1):
        if self.in_macro:
            self.reject("Nested macro definitions are not permitted", node)
        if self.loops:
            self.reject("Macro definitions must be at module scope", node)
        if node.decorator_list or node.returns or any(arg.annotation for arg in node.args.args):
            self.reject("Macro decorators and annotations are not permitted", node)
        name = node.name
        if not _valid_name(name):
            self.reject("Macro name must be a valid identifier", node)
        if name in self.aliases:
            self.reject("Registered operator aliases cannot be rebound", node, code="E_NAME")
        if name == LOOP_ITERATOR:
            self.reject(f"range cannot be rebound; it is only permitted as the loop iterator in {_LOOP_FORM}", node)
        if name == LOOP_CONSTRUCT:
            self.reject("loop cannot be rebound; it is reserved for structured recurrent loops", node)
        if name == ROUTE_CONSTRUCT:
            self.reject("route cannot be rebound; it is reserved for structured deterministic routing", node)
        if name == TTT_CONSTRUCT:
            self.reject("ttt_memory cannot be rebound; it is reserved for test-time training fast-weight memory", node)
        if name == AFFINE_FLOW_CONSTRUCT:
            self.reject("affine_flow cannot be rebound; it is reserved for structured invertible normalizing flows", node)
        if name == INPUT_GRAD_CONSTRUCT:
            self.reject("input_grad cannot be rebound; it is reserved for structured input-gradient blocks", node)
        if name == JVP_CONSTRUCT:
            self.reject("jvp cannot be rebound; it is reserved for structured forward-mode JVP blocks", node)
        if name == LOOP_TARGET:
            self.reject("_ cannot be used as a macro name", node)
        if name in self.constants:
            self.reject(f"Macro name {name!r} collides with defined constant", node, code="E_BINDING")
        if name in self.macros:
            self.reject(f"Duplicate macro name {name!r}", node, code="E_NAME")
        if node.args.vararg or node.args.kwarg or node.args.kwonlyargs or getattr(node.args, "posonlyargs", None):
            self.reject("Macro definitions take simple positional parameters only", node)
        params = [arg.arg for arg in node.args.args]
        for p in params:
            if not _valid_name(p):
                self.reject("Macro parameter must be a valid identifier", node)
            if p in self.aliases:
                self.reject("Registered operator aliases cannot be used as parameters", node, code="E_NAME")
            if p in (LOOP_ITERATOR, LOOP_CONSTRUCT, ROUTE_CONSTRUCT, TTT_CONSTRUCT, AFFINE_FLOW_CONSTRUCT, INPUT_GRAD_CONSTRUCT, JVP_CONSTRUCT, LOOP_TARGET, "name"):
                self.reject(f"{p} cannot be used as a macro parameter", node)
            if p in self.constants:
                self.reject(f"Macro parameter {p!r} collides with defined constant", node, code="E_BINDING")
        if len(set(params)) != len(params):
            self.reject("Macro parameters must be distinct", node)

        for n in ast.walk(node):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                if n.func.id == name:
                    self.reject(f"Recursion is forbidden; macro {name!r} cannot call itself", node)
                if (n.func.id == LOOP_CONSTRUCT and n.args
                        and isinstance(n.args[0], ast.Name) and n.args[0].id == name):
                    self.reject(f"Recursion is forbidden; macro {name!r} cannot loop over itself", node)
                if (n.func.id == MOE_CONSTRUCT and n.args
                        and isinstance(n.args[0], ast.Name) and n.args[0].id == name):
                    self.reject(f"Recursion is forbidden; macro {name!r} cannot route over itself", node)
                if (n.func.id == ROUTE_CONSTRUCT and n.args
                        and isinstance(n.args[0], (ast.Tuple, ast.List))
                        and any(isinstance(elt, ast.Name) and elt.id == name for elt in n.args[0].elts)):
                    self.reject(f"Recursion is forbidden; macro {name!r} cannot route over itself", node)
                if (n.func.id == TTT_CONSTRUCT and n.args
                        and isinstance(n.args[0], ast.Name) and n.args[0].id == name):
                    self.reject(f"Recursion is forbidden; macro {name!r} cannot wrap itself in ttt_memory", node)
                if (n.func.id == AFFINE_FLOW_CONSTRUCT and n.args
                        and isinstance(n.args[0], ast.Name) and n.args[0].id == name):
                    self.reject(f"Recursion is forbidden; macro {name!r} cannot condition an affine_flow over itself", node)
                if (n.func.id == INPUT_GRAD_CONSTRUCT and n.args
                        and isinstance(n.args[0], ast.Name) and n.args[0].id == name):
                    self.reject(f"Recursion is forbidden; macro {name!r} cannot differentiate itself via input_grad", node)
                if (n.func.id == JVP_CONSTRUCT and n.args
                        and isinstance(n.args[0], ast.Name) and n.args[0].id == name):
                    self.reject(f"Recursion is forbidden; macro {name!r} cannot differentiate itself via jvp", node)

        defaults = {}
        for param, value in zip(reversed(params), reversed(node.args.defaults)):
            if any(isinstance(n, ast.Name) and n.id not in self.constants for n in ast.walk(value)):
                self.reject("Macro defaults must be literals or defined constants", value)
            defaults[param] = self.literal(value, depth=depth + 1)
        outer_constants, outer_scalars = self.constants, self.scalar_locals
        self.constants, self.scalar_locals = self.constants.copy(), self.scalar_locals.copy()
        self.in_macro = True
        self.macro_params = set(params)
        try:
            body = self.statements(node.body, depth=depth + 1)
        finally:
            self.constants, self.scalar_locals = outer_constants, outer_scalars
            self.in_macro = False
            self.macro_params = set()

        macro_nodes = 0
        for statement in body:
            macro_nodes += _node_count(statement)
            if statement["kind"] == "return":
                break
        if not macro_nodes:
            self.reject("A macro body must call at least one operator", node)

        rec = {"kind": "macro_def", "name": name, "params": params, "defaults": defaults, "body": body,
               "nodes": macro_nodes, "source": self.location(node)}
        self.macros[name] = rec
        return rec

    def return_statement(self, node, depth=1):
        if not self.in_macro:
            self.reject("return is only permitted inside a def macro", node)
        if self.loops:
            self.reject("return must be directly in the macro body", node)
        if node.value is None:
            return {"kind": "return", "value": None, "source": self.location(node)}
        if isinstance(node.value, ast.Dict):
            return {"kind": "return", "value": self._tensor_dict(node.value, depth=depth + 1),
                    "source": self.location(node)}
        return {"kind": "return", "value": self.expression(node.value, assignment=True, depth=depth + 1),
                "source": self.location(node)}

    def for_statement(self, node, depth=1):
        """``for _ in range(N):`` or literal tuple loop ``for c in (...):``."""
        iterator = node.iter
        is_tuple = isinstance(iterator, ast.Tuple)

        targets = []
        items = None
        count_name = None
        if not is_tuple:
            if not isinstance(node.target, ast.Name) or node.target.id != LOOP_TARGET:
                self.reject(f"The loop target must be _, as in {_LOOP_FORM}", node.target)
            if not (isinstance(iterator, ast.Call) and isinstance(iterator.func, ast.Name)
                    and iterator.func.id == LOOP_ITERATOR):
                self.reject(f"Loops must iterate over range(N), as in {_LOOP_FORM}", iterator)
            if iterator.keywords or len(iterator.args) != 1:
                self.reject("range() in a loop takes exactly one argument", iterator)
            arg = iterator.args[0]
            if isinstance(arg, ast.Name) and arg.id in self.bound_values:
                count_name = arg.id
                count = 1  # Lower bound. Check the bound value before expanding the loop.
            else:
                lit = self._try_literal(arg) if isinstance(arg, (ast.Name, ast.Constant)) else None
                count = lit["value"] if lit else None
                if type(count) is not int or count <= 0:
                    self.reject("range() count must be a positive integer literal or bound integer", arg)
        else:
            unpack = isinstance(node.target, ast.Tuple)
            for target in node.target.elts if unpack else [node.target]:
                if not isinstance(target, ast.Name) or not _valid_name(target.id):
                    self.reject("Loop targets must be names or a flat tuple of names", target)
                name = target.id
                if name in self.aliases:
                    self.reject("Registered operator aliases cannot be rebound", target, code="E_NAME")
                if name == LOOP_ITERATOR:
                    self.reject("range cannot be rebound", target)
                if name == LOOP_CONSTRUCT:
                    self.reject("loop cannot be rebound", target)
                if name == ROUTE_CONSTRUCT:
                    self.reject("route cannot be rebound", target)
                if name == TTT_CONSTRUCT:
                    self.reject("ttt_memory cannot be rebound", target)
                if name == AFFINE_FLOW_CONSTRUCT:
                    self.reject("affine_flow cannot be rebound", target)
                if name == INPUT_GRAD_CONSTRUCT:
                    self.reject("input_grad cannot be rebound", target)
                if name == JVP_CONSTRUCT:
                    self.reject("jvp cannot be rebound", target)
                if name in self.constants:
                    self.reject(f"Constant '{name}' cannot be rebound", target, code="E_BINDING")
                if name != LOOP_TARGET and name in targets:
                    self.reject("Loop targets must be distinct", target)
                targets.append(name)
            items = []
            for elt in iterator.elts:
                if unpack and (not isinstance(elt, ast.Tuple) or len(elt.elts) != len(targets)):
                    self.reject("Loop tuple must match the unpacking targets", elt)
                row = []
                for item in elt.elts if unpack else [elt]:
                    lit = self._try_literal(item, depth + 1)
                    if lit is None:
                        self.reject("Loop tuple elements must be literals or defined constants", item)
                    row.append(lit["value"])
                items.append(row)
            count = len(items)

        if node.orelse:
            self.reject("for ... else is not permitted", node.orelse[0])
        if self.loops >= MAX_LOOP_DEPTH:
            self.reject(f"Source nests loops more than {MAX_LOOP_DEPTH} levels deep", node, code="E_RESOURCE")
        outer_names = self.loop_names
        self.loop_names = outer_names.union(targets)
        self.loops += 1
        try:
            body = self.statements(node.body, depth=depth + 1)
        finally:
            self.loops -= 1
            self.loop_names = outer_names
        nodes = sum(_node_count(statement) for statement in body)
        if not nodes:
            self.reject("A loop body must call at least one operator; assignments alone would repeat "
                        "without building anything", node)
        return {"kind": "for", "targets": targets, "count": count, "count_name": count_name, "items": items,
                "body_nodes": nodes,
                "body": body, "nodes": count * nodes, "source": self.location(node)}

    STATEMENTS = {
        ast.Expr: expr_statement,
        ast.Assign: assign_statement,
        ast.For: for_statement,
        ast.FunctionDef: def_statement,
        ast.Return: return_statement,
    }
    REJECTED = {
        ast.While: f"while loops are not permitted; use a bounded {_LOOP_FORM}",
        ast.AsyncFor: f"async for is not permitted; use {_LOOP_FORM}",
        ast.If: f"if statements are not permitted; configs have no conditionals, so {_ESCAPE_HATCH}",
        ast.Break: "break is not permitted; a loop always runs all of its range(N) iterations",
        ast.Continue: "continue is not permitted; a loop always runs its whole body",
    }

    # Expressions ----------------------------------------------------------

    def keywords(self, node):
        names = [keyword.arg for keyword in node.keywords]
        if None in names or len(set(names)) != len(names):
            self.reject("Keyword expansion or duplicate keywords are not permitted", node)
        return names

    def reserved(self, node):
        """Reject the loop placeholder and ``range`` outside the loop header."""
        name = node.id if isinstance(node, ast.Name) else (
            node.func.id if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) else None)
        if name == LOOP_TARGET:
            self.reject(f"_ is the loop placeholder and cannot be used as a value; loops have no usable "
                        f"loop variable, so {_ESCAPE_HATCH}", node)
        if name == LOOP_ITERATOR:
            self.reject(f"range is only permitted as the loop iterator in {_LOOP_FORM}", node)
        if isinstance(node, ast.Name) and node.id == LOOP_CONSTRUCT:
            self.reject("loop is reserved for structured recurrent loop calls loop(macro, state, ...)", node)
        if isinstance(node, ast.Name) and node.id == ROUTE_CONSTRUCT:
            self.reject("route is reserved for structured routing calls route((branch_0, ...), x, route_ids, ...)", node)
        if isinstance(node, ast.Name) and node.id == TTT_CONSTRUCT:
            self.reject("ttt_memory is reserved for fast-weight memory calls ttt_memory(mem_macro, q, k, v, ...)", node)
        if isinstance(node, ast.Name) and node.id == AFFINE_FLOW_CONSTRUCT:
            self.reject("affine_flow is reserved for structured flow calls affine_flow(cond_macro, x, ...)", node)
        if isinstance(node, ast.Name) and node.id == INPUT_GRAD_CONSTRUCT:
            self.reject("input_grad is reserved for structured input-gradient calls input_grad(fn_macro, x, ...)", node)
        if isinstance(node, ast.Name) and node.id == JVP_CONSTRUCT:
            self.reject("jvp is reserved for structured forward-mode JVP calls jvp(fn_macro, primals, tangents, ...)", node)
        comprehension = self.COMPREHENSIONS.get(type(node))
        if comprehension is not None:
            self.reject(f"{comprehension} are not permitted; use {_LOOP_FORM} to repeat statements", node)
        if isinstance(node, ast.IfExp):
            self.reject(f"Conditional expressions are not permitted; {_ESCAPE_HATCH}", node)

    COMPREHENSIONS = {ast.ListComp: "List comprehensions", ast.SetComp: "Set comprehensions",
                      ast.DictComp: "Dict comprehensions", ast.GeneratorExp: "Generator expressions"}

    def _tensor_dict(self, node, depth=1):
        self._check_depth(node, depth)
        if not isinstance(node, ast.Dict):
            self.reject("Expected a dictionary mapping port names to tensor expressions", node)
        pairs = []
        keys = set()
        for key, value in zip(node.keys, node.values):
            if not isinstance(key, ast.Constant) or type(key.value) is not str:
                self.reject("Tensor dictionaries require unique string keys", node)
            if key.value in keys:
                self.reject("Duplicate dictionary key", key)
            keys.add(key.value)
            pairs.append([key.value, self.expression(value, assignment=True, depth=depth + 1)])
        return {"kind": "tensor_dict", "items": pairs, "source": self.location(node)}

    def _loop_call(self, node, depth=1):
        self._check_depth(node, depth)
        if any(isinstance(arg, ast.Starred) for arg in node.args):
            self.reject("Star argument expansion is not permitted", node)
        kw_names = self.keywords(node)
        unknown = sorted(set(kw_names) - _LOOP_KWARGS)
        if unknown:
            self.reject(f"Unknown loop() argument(s): {', '.join(unknown)}", node, code="E_ARGUMENT")
        if len(node.args) < 1:
            self.reject("loop() requires a defined macro name as its first argument", node, code="E_ARGUMENT")
        if len(node.args) > 3:
            self.reject("loop() accepts at most 3 positional arguments (body, state, steps)", node, code="E_ARGUMENT")
        body_arg = node.args[0]
        if not isinstance(body_arg, ast.Name):
            self.reject("loop() first argument must be a defined def macro name", body_arg, code="E_SYNTAX")
        if body_arg.id not in self.macros:
            self.reject(f"loop() target macro {body_arg.id!r} is not defined", body_arg, code="E_NAME")
        kw_map = {kw.arg: kw.value for kw in node.keywords}
        if len(node.args) >= 2:
            if "state" in kw_map:
                self.reject("loop() state supplied positionally and by keyword", node, code="E_ARGUMENT")
            state_node = node.args[1]
        elif "state" in kw_map:
            state_node = kw_map["state"]
        else:
            self.reject("loop() requires an initial state tensor or dict of state tensors", node, code="E_ARGUMENT")
        if isinstance(state_node, ast.Dict):
            state_rec = self._tensor_dict(state_node, depth=depth + 1)
        else:
            state_rec = self.expression(state_node, assignment=True, depth=depth + 1)
        parsed_kwargs = []
        if len(node.args) == 3:
            if "steps" in kw_map:
                self.reject("loop() steps supplied positionally and by keyword", node, code="E_ARGUMENT")
            parsed_kwargs.append(["steps", self.literal(node.args[2], depth=depth + 1)])
        for kw in node.keywords:
            if kw.arg == "state":
                continue
            if kw.arg == "const":
                if isinstance(kw.value, ast.Constant) and kw.value.value is None:
                    parsed_kwargs.append(["const", {"kind": "literal", "value": None}])
                else:
                    parsed_kwargs.append(["const", self._tensor_dict(kw.value, depth=depth + 1)])
            else:
                parsed_kwargs.append([kw.arg, self.literal(kw.value, depth=depth + 1)])
        return {
            "kind": "loop_call",
            "macro": body_arg.id,
            "state": state_rec,
            "kwargs": parsed_kwargs,
            "source": self.location(node),
        }

    def _moe_block_call(self, node, depth=1):
        self._check_depth(node, depth)
        if any(isinstance(arg, ast.Starred) for arg in node.args):
            self.reject("Star argument expansion is not permitted", node)
        kw_names = self.keywords(node)
        unknown = sorted(set(kw_names) - _MOE_BLOCK_KWARGS)
        if unknown:
            self.reject(f"Unknown moe(macro, ...) argument(s): {', '.join(unknown)}", node, code="E_ARGUMENT")
        if len(node.args) > 4:
            self.reject(
                "moe(macro, ...) accepts at most 4 positional arguments (macro, x, experts, top_k)",
                node,
                code="E_ARGUMENT",
            )
        body_arg = node.args[0]
        parsed_args = [self.expression(arg, depth=depth + 1) for arg in node.args[1:]]
        parsed_kwargs = []
        for kw in node.keywords:
            if kw.arg == "const":
                if isinstance(kw.value, ast.Constant) and kw.value.value is None:
                    parsed_kwargs.append(["const", {"kind": "literal", "value": None}])
                else:
                    parsed_kwargs.append(["const", self._tensor_dict(kw.value, depth=depth + 1)])
            elif kw.arg == "x":
                parsed_kwargs.append(["x", self.expression(kw.value, assignment=True, depth=depth + 1)])
            elif kw.arg == "init":
                parsed_kwargs.append(["init", self.literal(kw.value, initializers=True, depth=depth + 1)])
            else:
                parsed_kwargs.append([kw.arg, self.literal(kw.value, depth=depth + 1)])
        return {
            "kind": "moe_block_call",
            "macro": body_arg.id,
            "args": parsed_args,
            "kwargs": parsed_kwargs,
            "source": self.location(node),
        }

    def _route_block_call(self, node, depth=1):
        self._check_depth(node, depth)
        if any(isinstance(arg, ast.Starred) for arg in node.args):
            self.reject("Star argument expansion is not permitted", node)
        kw_names = self.keywords(node)
        unknown = sorted(set(kw_names) - _ROUTE_BLOCK_KWARGS)
        if unknown:
            self.reject(f"Unknown route() argument(s): {', '.join(unknown)}", node, code="E_ARGUMENT")
        if len(node.args) < 1:
            self.reject("route() requires a tuple or list of defined macro names as its first argument", node, code="E_ARGUMENT")
        if len(node.args) > 3:
            self.reject(
                "route() accepts at most 3 positional arguments (branches, x, route_ids)",
                node,
                code="E_ARGUMENT",
            )
        branches_arg = node.args[0]
        if not isinstance(branches_arg, (ast.Tuple, ast.List)):
            self.reject("route() first argument must be a tuple or list of defined def macro names", branches_arg, code="E_SYNTAX")
        if not branches_arg.elts:
            self.reject("route() branches must contain at least one branch macro", branches_arg, code="E_ARGUMENT")
        branch_names = []
        for elt in branches_arg.elts:
            if not isinstance(elt, ast.Name):
                self.reject("route() branch entries must be defined def macro names", elt, code="E_SYNTAX")
            if elt.id not in self.macros or elt.id in self.bound_values:
                self.reject(f"route() target macro {elt.id!r} is not defined", elt, code="E_NAME")
            branch_names.append(elt.id)
        parsed_args = [self.expression(arg, assignment=True, depth=depth + 1) for arg in node.args[1:]]
        parsed_kwargs = []
        for kw in node.keywords:
            if kw.arg == "const":
                if isinstance(kw.value, ast.Constant) and kw.value.value is None:
                    parsed_kwargs.append(["const", {"kind": "literal", "value": None}])
                else:
                    parsed_kwargs.append(["const", self._tensor_dict(kw.value, depth=depth + 1)])
            elif kw.arg in ("x", "route_ids"):
                parsed_kwargs.append([kw.arg, self.expression(kw.value, assignment=True, depth=depth + 1)])
            elif kw.arg == "init":
                parsed_kwargs.append(["init", self.literal(kw.value, initializers=True, depth=depth + 1)])
            else:
                parsed_kwargs.append([kw.arg, self.literal(kw.value, depth=depth + 1)])
        return {
            "kind": "route_block_call",
            "macros": branch_names,
            "args": parsed_args,
            "kwargs": parsed_kwargs,
            "source": self.location(node),
        }

    def _ttt_block_call(self, node, depth=1):
        self._check_depth(node, depth)
        if any(isinstance(arg, ast.Starred) for arg in node.args):
            self.reject("Star argument expansion is not permitted", node)
        kw_names = self.keywords(node)
        unknown = sorted(set(kw_names) - _TTT_BLOCK_KWARGS)
        if unknown:
            self.reject(f"Unknown ttt_memory() argument(s): {', '.join(unknown)}", node, code="E_ARGUMENT")
        if len(node.args) < 1:
            self.reject("ttt_memory() requires a defined macro name as its first argument", node, code="E_ARGUMENT")
        if len(node.args) > 4:
            self.reject(
                "ttt_memory() accepts at most 4 positional arguments (memory, q, k, v)",
                node,
                code="E_ARGUMENT",
            )
        body_arg = node.args[0]
        if not isinstance(body_arg, ast.Name):
            self.reject("ttt_memory() first argument must be a defined def macro name", body_arg, code="E_SYNTAX")
        if body_arg.id not in self.macros or body_arg.id in self.bound_values:
            self.reject(f"ttt_memory() target macro {body_arg.id!r} is not defined", body_arg, code="E_NAME")
        parsed_args = [self.expression(arg, assignment=True, depth=depth + 1) for arg in node.args[1:]]
        parsed_kwargs = []
        for kw in node.keywords:
            if kw.arg in ("q", "k", "v"):
                parsed_kwargs.append([kw.arg, self.expression(kw.value, assignment=True, depth=depth + 1)])
            elif kw.arg in ("lr", "decay", "momentum"):
                if isinstance(kw.value, ast.Constant) and kw.value.value is None:
                    parsed_kwargs.append([kw.arg, {"kind": "literal", "value": None}])
                else:
                    parsed_kwargs.append([kw.arg, self.expression(kw.value, assignment=True, depth=depth + 1)])
            elif kw.arg == "init":
                parsed_kwargs.append(["init", self.literal(kw.value, initializers=True, depth=depth + 1)])
            else:
                parsed_kwargs.append([kw.arg, self.literal(kw.value, depth=depth + 1)])
        return {
            "kind": "ttt_block_call",
            "macro": body_arg.id,
            "args": parsed_args,
            "kwargs": parsed_kwargs,
            "source": self.location(node),
        }

    def _flow_block_call(self, node, depth=1):
        self._check_depth(node, depth)
        if any(isinstance(arg, ast.Starred) for arg in node.args):
            self.reject("Star argument expansion is not permitted", node)
        kw_names = self.keywords(node)
        unknown = sorted(set(kw_names) - _FLOW_BLOCK_KWARGS)
        if unknown:
            self.reject(f"Unknown affine_flow() argument(s): {', '.join(unknown)}", node, code="E_ARGUMENT")
        if len(node.args) < 1:
            self.reject("affine_flow() requires a defined conditioner macro name as its first argument", node, code="E_ARGUMENT")
        if len(node.args) > 2:
            self.reject(
                "affine_flow() accepts at most 2 positional arguments (cond_macro, x)",
                node,
                code="E_ARGUMENT",
            )
        body_arg = node.args[0]
        if not isinstance(body_arg, ast.Name):
            self.reject("affine_flow() first argument must be a defined def macro name", body_arg, code="E_SYNTAX")
        if body_arg.id not in self.macros or body_arg.id in self.bound_values:
            self.reject(f"affine_flow() conditioner macro {body_arg.id!r} is not defined", body_arg, code="E_NAME")
        parsed_args = [self.expression(arg, assignment=True, depth=depth + 1) for arg in node.args[1:]]
        parsed_kwargs = []
        for kw in node.keywords:
            if kw.arg == "const":
                if isinstance(kw.value, ast.Constant) and kw.value.value is None:
                    parsed_kwargs.append(["const", {"kind": "literal", "value": None}])
                else:
                    parsed_kwargs.append(["const", self._tensor_dict(kw.value, depth=depth + 1)])
            elif kw.arg == "x":
                parsed_kwargs.append(["x", self.expression(kw.value, assignment=True, depth=depth + 1)])
            elif kw.arg == "init":
                parsed_kwargs.append(["init", self.literal(kw.value, initializers=True, depth=depth + 1)])
            else:
                parsed_kwargs.append([kw.arg, self.literal(kw.value, depth=depth + 1)])
        return {
            "kind": "flow_block_call",
            "macro": body_arg.id,
            "args": parsed_args,
            "kwargs": parsed_kwargs,
            "source": self.location(node),
        }

    def _grad_block_call(self, node, depth=1):
        self._check_depth(node, depth)
        if any(isinstance(arg, ast.Starred) for arg in node.args):
            self.reject("Star argument expansion is not permitted", node)
        kw_names = self.keywords(node)
        unknown = sorted(set(kw_names) - _GRAD_BLOCK_KWARGS)
        if unknown:
            self.reject(f"Unknown input_grad() argument(s): {', '.join(unknown)}", node, code="E_ARGUMENT")
        if len(node.args) < 1:
            self.reject("input_grad() requires a defined macro name as its first argument", node, code="E_ARGUMENT")
        if len(node.args) > 3:
            self.reject(
                "input_grad() accepts at most 3 positional arguments (fn_macro, x, const)",
                node,
                code="E_ARGUMENT",
            )
        body_arg = node.args[0]
        if not isinstance(body_arg, ast.Name):
            self.reject("input_grad() first argument must be a defined def macro name", body_arg, code="E_SYNTAX")
        if body_arg.id not in self.macros or body_arg.id in self.bound_values:
            self.reject(f"input_grad() target macro {body_arg.id!r} is not defined", body_arg, code="E_NAME")
        parsed_args = []
        for idx, arg in enumerate(node.args[1:]):
            if idx == 1:
                if isinstance(arg, ast.Constant) and arg.value is None:
                    parsed_args.append({"kind": "literal", "value": None})
                elif isinstance(arg, ast.Dict):
                    parsed_args.append(self._tensor_dict(arg, depth=depth + 1))
                else:
                    parsed_args.append(self.expression(arg, assignment=True, depth=depth + 1))
            else:
                parsed_args.append(self.expression(arg, assignment=True, depth=depth + 1))
        parsed_kwargs = []
        for kw in node.keywords:
            if kw.arg == "const":
                if isinstance(kw.value, ast.Constant) and kw.value.value is None:
                    parsed_kwargs.append(["const", {"kind": "literal", "value": None}])
                elif isinstance(kw.value, ast.Dict):
                    parsed_kwargs.append(["const", self._tensor_dict(kw.value, depth=depth + 1)])
                else:
                    parsed_kwargs.append(["const", self.expression(kw.value, assignment=True, depth=depth + 1)])
            elif kw.arg == "x":
                parsed_kwargs.append(["x", self.expression(kw.value, assignment=True, depth=depth + 1)])
            elif kw.arg == "init":
                parsed_kwargs.append(["init", self.literal(kw.value, initializers=True, depth=depth + 1)])
            else:
                parsed_kwargs.append([kw.arg, self.literal(kw.value, depth=depth + 1)])
        return {
            "kind": "grad_block_call",
            "macro": body_arg.id,
            "args": parsed_args,
            "kwargs": parsed_kwargs,
            "source": self.location(node),
        }

    def _parse_jvp_tensors(self, arg, *, depth=1):
        if isinstance(arg, (ast.Tuple, ast.List)):
            if not arg.elts:
                self.reject("jvp() primals and tangents tuples must contain at least one tensor", arg, code="E_ARGUMENT")
            return {
                "kind": "tensor_tuple",
                "items": [self.expression(elt, assignment=True, depth=depth + 1) for elt in arg.elts],
                "source": self.location(arg),
            }
        return self.expression(arg, assignment=True, depth=depth + 1)

    def _jvp_block_call(self, node, depth=1):
        self._check_depth(node, depth)
        if any(isinstance(arg, ast.Starred) for arg in node.args):
            self.reject("Star argument expansion is not permitted", node)
        kw_names = self.keywords(node)
        unknown = sorted(set(kw_names) - _JVP_BLOCK_KWARGS)
        if unknown:
            self.reject(f"Unknown jvp() argument(s): {', '.join(unknown)}", node, code="E_ARGUMENT")
        if len(node.args) < 1:
            self.reject("jvp() requires a defined macro name as its first argument", node, code="E_ARGUMENT")
        if len(node.args) > 4:
            self.reject(
                "jvp() accepts at most 4 positional arguments (fn_macro, primals, tangents, const)",
                node,
                code="E_ARGUMENT",
            )
        body_arg = node.args[0]
        if not isinstance(body_arg, ast.Name):
            self.reject("jvp() first argument must be a defined def macro name", body_arg, code="E_SYNTAX")
        if body_arg.id not in self.macros or body_arg.id in self.bound_values:
            self.reject(f"jvp() target macro {body_arg.id!r} is not defined", body_arg, code="E_NAME")
        parsed_args = []
        for idx, arg in enumerate(node.args[1:]):
            if idx == 2:
                if isinstance(arg, ast.Constant) and arg.value is None:
                    parsed_args.append({"kind": "literal", "value": None})
                elif isinstance(arg, ast.Dict):
                    parsed_args.append(self._tensor_dict(arg, depth=depth + 1))
                else:
                    parsed_args.append(self.expression(arg, assignment=True, depth=depth + 1))
            else:
                parsed_args.append(self._parse_jvp_tensors(arg, depth=depth + 1))
        parsed_kwargs = []
        for kw in node.keywords:
            if kw.arg == "const":
                if isinstance(kw.value, ast.Constant) and kw.value.value is None:
                    parsed_kwargs.append(["const", {"kind": "literal", "value": None}])
                elif isinstance(kw.value, ast.Dict):
                    parsed_kwargs.append(["const", self._tensor_dict(kw.value, depth=depth + 1)])
                else:
                    parsed_kwargs.append(["const", self.expression(kw.value, assignment=True, depth=depth + 1)])
            elif kw.arg in ("primals", "tangents"):
                parsed_kwargs.append([kw.arg, self._parse_jvp_tensors(kw.value, depth=depth + 1)])
            elif kw.arg == "init":
                parsed_kwargs.append(["init", self.literal(kw.value, initializers=True, depth=depth + 1)])
            else:
                parsed_kwargs.append([kw.arg, self.literal(kw.value, depth=depth + 1)])
        return {
            "kind": "jvp_block_call",
            "macro": body_arg.id,
            "args": parsed_args,
            "kwargs": parsed_kwargs,
            "source": self.location(node),
        }

    def expression(self, node, *, assignment=False, initializers=False, depth=1):
        self._check_depth(node, depth)
        self.reserved(node)
        if isinstance(node, ast.Name):
            if not _valid_name(node.id):
                self.reject("Invalid local name", node)
            if self.in_macro and node.id in self.macro_params:
                return {"kind": "name", "id": node.id, "source": self.location(node)}
            if node.id in self.constants:
                return {"kind": "constant", "id": node.id, "value": self.constants[node.id], "source": self.location(node)}
            return {"kind": "name", "id": node.id, "source": self.location(node)}
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "ops":
                self.reject(f"In .hndl configuration, call operators directly ('{node.func.attr}(...)') without 'ops.' prefix", node)
            if not isinstance(node.func, ast.Name):
                self.reject("Calls must name a registered operator directly", node)
            alias = node.func.id
            if alias == LOOP_CONSTRUCT:
                return self._loop_call(node, depth=depth + 1)
            if alias == ROUTE_CONSTRUCT:
                return self._route_block_call(node, depth=depth + 1)
            if alias == TTT_CONSTRUCT:
                return self._ttt_block_call(node, depth=depth + 1)
            if alias == AFFINE_FLOW_CONSTRUCT:
                return self._flow_block_call(node, depth=depth + 1)
            if alias == INPUT_GRAD_CONSTRUCT:
                return self._grad_block_call(node, depth=depth + 1)
            if alias == JVP_CONSTRUCT:
                return self._jvp_block_call(node, depth=depth + 1)
            if (alias == MOE_CONSTRUCT and node.args
                    and isinstance(node.args[0], ast.Name)
                    and node.args[0].id in self.macros
                    and node.args[0].id not in self.bound_values):
                return self._moe_block_call(node, depth=depth + 1)
            if alias in self.macros:
                if any(isinstance(arg, ast.Starred) for arg in node.args):
                    self.reject("Star argument expansion is not permitted", node)
                self.keywords(node)
                return {"kind": "macro_call", "name": alias, "nodes": self.macros[alias]["nodes"],
                        "args": [self.expression(arg, depth=depth + 1) for arg in node.args],
                        "kwargs": [[keyword.arg, self.expression(keyword.value, initializers=keyword.arg == "init", depth=depth + 1)]
                                   for keyword in node.keywords],
                        "source": self.location(node)}
            if alias not in self.aliases:
                import difflib
                matches = difflib.get_close_matches(alias, sorted(self.aliases), n=1)
                suggestion = f". Did you mean {matches[0]!r}?" if matches else ""
                self.reject(f"Calls must name a registered operator directly: unknown operator {alias!r}{suggestion}", node)
            if any(isinstance(arg, ast.Starred) for arg in node.args):
                self.reject("Star argument expansion is not permitted", node)
            self.keywords(node)
            return {"kind": "call", "alias": alias,
                    "args": [self.expression(arg, depth=depth + 1) for arg in node.args],
                    "kwargs": [[keyword.arg, self.expression(keyword.value, initializers=keyword.arg == "init", depth=depth + 1)]
                               for keyword in node.keywords],
                    "source": self.location(node)}
        if isinstance(node, ast.BinOp):
            return self.arithmetic(node, depth)
        if assignment:
            if isinstance(node, ast.Tuple) and node.elts and all(isinstance(item, (ast.Name, ast.Call)) for item in node.elts):
                return {"kind": "tensor_tuple", "items": [self.expression(item, assignment=True, depth=depth + 1) for item in node.elts],
                        "source": self.location(node)}
            self.reject("Assignments must bind tensor expressions, not literal values", node)
        return self.literal(node, initializers=initializers, depth=depth + 1)

    def initializer_call(self, node, depth=1):
        """One allowlisted initializer scheme; keyword-only, literal arguments."""
        self._check_depth(node, depth)
        if node.args:
            self.reject("Initializer calls take keyword arguments only", node)
        if any(not _valid_name(name) for name in self.keywords(node)):
            self.reject("Invalid initializer keyword", node)
        return {"kind": "init_call", "name": node.func.id,
                "kwargs": [[keyword.arg, self.literal(keyword.value, depth=depth + 1)] for keyword in node.keywords],
                "source": self.location(node)}

    def literal(self, node, *, initializers=False, call=False, depth=1):
        self._check_depth(node, depth)
        self.reserved(node)
        if isinstance(node, ast.BinOp):
            return self.arithmetic(node, depth)
        if isinstance(node, ast.Name) and node.id in self.bound_values:
            return self.expression(node, depth=depth + 1)
        if isinstance(node, ast.Name) and node.id in self.constants:
            return {"kind": "literal", "value": self.constants[node.id]}
        if isinstance(node, ast.Call):
            # Only an init= mapping value may be a call, and only one of the
            # fixed initializer schemes; operator aliases stay out of literals.
            if not call or not isinstance(node.func, ast.Name) or node.func.id not in SCHEME_NAMES:
                self.reject("Arguments must be literal values or tensor expressions; containers cannot contain calls",
                            node)
            return self.initializer_call(node, depth=depth + 1)
        if isinstance(node, ast.Constant):
            value = node.value
            if type(value) not in (int, float, bool, str, type(None)):
                self.reject("Unsupported literal type", node)
            if type(value) is float and not math.isfinite(value):
                self.reject("Numeric literals must be finite", node)
            return {"kind": "literal", "value": value}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            if not isinstance(node.operand, ast.Constant) or type(node.operand.value) not in (int, float):
                self.reject("Only a sign on a numeric literal is permitted", node)
            value = self.literal(node.operand, depth=depth + 1)["value"]
            return {"kind": "literal", "value": -value if isinstance(node.op, ast.USub) else value}
        if isinstance(node, (ast.List, ast.Tuple)):
            return {"kind": "tuple" if isinstance(node, ast.Tuple) else "list",
                    "items": [self.literal(item, depth=depth + 1) for item in node.elts]}
        if isinstance(node, ast.Dict):
            pairs = []
            keys = set()
            for key, value in zip(node.keys, node.values):
                if not isinstance(key, ast.Constant) or type(key.value) is not str:
                    self.reject("Literal dictionaries require unique string keys", node)
                if key.value in keys:
                    self.reject("Duplicate literal dictionary key", key)
                keys.add(key.value)
                pairs.append([key.value, self.literal(value, call=initializers, depth=depth + 1)])
            return {"kind": "dict", "items": pairs}
        self.reject("Arguments must be literal values or tensor expressions; containers cannot contain calls", node)


def _node_count(record):
    """How many nodes one statement or expression record emits when interpreted."""
    kind = record["kind"]
    if kind == "for":
        return record["nodes"]
    if kind in ("expr", "assign", "return"):
        return _node_count(record["value"]) if record.get("value") else 0
    if kind == "macro_def":
        return 0
    if kind == "macro_call":
        return record["nodes"] + sum(map(_node_count, record["args"])) + sum(_node_count(value) for _, value in record["kwargs"])
    if kind == "call":
        return 1 + sum(map(_node_count, record["args"])) + sum(_node_count(value) for _, value in record["kwargs"])
    if kind == "loop_call":
        return 1 + _node_count(record["state"]) + sum(_node_count(value) for _, value in record["kwargs"])
    if kind == "moe_block_call":
        return 1 + sum(map(_node_count, record["args"])) + sum(_node_count(value) for _, value in record["kwargs"])
    if kind == "route_block_call":
        return 1 + sum(map(_node_count, record["args"])) + sum(_node_count(value) for _, value in record["kwargs"])
    if kind in ("ttt_block_call", "flow_block_call", "grad_block_call", "jvp_block_call"):
        return 1 + sum(map(_node_count, record["args"])) + sum(_node_count(value) for _, value in record["kwargs"])
    if kind == "tensor_dict":
        return sum(_node_count(value) for _, value in record["items"])
    if kind in ("tuple", "list", "tensor_tuple"):
        return sum(map(_node_count, record["items"]))
    return 0  # names, literals, dicts and initializer calls hold no operator call


def parse(source, aliases):
    """Validate ``source`` against the allowlist and return its statement records."""
    source = _source_text(source)
    aliases = tuple(aliases)
    if ("x" in aliases or "out" in aliases or LOOP_ITERATOR in aliases or LOOP_CONSTRUCT in aliases
            or ROUTE_CONSTRUCT in aliases or TTT_CONSTRUCT in aliases or AFFINE_FLOW_CONSTRUCT in aliases
            or INPUT_GRAD_CONSTRUCT in aliases or JVP_CONSTRUCT in aliases):
        raise HNDLError(
            "E_NAME",
            "Operator aliases x, out, range, loop, route, ttt_memory, affine_flow, input_grad and jvp are reserved by the declarative frontend",
        )
    shadowed = sorted(SCHEME_NAMES.intersection(aliases))
    if shadowed:
        raise HNDLError("E_NAME", "Operator aliases shadow initializer schemes reserved by the "
                                  f"declarative frontend: {', '.join(shadowed)}")
    dedented = textwrap.dedent(source)
    original_lines = source.split("\n")
    clean_lines = dedented.split("\n")
    offsets = [max(0, len(original) - len(clean)) for original, clean in zip(original_lines, clean_lines)]
    _screen(dedented, offsets)
    try:
        with warnings.catch_warnings():
            # Invalid escape sequences and the like are the literal's business.
            warnings.simplefilter("ignore")
            module = ast.parse(dedented, mode="exec", feature_version=(3, 11))
    except SyntaxError as exc:
        line = exc.lineno or 1
        offset = offsets[line - 1] if 1 <= line <= len(offsets) else 0
        raise HNDLError("E_SYNTAX", exc.msg, line=line, column=(exc.offset or 1) + offset) from None
    except ValueError as exc:  # null bytes on Python 3.11
        raise HNDLError("E_SYNTAX", str(exc)) from None
    except (MemoryError, RecursionError):
        # How CPython's parser reports nesting the screen let through.
        raise HNDLError("E_RESOURCE", "Source is nested too deeply to parse") from None
    return {"statements": Validator(aliases, offsets, clean_lines).statements(module.body)}
