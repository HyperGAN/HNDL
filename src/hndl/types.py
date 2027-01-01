"""Immutable, torch-free graph records and portable resolved plans."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
import json
import keyword
import math
import re
import warnings
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from .errors import HNDLError
from .settings import (DEFAULT_INITIALIZATION, DEFAULT_TRAINABILITY,
                       validate_initialization, validate_trainability)

if TYPE_CHECKING:
    from .matching import PlanAlignment
    from .registry import Registry


EXTERNAL_INPUT = "x"
EXTERNAL_OUTPUT = "output"
LOOP_OP = "loop@1"
MOE_BLOCK_OP = "moe_block@1"
ROUTE_BLOCK_OP = "route_block@1"
TTT_BLOCK_OP = "ttt_block@1"
FLOW_BLOCK_OP = "flow_block@1"
GRAD_BLOCK_OP = "grad_block@1"
JVP_BLOCK_OP = "jvp_block@1"
STRUCTURED_OPS = frozenset({
    LOOP_OP, MOE_BLOCK_OP, ROUTE_BLOCK_OP, TTT_BLOCK_OP, FLOW_BLOCK_OP, GRAD_BLOCK_OP, JVP_BLOCK_OP,
})
MAX_JVP_PRIMALS = 8
MAX_EXTERNAL_PORTS = 32
BATCH = "B"
MAX_BATCH_MULTIPLE = 1024
_PORT_NAME = re.compile(r"[a-z][a-z0-9_]*\Z")
_BATCH_MULTIPLE = re.compile(r"([1-9][0-9]{0,6})\*B\Z")


_CORRUPTED = ("Saved plan is corrupted or was edited by hand: its {field} does not match its contents. "
              "Restore the file, or re-resolve the plan from its source; to change a plan, edit it in "
              "Python and save it with to_json().")


def batch_multiple(value: Any) -> int | None:
    """How many plan batches a symbolic batch entry stands for, or ``None``.

    Batch is the one dimension that stays symbolic after resolution. ``"B"`` is
    one plan batch; ``"k*B"`` is ``k`` of them, which is what joining tensors
    along axis 0 produces and what splitting them consumes. Each multiple has
    exactly one spelling --- ``"1*B"``, ``"0*B"``, ``"B*2"`` and a leading zero
    are all rejected --- so a plan that never touches the batch axis keeps the
    encoding, and therefore the digests, it had before multiples existed.
    """
    if value == BATCH:
        return 1
    if type(value) is not str:
        return None
    match = _BATCH_MULTIPLE.fullmatch(value)
    if match is None:
        return None
    multiple = int(match.group(1))
    return multiple if 2 <= multiple <= MAX_BATCH_MULTIPLE else None


def batch_symbol(multiple: Any) -> str | None:
    """The canonical spelling of ``multiple`` plan batches, or ``None``."""
    if type(multiple) is not int or not 1 <= multiple <= MAX_BATCH_MULTIPLE:
        return None
    return BATCH if multiple == 1 else f"{multiple}*B"


def batch_units(value: Any) -> int | None:
    """The batch count a batch entry carries: ``k`` for ``"k*B"``, the literal
    itself for a fixed integer batch, or ``None`` when it is neither."""
    if type(value) is int:
        return value if value > 0 else None
    return batch_multiple(value)


def batch_dimension(units, symbolic):
    """Rebuild a batch entry from a unit count, symbolic or fixed."""
    if type(units) is not int or units < 1:
        return None
    return batch_symbol(units) if symbolic else units


def batch_extent(value, batch):
    """The concrete size a batch entry requires of a tensor at runtime."""
    multiple = batch_multiple(value)
    return value if multiple is None else multiple * batch


class Immutable:
    """A record that never changes once constructed, so copies can share it.

    These records hold frozen mappings, which cannot be pickled, and they are
    compared by value, so copying one would only cost memory. Returning
    ``self`` keeps ``copy.deepcopy`` of anything that references a plan --- a
    built network, for one --- cheap and correct.
    """

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        memo[id(self)] = self
        return self


def freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise HNDLError("E_SCHEMA", f"Unsupported or non-finite data value: {type(value).__name__}")


def plain(value):
    if isinstance(value, Mapping):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [plain(item) for item in value]
    return value


def canonical(value):
    return json.dumps(plain(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return sha256(canonical(value).encode("utf-8")).hexdigest()


def _digest_plain(value):
    return sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def format_shape(shape: Any) -> str:
    """Format a shape sequence into the canonical bracketed string '[B, 64]'."""
    return "[" + ", ".join(str(part) for part in shape) + "]"


def _validate_port_name(name: str, label: str) -> None:
    if type(name) is not str or _PORT_NAME.fullmatch(name) is None:
        raise HNDLError("E_SCHEMA", f"{label} names must match [a-z][a-z0-9_]*")
    if keyword.iskeyword(name):
        raise HNDLError("E_SCHEMA", f"{label} names must not be Python keywords")


def named_contracts(value, label, default_name):
    """Accept one shape tuple or a mapping of named shapes; keep author order.

    Returns the ordered mapping and whether the author named the ports.
    """
    if isinstance(value, Mapping):
        if not value or len(value) > MAX_EXTERNAL_PORTS:
            raise HNDLError("E_SCHEMA", f"{label} must name between 1 and {MAX_EXTERNAL_PORTS} tensors")
        names = tuple(value)
        for name in names:
            _validate_port_name(name, label)
        return {name: _shape(value[name], f"{label}[{name}]") for name in names}, True
    return {default_name: _shape(value, label)}, False


def named_dtypes(value, names, label="input_dtype"):
    """Accept one dtype for every input or a mapping naming some of them."""
    if isinstance(value, Mapping):
        unknown = sorted(set(value) - set(names))
        if unknown:
            raise HNDLError("E_SCHEMA", f"{label} names undeclared inputs: {', '.join(unknown)}")
        return {name: value.get(name) for name in names}
    return {name: value for name in names}


def _shape(value, label):
    if not isinstance(value, (tuple, list)):
        raise HNDLError("E_SCHEMA", f"{label} must be a shape tuple including batch, or a mapping of named shapes")
    return tuple(value)


def _external_ports(record):
    """Derive the canonical port mappings; a single x -> output graph keeps its
    original fields, so ``named_inputs``/``named_outputs`` stay ``None`` and the
    saved encoding is unchanged."""
    if record.input_dtype is None:
        object.__setattr__(record, "input_dtype", record.dtype)
    if record.named_inputs is None:
        inputs = {EXTERNAL_INPUT: {"shape": _shape(record.input_shape, "input_shape"),
                                   "dtype": record.input_dtype}}
    else:
        inputs = {}
        for name, entry in _entries(record.named_inputs, "inputs", ("shape",), ("dtype",)):
            inputs[name] = {"shape": _shape(entry["shape"], f"input_shape[{name}]"),
                            "dtype": record.dtype if entry.get("dtype") is None else entry.get("dtype")}
    leading = next(iter(inputs.values()))
    object.__setattr__(record, "input_shape", leading["shape"])
    object.__setattr__(record, "input_dtype", leading["dtype"])
    frozen = _frozen_ports(inputs)
    object.__setattr__(record, "named_inputs", None if tuple(inputs) == (EXTERNAL_INPUT,) else frozen)
    object.__setattr__(record, "_inputs", frozen)
    if record.named_outputs is None:
        outputs = {EXTERNAL_OUTPUT: {"ref": record.output_ref,
                                     "shape": _shape(record.output_shape, "output_shape")}}
    else:
        outputs = {}
        for name, entry in _entries(record.named_outputs, "outputs", ("ref", "shape"), ()):
            if not isinstance(entry["ref"], str):
                raise HNDLError("E_SCHEMA", f"Output {name} must name one tensor reference")
            outputs[name] = {"ref": entry["ref"], "shape": _shape(entry["shape"], f"output_shape[{name}]")}
    leading = next(iter(outputs.values()))
    object.__setattr__(record, "output_ref", leading["ref"])
    object.__setattr__(record, "output_shape", leading["shape"])
    frozen = _frozen_ports(outputs)
    object.__setattr__(record, "named_outputs", None if tuple(outputs) == (EXTERNAL_OUTPUT,) else frozen)
    object.__setattr__(record, "_outputs", frozen)


def _entries(mapping, label, required, optional):
    if not isinstance(mapping, Mapping) or not mapping or len(mapping) > MAX_EXTERNAL_PORTS:
        raise HNDLError("E_SCHEMA", f"Graph {label} must be a mapping of 1 to {MAX_EXTERNAL_PORTS} named contracts")
    for name, entry in mapping.items():
        _validate_port_name(name, f"External {label}")
        if (not isinstance(entry, Mapping) or set(required) - set(entry)
                or set(entry) - set(required) - set(optional)):
            raise HNDLError("E_SCHEMA", f"Each external {label[:-1]} declares {', '.join(required)}")
        yield name, entry


def _saved_ports(items, label, fields):
    """Restore the ordered named-port arrays a multi-port plan stores."""
    if type(items) is not list or not items or len(items) > MAX_EXTERNAL_PORTS:
        raise HNDLError("E_SCHEMA", f"Saved {label} must be an ordered array of named contracts")
    restored = {}
    for item in items:
        if type(item) is not dict or set(item) != set(fields):
            raise HNDLError("E_SCHEMA", f"Saved {label} require the fields {', '.join(fields)}")
        entry = dict(item)
        name = entry.pop("name")
        if type(name) is not str or name in restored:
            raise HNDLError("E_SCHEMA", f"Saved {label} names must be unique strings")
        restored[name] = entry
    return restored


def _frozen_ports(mapping):
    return MappingProxyType({name: MappingProxyType(dict(entry)) for name, entry in mapping.items()})


def moe_block_router_dim(x_shape: tuple[Any, ...], granularity: str) -> int:
    """Router linear input width derived from x's shape and routing granularity."""
    if granularity == "token":
        return int(x_shape[-1])
    if len(x_shape) >= 4:
        return int(x_shape[1])
    return int(x_shape[-1])


def jvp_primal_ports(num_primals: int) -> tuple[str, ...]:
    """Canonical primal input port names for a ``jvp_block@1`` node."""
    return (EXTERNAL_INPUT,) if num_primals == 1 else tuple(f"x{i}" for i in range(num_primals))


def jvp_tangent_ports(num_primals: int) -> tuple[str, ...]:
    """Canonical tangent input port names for a ``jvp_block@1`` node."""
    return ("v",) if num_primals == 1 else tuple(f"v{i}" for i in range(num_primals))


def _collect_loop_defaults(plan: ResolvedPlan) -> dict[str, int]:
    resolved: dict[str, int] = {}

    def _walk(p: ResolvedPlan, prefix="") -> None:
        for node in p.nodes:
            if node.op == LOOP_OP:
                resolved[prefix + node.id] = int(node.args["steps"])
            if node.body is not None:
                _walk(node.body, prefix + node.id + "/")
            if node.branches is not None:
                for idx, branch in enumerate(node.branches):
                    _walk(branch, f"{prefix}{node.id}/branches.{idx}/")

    _walk(plan)
    return resolved


def _loop_aliases(paths):
    """Map unambiguous local names to full paths across structured bodies."""
    unique = {}
    for path in paths:
        name = path.rsplit("/", 1)[-1]
        unique[name] = path if name not in unique else None
    return {name: path for name, path in unique.items() if path is not None}


def _resolve_loop_steps(defaults, loop_steps):
    resolved = dict(defaults)
    if loop_steps is None:
        return resolved
    if type(loop_steps) is int:
        if loop_steps < 1:
            raise ValueError(f"loop_steps must be a positive integer, got {loop_steps}")
        if len(resolved) != 1:
            raise ValueError(f"Scalar loop_steps requires exactly one loop node (found {len(resolved)})")
        return {next(iter(resolved)): loop_steps}
    if not isinstance(loop_steps, Mapping):
        raise ValueError("loop_steps must be a positive integer or a mapping of loop paths to positive integers")
    aliases = _loop_aliases(defaults)
    seen = set()
    for key, value in loop_steps.items():
        path = aliases.get(key, key)
        if path not in defaults:
            raise ValueError(f"Unknown or ambiguous loop node {key!r} in loop_steps. Available paths are {sorted(defaults)}")
        if path in seen:
            raise ValueError(f"Duplicate loop_steps override for {path!r}")
        if type(value) is not int or value < 1:
            raise ValueError(f"loop_steps[{key!r}] must be a positive integer, got {value!r}")
        resolved[path] = value
        seen.add(path)
    return resolved


def _has_loop(nodes: Collection[Any]) -> bool:
    for node in nodes:
        if node.op == LOOP_OP:
            return True
        if node.body is not None and _has_loop(node.body.nodes):
            return True
        if node.branches is not None and any(_has_loop(b.nodes) for b in node.branches):
            return True
    return False


def _has_loop_serialized(nodes: Any) -> bool:
    if not isinstance(nodes, list):
        return False
    for item in nodes:
        if isinstance(item, dict):
            if item.get("op") == LOOP_OP:
                return True
            body = item.get("body")
            if isinstance(body, dict) and _has_loop_serialized(body.get("nodes")):
                return True
            branches = item.get("branches")
            if isinstance(branches, list) and any(
                isinstance(b, dict) and _has_loop_serialized(b.get("nodes")) for b in branches
            ):
                return True
    return False


def _has_structured_node(nodes: Collection[Any]) -> bool:
    for node in nodes:
        if node.op in STRUCTURED_OPS:
            return True
        if node.body is not None and _has_structured_node(node.body.nodes):
            return True
        if node.branches is not None and any(_has_structured_node(b.nodes) for b in node.branches):
            return True
    return False


def _has_structured_node_serialized(nodes: Any) -> bool:
    if not isinstance(nodes, list):
        return False
    for item in nodes:
        if isinstance(item, dict):
            if item.get("op") in STRUCTURED_OPS:
                return True
            body = item.get("body")
            if isinstance(body, dict) and _has_structured_node_serialized(body.get("nodes")):
                return True
            branches = item.get("branches")
            if isinstance(branches, list) and any(
                isinstance(b, dict) and _has_structured_node_serialized(b.get("nodes")) for b in branches
            ):
                return True
    return False


def _is_chain(plan: ResolvedPlan | Graph) -> bool:
    """A chain has one external input feeding one unary node after another."""
    if len(plan.inputs) != 1 or len(plan.outputs) != 1:
        return False
    registry = getattr(plan, "registry", None)
    previous = f"input:{next(iter(plan.inputs))}"
    for node in plan.nodes:
        variadic = False
        if node.op not in STRUCTURED_OPS and registry is not None:
            try:
                variadic = tuple(node.outputs) != registry.by_identity(node.op).output_ports
            except HNDLError:
                pass
        if (len(node.inputs) != 1 or tuple(node.inputs.values()) != (previous,)
                or len(node.outputs) != 1
                or variadic
                or (node.outputs[0].startswith("out") and node.outputs[0][3:].isdigit())):
            return False
        previous = f"node:{node.id}/{node.outputs[0]}"
    return plan.output_ref == previous


def contract_header(plan: ResolvedPlan | Graph, label: str) -> str:
    """The one-line contract header shared by plans and built modules."""
    def side(ports: Mapping[str, Any], default: str) -> str:
        if tuple(ports) == (default,):
            return format_shape(ports[default]["shape"])
        return ", ".join(f"{name}={format_shape(entry['shape'])}" for name, entry in ports.items())

    header = (f"{label}: {side(plan.inputs, EXTERNAL_INPUT)} -> "
              f"{side(plan.outputs, EXTERNAL_OUTPUT)}  dtype={plan.dtype}")
    differing = {name: entry["dtype"] for name, entry in plan.inputs.items() if entry["dtype"] != plan.dtype}
    if differing:
        if tuple(plan.inputs) == (EXTERNAL_INPUT,):
            header += f"  input_dtype={plan.input_dtype}"
        else:
            header += "  input_dtype=" + ", ".join(f"{name}={value}" for name, value in differing.items())
    return header


@dataclass(frozen=True)
class Node(Immutable):
    id: str
    op: str
    args: Mapping[str, Any] = field(default_factory=dict)
    inputs: Mapping[str, str] = field(default_factory=dict)
    outputs: tuple[str, ...] = ("out",)
    source: Mapping[str, Any] | None = None
    initialization: Mapping[str, Any] = field(default_factory=lambda: DEFAULT_INITIALIZATION, kw_only=True)
    trainability: Mapping[str, Any] = field(default_factory=lambda: DEFAULT_TRAINABILITY, kw_only=True)
    body: Graph | None = field(default=None, kw_only=True)
    branches: tuple[Graph, ...] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.args, Mapping):
            raise TypeError(f"Node args must be a Mapping, got {type(self.args).__name__}")
        if not isinstance(self.inputs, Mapping):
            raise TypeError(f"Node inputs must be a Mapping, got {type(self.inputs).__name__}")
        if isinstance(self.outputs, str) or not isinstance(self.outputs, (tuple, list)):
            raise TypeError(f"Node outputs must be a sequence of strings, got {type(self.outputs).__name__}")
        if not all(isinstance(port, str) for port in self.outputs):
            raise TypeError("All output ports must be strings")
        if self.body is not None and self.branches is not None:
            raise TypeError("Node cannot specify both body and branches")
        if self.body is not None:
            expected_body = ResolvedPlan if isinstance(self, ResolvedNode) else Graph
            if not isinstance(self.body, expected_body):
                raise TypeError(f"Node body must be {expected_body.__name__} or None, got {type(self.body).__name__}")
        if self.branches is not None:
            expected_branch = ResolvedPlan if isinstance(self, ResolvedNode) else Graph
            if isinstance(self.branches, (str, Mapping)) or not isinstance(self.branches, (tuple, list)) or not self.branches:
                raise TypeError(f"Node branches must be a non-empty sequence of {expected_branch.__name__} or None")
            if not all(isinstance(branch, expected_branch) for branch in self.branches):
                raise TypeError(f"All node branches must be {expected_branch.__name__}")
            object.__setattr__(self, "branches", tuple(self.branches))
        object.__setattr__(self, "args", freeze(self.args))
        object.__setattr__(self, "inputs", freeze(self.inputs))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(self, "source", freeze(self.source))
        if self.initialization is DEFAULT_INITIALIZATION or self.initialization == DEFAULT_INITIALIZATION:
            object.__setattr__(self, "initialization", DEFAULT_INITIALIZATION)
        else:
            object.__setattr__(self, "initialization", freeze(validate_initialization(self.initialization)))
        if self.trainability is DEFAULT_TRAINABILITY or self.trainability == DEFAULT_TRAINABILITY:
            object.__setattr__(self, "trainability", DEFAULT_TRAINABILITY)
        else:
            object.__setattr__(self, "trainability", freeze(validate_trainability(self.trainability)))


@dataclass(frozen=True)
class Graph(Immutable):
    nodes: tuple[Node, ...]
    input_shape: tuple[int | str, ...]
    output_shape: tuple[int | str, ...]
    output_ref: str
    dtype: str = "float32"
    frontend: str = "python_config@1"
    input_dtype: str | Mapping[str, str] | None = None
    named_inputs: Mapping[str, Any] | None = None
    named_outputs: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", tuple(self.nodes))
        _external_ports(self)

    inputs = property(lambda self: self._inputs)
    outputs = property(lambda self: self._outputs)


@dataclass(frozen=True)
class ResolvedNode(Node):
    input_shapes: Mapping[str, tuple[int | str, ...]] = field(default_factory=dict)
    output_shapes: Mapping[str, tuple[int | str, ...]] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)
    body: ResolvedPlan | None = field(default=None, kw_only=True)
    branches: tuple[ResolvedPlan, ...] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "input_shapes", freeze(self.input_shapes))
        object.__setattr__(self, "output_shapes", freeze(self.output_shapes))
        object.__setattr__(self, "provenance", freeze(self.provenance))

    @property
    def parameter_ties(self) -> Mapping[str, str]:
        """Resolved target parameter paths and the source paths they share."""
        return self.source.get("tie", {}) if isinstance(self.source, Mapping) else {}

    def to_dict(self, *, semantic: bool = False) -> dict[str, Any]:
        result = {key: plain(getattr(self, key)) for key in (
            "id", "op", "args", "inputs", "outputs", "input_shapes", "output_shapes",
            "initialization", "trainability"
        )}
        if self.body is not None:
            result["body"] = self.body._data(semantic=semantic)
        if self.branches is not None:
            result["branches"] = [branch._data(semantic=semantic) for branch in self.branches]
        if semantic and self.parameter_ties:
            result["tie"] = plain(self.parameter_ties)
        if not semantic:
            result.update(source=plain(self.source), provenance=plain(self.provenance))
        return result


@dataclass(frozen=True)
class ResolvedPlan(Immutable):
    nodes: tuple[ResolvedNode, ...]
    input_shape: tuple[int | str, ...]
    output_shape: tuple[int | str, ...]
    output_ref: str
    dtype: str = "float32"
    frontend: str = "python_config@1"
    registry: Registry | None = field(default=None, repr=False, compare=False)
    schema_version: int = 1
    resolution_version: int = 1
    input_dtype: str | Mapping[str, str] | None = None
    named_inputs: Mapping[str, Any] | None = None
    named_outputs: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", tuple(self.nodes))
        _external_ports(self)
        object.__setattr__(self, "_semantic_digest", _digest_plain(self._data(semantic=True)))
        object.__setattr__(self, "_validated_stamp", None)

    inputs = property(lambda self: self._inputs)
    outputs = property(lambda self: self._outputs)

    def _data(self, *, semantic=False):
        data = {
            "schema_version": self.schema_version,
            "resolution_version": self.resolution_version,
            "nodes": [node.to_dict(semantic=semantic) for node in self.nodes],
            "input_shape": list(self.input_shape), "output_shape": list(self.output_shape),
            "output_ref": self.output_ref, "dtype": self.dtype, "input_dtype": self.input_dtype,
        }
        # Named ports are extra fields, so a single x -> output plan keeps the
        # original encoding and digests byte for byte.
        if self.named_inputs is not None:
            data["inputs"] = [{"name": name, "shape": list(entry["shape"]), "dtype": entry["dtype"]}
                              for name, entry in self.inputs.items()]
        if self.named_outputs is not None:
            data["outputs"] = [{"name": name, "ref": entry["ref"], "shape": list(entry["shape"])}
                               for name, entry in self.outputs.items()]
        if not semantic:
            data["frontend"] = self.frontend
        return data

    @property
    def _chain(self) -> bool:
        return _is_chain(self)

    @property
    def semantic_digest(self) -> str:
        return self._semantic_digest

    def to_json(self) -> str:
        data = self._data()
        data["semantic_digest"] = self._semantic_digest
        data_str = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        artifact_digest = sha256(data_str.encode("utf-8")).hexdigest()
        # "artifact_digest" sorts before every other top-level key ("dtype", "frontend", ...),
        # so prepending it produces canonical sort_keys=True JSON without serializing twice.
        return f'{{"artifact_digest":"{artifact_digest}",{data_str[1:]}'

    @classmethod
    def _from_data(cls, data: dict[str, Any], effective_registry: Registry, *, is_body: bool = False) -> ResolvedPlan:
        expected = {"schema_version", "resolution_version", "nodes", "input_shape", "output_shape",
                    "output_ref", "dtype", "input_dtype", "frontend"}
        if set(data) - {"inputs", "outputs"} != expected:
            raise ValueError("unexpected or missing plan fields")
        serialized_nodes = data["nodes"]
        if not isinstance(serialized_nodes, list):
            raise HNDLError("E_SCHEMA", "Saved nodes must be a list")
        has_structured = _has_structured_node_serialized(serialized_nodes)
        expected_schema = 2 if has_structured else 1
        if (type(data["schema_version"]) is not int or data["schema_version"] != expected_schema
                or type(data["resolution_version"]) is not int or data["resolution_version"] != 1):
            if expected_schema == 1:
                raise HNDLError("E_STATE_VERSION", "Expected plan schema 1 and resolution version 1")
            raise HNDLError(
                "E_STATE_VERSION",
                "Expected plan schema 2 for plans containing structured (loop/moe_block/route_block/ttt_block/flow_block/grad_block/jvp_block) nodes and resolution version 1",
            )
        data = dict(data)
        serialized_nodes = data.pop("nodes")
        required_node_fields = {"id", "op", "args", "inputs", "outputs", "input_shapes", "output_shapes",
                                "initialization", "trainability", "source", "provenance"}
        restored_nodes = []
        for item in serialized_nodes:
            if type(item) is not dict:
                raise HNDLError("E_SCHEMA", "Saved schema 1 nodes require all canonical fields, including initialization and trainability")
            is_structured_node = item.get("op") in STRUCTURED_OPS
            if item.get("op") == ROUTE_BLOCK_OP:
                if data["schema_version"] != 2 or set(item) != (required_node_fields | {"branches"}):
                    raise HNDLError("E_SCHEMA", "Saved route_block nodes require all canonical fields plus branches")
                item_copy = dict(item)
                branches_data = item_copy.pop("branches")
                if type(branches_data) is not list or not branches_data or not all(type(b) is dict for b in branches_data):
                    raise HNDLError("E_SCHEMA", "Saved route_block branches must be a non-empty list of plan objects")
                item_copy["branches"] = tuple(
                    cls._from_data(b, effective_registry, is_body=True) for b in branches_data
                )
                restored_nodes.append(ResolvedNode(**item_copy))
            elif is_structured_node:
                if data["schema_version"] != 2 or set(item) != (required_node_fields | {"body"}):
                    raise HNDLError("E_SCHEMA", "Saved structured nodes require all canonical fields plus body")
                item_copy = dict(item)
                body_data = item_copy.pop("body")
                if type(body_data) is not dict:
                    raise HNDLError("E_SCHEMA", "Saved structured node body must be a plan object")
                item_copy["body"] = cls._from_data(body_data, effective_registry, is_body=True)
                restored_nodes.append(ResolvedNode(**item_copy))
            else:
                if set(item) != required_node_fields:
                    raise HNDLError("E_SCHEMA", "Saved schema 1 nodes require all canonical fields, including initialization and trainability")
                restored_nodes.append(ResolvedNode(**item))
        for key, fields in (("inputs", ("name", "shape", "dtype")), ("outputs", ("name", "ref", "shape"))):
            if key in data:
                data[f"named_{key}"] = _saved_ports(data.pop(key), key, fields)
        return cls(nodes=tuple(restored_nodes), registry=effective_registry, **data)

    @classmethod
    def from_json(
        cls,
        source: str,
        *,
        registry: Registry | None = None,
        limits: Mapping[str, int] | None = None,
    ) -> ResolvedPlan:
        if not isinstance(source, str):
            raise HNDLError("E_SCHEMA", "Saved plan must be a JSON string")
        def unique_pairs(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise HNDLError("E_SCHEMA", f"Duplicate JSON field {key!r}")
                result[key] = value
            return result
        try:
            data = json.loads(source, object_pairs_hook=unique_pairs,
                              parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            if not isinstance(data, dict):
                raise ValueError("plan must be an object")
            expected = {"schema_version", "resolution_version", "nodes", "input_shape", "output_shape",
                        "output_ref", "dtype", "input_dtype", "frontend", "semantic_digest", "artifact_digest"}
            if set(data) - {"inputs", "outputs"} != expected:
                raise ValueError("unexpected or missing plan fields")
            has_structured = _has_structured_node_serialized(data.get("nodes"))
            expected_schema = 2 if has_structured else 1
            if (type(data["schema_version"]) is not int or data["schema_version"] != expected_schema
                    or type(data["resolution_version"]) is not int or data["resolution_version"] != 1):
                if expected_schema == 1:
                    raise HNDLError("E_STATE_VERSION", "Expected plan schema 1 and resolution version 1")
                raise HNDLError(
                    "E_STATE_VERSION",
                    "Expected plan schema 2 for plans containing structured (loop/moe_block/route_block/ttt_block/flow_block/grad_block/jvp_block) nodes and resolution version 1",
                )
            # The digests detect corruption and hand edits; they are not a
            # signature. Consistency with the operators is checked below.
            artifact = data.pop("artifact_digest")
            if artifact != _digest_plain(data):
                raise HNDLError("E_INTEGRITY", _CORRUPTED.format(field="artifact_digest"))
            semantic = data.pop("semantic_digest")
            from .registry import Registry as _Registry
            effective_registry = _Registry.builtins() if registry is None else registry
            plan = cls._from_data(data, effective_registry)
            if semantic != plan.semantic_digest:
                # Through 0.11.0, schema 1 stored ties in the checksummed
                # artifact but excluded them from the semantic digest.
                legacy = plan._data(semantic=True)
                for node in legacy["nodes"]:
                    node.pop("tie", None)
                if plan.schema_version != 1 or not any(node.parameter_ties for node in plan.nodes) or semantic != _digest_plain(legacy):
                    raise HNDLError("E_INTEGRITY", _CORRUPTED.format(field="semantic_digest"))
                warnings.warn("Upgraded saved plan semantic digest to include parameter ties; "
                              "save it again with to_json() to record the new digest.", stacklevel=2)
            from .resolver import validate_concrete_plan
            return validate_concrete_plan(plan, registry=effective_registry, limits=limits)
        except HNDLError:
            raise
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError) as error:
            raise HNDLError("E_SCHEMA", f"Invalid saved plan: {error}") from error

    def _operation_name(self, op: str) -> str:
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
        if self.registry is not None:
            try:
                return self.registry.by_identity(op).alias
            except HNDLError:
                pass
        return op.split("@")[0] if "@" in op else op

    def __repr__(self) -> str:
        return format_plan_table(self, "Network")

    def describe(self) -> str:
        lines = [repr(self), f"Semantic digest: {self.semantic_digest}"]
        for node in self.nodes:
            lines.append(f"{node.id}: " + ", ".join(f"{key}={plain(value)}" for key, value in node.provenance.items()))
            if node.source:
                for call in node.source.get("macros", ()):
                    lines.append(f"  macro {call['macro']} ({call['scope']}) at line {call['line']}, column {call['column']}")
                if node.source.get("iterations"):
                    from .errors import describe_iterations
                    lines.append("  " + describe_iterations(node.source["iterations"]))
            lines.append(f"  initialization={plain(node.initialization)}, trainability={plain(node.trainability)}")
            if node.body is not None:
                if node.op == MOE_BLOCK_OP:
                    lines.append(
                        f"  moe_block body (experts={node.args.get('experts')}, "
                        f"top_k={node.args.get('top_k')}, granularity={node.args.get('granularity')!r}):"
                    )
                elif node.op == TTT_BLOCK_OP:
                    lines.append(
                        f"  ttt_block body (chunk_size={node.args.get('chunk_size')}, "
                        f"loss={node.args.get('loss')!r}):"
                    )
                elif node.op == FLOW_BLOCK_OP:
                    lines.append(
                        f"  flow_block conditioner (reverse={node.args.get('reverse')!r}, "
                        f"scale_clamp={node.args.get('scale_clamp')!r}):"
                    )
                elif node.op == GRAD_BLOCK_OP:
                    lines.append(
                        f"  grad_block body (create_graph={node.args.get('create_graph')!r}):"
                    )
                elif node.op == JVP_BLOCK_OP:
                    lines.append(
                        f"  jvp_block body (num_primals={node.args.get('num_primals', 1)}, "
                        f"stop_tangent_grad={bool(node.args.get('stop_tangent_grad', False))!r}):"
                    )
                else:
                    lines.append(f"  loop body (steps={node.args.get('steps')}):")
                for sub_line in node.body.describe().splitlines():
                    lines.append("    " + sub_line)
            if node.branches is not None:
                lines.append(
                    f"  route_block branches (count={len(node.branches)}, "
                    f"granularity={node.args.get('granularity')!r}):"
                )
                for idx, branch in enumerate(node.branches):
                    lines.append(f"    branch[{idx}]:")
                    for sub_line in branch.describe().splitlines():
                        lines.append("      " + sub_line)
        return "\n".join(lines)

    def to_python_source(self, class_name: str = "Model", *args: Any, **kwargs: Any) -> str:
        """Emit a standalone, self-contained PyTorch module from this plan."""
        from .codegen import to_python_source
        return to_python_source(self, class_name=class_name, *args, **kwargs)

    def profile(
        self,
        batch_size: int = 1,
        sequence_lengths: Mapping[str, int] | None = None,
        *,
        cache_capacity: int | None = None,
        absorbed_mla: bool | Collection[str] = False,
        loop_steps: int | Mapping[str, int] | None = None,
    ) -> Any:
        """Evaluate parameter counts, FLOPs, peak memory, and KV state memory statically."""
        from .profile import profile_plan
        return profile_plan(self, batch_size=batch_size, sequence_lengths=sequence_lengths,
                            cache_capacity=cache_capacity, absorbed_mla=absorbed_mla,
                            loop_steps=loop_steps)

    def to_mermaid(self) -> str:
        """Render this plan as a shape-annotated Mermaid flowchart diagram."""
        lines = ["graph TD", "    subgraph Inputs"]
        for name, port in self.inputs.items():
            s = port["shape"] if isinstance(port, Mapping) else port.shape
            lines.append(f'        in_{name}["{name}<br/>{format_shape(s)}"]')
        lines.append("    end")

        for node in self.nodes:
            op_name = self._operation_name(node.op)
            if node.op == LOOP_OP:
                op_name = f"loop(x{node.args.get('steps', '?')})"
            elif node.op == MOE_BLOCK_OP:
                op_name = f"moe_block({node.args.get('experts', '?')}x, top_k={node.args.get('top_k', '?')})"
            elif node.op == ROUTE_BLOCK_OP:
                n_br = len(node.branches) if node.branches is not None else "?"
                op_name = f"route_block({n_br}x, {node.args.get('granularity', 'token')})"
            elif node.op == TTT_BLOCK_OP:
                op_name = f"ttt_block(chunk={node.args.get('chunk_size', '?')}, loss={node.args.get('loss', 'l2')})"
            elif node.op == FLOW_BLOCK_OP:
                op_name = f"flow_block(reverse={bool(node.args.get('reverse', False))})"
            elif node.op == GRAD_BLOCK_OP:
                op_name = f"grad_block(create_graph={node.args.get('create_graph', 'auto')})"
            elif node.op == JVP_BLOCK_OP:
                op_name = (
                    f"jvp_block(primals={node.args.get('num_primals', 1)}, "
                    f"stop_tangent_grad={bool(node.args.get('stop_tangent_grad', False))})"
                )
            sanitized = node.id.replace("-", "_").replace(".", "_")
            in_s = ", ".join(f"{p}:{format_shape(s)}" for p, s in node.input_shapes.items()) if len(node.input_shapes) > 1 else (format_shape(next(iter(node.input_shapes.values()))) if node.input_shapes else "")
            out_s = ", ".join(f"{p}:{format_shape(s)}" for p, s in node.output_shapes.items()) if len(node.output_shapes) > 1 else (format_shape(next(iter(node.output_shapes.values()))) if node.output_shapes else "")
            shape_label = f"{in_s} -> {out_s}" if in_s else out_s
            lines.append(f'    n_{sanitized}["{node.id}: {op_name}<br/>{shape_label}"]')

        lines.append("    subgraph Outputs")
        for name, port in self.outputs.items():
            s = port["shape"] if isinstance(port, Mapping) else port.shape
            lines.append(f'        out_{name}["{name}<br/>{format_shape(s)}"]')
        lines.append("    end")

        # Edges
        for node in self.nodes:
            sanitized = node.id.replace("-", "_").replace(".", "_")
            for ref in node.inputs.values():
                if ref.startswith("input:"):
                    inp_name = ref.removeprefix("input:")
                    lines.append(f"    in_{inp_name} --> n_{sanitized}")
                elif ref in self.inputs:
                    lines.append(f"    in_{ref} --> n_{sanitized}")
                else:
                    body = ref.removeprefix("node:")
                    src_id = (body.split("/")[0] if "/" in body else body.split(":")[0]).replace("-", "_").replace(".", "_")
                    lines.append(f"    n_{src_id} --> n_{sanitized}")

        for name, port in self.outputs.items():
            ref = port["ref"] if isinstance(port, Mapping) else port.ref
            if ref.startswith("input:"):
                inp_name = ref.removeprefix("input:")
                lines.append(f"    in_{inp_name} --> out_{name}")
            elif ref in self.inputs:
                lines.append(f"    in_{ref} --> out_{name}")
            else:
                body = ref.removeprefix("node:")
                src_id = (body.split("/")[0] if "/" in body else body.split(":")[0]).replace("-", "_").replace(".", "_")
                lines.append(f"    n_{src_id} --> out_{name}")

        return "\n".join(lines) + "\n"

    def diff(self, other: ResolvedPlan) -> PlanDiff:
        """Compare this plan structurally and semantically against another plan."""
        return diff_plans(self, other)

    def align(
        self,
        other: ResolvedPlan,
        *,
        min_similarity: float = 0.45,
        strict_ambiguous: bool = False,
    ) -> PlanAlignment:
        """Align this (source) plan's stateful nodes to ``other`` (target) plan."""
        from .matching import align_plans

        return align_plans(self, other, min_similarity=min_similarity, strict_ambiguous=strict_ambiguous)


@dataclass(frozen=True)
class PlanDiff:
    """Semantic and structural comparison between two ResolvedPlans."""

    added_nodes: tuple[str, ...]
    removed_nodes: tuple[str, ...]
    modified_nodes: Mapping[str, dict[str, Any]]
    shape_deltas: Mapping[str, tuple[tuple[Any, ...], tuple[Any, ...]]]
    param_delta: int
    flop_delta: int
    same_digest: bool

    @property
    def identical(self) -> bool:
        return self.same_digest

    @property
    def parameter_delta(self) -> int:
        return self.param_delta

    def summary(self) -> str:
        """Human-readable multi-line formatted summary of plan diff."""
        lines = [
            "============================================================",
            "                     HNDL Plan Diff                         ",
            "============================================================",
            f"  Same Semantic Digest:   {self.same_digest}",
            f"  Parameter Delta:        {self.param_delta:+d}",
            f"  FLOP Delta:             {self.flop_delta:+d}",
            f"  Added Nodes:            {list(self.added_nodes)}",
            f"  Removed Nodes:          {list(self.removed_nodes)}",
            f"  Modified Nodes:         {list(self.modified_nodes.keys())}",
            "============================================================",
        ]
        return "\n".join(lines)

    __str__ = summary


def diff_plans(plan1: ResolvedPlan, plan2: ResolvedPlan) -> PlanDiff:
    """Compute semantic and structural differences between plan1 and plan2."""
    nodes1 = {n.id: n for n in plan1.nodes}
    nodes2 = {n.id: n for n in plan2.nodes}

    added = tuple(nid for nid in nodes2 if nid not in nodes1)
    removed = tuple(nid for nid in nodes1 if nid not in nodes2)

    modified: dict[str, dict[str, Any]] = {}
    shape_deltas: dict[str, tuple[tuple[Any, ...], tuple[Any, ...]]] = {}

    for nid in nodes1:
        if nid in nodes2:
            n1 = nodes1[nid]
            n2 = nodes2[nid]
            changes: dict[str, Any] = {}
            if n1.op != n2.op:
                changes["op"] = (n1.op, n2.op)
            if n1.args != n2.args:
                changes["args"] = (dict(n1.args), dict(n2.args))
            if n1.inputs != n2.inputs:
                changes["inputs"] = (dict(n1.inputs), dict(n2.inputs))
            if n1.parameter_ties != n2.parameter_ties:
                changes["tie"] = (dict(n1.parameter_ties), dict(n2.parameter_ties))
            if n1.initialization != n2.initialization:
                changes["initialization"] = (plain(n1.initialization), plain(n2.initialization))
            if n1.trainability != n2.trainability:
                changes["trainability"] = (plain(n1.trainability), plain(n2.trainability))
            if n1.input_shapes != n2.input_shapes:
                changes["input_shapes"] = (dict(n1.input_shapes), dict(n2.input_shapes))
            if n1.output_shapes != n2.output_shapes:
                changes["output_shapes"] = (dict(n1.output_shapes), dict(n2.output_shapes))
            if (n1.body is None) != (n2.body is None) or (
                n1.body is not None and n2.body is not None and n1.body.semantic_digest != n2.body.semantic_digest
            ):
                changes["body"] = (
                    n1.body.semantic_digest if n1.body is not None else None,
                    n2.body.semantic_digest if n2.body is not None else None,
                )
            b1 = tuple(b.semantic_digest for b in n1.branches) if n1.branches is not None else None
            b2 = tuple(b.semantic_digest for b in n2.branches) if n2.branches is not None else None
            if b1 != b2:
                changes["branches"] = (b1, b2)
            if changes:
                modified[nid] = changes

            if len(n1.output_shapes) <= 1 and len(n2.output_shapes) <= 1:
                out1 = next(iter(n1.output_shapes.values())) if n1.output_shapes else ()
                out2 = next(iter(n2.output_shapes.values())) if n2.output_shapes else ()
                if out1 != out2:
                    shape_deltas[nid] = (out1, out2)
            elif n1.output_shapes != n2.output_shapes:
                shape_deltas[nid] = (tuple(n1.output_shapes.values()), tuple(n2.output_shapes.values()))

    def _safe_profile(plan: ResolvedPlan) -> tuple[int, int]:
        try:
            prof = plan.profile(batch_size=1)
            return prof.total_parameters, prof.forward_flops
        except HNDLError:
            params, flops = 0, 0
            for node in plan.nodes:
                if node.op == LOOP_OP and node.body is not None:
                    bp, bf = _safe_profile(node.body)
                    params += bp
                    flops += bf * int(node.args.get("steps", 1))
                elif node.op == MOE_BLOCK_OP and node.body is not None:
                    bp, bf = _safe_profile(node.body)
                    num_experts = int(node.args.get("experts", 1))
                    top_k = int(node.args.get("top_k", 1))
                    x_s = node.input_shapes.get("x")
                    rdim = moe_block_router_dim(x_s, str(node.args.get("granularity", "sample"))) if x_s else 0
                    r_params = rdim * num_experts + (num_experts if node.args.get("router_bias") else 0)
                    params += r_params + num_experts * bp
                    flops += 2 * rdim * num_experts + top_k * bf
                elif node.op == ROUTE_BLOCK_OP and node.branches:
                    b_profs = [_safe_profile(branch) for branch in node.branches]
                    params += sum(bp for bp, _ in b_profs)
                    flops += round(sum(bf for _, bf in b_profs) / len(b_profs))
                elif node.op == TTT_BLOCK_OP and node.body is not None:
                    bp, bf = _safe_profile(node.body)
                    params += bp
                    flops += 3 * bf
                elif node.op == FLOW_BLOCK_OP and node.body is not None:
                    bp, bf = _safe_profile(node.body)
                    params += bp
                    x_s = node.input_shapes.get("x")
                    active = (max(0, int(x_s[1]) - 1) * int(x_s[2])) if (x_s and len(x_s) == 3 and type(x_s[1]) is int and type(x_s[2]) is int) else 0
                    per_elem = 8 if node.args.get("scale_clamp") is not None else 5
                    flops += bf + per_elem * active
                elif node.op == GRAD_BLOCK_OP and node.body is not None:
                    bp, bf = _safe_profile(node.body)
                    params += bp
                    flops += 3 * bf
                elif node.op == JVP_BLOCK_OP and node.body is not None:
                    bp, bf = _safe_profile(node.body)
                    params += bp
                    flops += 3 * bf
            return params, flops

    p1, f1 = _safe_profile(plan1)
    p2, f2 = _safe_profile(plan2)

    return PlanDiff(
        added_nodes=added,
        removed_nodes=removed,
        modified_nodes=MappingProxyType(modified),
        shape_deltas=MappingProxyType(shape_deltas),
        param_delta=p2 - p1,
        flop_delta=f2 - f1,
        same_digest=(plan1.semantic_digest == plan2.semantic_digest),
    )


def format_plan_table(plan: ResolvedPlan, label: str) -> str:
    """Render a formatted ASCII table representing a resolved plan."""
    lines = [contract_header(plan, label)]
    chain = _is_chain(plan)
    rows = [("index", "name", "operation", "input shape", "output shape")
            if chain else ("name", "operation", "input shapes", "output shapes")]
    for index, node in enumerate(plan.nodes):
        op_name = plan._operation_name(node.op) if hasattr(plan, "_operation_name") else (
            node.op.split("@")[0] if "@" in node.op else node.op
        )
        if node.op == LOOP_OP:
            op_name = f"loop(x{node.args.get('steps', '?')})"
        elif node.op == MOE_BLOCK_OP:
            op_name = f"moe_block({node.args.get('experts', '?')}x, top_k={node.args.get('top_k', '?')})"
        elif node.op == ROUTE_BLOCK_OP:
            n_br = len(node.branches) if node.branches is not None else "?"
            op_name = f"route_block({n_br}x, {node.args.get('granularity', 'token')})"
        elif node.op == TTT_BLOCK_OP:
            op_name = f"ttt_block(chunk={node.args.get('chunk_size', '?')}, loss={node.args.get('loss', 'l2')})"
        elif node.op == FLOW_BLOCK_OP:
            op_name = f"flow_block(reverse={bool(node.args.get('reverse', False))})"
        elif node.op == GRAD_BLOCK_OP:
            op_name = f"grad_block(create_graph={node.args.get('create_graph', 'auto')})"
        elif node.op == JVP_BLOCK_OP:
            op_name = (
                f"jvp_block(primals={node.args.get('num_primals', 1)}, "
                f"stop_tangent_grad={bool(node.args.get('stop_tangent_grad', False))})"
            )
        if chain:
            rows.append((str(index), node.id, op_name,
                         format_shape(next(iter(node.input_shapes.values()))),
                         format_shape(next(iter(node.output_shapes.values())))))
        else:
            inputs = ", ".join(f"{p}={node.inputs[p]}:{format_shape(s)}" for p, s in node.input_shapes.items())
            outputs = ", ".join(f"{p}={format_shape(s)}" for p, s in node.output_shapes.items())
            rows.append((node.id, op_name, inputs, outputs))
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines.extend("  ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip() for row in rows)
    return "\n".join(lines)
