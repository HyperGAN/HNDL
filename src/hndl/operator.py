"""The ``@operator`` declaration that every HNDL operation carries.

An operator is an ``nn.Module`` subclass decorated with its alias, a one-line
summary, a shape relation, scalar arguments with help text, and runnable
examples. The declaration is data: the resolver reads it without constructing
modules, the backend constructs the class from concrete arguments, and the
documentation generator renders it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
import inspect
import keyword
import math
import re
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from .errors import HNDLError
from .types import Immutable

if TYPE_CHECKING:
    from torch import nn

REQUIRED = object()
ELLIPSIS = "..."
MAX_PORTS = 32
MAX_ARGUMENTS = 64
MAX_SYMBOLS = 64
MAX_NAME_LENGTH = 64
MAX_DIMENSION_LITERAL = 2**31 - 1
MAX_INTEGER_ARGUMENT = 2**63 - 1
MAX_STRING_BYTES = 16_384
SUPPORTED_RANKS = (2, 3, 4, 5)
COMPUTE_DTYPES = ("float32", "float16", "bfloat16")
INDEX_DTYPES = ("int64", "int32", "bool")
PARAMETER_ROLES = frozenset({"projection_weight", "bias", "norm_scale", "norm_bias",
                             "residual_gate", "embedding", "operator_state"})
RESERVED = frozenset({"name", "policy", "init", "trainable"})
PAIR = "pair"
INTS = "ints"
STRS = "strs"
_TYPES = {int: "int", float: "float", bool: "bool", str: "str", PAIR: "pair", INTS: "ints", STRS: "strs"}
_RELEASE = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+\Z")
_IDENT = re.compile(r"[a-z][a-z0-9_]*\Z")
_SYMBOL = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
_PORT_SPEC = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*)([*?]?)\s*(?:\[([^\]]*)\])?\s*(?::\s*([A-Za-z0-9_]+))?\s*\Z")
_DTYPES = ("compute", "any") + COMPUTE_DTYPES + INDEX_DTYPES


def _registry_error(message: str) -> None:
    raise HNDLError("E_REGISTRY", message)


def _integer_in_range(value: Any, name: str, minimum: int | None, maximum: int | None) -> int:
    if type(value) is not int:
        raise HNDLError("E_ARGUMENT", f"{name} must have type int")
    if abs(value) > MAX_INTEGER_ARGUMENT:
        raise HNDLError("E_RESOURCE", f"{name} exceeds the supported integer argument bound")
    if minimum is not None and value < minimum:
        raise HNDLError("E_ARGUMENT", f"{name} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise HNDLError("E_ARGUMENT", f"{name} must be <= {maximum}")
    return value


@dataclass(frozen=True)
class Arg(Immutable):
    """One scalar operator argument.

    ``Arg(float, 1e-5, min=0, exclusive_min=True, help="...")`` describes a
    positive epsilon. Omit ``default`` to require the value; set
    ``inferable=True`` for a dimension the resolver may solve when omitted, and
    ``dim="D"`` to tie it to a shape symbol so it flows in both directions.
    Types are ``int``, ``float``, ``bool``, ``str``, ``"pair"`` (an int or two
    ints, normalized to a pair), ``"ints"`` (a tuple of ints) or ``"strs"``
    (a tuple of strings).

    ``since="0.7.0"`` marks an argument added to an operator after it was
    released, without bumping the operator's version. Its default must keep
    the released behavior: a node holding that default omits the argument from
    its resolved args, so plans that do not use it serialize and digest exactly
    as they did before it existed, and saved plans without it still load.
    """

    type: type | str
    default: Any = field(default=REQUIRED, repr=False)
    _: KW_ONLY
    min: int | float | None = None
    max: int | float | None = None
    exclusive_min: bool = False
    exclusive_max: bool = False
    help: str = ""
    inferable: bool = False
    dim: str | None = None
    positional: bool = True
    choices: Sequence[str] | None = None
    since: str | None = None

    def __post_init__(self):
        if self.type not in _TYPES:
            _registry_error("Arg type must be int, float, bool, str, 'pair', 'ints', or 'strs'")
        if type(self.help) is not str or not self.help.strip():
            _registry_error("Every Arg needs a non-empty help string")
        if type(self.inferable) is not bool or type(self.positional) is not bool:
            _registry_error("Arg flags must be booleans")
        if type(self.exclusive_min) is not bool or type(self.exclusive_max) is not bool:
            _registry_error("Arg exclusive-bound flags must be booleans")
        if self.inferable and self.has_default:
            _registry_error("An inferable argument cannot also declare a default")
        if self.since is not None:
            if type(self.since) is not str or not _RELEASE.fullmatch(self.since):
                _registry_error("Arg since must name the release that added it, for example since=\"0.7.0\"")
            if not self.has_default:
                _registry_error("An argument added after release (since=) needs a default that keeps the "
                                "released behavior")
        if self.dim is not None and (type(self.dim) is not str or not _SYMBOL.fullmatch(self.dim)):
            _registry_error("Arg dim must name a shape symbol")
        if self.dim is not None and self.type is not int:
            _registry_error("Only int arguments can bind to a shape symbol")
        numeric = self.type in (int, float, PAIR, INTS)
        for label, value, exclusive in (("min", self.min, self.exclusive_min), ("max", self.max, self.exclusive_max)):
            if exclusive and value is None:
                _registry_error(f"exclusive_{label} requires {label}")
            if value is not None:
                if not numeric:
                    _registry_error("Numeric bounds apply only to numeric arguments")
                if type(value) not in (int, float) or not math.isfinite(value):
                    _registry_error(f"{label} must be a finite numeric bound")
                if type(value) is int and abs(value) > MAX_INTEGER_ARGUMENT:
                    _registry_error(f"{label} exceeds the supported integer bound")
        if self.min is not None and self.max is not None:
            if self.min > self.max or (self.min == self.max and (self.exclusive_min or self.exclusive_max)):
                _registry_error("Arg bounds describe an empty interval")
        if self.type in (int, PAIR, INTS):
            lower = -MAX_INTEGER_ARGUMENT if self.min is None else math.ceil(self.min)
            upper = MAX_INTEGER_ARGUMENT if self.max is None else math.floor(self.max)
            if self.exclusive_min and lower == self.min:
                lower += 1
            if self.exclusive_max and upper == self.max:
                upper -= 1
            if lower > upper:
                _registry_error("Arg bounds admit no supported integer")
        if self.choices is not None:
            if self.type is not str or not isinstance(self.choices, (tuple, list)) or not self.choices:
                _registry_error("choices apply to str arguments and must be a non-empty sequence")
            if any(type(choice) is not str for choice in self.choices):
                _registry_error("choices must be strings")
            object.__setattr__(self, "choices", tuple(self.choices))
        if self.has_default:
            try:
                object.__setattr__(self, "default", self.validate(self.default, "default"))
            except HNDLError as exc:
                _registry_error(f"Invalid argument default: {exc.message}")

    @property
    def has_default(self):
        return self.default is not REQUIRED

    @property
    def required(self):
        return not self.has_default and not self.inferable

    def omitted(self, value):
        """Whether a resolved node leaves this argument out: it was added after
        release (``since``) and ``value`` is its default."""
        return self.since is not None and type(value) is type(self.default) and value == self.default

    @property
    def type_name(self):
        return _TYPES[self.type]

    def _bounds(self, value, name):
        if self.min is not None and (value < self.min or self.exclusive_min and value == self.min):
            raise HNDLError("E_ARGUMENT", f"{name} must be {'>' if self.exclusive_min else '>='} {self.min}")
        if self.max is not None and (value > self.max or self.exclusive_max and value == self.max):
            raise HNDLError("E_ARGUMENT", f"{name} must be {'<' if self.exclusive_max else '<='} {self.max}")

    def _element(self, value, name):
        if type(value) is not int:
            raise HNDLError("E_ARGUMENT", f"{name} must be an integer or a sequence of integers")
        if abs(value) > MAX_INTEGER_ARGUMENT:
            raise HNDLError("E_RESOURCE", f"{name} exceeds the supported integer argument bound")
        self._bounds(value, name)
        return value

    def _text(self, value, name):
        if type(value) is not str:
            raise HNDLError("E_ARGUMENT", f"{name} must have type str")
        if len(value) > MAX_STRING_BYTES:
            raise HNDLError("E_RESOURCE", f"{name} exceeds {MAX_STRING_BYTES} UTF-8 bytes")
        try:
            length = len(value.encode("utf-8"))
        except UnicodeEncodeError:
            raise HNDLError("E_ARGUMENT", f"{name} must be valid UTF-8 text") from None
        if length > MAX_STRING_BYTES:
            raise HNDLError("E_RESOURCE", f"{name} exceeds {MAX_STRING_BYTES} UTF-8 bytes")
        if self.choices is not None and value not in self.choices:
            raise HNDLError("E_ARGUMENT", f"{name} must be one of {', '.join(self.choices)}")
        return value

    def validate(self, value, name):
        if self.type is STRS:
            if type(value) is str or not isinstance(value, (list, tuple)):
                raise HNDLError("E_ARGUMENT", f"{name} must be a sequence of strings")
            if len(value) > MAX_PORTS:
                raise HNDLError("E_RESOURCE", f"{name} has too many entries")
            return tuple(self._text(item, name) for item in value)
        if self.type is PAIR:
            if type(value) is int:
                return (self._element(value, name),) * 2
            if isinstance(value, (list, tuple)) and len(value) == 2:
                return tuple(self._element(item, name) for item in value)
            raise HNDLError("E_ARGUMENT", f"{name} must be an integer or pair of integers")
        if self.type is INTS:
            if type(value) is int:
                return (self._element(value, name),)
            if not isinstance(value, (list, tuple)):
                raise HNDLError("E_ARGUMENT", f"{name} must be an integer or a sequence of integers")
            if len(value) > MAX_PORTS:
                raise HNDLError("E_RESOURCE", f"{name} has too many entries")
            return tuple(self._element(item, name) for item in value)
        if self.type is float:
            if type(value) not in (float, int):
                raise HNDLError("E_ARGUMENT", f"{name} must be a finite float, not {type(value).__name__}")
            try:
                value = float(value)
            except (OverflowError, ValueError):
                raise HNDLError("E_ARGUMENT", f"{name} must be finite") from None
            if not math.isfinite(value):
                raise HNDLError("E_ARGUMENT", f"{name} must be finite")
        elif name == "groups" and value == "depthwise":
            return "depthwise"
        elif type(value) is not self.type:
            raise HNDLError("E_ARGUMENT", f"{name} must have type {self.type.__name__}")
        if self.type is int and abs(value) > MAX_INTEGER_ARGUMENT:
            raise HNDLError("E_RESOURCE", f"{name} exceeds the supported integer argument bound")
        if self.type is str:
            self._text(value, name)
        if self.type in (int, float):
            self._bounds(value, name)
        return value


@dataclass(frozen=True)
class Sym(Immutable):
    """A positive node-local dimension symbol multiplied by a fixed integer."""

    name: str
    scale: int = 1


@dataclass(frozen=True)
class Port(Immutable):
    name: str
    pattern: tuple[str | Sym | int | None, ...] | None = None
    dtype: str = "compute"
    variadic: bool = False
    optional: bool = False


@dataclass(frozen=True)
class Policy(Immutable):
    """A named construction profile: hard requirements that fill omitted fields."""

    identity: str
    requires: Mapping[str, Any]

    def __post_init__(self) -> None:
        if type(self.identity) is not str or not self.identity:
            _registry_error("Policy identity must be a non-empty string")
        if not isinstance(self.requires, Mapping) or not self.requires:
            _registry_error("Policy requires must be a non-empty mapping")
        object.__setattr__(self, "requires", MappingProxyType(dict(self.requires)))


@dataclass(frozen=True)
class Example(Immutable):
    """A runnable configuration snippet rendered into the operator's docs.

    ``input_dtype`` names an integer graph input such as token ids. ``network``
    marks examples that download a checkpoint; the harness runs them only when
    network tests are selected and the docs render them without shape tables.
    """

    source: str
    input_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]]
    output_shape: tuple[int | str, ...] | Mapping[str, tuple[int | str, ...]]
    note: str = ""
    input_dtype: str | None = None
    network: bool = False

    def __post_init__(self):
        if type(self.source) is not str or not self.source.strip():
            _registry_error("Example source must be a non-empty configuration string")

        def _freeze_contract(contract, label):
            if isinstance(contract, Mapping):
                if not contract:
                    _registry_error(f"Example {label} must not be empty")
                frozen = {}
                for k, v in contract.items():
                    if not isinstance(k, str) or isinstance(v, str) or not isinstance(v, (tuple, list)):
                        _registry_error(f"Example {label}[{k!r}] must be a shape sequence")
                    frozen[k] = tuple(v)
                return frozen
            if isinstance(contract, str) or not isinstance(contract, (tuple, list)):
                _registry_error(f"Example {label} must be a shape sequence or mapping of shape sequences")
            return tuple(contract)

        object.__setattr__(self, "input_shape", _freeze_contract(self.input_shape, "input_shape"))
        object.__setattr__(self, "output_shape", _freeze_contract(self.output_shape, "output_shape"))
        if self.input_dtype is not None and self.input_dtype not in COMPUTE_DTYPES + INDEX_DTYPES:
            _registry_error(f"Example input_dtype must be one of {', '.join(COMPUTE_DTYPES + INDEX_DTYPES)}")
        if type(self.network) is not bool:
            _registry_error("Example network flag must be a boolean")

    inputs = property(lambda self: self.input_shape)
    outputs = property(lambda self: self.output_shape)


def _validate_name(name, kind):
    if type(name) is not str or len(name) > MAX_NAME_LENGTH or not _IDENT.fullmatch(name) or keyword.iskeyword(name):
        _registry_error(f"{kind} names must be non-keyword lowercase identifiers of at most {MAX_NAME_LENGTH} characters")
    if name in RESERVED:
        _registry_error(f"{kind} {name!r} conflicts with reserved frontend metadata")
    return name


def _parse_pattern(text, port):
    entries = [entry.strip() for entry in text.split(",")] if text.strip() else []
    if not entries:
        _registry_error(f"Shape pattern for {port} must list at least the batch axis")
    if len(entries) > 6:
        _registry_error(f"Shape pattern for {port} exceeds the supported rank")
    dims = []
    seen_ellipsis = False
    for axis, entry in enumerate(entries):
        if entry == ELLIPSIS:
            if axis == 0 or seen_ellipsis:
                _registry_error(f"Shape pattern for {port} may use ... once, after the batch axis")
            seen_ellipsis = True
            dims.append(ELLIPSIS)
            continue
        if entry == "B":
            if axis != 0:
                _registry_error("The batch symbol B is only valid at axis 0")
            dims.append("B")
            continue
        if axis == 0:
            _registry_error(f"Shape pattern for {port} must start with B")
        scale, name = 1, entry
        if "*" in entry:
            left, _, right = entry.partition("*")
            left, right = left.strip(), right.strip()
            if not left.isdigit():
                _registry_error(f"Scaled dimension must be written as k*Name, got {entry!r}")
            scale, name = int(left), right
            if not 1 <= scale <= MAX_DIMENSION_LITERAL:
                _registry_error("Dimension scale must be a positive bounded integer")
        if name.isdigit():
            if scale != 1:
                _registry_error("Literal dimensions cannot be scaled")
            value = int(name)
            if not 1 <= value <= MAX_DIMENSION_LITERAL:
                _registry_error("Dimension literals must be positive bounded integers")
            dims.append(value)
            continue
        if name == "B" or not _SYMBOL.fullmatch(name) or len(name) > MAX_NAME_LENGTH:
            _registry_error(f"Dimension {name!r} must be an identifier other than B")
        dims.append(Sym(name, scale))
    if not seen_ellipsis and len(dims) not in SUPPORTED_RANKS:
        ranks = ", ".join(map(str, SUPPORTED_RANKS))
        _registry_error(f"Shape pattern for {port} must have rank {ranks} including batch, or use ...")
    return tuple(dims)


def parse_shape(text):
    """Parse ``"x[B, D_in], y[B, D_in] -> out[B, D_out]"`` into ports."""
    if type(text) is not str or "->" not in text:
        _registry_error("shape must be a string of the form 'inputs -> outputs'")
    left, arrow, right = text.partition("->")
    if "->" in right:
        _registry_error("shape must contain exactly one ->")
    sides = []
    for side, is_input in ((left, True), (right, False)):
        ports = []
        # Split on commas outside brackets.
        depth, start, pieces = 0, 0, []
        for index, char in enumerate(side):
            if char == "[":
                depth += 1
            elif char == "]":
                depth -= 1
            elif char == "," and depth == 0:
                pieces.append(side[start:index])
                start = index + 1
        pieces.append(side[start:])
        for piece in pieces:
            if not piece.strip():
                if len(pieces) == 1:
                    continue
                _registry_error("Empty port entry in shape")
            match = _PORT_SPEC.fullmatch(piece)
            if match is None:
                _registry_error(f"Invalid port specification {piece.strip()!r}")
            name, marker, pattern, dtype = match.groups()
            _validate_name(name, "Port")
            is_variadic = marker == "*"
            is_optional = marker == "?"
            if is_optional and not is_input:
                _registry_error("Optional port marker '?' is only valid on input ports")
            if is_variadic and not is_input and pattern is not None:
                _registry_error("A variadic output port carries no shape pattern; constrain it with relation=")
            if dtype is not None and dtype not in _DTYPES:
                _registry_error(f"Unsupported port dtype {dtype!r}")
            ports.append(Port(name, None if pattern is None else _parse_pattern(pattern, name),
                              dtype or "compute", is_variadic, is_optional))
        if not 1 <= len(ports) <= MAX_PORTS:
            _registry_error(f"Declare between 1 and {MAX_PORTS} {'input' if is_input else 'output'} ports")
        names = [port.name for port in ports]
        if len(set(names)) != len(names):
            _registry_error("Port names must be unique within their input/output namespace")
        sides.append(tuple(ports))
    inputs, outputs = sides
    if sum(port.variadic for port in inputs) > 1 or any(port.variadic for port in inputs) and len(inputs) != 1:
        _registry_error("A variadic input must be the sole declared input port")
    if any(port.optional for port in inputs):
        seen_optional = False
        for port in inputs:
            if port.optional:
                seen_optional = True
            elif seen_optional:
                _registry_error("Optional input ports must follow all required input ports")
    if any(port.variadic for port in outputs) and len(outputs) != 1:
        _registry_error("A variadic output must be the sole declared output port")
    symbols = {dim.name for port in (*inputs, *outputs) if port.pattern
               for dim in port.pattern if isinstance(dim, Sym)}
    if len(symbols) > MAX_SYMBOLS:
        _registry_error(f"shape exceeds {MAX_SYMBOLS} distinct dimension symbols")
    return inputs, outputs, frozenset(symbols)


@dataclass(frozen=True)
class Operator(Immutable):
    """The registered declaration of one operation and its module class."""

    alias: str
    identity: str
    version: int
    summary: str
    doc: str
    category: str
    inputs: tuple[Port, ...]
    outputs: tuple[Port, ...]
    args: Mapping[str, Arg]
    symbols: frozenset[str]
    shape_text: str
    relation: Callable[[Any], None] | None = None
    relation_text: str = ""
    examples: tuple[Example, ...] = ()
    module: type[nn.Module] | None = None
    positional_rest: str | None = None
    outputs_from: str | None = None
    batch: str = "shared"
    policies: Mapping[str, Policy] = field(default_factory=dict)
    validate: Callable[..., None] | None = None
    finalize: Callable[..., Any] | None = None
    reference: Callable[..., Any] | None = None
    init_symbols: tuple[str, ...] = ()
    init_shapes: tuple[str, ...] = ()
    param_roles: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.param_roles, Mapping):
            _registry_error("param_roles must map relative parameter paths to roles")
        for path, role in self.param_roles.items():
            if not isinstance(path, str) or not all(re.fullmatch(r"[A-Za-z0-9_]+", part) for part in path.split(".")):
                _registry_error(f"Invalid parameter path {path!r} in param_roles")
            if not isinstance(role, str) or role not in PARAMETER_ROLES:
                _registry_error(f"Unknown parameter role {role!r} for {path!r}")
        object.__setattr__(self, "param_roles", MappingProxyType(dict(self.param_roles)))
        object.__setattr__(self, "args", MappingProxyType(dict(self.args)))
        object.__setattr__(self, "policies", MappingProxyType(dict(self.policies)))
        if self.positional_rest is not None:
            for name, arg in self.args.items():
                if name != self.positional_rest and getattr(arg, "positional", False):
                    raise HNDLError(
                        "E_SCHEMA",
                        f"Argument {name!r} cannot be positional when positional_rest ({self.positional_rest!r}) is used",
                    )
        object.__setattr__(self, "input_ports", tuple(port.name for port in self.inputs))
        object.__setattr__(self, "required_input_ports", tuple(port.name for port in self.inputs if not port.optional))
        object.__setattr__(self, "optional_input_ports", tuple(port.name for port in self.inputs if port.optional))
        object.__setattr__(self, "output_ports", tuple(port.name for port in self.outputs))
        pos_names = () if self.positional_rest is not None else tuple(name for name, arg in self.args.items() if arg.positional)
        object.__setattr__(self, "positional_names", pos_names)
        object.__setattr__(self, "required", tuple(name for name, arg in self.args.items() if arg.required))
        object.__setattr__(self, "_port_dtypes", {p.name: p.dtype for p in (*self.inputs, *self.outputs)})
        object.__setattr__(self, "_pattern_entries", tuple((port.name, port.pattern) for port in (*self.inputs, *self.outputs) if port.pattern is not None))
        object.__setattr__(self, "_dim_bound_args", {arg.dim: name for name, arg in self.args.items() if arg.dim is not None})

    @property
    def key(self) -> str:
        return f"{self.identity}@{self.version}"

    @property
    def variadic(self) -> str | None:
        return self.inputs[0].name if self.inputs and self.inputs[0].variadic else None

    @property
    def variadic_output(self) -> str | None:
        return self.outputs[0].name if self.outputs and self.outputs[0].variadic else None

    def input_ports_for(self, args: Mapping[str, Any], bound: Mapping[str, Any] | None = None) -> tuple[str, ...]:
        if self.variadic is not None:
            return tuple(f"{self.variadic}{i}" for i in range(args["input_count"]))
        if self.optional_input_ports and bound is not None:
            return tuple(port for port in self.input_ports if port in bound)
        return self.input_ports

    def output_ports_for(self, args: Mapping[str, Any]) -> tuple[str, ...]:
        """The output ports of one node: ``out0, out1, ...`` for a variadic output.

        The count comes from the argument named by ``outputs_from``: the length
        of a sequence argument, or the value of an ``int`` one. A count of zero
        leaves the single declared port, so an operator that only sometimes
        fans out keeps its ordinary ``out``.
        """
        prefix = self.variadic_output
        if prefix is None:
            return self.output_ports
        value = args.get(self.outputs_from)
        count = value if type(value) is int else len(value or ())
        return self.output_ports if count == 0 else tuple(f"{prefix}{i}" for i in range(count))

    def returns_tuple(self, args: Mapping[str, Any]) -> bool:
        """Whether a call produces a tuple of tensors, which clears current."""
        ports = self.output_ports_for(args)
        return len(ports) > 1 or ports != self.output_ports

    def _variadic_member(self, prefix: str | None, port: str) -> bool:
        return prefix is not None and port.startswith(prefix) and port[len(prefix):].isdigit()

    def port_dtype(self, port: str, compute: str) -> str:
        """The concrete dtype name of a port given the plan's compute dtype."""
        if self._variadic_member(self.variadic, port):
            declared = self.inputs[0].dtype
        elif self._variadic_member(self.variadic_output, port):
            declared = self.outputs[0].dtype
        else:
            declared = self._port_dtypes.get(port, "compute")
        return compute if declared == "compute" else declared

    @property
    def defaults(self) -> dict[str, Any]:
        return {name: arg.default for name, arg in self.args.items() if arg.has_default}


def _check_init_signature(cls, args, symbols):
    try:
        signature = inspect.signature(cls.__init__)
    except (TypeError, ValueError):
        return (), ()
    parameters = list(signature.parameters.values())[1:]
    accepts_var_keyword = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters)
    names = {p.name for p in parameters if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)}
    if not accepts_var_keyword:
        missing = [name for name in args if name not in names]
        if missing:
            _registry_error(f"{cls.__name__}.__init__ does not accept declared arguments: {', '.join(missing)}")
    requested_symbols, requested_shapes = [], []
    for parameter in parameters:
        if parameter.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if parameter.name in args:
            continue
        if parameter.name in ("input_shapes", "output_shapes"):
            requested_shapes.append(parameter.name)
        elif parameter.name in symbols:
            requested_symbols.append(parameter.name)
        elif parameter.default is inspect.Parameter.empty:
            _registry_error(f"{cls.__name__}.__init__ parameter {parameter.name!r} is neither a declared argument, "
                            "a shape symbol, nor input_shapes/output_shapes")
    return tuple(requested_symbols), tuple(requested_shapes)


def make_operator(
    cls: type[nn.Module],
    alias: str,
    *,
    identity: str | None = None,
    version: int = 1,
    summary: str = "",
    category: str = "other",
    relation: Callable[[Any], None] | None = None,
    shape_text: str | None = None,
    positional_rest: str | None = None,
    policies: Mapping[str, Policy] | None = None,
    validate: Callable[..., None] | None = None,
    finalize: Callable[..., Any] | None = None,
    reference: Callable[..., Any] | None = None,
    args: Mapping[str, Arg] | None = None,
    param_roles: Mapping[str, str] | None = None,
    shape: str = "",
    examples: Sequence[Example | tuple[Any, ...]] = (),
    outputs_from: str | None = None,
    batch: str = "shared",
) -> Operator:
    if not isinstance(alias, str) or not alias.isidentifier() or alias in ("x", "out") or alias.startswith("_"):
        _registry_error("Operator alias must be an identifier other than x/out without a leading underscore")
    if keyword.iskeyword(alias):
        _registry_error(f"Keyword cannot be an operator alias: {alias}")
    identity = alias if identity is None else identity
    if type(identity) is not str or not re.fullmatch(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*", identity):
        _registry_error("Operator identity must be lowercase dotted identifiers, for example example.silu")
    if type(version) is not int or isinstance(version, bool) or version < 1:
        _registry_error("Operator version must be a positive integer")
    if type(summary) is not str or not summary.strip():
        _registry_error(f"Operator {alias!r} needs a one-line summary")
    if type(category) is not str or not _IDENT.fullmatch(category.replace("-", "_")):
        _registry_error("Operator category must be a short lowercase identifier")
    if batch not in ("shared", "relation"):
        _registry_error('batch must be "shared" (the default) or "relation"')
    inputs, outputs, symbols = parse_shape(shape)
    if relation is not None and not callable(relation):
        _registry_error("relation must be a callable receiving the node view")
    if shape_text is not None and type(shape_text) is not str:
        _registry_error("shape_text must be a string describing the relation")
    for hook, label in ((validate, "validate"), (finalize, "finalize"), (reference, "reference")):
        if hook is not None and not callable(hook):
            _registry_error(f"{label} must be callable")
    args = {} if args is None else args
    if not isinstance(args, Mapping) or len(args) > MAX_ARGUMENTS:
        _registry_error(f"args must be a mapping with at most {MAX_ARGUMENTS} fields")
    port_names = {port.name for port in (*inputs, *outputs)}
    checked = {}
    for name, arg in args.items():
        _validate_name(name, "Argument")
        if name in port_names:
            _registry_error(f"Argument {name!r} conflicts with a port")
        if type(arg) is not Arg:
            _registry_error(f"Argument {name!r} must be an Arg declaration")
        if arg.dim is not None and arg.dim not in symbols:
            _registry_error(f"Argument {name!r} binds to unknown shape symbol {arg.dim!r}")
        checked[name] = arg
    bound = [name for name, arg in checked.items() if arg.dim is not None]
    if len({checked[name].dim for name in bound}) != len(bound):
        _registry_error("Two arguments cannot bind to the same shape symbol")
    if positional_rest is not None:
        if positional_rest not in checked or checked[positional_rest].type is not INTS:
            _registry_error("positional_rest must name an 'ints' argument")
        for name, arg in checked.items():
            if name != positional_rest and arg.positional:
                _registry_error(
                    f"Argument {name!r} cannot be positional when positional_rest ({positional_rest!r}) is used"
                )
    variadic = inputs[0].variadic if inputs else False
    if variadic and ("input_count" not in checked or checked["input_count"].type is not int):
        _registry_error("A variadic operator must declare an int argument named input_count")
    variadic_output = outputs[0].variadic if outputs else False
    if variadic_output and outputs_from is None:
        _registry_error("A variadic output must name the sequence argument fixing its port count with outputs_from")
    if outputs_from is not None:
        if not variadic_output:
            _registry_error("outputs_from applies to an operator that declares a variadic output port")
        if outputs_from not in checked or checked[outputs_from].type not in (int, INTS, STRS):
            _registry_error("outputs_from must name an 'int', 'ints', or 'strs' argument")
        if checked[outputs_from].type is int and (checked[outputs_from].min is None or checked[outputs_from].min < 0
                                                  or checked[outputs_from].max is None
                                                  or checked[outputs_from].max > MAX_PORTS):
            _registry_error(f"An int outputs_from argument must be bounded to 0..{MAX_PORTS} ports")
    policies = {} if policies is None else policies
    if not isinstance(policies, Mapping):
        _registry_error("policies must be a mapping of alias to Policy")
    for policy_alias, policy in policies.items():
        _validate_name(policy_alias, "Policy")
        if type(policy) is not Policy:
            _registry_error("policies values must be Policy declarations")
        unknown = set(policy.requires) - set(checked)
        if unknown:
            _registry_error(f"Policy {policy_alias!r} requires unknown arguments: {', '.join(sorted(unknown))}")
    normalized_examples = []
    for example in examples:
        if type(example) is Example:
            normalized_examples.append(example)
        elif isinstance(example, (tuple, list)) and 3 <= len(example) <= 6:
            normalized_examples.append(Example(*example))
        else:
            _registry_error("examples must be Example(source, input_shape, output_shape) entries")
    if not (inspect.isclass(cls) and hasattr(cls, "forward")):
        _registry_error("@operator decorates an nn.Module subclass with a forward method")
    init_symbols, init_shapes = _check_init_signature(cls, checked, symbols)
    doc = inspect.getdoc(cls) or ""
    return Operator(
        alias=alias, identity=identity, version=version, summary=summary.strip(), doc=doc, category=category,
        inputs=inputs, outputs=outputs, args=checked, symbols=symbols, shape_text=shape.strip(),
        relation=relation, relation_text=(shape_text or "").strip(), examples=tuple(normalized_examples),
        module=cls, positional_rest=positional_rest, outputs_from=outputs_from, batch=batch,
        policies=policies, validate=validate, finalize=finalize, reference=reference,
        init_symbols=init_symbols, init_shapes=init_shapes,
        param_roles={} if param_roles is None else param_roles,
    )


def operator(alias: str, **declaration: Any) -> Callable[[type[nn.Module]], type[nn.Module]]:
    """Declare an operation on the ``nn.Module`` class that implements it.

    The decorated class gains an ``__hndl_operator__`` attribute. Classes in
    ``hndl.operators`` are discovered as built-ins; other classes are added to
    a registry with ``registry.add(cls)`` or declared with
    ``@registry.operator(...)``.
    """

    def decorate(cls):
        cls.__hndl_operator__ = make_operator(cls, alias, **declaration)
        return cls

    return decorate


class NodeView:
    """The bounded solver facade a shape relation sees for one node."""

    def __init__(self, solver, node, spec):
        self._solver = solver
        self._node = node
        self.spec = spec
        self.args = solver.args[node.id]
        refs = dict(node.inputs)
        refs.update({port: f"node:{node.id}/{port}" for port in node.outputs})
        self._refs = refs
        self.inputs = tuple(node.inputs)
        self.outputs = tuple(node.outputs)
        self.policy = (node.source or {}).get("policy")

    def dtype(self, port):
        """The dtype name carried by a port's edge (inputs) or declared for an output."""
        return self._solver.dtypes.get(self._ref(port))

    def _ref(self, port):
        try:
            return self._refs[port]
        except KeyError:
            raise HNDLError("E_REGISTRY", f"Shape relation referenced unknown port {port!r}") from None

    def shape(self, port):
        """The known dimensions of a port (None entries unknown), or None."""
        shape = self._solver.shapes.get(self._ref(port))
        return None if shape is None else tuple(shape)

    def rank(self, port, rank):
        return tuple(self._solver.rank(self._ref(port), rank))

    def axis(self, port, axis, value, code="E_CONSTRAINT"):
        self._solver.axis(self._ref(port), axis, value, code)

    def batch(self, port):
        """The batch entry a port carries: ``"B"``, a multiple such as
        ``"2*B"``, a fixed integer batch, or ``None`` when it is not known."""
        shape = self.shape(port)
        return None if shape is None else shape[0]

    def share_batch(self, *ports):
        """Give every named port the one batch entry they share."""
        self._solver.share_batch([self._ref(port) for port in ports])

    def equal(self, left, right):
        self._solver.equal(self._ref(left), self._ref(right))

    def arg(self, name, value):
        self._solver.argument(self.args, name, value)

    def product(self, left, right):
        self._solver.product(self._ref(left), self._ref(right))

    def interval(self, port, axis, lower, upper):
        self._solver.interval(self._ref(port), axis, lower, upper)

    def error(self, code, message):
        self._solver.error(code, message)


__all__ = ["Arg", "Example", "NodeView", "Operator", "Policy", "Port", "Sym", "operator", "parse_shape",
           "make_operator", "REQUIRED", "PAIR", "INTS", "STRS", "ELLIPSIS", "SUPPORTED_RANKS", "COMPUTE_DTYPES",
           "INDEX_DTYPES"]
