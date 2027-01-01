"""Static two-input Einstein summation tensor contraction across ranks 2--5."""

import re

import torch
from torch import nn

from ..errors import HNDLError
from ..operator import Arg, Example, SUPPORTED_RANKS, operator

_SUBSCRIPT_RE = re.compile(r"^[a-z]+$")


def _parse_equation(equation: str) -> tuple[str, str, str]:
    """Validate and split a static 2-input HNDL einsum equation ``a_sub,b_sub->out_sub``."""
    if type(equation) is not str or not equation:
        raise HNDLError("E_ARGUMENT", "einsum equation must be a non-empty string")
    if equation.count("->") != 1:
        raise HNDLError(
            "E_ARGUMENT",
            f"einsum equation {equation!r} must contain exactly one '->' separating inputs and output",
        )
    lhs, out_sub = equation.split("->")
    if lhs.count(",") != 1:
        raise HNDLError(
            "E_ARGUMENT",
            f"einsum equation {equation!r} must specify exactly two operands separated by ','",
        )
    a_sub, b_sub = lhs.split(",")
    for label, sub in (("first operand", a_sub), ("second operand", b_sub), ("output", out_sub)):
        if not _SUBSCRIPT_RE.fullmatch(sub):
            raise HNDLError(
                "E_ARGUMENT",
                f"einsum {label} subscript {sub!r} in {equation!r} must use only lowercase ASCII letters (a-z)",
            )
        if len(sub) not in SUPPORTED_RANKS:
            raise HNDLError(
                "E_ARGUMENT",
                f"einsum {label} subscript {sub!r} has rank {len(sub)}, outside supported ranks {SUPPORTED_RANKS}",
            )
    batch_sym = a_sub[0]
    if b_sub[0] != batch_sym or out_sub[0] != batch_sym:
        raise HNDLError(
            "E_ARGUMENT",
            f"einsum equation {equation!r} must preserve batch symbol {batch_sym!r} as leading axis 0 on a, b, and out",
        )
    for label, sub in (("a", a_sub), ("b", b_sub), ("out", out_sub)):
        if batch_sym in sub[1:]:
            raise HNDLError(
                "E_ARGUMENT",
                f"einsum equation {equation!r} cannot reuse batch symbol {batch_sym!r} on a non-batch axis of {label}",
            )
    if len(set(out_sub)) != len(out_sub):
        raise HNDLError(
            "E_ARGUMENT",
            f"einsum output subscript {out_sub!r} in {equation!r} cannot contain duplicate symbols",
        )
    input_syms = set(a_sub) | set(b_sub)
    unknown = sorted(set(out_sub) - input_syms)
    if unknown:
        raise HNDLError(
            "E_ARGUMENT",
            f"einsum output subscript {out_sub!r} references symbol(s) {unknown!r} not present in inputs",
        )
    return a_sub, b_sub, out_sub


def _validate(args):
    _parse_equation(args["equation"])


def _relation(s):
    equation = s.args["equation"]
    a_sub, b_sub, out_sub = _parse_equation(equation)

    s.rank("a", len(a_sub))
    s.rank("b", len(b_sub))
    s.rank("out", len(out_sub))

    shapes = {"a": s.shape("a"), "b": s.shape("b"), "out": s.shape("out")}
    sym_extents: dict[str, tuple[int, str, int]] = {}
    for port, sub in (("a", a_sub), ("b", b_sub), ("out", out_sub)):
        sh = shapes[port]
        for ax in range(1, len(sub)):
            ext = sh[ax]
            if ext is None:
                continue
            sym = sub[ax]
            prev = sym_extents.get(sym)
            if prev is None:
                sym_extents[sym] = (ext, port, ax)
            elif prev[0] != ext:
                s.error(
                    "E_CONSTRAINT",
                    f"einsum {equation!r} symbol {sym!r} has conflicting extents "
                    f"{prev[0]} ({prev[1]}[{prev[2]}]) and {ext} ({port}[{ax}])",
                )

    for port, sub in (("a", a_sub), ("b", b_sub), ("out", out_sub)):
        for ax in range(1, len(sub)):
            entry = sym_extents.get(sub[ax])
            if entry is not None:
                s.axis(port, ax, entry[0])


def _reference(module):
    eq = module.equation

    def run(a, b):
        return torch.einsum(eq, a, b)

    return run


@operator(
    "einsum",
    summary="Static two-input Einstein summation contraction across ranks 2--5.",
    shape="a, b -> out",
    relation=_relation,
    validate=_validate,
    reference=_reference,
    shape_text="ranks and non-batch axes match the subscript symbols of equation; batch axis 0 is shared across a, b, and out",
    args={
        "equation": Arg(
            str,
            help="Explicit two-operand Einstein summation string with lowercase ASCII letters "
                 "and shared leading batch symbol (e.g. 'bikc,bjkc->bijc').",
        ),
    },
    examples=[
        Example(
            "einsum(x, x, \"bikc,bjkc->bijc\")",
            ("B", 4, 4, 8),
            ("B", 4, 4, 8),
            "AlphaFold 3 / Boltz-2 Triangle Multiplicative Update (Outgoing): contracts shared edge k.",
        ),
        Example(
            "einsum(x, x, \"bkic,bkjc->bijc\")",
            ("B", 4, 4, 8),
            ("B", 4, 4, 8),
            "Triangle Multiplicative Update (Incoming): contracts incoming edge k.",
        ),
        Example(
            "op = einsum(x, x, \"bsic,bsjd->bijcd\")\nreshape(op, 4, 4, 16)",
            ("B", 3, 4, 4),
            ("B", 4, 4, 16),
            "Outer Product Mean contraction producing a rank-5 [B, N, N, C, D] pairwise tensor.",
        ),
        Example(
            "a = linear(x)\neinsum(a, x, \"bik,bjk->bij\")",
            ("B", 4, 6),
            ("B", 4, 4),
            "Bidirectional symbol solving infers the linear width k=6 from operand b.",
        ),
    ],
    category="arithmetic",
)
class Einsum(nn.Module):
    """Computes ``torch.einsum(equation, a, b)`` for a static, explicit
    two-operand Einstein summation across HNDL ranks 2 through 5.

    ``equation`` must have the form ``"<a_sub>,<b_sub>-><out_sub>"`` where each
    subscript uses lowercase ASCII letters (``a-z``), has length in ``2..5``,
    shares the same leading batch symbol on axis 0 of ``a``, ``b``, and ``out``
    (never reused on any non-batch axis), has no duplicate output symbols, and
    only references input symbols in ``out_sub``.

    Every subscript letter acts as a bidirectional dimension symbol during plan
    resolution: a known extent on any operand or on the output propagates to
    every other axis bearing the same letter, and disagreements fail at
    resolution time with ``E_CONSTRAINT``.

    Unifies pairwise and relational contractions such as AlphaFold 3 / Boltz-2
    Triangle Multiplicative Updates (``"bikc,bjkc->bijc"``,
    ``"bkic,bkjc->bijc"``), Outer Product Mean (``"bsic,bsjd->bijcd"``), and
    Transolver physics slice aggregation/deslicing (``"bhnm,bhnd->bhmd"``,
    ``"bhnm,bhmd->bhnd"``). Stateless with zero parameters; analytical FLOPs are
    ``2 * prod(unique_dims)``. Supports ``fwAD``, ``torch.compile(fullgraph=True)``,
    and standalone PyTorch export.
    """

    def __init__(self, equation):
        super().__init__()
        self._a_sub, self._b_sub, self._out_sub = _parse_equation(equation)
        self.equation = equation

    def forward(self, a, b):
        if a.ndim != len(self._a_sub):
            raise HNDLError(
                "E_CONSTRAINT",
                f"einsum {self.equation!r} expects rank {len(self._a_sub)} for operand a, got {a.ndim}",
            )
        if b.ndim != len(self._b_sub):
            raise HNDLError(
                "E_CONSTRAINT",
                f"einsum {self.equation!r} expects rank {len(self._b_sub)} for operand b, got {b.ndim}",
            )
        return torch.einsum(self.equation, a, b)

    def extra_repr(self):
        return f"equation={self.equation!r}"
