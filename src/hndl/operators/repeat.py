"""Repeat elements or tile a tensor along one axis (including symbolic batch axis 0)."""

import torch
from torch import nn

from ..errors import HNDLError
from ..operator import Arg, Example, MAX_DIMENSION_LITERAL, SUPPORTED_RANKS, operator
from ..types import MAX_BATCH_MULTIPLE, batch_dimension, batch_units


def _relation(s):
    repeats = s.args["repeats"]
    dim = s.args["dim"]
    x_shape = s.shape("x")
    out_shape = s.shape("out")
    rank = len(x_shape) if x_shape is not None else (len(out_shape) if out_shape is not None else None)
    if rank is None:
        return

    resolved = dim + rank if dim < 0 else dim
    if resolved < 0 or resolved >= rank:
        s.error("E_ARGUMENT", f"repeat dim={dim} is outside tensor rank {rank}")

    s.rank("x", rank)
    s.rank("out", rank)
    x_shape = s.shape("x")
    out_shape = s.shape("out")

    for axis in range(1, rank):
        if axis == resolved:
            in_ext = x_shape[axis]
            out_ext = out_shape[axis]
            if in_ext is not None:
                product = in_ext * repeats
                if product > MAX_DIMENSION_LITERAL:
                    s.error(
                        "E_RESOURCE",
                        f"repeat output extent {product} on dim {resolved} exceeds the maximum dimension literal",
                    )
                s.axis("out", axis, product)
            if out_ext is not None:
                in_val, rem = divmod(out_ext, repeats)
                if rem != 0 or in_val < 1:
                    s.error(
                        "E_CONSTRAINT",
                        f"repeat output extent {out_ext} on dim {resolved} is not divisible by repeats={repeats}",
                    )
                s.axis("x", axis, in_val)
        else:
            extent = x_shape[axis] if x_shape[axis] is not None else out_shape[axis]
            if extent is not None:
                s.axis("x", axis, extent)
                s.axis("out", axis, extent)

    if resolved != 0:
        s.share_batch("x", "out")
        return

    in_batch = s.batch("x")
    out_batch = s.batch("out")
    reference = in_batch if in_batch is not None else out_batch
    if reference is None:
        return
    symbolic = type(reference) is str

    def entry(units):
        if not symbolic and units > MAX_DIMENSION_LITERAL:
            s.error(
                "E_RESOURCE",
                f"repeat batch extent {units} exceeds the maximum dimension literal",
            )
        value = batch_dimension(units, symbolic)
        if value is None:
            s.error(
                "E_RESOURCE",
                f"repeat batch multiple {units} exceeds the maximum of {MAX_BATCH_MULTIPLE} plan batches",
            )
        return value

    if in_batch is not None:
        s.axis("out", 0, entry(batch_units(in_batch) * repeats))
    if out_batch is not None:
        in_u, rem = divmod(batch_units(out_batch), repeats)
        if rem != 0 or in_u < 1:
            s.error(
                "E_CONSTRAINT",
                f"repeat output batch {out_batch!r} is not divisible by repeats={repeats}",
            )
        s.axis("x", 0, entry(in_u))


def _reference(module):
    repeats = module.repeats
    dim = module.dim
    interleave = module.interleave

    def run(x):
        resolved = dim + x.ndim if dim < 0 else dim
        if interleave:
            return torch.repeat_interleave(x, repeats, dim=resolved)
        sizes = [1] * x.ndim
        sizes[resolved] = repeats
        return x.repeat(*sizes)

    return run


@operator(
    "repeat",
    summary="Repeat or tile a tensor along one axis, including the symbolic batch axis.",
    shape="x -> out",
    relation=_relation,
    reference=_reference,
    batch="relation",
    shape_text="out[dim] == repeats * x[dim] (including symbolic batch multiple k*B when dim == 0); "
               "every other axis is unchanged",
    args={
        "repeats": Arg(
            int,
            min=1,
            max=MAX_DIMENSION_LITERAL,
            help="Positive number of times to repeat along dim.",
        ),
        "dim": Arg(
            int,
            1,
            min=-max(SUPPORTED_RANKS),
            max=max(SUPPORTED_RANKS) - 1,
            help="Axis to repeat along; defaults to 1 and supports negative indexing, including axis 0 (batch).",
        ),
        "interleave": Arg(
            bool,
            False,
            positional=False,
            help="When True, repeat each element consecutively (repeat_interleave); "
                 "when False, tile the entire axis blockwise (repeat).",
        ),
    },
    examples=[
        Example(
            "h = reshape(x, 4, 1, 6)\nrepeat(h, 4, dim=2)",
            ("B", 4, 6),
            ("B", 4, 4, 6),
            "Expands [B, N, 1, D] to [B, N, N, D] for pairwise edge feature construction.",
        ),
        Example(
            "repeat(x, 3, dim=-1, interleave=True)",
            ("B", 4, 2),
            ("B", 4, 6),
            "Interleaves each feature element 3 times along the last axis via negative indexing.",
        ),
        Example(
            "z = fold_batch(x, 1)\n"
            "b = linear(z, 2)\n"
            "b = permute(unfold_batch(b, 4, 1), 3, 1, 2)\n"
            "b_tiled = repeat(b, 4, dim=0, interleave=True)\n"
            "q = linear(z, 8)\nk = linear(z, 8)\nv = linear(z, 8)\n"
            "y = sdpa(q, k, v, 2, attn_bias=b_tiled)\n"
            "unfold_batch(y, 4, 1)",
            ("B", 4, 4, 8),
            ("B", 4, 4, 8),
            "Tiles a [B, H, N, N] pair bias to [N*B, H, N, N] with interleave=True to align with fold_batch(1) "
            "and sdpa(..., attn_bias=...) for Triangle Self-Attention.",
        ),
        Example(
            "linear()\nrepeat(2, dim=2)",
            ("B", 4, 6),
            ("B", 4, 16),
            "Bidirectional shape inference divides the output width 16 by repeats=2 to infer linear width 8.",
        ),
    ],
    category="shape",
)
class Repeat(nn.Module):
    """Repeats a tensor ``repeats`` times along axis ``dim`` across ranks 2--5.

    When ``interleave=False`` (default), tiles the full axis blockwise via
    ``x.repeat(...)`` (e.g. ``[a, b] -> [a, b, a, b]``). When
    ``interleave=True``, repeats each slice consecutively via
    ``x.repeat_interleave(repeats, dim=dim)`` (e.g. ``[a, b] -> [a, a, b, b]``).

    When ``dim`` resolves to axis 0 (the batch axis), the output carries the
    multiplied symbolic batch dimension ``(repeats * m)*B`` (matching
    `fold_batch`). In particular, ``repeat(bias, N, dim=0, interleave=True)``
    maps ``[B, H, N, N] -> [N*B, H, N, N]`` so sample ``b``'s bias aligns with
    every ``(b, i)`` slice produced by ``fold_batch(z, 1)``.

    Shape inference is fully bidirectional on every axis (including symbolic
    batch multiples): an output extent not divisible by ``repeats`` fails with
    ``E_CONSTRAINT`` at resolution time. Stateless with zero parameters and
    zero FLOPs; supports ``torch.compile(fullgraph=True)``, ``torch.export``,
    and forward-mode AD.
    """

    def __init__(self, repeats, dim=1, interleave=False):
        super().__init__()
        self.repeats = int(repeats)
        if self.repeats < 1:
            raise HNDLError("E_ARGUMENT", f"repeat repeats must be >= 1, got {self.repeats}")
        self.dim = int(dim)
        self.interleave = bool(interleave)

    def forward(self, x):
        rank = x.ndim
        resolved = self.dim + rank if self.dim < 0 else self.dim
        if resolved < 0 or resolved >= rank:
            raise HNDLError("E_ARGUMENT", f"repeat dim={self.dim} is invalid for rank-{rank} tensor")
        if self.repeats == 1:
            return x
        if self.interleave:
            return x.repeat_interleave(self.repeats, dim=resolved)
        sizes = [1] * rank
        sizes[resolved] = self.repeats
        return x.repeat(*sizes)

    def extra_repr(self):
        return f"repeats={self.repeats}, dim={self.dim}, interleave={self.interleave}"
