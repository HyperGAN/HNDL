"""Unfold a static factor out of the batch axis (axis 0) into a new non-batch axis."""

from torch import nn

from ..errors import HNDLError
from ..operator import Arg, Example, MAX_DIMENSION_LITERAL, SUPPORTED_RANKS, operator
from ..types import MAX_BATCH_MULTIPLE, batch_dimension, batch_units


def _validate(args):
    if args["axis"] == 0:
        raise HNDLError("E_ARGUMENT", "unfold_batch cannot unfold into the batch axis (axis=0)")


def _relation(s):
    size = s.args["size"]
    axis = s.args["axis"]
    x_shape = s.shape("x")
    out_shape = s.shape("out")
    if x_shape is not None:
        in_rank = len(x_shape)
        if in_rank >= max(SUPPORTED_RANKS):
            s.error(
                "E_CONSTRAINT",
                f"unfold_batch output rank {in_rank + 1} exceeds the maximum supported rank {max(SUPPORTED_RANKS)}",
            )
        out_rank = in_rank + 1
    elif out_shape is not None:
        out_rank = len(out_shape)
        if out_rank < 3:
            s.error("E_CONSTRAINT", f"unfold_batch output rank must be >= 3, got {out_rank}")
        in_rank = out_rank - 1
    else:
        return

    resolved = axis + out_rank if axis < 0 else axis
    if resolved < 0 or resolved >= out_rank:
        s.error("E_ARGUMENT", f"unfold_batch axis={axis} is outside output rank {out_rank}")
    if resolved == 0:
        s.error(
            "E_ARGUMENT",
            f"unfold_batch cannot unfold into the batch axis (axis={axis} resolves to axis 0 for output rank {out_rank})",
        )

    s.rank("x", in_rank)
    s.rank("out", out_rank)
    s.axis("out", resolved, size)
    x_shape = s.shape("x")
    out_shape = s.shape("out")

    for in_dim in range(1, in_rank):
        out_dim = in_dim if in_dim < resolved else in_dim + 1
        extent = x_shape[in_dim] if x_shape[in_dim] is not None else out_shape[out_dim]
        if extent is not None:
            s.axis("x", in_dim, extent)
            s.axis("out", out_dim, extent)

    in_batch = s.batch("x")
    out_batch = s.batch("out")
    reference = in_batch if in_batch is not None else out_batch
    if reference is None:
        return
    symbolic = type(reference) is str

    def entry(units):
        value = batch_dimension(units, symbolic)
        if value is None:
            s.error(
                "E_RESOURCE",
                f"unfold_batch batch multiple {units} exceeds the maximum of {MAX_BATCH_MULTIPLE} plan batches",
            )
        return value

    if in_batch is not None:
        out_u, rem = divmod(batch_units(in_batch), size)
        if rem != 0 or out_u < 1:
            s.error(
                "E_CONSTRAINT",
                f"unfold_batch cannot divide batch {in_batch!r} by size={size}; "
                f"input batch must be a multiple of {size}",
            )
        s.axis("out", 0, entry(out_u))
    else:
        in_u = batch_units(out_batch) * size
        s.axis("x", 0, entry(in_u))


def _reference(module):
    size, axis = module.size, module.axis

    def unfold_batch(x):
        out_rank = x.ndim + 1
        resolved = axis + out_rank if axis < 0 else axis
        unfolded = x.reshape(x.shape[0] // size, size, *x.shape[1:])
        return unfolded if resolved == 1 else unfolded.movedim(1, resolved)

    return unfold_batch


@operator(
    "unfold_batch",
    summary="Unfold a static factor out of the batch axis (axis 0) into a new non-batch axis.",
    shape="x -> out",
    relation=_relation,
    validate=_validate,
    reference=_reference,
    batch="relation",
    shape_text="x[0] == size*out[0] (symbolic multiple); out inserts an axis of length size at axis (rank <= 5)",
    args={
        "size": Arg(
            int,
            min=1,
            max=MAX_DIMENSION_LITERAL,
            help="Positive factor to split out of axis 0 into the newly inserted output axis.",
        ),
        "axis": Arg(
            int,
            1,
            min=-(max(SUPPORTED_RANKS) - 1),
            max=max(SUPPORTED_RANKS) - 1,
            help="Target non-batch axis in the output for the unfolded dimension; defaults to 1 and supports negative indexing.",
        ),
    },
    examples=[
        Example(
            "fold_batch(1)\nattention(2)\nunfold_batch(3, 1)",
            ("B", 3, 6, 8),
            ("B", 3, 6, 8),
            "Runs 1D attention independently over each of 3 frames and restores [B, 3, 6, 8].",
        ),
        Example(
            "fold_batch(2)\nlinear()\nunfold_batch(4, 2)",
            ("B", 2, 4, 6),
            ("B", 2, 4, 12),
            "Restores the folded axis at position 2 while propagating width 12 backward.",
        ),
        Example(
            "fold_batch(-1)\nlinear(5)\nunfold_batch(2, -1)",
            ("B", 3, 4, 2),
            ("B", 3, 5, 2),
            "Negative axis indexing unfolds the factor back to the last axis.",
        ),
    ],
    category="shape",
)
class UnfoldBatch(nn.Module):
    """Exact inverse of ``fold_batch``: splits a static factor ``size`` out of
    symbolic axis 0 (``(size*m)*B -> m*B`` or ``size*B -> B``) into a new
    non-batch axis at ``axis``.

    Implemented as ``x.reshape(x.shape[0] // size, size, *x.shape[1:])``
    followed by ``movedim(1, axis)`` when ``axis != 1``. Shape inference is
    fully bidirectional: a known output shape ``[B, S, M, D]`` propagates
    ``[S*B, M, D]`` backward to upstream layers.
    """

    def __init__(self, size, axis=1):
        super().__init__()
        self.size = int(size)
        if self.size < 1:
            raise HNDLError("E_ARGUMENT", f"unfold_batch size must be >= 1, got {self.size}")
        self.axis = int(axis)
        if self.axis == 0:
            raise HNDLError("E_ARGUMENT", "unfold_batch cannot unfold into the batch axis (axis=0)")

    def forward(self, x):
        out_rank = x.ndim + 1
        if out_rank > max(SUPPORTED_RANKS):
            raise HNDLError(
                "E_CONSTRAINT",
                f"unfold_batch output rank {out_rank} exceeds maximum supported rank {max(SUPPORTED_RANKS)}",
            )
        resolved = self.axis + out_rank if self.axis < 0 else self.axis
        if resolved <= 0 or resolved >= out_rank:
            raise HNDLError("E_ARGUMENT", f"unfold_batch axis={self.axis} is invalid for output rank {out_rank}")
        batch_total = x.shape[0]
        if batch_total % self.size != 0:
            raise HNDLError(
                "E_RUNTIME",
                f"unfold_batch: axis 0 extent {batch_total} is not divisible by size={self.size}",
            )
        unfolded = x.reshape(batch_total // self.size, self.size, *x.shape[1:])
        return unfolded if resolved == 1 else unfolded.movedim(1, resolved)

    def extra_repr(self):
        return f"size={self.size}, axis={self.axis}"
