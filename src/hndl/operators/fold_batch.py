"""Fold a static non-batch axis into the batch axis (axis 0)."""

from torch import nn

from ..errors import HNDLError
from ..operator import Arg, Example, SUPPORTED_RANKS, operator
from ..types import MAX_BATCH_MULTIPLE, batch_dimension, batch_units


def _validate(args):
    if args["axis"] == 0:
        raise HNDLError("E_ARGUMENT", "fold_batch cannot fold the batch axis (axis=0)")


def _relation(s):
    x_shape = s.shape("x")
    out_shape = s.shape("out")
    if x_shape is not None:
        in_rank = len(x_shape)
        if in_rank < 3:
            s.error(
                "E_CONSTRAINT",
                f"fold_batch requires input rank >= 3 (got rank {in_rank}) so output rank >= 2",
            )
        out_rank = in_rank - 1
    elif out_shape is not None:
        out_rank = len(out_shape)
        if out_rank >= max(SUPPORTED_RANKS):
            s.error(
                "E_CONSTRAINT",
                f"fold_batch output rank {out_rank} would require unsupported input rank {out_rank + 1}",
            )
        in_rank = out_rank + 1
    else:
        return

    axis = s.args["axis"]
    resolved = axis + in_rank if axis < 0 else axis
    if resolved < 0 or resolved >= in_rank:
        s.error("E_ARGUMENT", f"fold_batch axis={axis} is outside input rank {in_rank}")
    if resolved == 0:
        s.error(
            "E_ARGUMENT",
            f"fold_batch cannot fold the batch axis (axis={axis} resolves to axis 0 for rank {in_rank})",
        )

    s.rank("x", in_rank)
    s.rank("out", out_rank)
    x_shape = s.shape("x")
    out_shape = s.shape("out")

    for in_dim in range(1, in_rank):
        if in_dim == resolved:
            continue
        out_dim = in_dim if in_dim < resolved else in_dim - 1
        extent = x_shape[in_dim] if x_shape[in_dim] is not None else out_shape[out_dim]
        if extent is not None:
            s.axis("x", in_dim, extent)
            s.axis("out", out_dim, extent)

    in_batch = s.batch("x")
    out_batch = s.batch("out")
    folded = x_shape[resolved]
    reference = in_batch if in_batch is not None else out_batch
    if reference is None:
        return
    symbolic = type(reference) is str

    def entry(units):
        value = batch_dimension(units, symbolic)
        if value is None:
            s.error(
                "E_RESOURCE",
                f"fold_batch batch multiple {units} exceeds the maximum of {MAX_BATCH_MULTIPLE} plan batches",
            )
        return value

    if in_batch is not None and folded is not None:
        in_u = batch_units(in_batch)
        s.axis("out", 0, entry(in_u * folded))
    elif out_batch is not None and folded is not None:
        out_u = batch_units(out_batch)
        in_u, rem = divmod(out_u, folded)
        if rem != 0 or in_u < 1:
            s.error(
                "E_CONSTRAINT",
                f"fold_batch output batch {out_batch!r} is not divisible by folded axis extent {folded}",
            )
        s.axis("x", 0, entry(in_u))
    elif in_batch is not None and out_batch is not None:
        in_u = batch_units(in_batch)
        out_u = batch_units(out_batch)
        factor, rem = divmod(out_u, in_u)
        if rem != 0 or factor < 1:
            s.error(
                "E_CONSTRAINT",
                f"fold_batch output batch {out_batch!r} is not a positive multiple of input batch {in_batch!r}",
            )
        s.axis("x", resolved, factor)


def _reference(module):
    axis = module.axis

    def fold_batch(x):
        resolved = axis + x.ndim if axis < 0 else axis
        moved = x.movedim(resolved, 1)
        return moved.reshape(moved.shape[0] * moved.shape[1], *moved.shape[2:])

    return fold_batch


@operator(
    "fold_batch",
    summary="Fold one static non-batch axis into the batch axis (axis 0).",
    shape="x -> out",
    relation=_relation,
    validate=_validate,
    reference=_reference,
    batch="relation",
    shape_text="out[0] == x[axis]*x[0] (symbolic multiple k*B), dropping axis while preserving all other axes",
    args={
        "axis": Arg(
            int,
            1,
            min=-(max(SUPPORTED_RANKS) - 1),
            max=max(SUPPORTED_RANKS) - 1,
            help="Non-batch axis to fold into axis 0; defaults to 1 and supports negative indexing.",
        ),
    },
    examples=[
        Example(
            "fold_batch(1)\nlinear(16)\nunfold_batch(4, 1)",
            ("B", 4, 8, 12),
            ("B", 4, 8, 16),
            "Folds axis 1 (size 4) into batch [4*B, 8, 12] for a shared sequence op, then unfolds back.",
        ),
        Example(
            "fold_batch(2)\nlinear()\nunfold_batch(3, 2)",
            ("B", 5, 3, 8),
            ("B", 5, 3, 10),
            "Folds axis 2 into batch and infers projection width 10 backward through unfold_batch.",
        ),
        Example(
            "fold_batch(-2)\nlinear(6)\nunfold_batch(3, -2)",
            ("B", 2, 3, 4),
            ("B", 2, 3, 6),
            "Negative axis indexing folds the second-to-last axis into batch.",
        ),
    ],
    category="shape",
)
class FoldBatch(nn.Module):
    """Folds a static non-batch axis ``axis`` of extent ``k`` into axis 0,
    multiplying the symbolic batch dimension (e.g. ``[B, S, M, D]`` with
    ``axis=1`` becomes ``[S*B, M, D]``).

    Moves ``axis`` adjacent to axis 0 via ``movedim(axis, 1)`` before merging
    axes 0 and 1, so ``unfold_batch(k, axis)`` is its exact lossless inverse
    while preserving the relative order of all remaining axes. Supports stacking
    already-multiplied batches (``[m*B, S, ...] -> [(m*S)*B, ...]``) up to
    HNDL's batch multiple limit and trivially squeezes unit axes (``S == 1``).

    Pairing ``fold_batch`` with ``unfold_batch`` lets any existing 1D HNDL
    sequence operator (``attention``, ``transformer_block``, ``mamba2``,
    ``gated_delta_attention``, ``sdpa``, ``linear_attention``) execute over any
    axis of rank-4 or rank-5 multi-view, video, audio-codebook, or
    time-frequency tensors.
    """

    def __init__(self, axis=1):
        super().__init__()
        self.axis = int(axis)
        if self.axis == 0:
            raise HNDLError("E_ARGUMENT", "fold_batch cannot fold the batch axis (axis=0)")

    def forward(self, x):
        rank = x.ndim
        if rank < 3:
            raise HNDLError("E_CONSTRAINT", f"fold_batch requires input rank >= 3, got {rank}")
        resolved = self.axis + rank if self.axis < 0 else self.axis
        if resolved <= 0 or resolved >= rank:
            raise HNDLError("E_ARGUMENT", f"fold_batch axis={self.axis} is invalid for rank-{rank} tensor")
        moved = x if resolved == 1 else x.movedim(resolved, 1)
        return moved.reshape(moved.shape[0] * moved.shape[1], *moved.shape[2:])

    def extra_repr(self):
        return f"axis={self.axis}"
