"""Stack two or more equal-shape tensors along a new non-batch axis."""

import torch
from torch import nn

from ..operator import Arg, Example, MAX_PORTS, SUPPORTED_RANKS, operator


def _relation(s):
    refs = tuple(s.inputs)
    known_in = next((s.shape(port) for port in refs if s.shape(port) is not None), None)
    out_shape = s.shape("out")
    if known_in is not None:
        in_rank = len(known_in)
        out_rank = in_rank + 1
    elif out_shape is not None:
        out_rank = len(out_shape)
        in_rank = out_rank - 1
    else:
        return

    if out_rank > max(SUPPORTED_RANKS):
        s.error(
            "E_CONSTRAINT",
            f"stack output rank {out_rank} exceeds the maximum supported rank {max(SUPPORTED_RANKS)}",
        )
    if in_rank < min(SUPPORTED_RANKS):
        s.error(
            "E_CONSTRAINT",
            f"stack input rank {in_rank} is below the minimum supported rank {min(SUPPORTED_RANKS)}",
        )

    axis = s.args["axis"]
    resolved = axis + out_rank if axis < 0 else axis
    if not 0 <= resolved < out_rank:
        s.error("E_ARGUMENT", f"stack axis {axis} is outside output rank {out_rank}")
    if resolved == 0:
        s.error("E_ARGUMENT", f"stack axis {axis} resolves to the batch axis 0; stack must insert a non-batch axis")

    for port in refs:
        s.rank(port, in_rank)
    s.rank("out", out_rank)
    s.axis("out", resolved, len(refs))

    out_shape = s.shape("out")
    for in_dim in range(1, in_rank):
        out_dim = in_dim if in_dim < resolved else in_dim + 1
        extent = next(
            (s.shape(port)[in_dim] for port in refs if s.shape(port)[in_dim] is not None),
            out_shape[out_dim],
        )
        for port in refs:
            s.axis(port, in_dim, extent)
        s.axis("out", out_dim, extent)


def _reference(module):
    axis = module.axis

    def stack(*xs):
        return torch.stack(xs, dim=axis)

    return stack


@operator(
    "stack",
    summary="Stack two or more equal-shape tensors along a new non-batch axis.",
    shape="x* -> out",
    relation=_relation,
    reference=_reference,
    shape_text="all inputs share the same shape; out inserts a new axis of length input_count at axis (rank <= 5)",
    args={
        "input_count": Arg(
            int,
            min=2,
            max=MAX_PORTS,
            positional=False,
            help="Number of tensors stacked; set from the call.",
        ),
        "axis": Arg(
            int,
            -2,
            min=-max(SUPPORTED_RANKS),
            max=max(SUPPORTED_RANKS) - 1,
            positional=False,
            help="New axis to insert in the output; negative indices count from the output rank and axis 0 is forbidden.",
        ),
    },
    examples=[
        Example(
            "a = linear(8)\nb = linear(x, 8)\nstack(a, b)",
            ("B", 4, 6),
            ("B", 4, 2, 8),
            "Default axis=-2 stacks two [B, T, D] branches into [B, T, 2, D].",
        ),
        Example(
            "a = linear()\nb = linear(x)\nstack(a, b, axis=-1)",
            ("B", 6),
            ("B", 10, 2),
            "Backward inference fixes both projection widths to 10.",
        ),
        Example(
            "a = conv(4, kernel_size=1)\nb = conv(x, 4, kernel_size=1)\nstack(a, b, axis=1)",
            ("B", 3, 4, 4),
            ("B", 2, 4, 4, 4),
            "Stacks two rank-4 feature maps into a rank-5 tensor along axis 1.",
        ),
    ],
    category="shape",
)
class Stack(nn.Module):
    """``torch.stack(inputs, dim=axis)``: joins ``input_count`` tensors of
    identical shape along a newly inserted non-batch axis, raising the rank by
    one.

    Peer of ``concat``: whereas ``concat`` joins tensors along an existing
    axis without changing rank, ``stack`` creates a new branch or stream axis
    of extent ``input_count`` (between 2 and 32). Negative ``axis`` indices
    count backward from the output rank, so the default ``axis=-2`` stacks
    ``[B, T, D]`` sequences into ``[B, T, K, D]`` and ``[B, D]`` vectors into
    ``[B, K, D]``.

    Inserting at the batch axis ``0`` (whether via ``axis=0`` or a negative
    index that resolves to ``0``) is rejected with ``E_ARGUMENT`` so the batch
    axis always remains axis 0. Stacking rank-5 tensors would exceed HNDL's
    maximum supported rank of 5 and is rejected with ``E_CONSTRAINT``.

    Shape inference is bidirectional across all inputs and the output. The
    operator has no parameters and no buffers, behaves identically in train
    and eval mode, and is tokenwise streaming-safe whenever the inserted axis
    is at least 2 (preserving the sequence axis 1).
    """

    def __init__(self, input_count, axis=-2):
        super().__init__()
        self.input_count = int(input_count)
        self.axis = int(axis)

    def forward(self, *xs):
        return torch.stack(xs, dim=self.axis)

    def extra_repr(self):
        return f"input_count={self.input_count}, axis={self.axis}"
