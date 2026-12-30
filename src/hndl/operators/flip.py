"""Reverse the order of elements along a single non-batch axis."""

import torch
from torch import nn

from ..errors import HNDLError
from ..operator import Arg, Example, SUPPORTED_RANKS, operator


def _validate(args):
    if args["dim"] == 0:
        raise HNDLError("E_ARGUMENT", "flip cannot reverse the batch axis (dim=0)")


def _relation(s):
    shape = s.shape("x") or s.shape("out")
    if shape is None:
        return
    rank = len(shape)
    dim = s.args["dim"]
    resolved = dim + rank if dim < 0 else dim
    if resolved < 0 or resolved >= rank:
        s.error("E_ARGUMENT", f"flip dim={dim} is out of range for rank-{rank} tensor")
    if resolved == 0:
        s.error(
            "E_ARGUMENT",
            f"flip cannot reverse the batch axis (dim={dim} resolves to axis 0 for rank {rank})",
        )


def _reference(module):
    dim = module.dim

    def flip(x):
        resolved = dim + x.ndim if dim < 0 else dim
        idx = torch.arange(x.shape[resolved] - 1, -1, -1, device=x.device)
        return x.index_select(resolved, idx)

    return flip


@operator(
    "flip",
    summary="Reverse the order of elements along one non-batch axis.",
    shape="x[B, ...] -> out[B, ...]",
    relation=_relation,
    validate=_validate,
    reference=_reference,
    args={
        "dim": Arg(
            int,
            1,
            min=-(max(SUPPORTED_RANKS) - 1),
            max=max(SUPPORTED_RANKS) - 1,
            help="Non-batch axis to reverse; defaults to 1 and supports negative indexing.",
        ),
    },
    examples=[
        Example(
            "flip(1)",
            ("B", 8, 16),
            ("B", 8, 16),
            "Reverses token order along axis 1 of a sequence.",
        ),
        Example(
            "flip(-1)",
            ("B", 4, 6, 8),
            ("B", 4, 6, 8),
            "Negative indexing reverses the last axis of a rank-4 tensor.",
        ),
        Example(
            "linear()\nflip(1)",
            ("B", 6, 8),
            ("B", 6, 12),
            "Bidirectional inference propagates width 12 backward through flip.",
        ),
    ],
    category="shape",
)
class Flip(nn.Module):
    """``torch.flip(x, dims=(dim,))`` along one non-batch axis ``dim``.

    Supports ranks 2 through 5 and negative axis indexing, while rejecting the
    batch axis (``dim=0`` or a negative index resolving to 0). Stateless with
    zero parameters and zero FLOPs; exact self-inverse (``flip(flip(x, d), d) == x``).

    Composes with ``permute``, ``reshape``, ``concat(axis=0)``, ``mamba2``, and
    ``chunk(dim=0)`` to express multi-directional 2D cross-scans (VMamba,
    Vision-LSTM) and alternating scan reversals (TarFlow / STARFlow) without
    monolithic scan operators.
    """

    def __init__(self, dim=1):
        super().__init__()
        self.dim = int(dim)
        if self.dim == 0:
            raise HNDLError("E_ARGUMENT", "flip cannot reverse the batch axis (dim=0)")

    def forward(self, x):
        resolved = self.dim + x.ndim if self.dim < 0 else self.dim
        if resolved <= 0 or resolved >= x.ndim:
            raise HNDLError("E_ARGUMENT", f"flip dim={self.dim} is invalid for rank-{x.ndim} tensor")
        return torch.flip(x, dims=(resolved,))

    def extra_repr(self):
        return f"dim={self.dim}"
