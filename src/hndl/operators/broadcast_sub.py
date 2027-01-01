"""Elementwise difference of two equal-rank tensors with size-1 axis broadcasting."""

import torch
from torch import nn

from ..operator import Example, operator
from ..relations import broadcast


def _relation(s):
    broadcast(s, "broadcast_sub")


@operator(
    "broadcast_sub",
    summary="Elementwise difference of two tensors of equal rank, broadcasting size-1 axes.",
    shape="a, b -> out",
    relation=_relation,
    shape_text="equal rank and batch; per non-batch axis the extents are equal or one of them is 1; "
               "out takes the larger extent",
    reference=lambda module: torch.sub,
    examples=[
        Example(
            "h = linear(8)\ncenter = mean(h, 1, keepdim=True)\nbroadcast_sub(h, center)",
            ("B", 6, 4),
            ("B", 6, 8),
            "Centers every sequence position by subtracting its per-sample [B, 1, D] mean.",
        ),
        Example(
            "x_i = reshape(x, 6, 1, 3)\nx_j = reshape(x, 1, 6, 3)\nbroadcast_sub(x_i, x_j)",
            ("B", 6, 3),
            ("B", 6, 6, 3),
            "Computes all pairwise coordinate differences dx[b, i, j] = x[b, i] - x[b, j].",
        ),
        Example(
            "mean_map = adaptive_avg_pool(1)\nh = conv(x, 8, kernel_size=3, padding=1)\n"
            "m = conv(mean_map, 8, kernel_size=1)\nbroadcast_sub(h, m)",
            ("B", 3, 8, 8),
            ("B", 8, 8, 8),
            "Subtracts a [B, C, 1, 1] spatial bias from every position of a [B, C, H, W] map.",
        ),
    ],
    category="arithmetic",
)
class BroadcastSub(nn.Module):
    """``out = a - b`` with numpy-style broadcasting restricted to operands of
    **equal rank**. Use this for pairwise differences (such as ``[B, N, 1, 3] -
    [B, 1, N, 3] -> [B, N, N, 3]`` in geometric networks) or per-sample mean
    centering (``[B, T, D] - [B, 1, D]``); use `sub` when shapes must match
    without broadcasting.

    For every non-batch axis, the two extents must either match or one of them
    must be 1, and the output takes the larger extent. The batch axis is never
    broadcast and rank is never padded: operands of differing rank fail with
    ``E_CONSTRAINT``.

    Shape inference is bidirectional wherever the answer is unique. A known pair
    of inputs fixes the output; going backward, a known output plus one known
    operand fixes the other operand on any axis where the output is 1 or where
    the known operand is 1.

    The operator is stateless with no parameters or buffers, behaves identically
    in train and eval mode, and computes in the plan's compute dtype. Backward
    gradients reduce over broadcast axes deterministically via ``sum_to_size``.
    """

    def forward(self, a, b):
        return a - b
