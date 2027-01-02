"""Elementwise square root with optional stability epsilon."""

import torch
from torch import nn

from ..operator import Arg, Example, operator


def _reference(module):
    eps = module.eps

    def run(x):
        v = x + eps if eps > 0.0 else x
        pos = v > 0.0
        safe = torch.where(pos, v, v.new_ones(()))
        return torch.where(pos, torch.sqrt(safe), v.new_zeros(()))

    return run


@operator(
    "sqrt",
    summary="Elementwise square root with optional non-negative stability epsilon.",
    shape="x[B, ...] -> out[B, ...]",
    args={
        "eps": Arg(
            float,
            0.0,
            min=0.0,
            positional=False,
            help="Non-negative constant added inside the square root: sqrt(max(x + eps, 0)).",
        ),
    },
    reference=_reference,
    examples=[
        Example(
            "softplus()\nsqrt()",
            ("B", 8),
            ("B", 8),
            "Elementwise square root of strictly positive activations.",
        ),
        Example(
            "sq = mul(x, x)\nsqrt(sq, eps=1e-6)",
            ("B", 4, 8),
            ("B", 4, 8),
            "Stabilized square root of squared features (e.g. standard deviation from variance).",
        ),
    ],
    category="arithmetic",
)
class Sqrt(nn.Module):
    """Elementwise square root ``out = sqrt(max(x + eps, 0))``.

    On non-negative inputs (``x >= 0``), this is exact ``torch.sqrt(x + eps)``
    with exact forward and backward derivatives (including finite gradient
    ``0.5 / sqrt(eps)`` at ``x = 0`` when ``eps > 0``). Clamping ``x + eps`` at
    ``0.0`` guards against tiny negative cancellation errors in variance or
    distance computations while keeping gradients zero outside the domain.

    Shape-, rank-, and dtype-preserving with no parameters and identical train
    and eval behavior. Supports ranks 2 through 5, ``fwAD``, and tokenwise
    incremental streaming.
    """

    def __init__(self, eps=0.0):
        super().__init__()
        self.eps = float(eps)

    def forward(self, x):
        v = x + self.eps if self.eps > 0.0 else x
        pos = v > 0.0
        safe = torch.where(pos, v, v.new_ones(()))
        return torch.where(pos, torch.sqrt(safe), v.new_zeros(()))

    def extra_repr(self):
        return f"eps={self.eps}"
