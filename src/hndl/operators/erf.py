"""Elementwise Gauss error function activation."""

import torch
from torch import nn

from ..operator import Example, operator


@operator(
    "erf",
    summary="Gauss error function, smoothly squashing values into (-1, 1).",
    shape="x[B, ...] -> out[B, ...]",
    reference=lambda module: torch.erf,
    examples=[
        Example(
            "linear(16)\nerf()\nlinear()",
            ("B", 8),
            ("B", 4),
            "Smooth elementwise erf activation on a vector.",
        ),
        Example(
            "linear(16)\nerf()",
            ("B", 4, 8),
            ("B", 4, 16),
            "Elementwise erf activation on a [B, T, D] sequence.",
        ),
    ],
    category="activation",
)
class Erf(nn.Module):
    """Elementwise Gauss error function ``out = erf(x)``.

    Shape-, rank-, and dtype-preserving with no parameters and identical train
    and eval behavior. Supports ranks 2 through 5, forward-mode AD (``fwAD``),
    and tokenwise incremental streaming.
    """

    def forward(self, x):
        return torch.erf(x)
