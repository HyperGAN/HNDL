"""Elementwise floor rounding operator."""

import torch
from torch import nn

from ..operator import Example, operator


@operator(
    "floor",
    summary="Elementwise largest integer less than or equal to each element.",
    shape="x[B, ...] -> out[B, ...]",
    reference=lambda module: torch.floor,
    examples=[
        Example(
            "floor()",
            ("B", 8),
            ("B", 8),
            "Rounds every element down toward negative infinity.",
        ),
        Example(
            "scale(0.25)\nfloor()\nscale(1.0, bias=1.0)",
            ("B", 4, 8),
            ("B", 4, 8),
            "Quantized bucket index computation on a [B, T, D] sequence.",
        ),
    ],
    category="arithmetic",
)
class Floor(nn.Module):
    """Elementwise ``out = floor(x)``, computed via ``torch.floor(x)``.

    Shape-, rank-, and dtype-preserving with no parameters and identical train
    and eval behavior. The piecewise-constant floor function has zero gradient
    almost everywhere, matching ``torch.floor``. Supports ranks 2 through 5,
    ``fwAD``, and tokenwise incremental streaming.
    """

    def forward(self, x):
        return torch.floor(x)
