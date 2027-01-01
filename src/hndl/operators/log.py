"""Elementwise natural logarithm (log and log1p)."""

import torch
from torch import nn

from ..operator import Arg, Example, operator


def _reference(module):
    mode = module.mode

    def run(x):
        if mode == "log1p":
            floor_val = -1.0 + torch.finfo(x.dtype).eps
            return torch.log1p(torch.clamp(x, min=floor_val))
        return torch.log(torch.clamp(x, min=torch.finfo(x.dtype).tiny))

    return run


@operator(
    "log",
    summary="Elementwise natural logarithm: ln(x) or numerically stable ln(1 + x).",
    shape="x[B, ...] -> out[B, ...]",
    args={
        "mode": Arg(
            str,
            "log",
            choices=("log", "log1p"),
            positional=False,
            help="Logarithm variant: 'log' computes ln(x) and 'log1p' computes ln(1 + x).",
        ),
    },
    reference=_reference,
    examples=[
        Example(
            "softplus()\nlog()",
            ("B", 8),
            ("B", 8),
            "Natural logarithm of strictly positive features.",
        ),
        Example(
            'softplus()\nlog(mode="log1p")',
            ("B", 4, 8),
            ("B", 4, 8),
            "Numerically stable log(1 + x) on non-negative sequence features.",
        ),
    ],
    category="arithmetic",
)
class Log(nn.Module):
    """Elementwise natural logarithm ``ln(x)`` (``mode="log"``) or ``ln(1 + x)``
    (``mode="log1p"``).

    On all normal in-domain values (``x >= finfo(dtype).tiny`` for ``"log"`` and
    ``x >= -1 + finfo(dtype).eps`` for ``"log1p"``), the output and derivatives
    are bit-for-bit identical to ``torch.log(x)`` and ``torch.log1p(x)``. Inputs
    below the domain boundary are clamped to the smallest normal representable
    floor so out-of-domain elements stay finite with zero gradient.

    Shape-, rank-, and dtype-preserving with no parameters and identical train
    and eval behavior. Supports ranks 2 through 5, ``fwAD``, and tokenwise
    incremental streaming.
    """

    def __init__(self, mode="log"):
        super().__init__()
        self.mode = str(mode)

    def forward(self, x):
        if self.mode == "log1p":
            floor_val = -1.0 + torch.finfo(x.dtype).eps
            return torch.log1p(x.clamp_min(floor_val))
        return torch.log(x.clamp_min(torch.finfo(x.dtype).tiny))

    def extra_repr(self):
        return f"mode={self.mode!r}"
