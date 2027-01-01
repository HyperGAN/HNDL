"""Elementwise quotient of two equal-rank tensors with size-1 axis broadcasting."""

import torch
from torch import nn

from ..errors import HNDLError
from ..operator import Arg, Example, operator
from ..relations import broadcast


def _relation(s):
    broadcast(s, "broadcast_div")


def _reference(module):
    eps = module.eps

    def broadcast_div(a, b):
        return torch.div(a, b + eps) if eps != 0.0 else torch.div(a, b)

    return broadcast_div


@operator(
    "broadcast_div",
    summary="Elementwise quotient of two tensors of equal rank, broadcasting size-1 axes.",
    shape="a, b -> out",
    relation=_relation,
    shape_text="equal rank and batch; per non-batch axis the extents are equal or one of them is 1; "
               "out takes the larger extent",
    args={
        "eps": Arg(
            float,
            0.0,
            min=0.0,
            positional=False,
            help="Non-negative constant added to the denominator before division to avoid division by zero.",
        ),
    },
    reference=_reference,
    examples=[
        Example(
            "h = linear(8)\nscale_d = softplus(mean(h, 1, keepdim=True))\nbroadcast_div(h, scale_d, eps=1e-5)",
            ("B", 6, 4),
            ("B", 6, 8),
            "Normalizes every sequence token by a positive per-sample [B, 1, D] denominator.",
        ),
        Example(
            "w = softmax(linear(x, 4), dim=-1)\n"
            "num = einsum(w, x, \"bnm,bnd->bmd\")\n"
            "den = transpose(sum(w, 1, keepdim=True), 1, 2)\n"
            "broadcast_div(num, den, eps=1e-5)",
            ("B", 8, 6),
            ("B", 4, 6),
            "Soft slice normalization: divides aggregated slice sums [B, M, D] by slice masses [B, M, 1].",
        ),
    ],
    category="arithmetic",
)
class BroadcastDiv(nn.Module):
    """``out = a / (b + eps)`` (or ``a / b`` when ``eps == 0.0``) with
    numpy-style broadcasting restricted to operands of **equal rank**.

    Designed for normalized soft pooling (e.g. Transolver physics slices or Slot
    Attention), adaptive temperature scaling (``logits / tau``), and per-channel
    rescaling where one operand holds size-1 broadcast axes. Both operands must
    share equal rank and batch extent; incompatible axes fail with
    ``E_CONSTRAINT``.

    Shape inference is bidirectional wherever the result is uniquely determined:
    known inputs always fix the output, and a known output paired with one
    known operand fixes the other operand on any axis where the output is 1 or
    the known operand is 1.

    The operator has no parameters or buffers, behaves identically in train and
    eval mode, and executes in the plan's compute dtype. Setting a small
    positive ``eps`` (such as ``1e-5``) guards against zero denominators while
    remaining smooth for both reverse-mode and forward-mode differentiation.
    """

    def __init__(self, eps=0.0):
        super().__init__()
        self.eps = float(eps)
        if self.eps < 0.0:
            raise HNDLError("E_ARGUMENT", f"broadcast_div eps must be >= 0, got {self.eps}")

    def forward(self, a, b):
        if self.eps != 0.0:
            return a / (b + self.eps)
        return a / b

    def extra_repr(self):
        return f"eps={self.eps}"
