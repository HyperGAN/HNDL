"""Exact Birkhoff-von Neumann convex combination over permutation matrices."""

import itertools
import math

import torch
from torch import nn
from torch.nn import functional as F

from ..operator import Arg, Example, operator


def _permutation_basis(n: int) -> torch.Tensor:
    """Build the [n!, n * n] deterministic basis of all n x n permutation matrices."""
    perms = list(itertools.permutations(range(n)))
    basis = torch.zeros(len(perms), n, n, dtype=torch.float32)
    for idx, perm in enumerate(perms):
        for row, col in enumerate(perm):
            basis[idx, row, col] = 1.0
    return basis.reshape(len(perms), n * n).contiguous()


def _relation(s):
    n = s.args["n"]
    n_fact = math.factorial(n)
    x_shape = s.shape("x")
    out_shape = s.shape("out")
    if x_shape is not None:
        in_rank = len(x_shape)
        if in_rank not in (2, 3, 4):
            s.error("E_CONSTRAINT", f"birkhoff_mix requires input rank 2, 3, or 4, got rank {in_rank}")
        out_rank = in_rank + 1
    elif out_shape is not None:
        out_rank = len(out_shape)
        if out_rank not in (3, 4, 5):
            s.error("E_CONSTRAINT", f"birkhoff_mix produces output rank 3, 4, or 5, got rank {out_rank}")
        in_rank = out_rank - 1
    else:
        return

    s.rank("x", in_rank)
    s.rank("out", out_rank)
    x_shape = s.shape("x")
    out_shape = s.shape("out")
    for axis in range(1, in_rank - 1):
        extent = x_shape[axis] if x_shape[axis] is not None else out_shape[axis]
        s.axis("x", axis, extent)
        s.axis("out", axis, extent)
    s.axis("x", in_rank - 1, n_fact)
    s.axis("out", out_rank - 2, n)
    s.axis("out", out_rank - 1, n)


def _reference(module):
    n = module.n
    temperature = module.temperature
    perms = list(itertools.permutations(range(n)))

    def birkhoff_mix(x):
        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        weights = F.softmax(x.to(calc_dtype) / temperature, dim=-1)
        out = torch.zeros((*x.shape[:-1], n, n), device=x.device, dtype=calc_dtype)
        for idx, perm in enumerate(perms):
            w = weights[..., idx]
            for row, col in enumerate(perm):
                out[..., row, col] = out[..., row, col] + w
        return out.to(x.dtype)

    return birkhoff_mix


@operator(
    "birkhoff_mix",
    summary="Map permutation logits to an exact doubly-stochastic matrix via Birkhoff-von Neumann mixing.",
    shape="x -> out",
    relation=_relation,
    shape_text="x[B, ..., n!] -> out[B, ..., n, n] for n in {2, 3, 4} (ranks 2-4 to ranks 3-5)",
    args={
        "n": Arg(
            int,
            4,
            min=2,
            max=4,
            help="Matrix order n in {2, 3, 4}; input last axis must equal n! (2, 6, or 24).",
        ),
        "temperature": Arg(
            float,
            1.0,
            min=0.0,
            exclusive_min=True,
            positional=False,
            help="Positive softmax temperature dividing input logits before convex combination.",
        ),
    },
    reference=_reference,
    examples=[
        Example(
            "linear()\nbirkhoff_mix(4)",
            ("B", 8, 16),
            ("B", 8, 4, 4),
            "Infers 4! = 24 logits backward and produces exact 4x4 doubly-stochastic matrices per token.",
        ),
        Example(
            "birkhoff_mix(3)",
            ("B", 6),
            ("B", 3, 3),
            "Maps 3! = 6 logits to an exact 3x3 doubly-stochastic matrix.",
        ),
        Example(
            "birkhoff_mix(2, temperature=0.5)",
            ("B", 2, 4, 2),
            ("B", 2, 4, 2, 2),
            "Rank-4 logits produce rank-5 exact 2x2 doubly-stochastic matrices.",
        ),
    ],
    category="arithmetic",
)
class BirkhoffMix(nn.Module):
    """Exact Birkhoff-von Neumann parameterization of the Birkhoff polytope
    (as used in mHC-lite, Yang & Gao 2026).

    By the Birkhoff-von Neumann theorem, every ``n x n`` doubly-stochastic
    matrix is a convex combination of the ``n!`` permutation matrices
    ``{P_0, ..., P_{n!-1}}``. Given mixing logits ``x`` of shape
    ``[B, ..., n!]`` (rank 2, 3, or 4) for ``n in {2, 3, 4}`` (``n!`` in
    ``{2, 6, 24}``), computes:

    ```text
    w   = softmax(x / temperature, dim=-1)
    out = sum_k w[..., k] * P_k              # shape [B, ..., n, n]
    ```

    Permutations follow lexicographic order (``itertools.permutations(range(n))``),
    so index ``0`` is always the identity matrix ``I_n``. The permutation basis
    is stored as a deterministic non-persistent buffer ``perm_basis`` of shape
    ``[n!, n * n]`` so the layer remains stateless in ``state_dict()`` while
    following device moves automatically. Softmax and contraction accumulate in
    ``float32`` (or ``float64`` for ``float64`` inputs) before casting back to
    the input dtype, yielding exact row and column sums of 1 with zero iterative
    approximation error.

    The operator has no learned parameters, behaves identically in train and
    eval mode, supports ``torch.autograd.forward_ad`` and
    ``torch.compile(fullgraph=True)``, and acts independently per leading index
    so rank-3/4 sequence inputs ``[B, T, ..., n!]`` are tokenwise streaming-safe.
    """

    def __init__(self, n=4, temperature=1.0):
        super().__init__()
        self.n = int(n)
        self.temperature = float(temperature)
        self.register_buffer("perm_basis", _permutation_basis(self.n), persistent=False)

    def forward(self, x):
        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        logits = x.to(calc_dtype)
        if self.temperature != 1.0:
            logits = logits / self.temperature
        m = logits.detach().amax(dim=-1, keepdim=True)
        exp_l = torch.exp(logits - m)
        weights = exp_l / exp_l.sum(dim=-1, keepdim=True)
        basis = self.perm_basis.to(dtype=calc_dtype)
        out = torch.matmul(weights, basis).reshape(*x.shape[:-1], self.n, self.n)
        return out.to(x.dtype)

    def extra_repr(self):
        return f"n={self.n}, temperature={self.temperature}"
