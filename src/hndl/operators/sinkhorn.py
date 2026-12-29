"""Log-domain Sinkhorn-Knopp projection onto the Birkhoff polytope."""

import torch
from torch import nn
from torch.nn import functional as F

from ..operator import Arg, Example, operator


def _relation(s):
    shape = s.shape("x") or s.shape("out")
    if shape is None:
        return
    rank = len(shape)
    if rank not in (3, 4, 5):
        s.error("E_CONSTRAINT", f"sinkhorn requires rank 3, 4, or 5 tensors [B, ..., N, N], got rank {rank}")


def _reference(module):
    iters = module.iters
    temperature = module.temperature

    def sinkhorn(x):
        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        log_p = x.to(calc_dtype) / temperature
        for _ in range(iters):
            log_p = F.log_softmax(log_p, dim=-1)
            log_p = F.log_softmax(log_p, dim=-2)
        return torch.exp(log_p).to(x.dtype)

    return sinkhorn


@operator(
    "sinkhorn",
    summary="Project square logit matrices onto the Birkhoff polytope of doubly-stochastic matrices.",
    shape="x[B, ..., N, N] -> out[B, ..., N, N]",
    relation=_relation,
    shape_text="x and out share shape [B, ..., N, N] with rank 3, 4, or 5",
    args={
        "iters": Arg(
            int,
            20,
            min=1,
            max=1000,
            help="Number of alternating row and column log-normalization iterations.",
        ),
        "temperature": Arg(
            float,
            1.0,
            min=0.0,
            exclusive_min=True,
            positional=False,
            help="Positive softmax temperature dividing input logits before normalization.",
        ),
        "eps": Arg(
            float,
            1e-6,
            min=0.0,
            exclusive_min=True,
            positional=False,
            help="Minimum shifted-exponential denominator floor for numerical stability.",
        ),
    },
    reference=_reference,
    examples=[
        Example(
            "sinkhorn()",
            ("B", 4, 4),
            ("B", 4, 4),
            "Projects a batch of 4x4 logit matrices onto doubly-stochastic matrices.",
        ),
        Example(
            "linear(16)\nreshape(8, 4, 4)\nsinkhorn(20)",
            ("B", 8, 12),
            ("B", 8, 4, 4),
            "Per-token 4x4 doubly-stochastic stream-mixing matrices for mHC.",
        ),
        Example(
            "linear()\nreshape(4, 4)\nsinkhorn(10, temperature=0.5)",
            ("B", 12),
            ("B", 4, 4),
            "Projection width 16 flows backward through reshape and sinkhorn.",
        ),
    ],
    category="normalization",
)
class Sinkhorn(nn.Module):
    """Log-domain Sinkhorn-Knopp projection onto the Birkhoff polytope of
    doubly-stochastic matrices (non-negative entries with every row and column
    summing to 1).

    Given square logit matrices ``x`` of shape ``[B, ..., N, N]`` (rank 3, 4,
    or 5), initializes ``log_p = x / temperature`` in ``float32`` (or
    ``float64`` for ``float64`` inputs) and runs ``iters`` alternating row
    (``dim=-1``) and column (``dim=-2``) shifted log-sum-exp normalizations:

    ```text
    log_p <- log_p - logsumexp(log_p, dim=-1, keepdim=True)
    log_p <- log_p - logsumexp(log_p, dim=-2, keepdim=True)
    out    = exp(log_p)
    ```

    Intermediate reductions accumulate in ``float32`` for ``float16`` and
    ``bfloat16`` numerical stability before casting back to the input dtype.
    Max shifts are detached so forward-mode AD (``torch.autograd.forward_ad``),
    double backward, and ``torch.compile(fullgraph=True)`` all remain exact
    even under tied maxima.

    The operator has no parameters and no buffers, behaves identically in train
    and eval mode, and acts independently per leading index so rank-4/5
    sequences ``[B, T, ..., N, N]`` are tokenwise streaming-safe.
    """

    def __init__(self, iters=20, temperature=1.0, eps=1e-6):
        super().__init__()
        self.iters = int(iters)
        self.temperature = float(temperature)
        self.eps = float(eps)

    def forward(self, x):
        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        log_p = x.to(calc_dtype)
        if self.temperature != 1.0:
            log_p = log_p / self.temperature
        for _ in range(self.iters):
            m_row = log_p.detach().amax(dim=-1, keepdim=True)
            denom_row = torch.exp(log_p - m_row).sum(dim=-1, keepdim=True).clamp_min(self.eps)
            log_p = log_p - (m_row + torch.log(denom_row))
            m_col = log_p.detach().amax(dim=-2, keepdim=True)
            denom_col = torch.exp(log_p - m_col).sum(dim=-2, keepdim=True).clamp_min(self.eps)
            log_p = log_p - (m_col + torch.log(denom_col))
        return torch.exp(log_p).to(x.dtype)

    def extra_repr(self):
        return f"iters={self.iters}, temperature={self.temperature}, eps={self.eps}"
