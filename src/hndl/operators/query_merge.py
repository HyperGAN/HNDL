"""Content-dependent softmax attention pooling across variadic branch inputs."""

import torch
from torch import nn
from torch.nn import functional as F

from ..operator import Arg, Example, MAX_PORTS, SUPPORTED_RANKS, operator


def _relation(s):
    refs = tuple(s.inputs)
    all_ports = refs + ("out",)
    known = next((s.shape(port) for port in all_ports if s.shape(port) is not None), None)
    if known is None:
        return
    rank = len(known)
    if rank not in SUPPORTED_RANKS:
        s.error(
            "E_CONSTRAINT",
            f"query_merge input rank {rank} is unsupported; expected one of {SUPPORTED_RANKS}",
        )
    for port in all_ports:
        s.rank(port, rank)
    for dim in range(1, rank):
        extent = next((s.shape(port)[dim] for port in all_ports if s.shape(port)[dim] is not None), None)
        for port in all_ports:
            s.axis(port, dim, extent)


def _reference(module):
    query = module.query
    norm = module.norm
    eps = module.eps
    temperature = module.temperature

    def query_merge(*xs):
        values = torch.stack(xs, dim=-2)
        calc_dtype = torch.float64 if values.dtype == torch.float64 else torch.float32
        v_calc = values.to(calc_dtype)
        if norm == "rms_norm":
            keys = F.rms_norm(v_calc, (v_calc.shape[-1],), None, eps)
        else:
            keys = v_calc
        logits = torch.einsum("...kd,d->...k", keys, query.to(calc_dtype)) / temperature
        weights = F.softmax(logits, dim=-1)
        out = torch.einsum("...k,...kd->...d", weights, v_calc)
        return out.to(values.dtype)

    return query_merge


@operator(
    "query_merge",
    param_roles={"query": "residual_gate"},
    summary="Content-dependent softmax attention pooling across equal-shape branch or depth tensors.",
    shape="x* -> out",
    relation=_relation,
    reference=_reference,
    shape_text="all inputs and out share shape [B, ..., D]; weights are softmax(key_norm(x_i) @ query / temperature)",
    args={
        "input_count": Arg(
            int,
            min=2,
            max=MAX_PORTS,
            positional=False,
            help="Number of branch tensors merged; set from the call.",
        ),
        "norm": Arg(
            str,
            "rms_norm",
            choices=("rms_norm", "none"),
            positional=False,
            help="Key normalization applied to each input before scoring: 'rms_norm' (AttnRes) or 'none'.",
        ),
        "eps": Arg(
            float,
            1e-6,
            min=0.0,
            exclusive_min=True,
            positional=False,
            help="Epsilon added to the RMSNorm denominator when norm='rms_norm'.",
        ),
        "temperature": Arg(
            float,
            1.0,
            min=0.0,
            exclusive_min=True,
            positional=False,
            help="Positive softmax temperature dividing query-key scores before pooling.",
        ),
    },
    examples=[
        Example(
            "b0 = linear(16)\nb1 = linear(x, 16)\nquery_merge(b0, b1)",
            ("B", 8, 12),
            ("B", 8, 16),
            "Pools two [B, T, D] branches with RMSNorm-keyed softmax depth attention (AttnRes).",
        ),
        Example(
            "b0 = linear()\nb1 = linear(x)\nquery_merge(b0, b1, init={'query': normal(std=0.5)})",
            ("B", 12),
            ("B", 16),
            "Backward inference fixes both branch widths to 16; non-zero query tests content-dependent weights.",
        ),
        Example(
            "b0 = linear(8)\nb1 = linear(x, 8)\nb2 = linear(x, 8)\nquery_merge(b0, b1, b2, norm='none', temperature=0.5)",
            ("B", 4, 6),
            ("B", 4, 8),
            "Pools three branches without key normalization and with sharper softmax temperature.",
        ),
    ],
    category="sequence",
)
class QueryMerge(nn.Module):
    """Content-dependent softmax attention pooling across ``input_count``
    equal-shape branch tensors ``x_0, ..., x_{K-1}`` of shape ``[B, ..., D]``,
    implementing the depth-wise Attention Residuals (AttnRes, Kimi Team 2026)
    primitive.

    ```text
    V = stack([x_0, ..., x_{K-1}], dim=-2)       # [B, ..., K, D]
    K = RMSNorm(V, eps) if norm == "rms_norm" else V
    alpha = softmax((K @ query) / temperature, dim=-1)   # [B, ..., K]
    out = sum_i alpha[..., i] * x_i              # [B, ..., D]
    ```

    The sole learned parameter is the pseudo-query vector ``query`` of shape
    ``[D]`` (role ``residual_gate``), initialized to zeros so that training
    starts with uniform ``1/K`` weights across all branches, preventing early
    depth collapse. Key normalization (``norm="rms_norm"`` by default) stops
    branches with larger activation norms from dominating the softmax logits.

    Normalization, scoring, softmax, and weighted summation accumulate in
    ``float32`` (or ``float64`` for ``float64`` inputs) before casting back to
    the input dtype, supporting ``float16``/``bfloat16`` stability,
    ``torch.autograd.forward_ad``, and ``torch.compile(fullgraph=True)``.
    There are no buffers, train and eval behave identically, and pooling acts
    independently per token so sequence graphs remain streaming-safe.
    """

    def __init__(self, input_count, norm="rms_norm", eps=1e-6, temperature=1.0, *, input_shapes):
        super().__init__()
        self.input_count = int(input_count)
        self.norm = str(norm)
        self.eps = float(eps)
        self.temperature = float(temperature)
        self.features = int(input_shapes["x0"][-1])
        self.query = nn.Parameter(torch.zeros(self.features))

    def forward(self, *xs):
        values = torch.stack(xs, dim=-2)
        calc_dtype = torch.float64 if values.dtype == torch.float64 else torch.float32
        v_calc = values.to(calc_dtype)
        if self.norm == "rms_norm":
            keys = v_calc * torch.rsqrt(v_calc.square().mean(dim=-1, keepdim=True) + self.eps)
        else:
            keys = v_calc
        logits = torch.matmul(keys, self.query.to(calc_dtype))
        if self.temperature != 1.0:
            logits = logits / self.temperature
        m = logits.detach().amax(dim=-1, keepdim=True)
        exp_l = torch.exp(logits - m)
        weights = exp_l / exp_l.sum(dim=-1, keepdim=True)
        out = torch.matmul(weights.unsqueeze(-2), v_calc).squeeze(-2)
        return out.to(values.dtype)

    def extra_repr(self):
        return (
            f"input_count={self.input_count}, features={self.features}, "
            f"norm={self.norm!r}, eps={self.eps}, temperature={self.temperature}"
        )
