"""Expert-choice top-k token capacity selection with optional causal order preservation."""

import torch
from torch import nn

from ..errors import HNDLError
from ..operator import Arg, Example, MAX_DIMENSION_LITERAL, operator

GATES = ("sigmoid", "softmax", "none")


def _relation(s):
    s.share_batch("x", "scores", "packed", "indices", "weights")
    x_s = s.shape("x")
    sc_s = s.shape("scores")

    if sc_s is not None:
        if len(sc_s) not in (2, 3):
            s.error(
                "E_RANK",
                f"token_select scores must have rank 3 [B, T, 1] or rank 2 [B, T], got rank {len(sc_s)}",
            )
        if len(sc_s) == 3:
            s.axis("scores", 2, 1)

    seq_len = None
    if x_s is not None and x_s[1] is not None:
        seq_len = x_s[1]
    elif sc_s is not None and sc_s[1] is not None:
        seq_len = sc_s[1]

    if seq_len is not None:
        s.axis("x", 1, seq_len)
        if sc_s is not None:
            s.axis("scores", 1, seq_len)

    k = s.args.get("k")
    if k is not None and seq_len is not None and k > seq_len:
        s.error(
            "E_CONSTRAINT",
            f"token_select k={k} cannot exceed sequence length T={seq_len}",
        )


def _reference(module):
    """Independent indexing reference using full argsort and row-index gathering."""
    k = module.k
    preserve_order = module.preserve_order
    gate = module.gate

    def run(x, scores):
        b, t, _ = x.shape
        logits = scores.squeeze(-1) if scores.ndim == 3 else scores
        ranked = torch.argsort(logits, dim=1, descending=True)[:, :k]
        indices = torch.sort(ranked, dim=1).values if preserve_order else ranked
        rows = torch.arange(b, device=x.device).unsqueeze(1)
        packed = x[rows, indices]
        if gate == "sigmoid":
            weights = torch.sigmoid(logits[rows, indices]).unsqueeze(-1)
        elif gate == "softmax":
            weights = torch.softmax(logits, dim=1)[rows, indices].unsqueeze(-1)
        else:
            weights = torch.ones((b, k, 1), device=x.device, dtype=x.dtype)
        if weights.dtype != x.dtype:
            weights = weights.to(x.dtype)
        return packed, indices, weights

    return run


@operator(
    "token_select",
    summary="Select top-k tokens per sequence from router logits, returning packed tokens, positions, and router weights.",
    shape="x[B, T, D], scores -> packed[B, K, D], indices[B, K]:int64, weights[B, K, 1]",
    relation=_relation,
    reference=_reference,
    shape_text="x[B, T, D], scores[B, T, 1] or [B, T] -> packed[B, k, D], indices[B, k]:int64, weights[B, k, 1] with 1 <= k <= T",
    args={
        "k": Arg(
            int,
            min=1,
            max=MAX_DIMENSION_LITERAL,
            dim="K",
            help="Number of tokens selected per batch item (1 <= k <= T).",
        ),
        "preserve_order": Arg(
            bool,
            True,
            positional=False,
            help="Sort selected token positions into ascending temporal order so causal subgraphs never leak future tokens.",
        ),
        "gate": Arg(
            str,
            "sigmoid",
            choices=GATES,
            positional=False,
            help="Router gate producing weights for selected tokens: 'sigmoid', 'softmax' (over sequence logits), or 'none' (unit weights).",
        ),
    },
    examples=[
        Example(
            "scores = linear(x, 1, bias=False)\n"
            "packed, idx, weights = token_select(x, scores, 4)\n"
            "broadcast_mul(packed, weights)",
            ("B", 8, 16),
            ("B", 4, 16),
            "Expert-choice selection of 4 of 8 tokens with causal order preservation and sigmoid router weights.",
        ),
        Example(
            "scores = mean(x, dim=2)\n"
            "packed, idx, weights = token_select(x, scores, 3, preserve_order=False, gate=\"softmax\")\n"
            "broadcast_mul(packed, weights)",
            ("B", 8, 16),
            ("B", 3, 16),
            "Rank-2 [B, T] scores with softmax weights ordered by descending router logit.",
        ),
        Example(
            "scores = linear(x, 1, bias=False)\n"
            "packed, idx, weights = token_select(x, scores, 4, gate=\"none\")\n"
            "y = linear(packed, 16)\n"
            "token_scatter(x, y, idx)",
            ("B", 8, 16),
            ("B", 8, 16),
            "Unweighted hard capacity routing paired with token_scatter.",
        ),
    ],
    category="sequence",
)
class TokenSelect(nn.Module):
    """Expert-choice static-capacity token selector for dynamic token compute
    architectures such as Mixture-of-Depths (MoD, arXiv:2404.02258) and
    Mixture-of-Recursions (MoR, arXiv:2507.10524).

    Given a sequence ``x[B, T, D]`` and per-token scalar router logits
    ``scores[B, T, 1]`` (or ``[B, T]``), selects the ``k`` highest-scoring
    positions per batch element and returns three tensors:

    ```text
    top_idx = topk(scores, k, dim=1).indices             # [B, k]
    indices = sort(top_idx, dim=1) if preserve_order else top_idx
    packed  = gather(x, dim=1, index=indices)            # [B, k, D]
    weights = gate(scores)[indices]                      # [B, k, 1]
    ```

    When ``preserve_order=True`` (the default), ``indices`` is sorted in
    strictly ascending temporal order along axis 1 so downstream causal
    attention or recurrent blocks operating on ``packed[B, k, D]`` never leak
    future token information into earlier positions.

    ``gate`` controls how router weights are computed from ``scores``:

    - ``"sigmoid"``: ``sigmoid(scores[b, indices[b, j]])`` independently per
      selected token.
    - ``"softmax"``: ``softmax(scores, dim=1)[b, indices[b, j]]`` normalized
      over all ``T`` positions before gathering the selected ``k`` weights.
    - ``"none"``: unit weights ``ones([B, k, 1])`` in ``x.dtype`` (hard
      selection with no gradient path into ``scores``).

    The operator is stateless with zero learnable parameters. Gradients flow
    through ``packed`` into the selected positions of ``x`` and through
    ``weights`` into ``scores`` (when ``gate != "none"``). Pair with
    ``token_scatter`` to merge processed active tokens back into the full
    ``[B, T, D]`` residual stream.
    """

    def __init__(self, k, preserve_order=True, gate="sigmoid"):
        super().__init__()
        self.k = int(k)
        if self.k < 1:
            raise HNDLError("E_ARGUMENT", f"token_select k must be >= 1, got {self.k}")
        self.preserve_order = bool(preserve_order)
        self.gate = str(gate)
        if self.gate not in GATES:
            raise HNDLError("E_ARGUMENT", f"token_select gate must be one of {GATES}, got {self.gate!r}")

    def forward(self, x, scores):
        if x.ndim != 3:
            raise HNDLError("E_RANK", f"token_select x must have rank 3 [B, T, D], got rank {x.ndim}")
        b, t, d = x.shape
        if scores.ndim == 3:
            if scores.shape[2] != 1:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"token_select 3D scores last axis must be 1, got {scores.shape[2]}",
                )
            logits = scores.squeeze(-1)
        elif scores.ndim == 2:
            logits = scores
        else:
            raise HNDLError(
                "E_RANK",
                f"token_select scores must have rank 3 [B, T, 1] or rank 2 [B, T], got rank {scores.ndim}",
            )
        if logits.shape[0] != b or logits.shape[1] != t:
            raise HNDLError(
                "E_CONSTRAINT",
                f"token_select scores shape {tuple(scores.shape)} does not match x batch/length ({b}, {t})",
            )
        if self.k > t:
            raise HNDLError(
                "E_CONSTRAINT",
                f"token_select k={self.k} cannot exceed sequence length T={t}",
            )

        _, top_idx = torch.topk(logits.detach(), self.k, dim=1, largest=True, sorted=True)
        if self.preserve_order:
            indices, _ = torch.sort(top_idx, dim=1)
        else:
            indices = top_idx

        idx_exp = indices.unsqueeze(-1).expand(-1, -1, d)
        packed = x.gather(1, idx_exp)

        if self.gate == "sigmoid":
            weights = torch.sigmoid(logits.gather(1, indices)).unsqueeze(-1)
        elif self.gate == "softmax":
            weights = torch.softmax(logits, dim=1).gather(1, indices).unsqueeze(-1)
        else:
            weights = torch.ones((b, self.k, 1), device=x.device, dtype=x.dtype)

        if weights.dtype != x.dtype:
            weights = weights.to(x.dtype)
        return packed, indices, weights

    def extra_repr(self):
        return f"k={self.k}, preserve_order={self.preserve_order}, gate={self.gate!r}"
