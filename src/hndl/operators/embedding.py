import torch
from torch import nn
from torch.nn import functional as F

from ..errors import HNDLError
from ..operator import Arg, Example, MAX_DIMENSION_LITERAL, operator


def _normalize_l2_rows(tensor):
    if tensor.dtype in (torch.float16, torch.bfloat16):
        return F.normalize(tensor.float(), p=2.0, dim=-1, eps=1e-12).to(tensor.dtype)
    return F.normalize(tensor, p=2.0, dim=-1, eps=1e-12)


def _reference(module):
    weight = module.weight
    weight_norm = getattr(module, "weight_norm", "none")

    def embed(ids):
        w = _normalize_l2_rows(weight) if weight_norm == "l2" else weight
        return F.embedding(ids, w)

    return embed


@operator(
    "embedding",
    summary="Look up a learned vector for every integer token id.",
    shape="ids[B, T]:int64 -> out[B, T, D]",
    args={
        "num_embeddings": Arg(int, min=1, max=MAX_DIMENSION_LITERAL,
                              help="Vocabulary size; ids must lie in [0, num_embeddings)."),
        "dim": Arg(int, inferable=True, dim="D", min=1, max=MAX_DIMENSION_LITERAL,
                   help="Width of each embedding vector. Omit it to infer the width from what follows."),
        "weight_norm": Arg(
            str,
            "none",
            choices=("none", "l2"),
            positional=False,
            since="0.20.0",
            help="Forward-time L2 normalization of each embedding row along dim=-1: 'none' or 'l2'.",
        ),
    },
    examples=[
        Example("embedding(1000, 32)\nlinear(8)", ("B", 16), ("B", 16, 8),
                "A vocabulary of 1000 tokens embedded into 32 features, then projected to 8.",
                input_dtype="int64"),
        Example("embedding(64)\nrelu()", ("B", 8), ("B", 8, 5),
                "The embedding width 5 is inferred from the output contract.",
                input_dtype="int64"),
        Example("embedding(128, 16, weight_norm='l2')\nlinear(8, bias=False, weight_norm='l2_in')",
                ("B", 6), ("B", 6, 8),
                "Hyperspherical unit-norm token embeddings paired with a unit-row linear projection.",
                input_dtype="int64"),
        Example("embedding(128, 16)\ncls_token()\npos_embed(32)\nlinear(4)", ("B", 6), ("B", 7, 4),
                "A token embedding followed by a class token and learned positions.",
                input_dtype="int64"),
    ],
    category="sequence",
    reference=_reference,
)
class Embedding(nn.Embedding):
    """A learned lookup table: row ``i`` of ``weight`` is the vector for token
    id ``i``.

    ```text
    out[b, t, :] = weight[ids[b, t], :]
    ```

    The input port ``ids`` carries **int64** values, not activations, so the
    graph input must be declared with ``input_dtype="int64"`` when
    ``embedding`` is the first operation:

    ```python
    network("embedding(1000, 32)\\nlinear(8)", input_shape=("B", 16),
            output_shape=("B", 16, 8), input_dtype="int64", device="cpu")
    ```

    Ids are positions on the ``T`` axis of a ``[B, T]`` tensor and the result
    is the ``[B, T, D]`` sequence those tokens embed to. Every id must satisfy
    ``0 <= id < num_embeddings``; an out-of-range id is a CUDA-side or
    CPU-side indexing fault, not a shape error, because ids are data.

    The single parameter is ``weight`` of shape ``[num_embeddings, dim]``,
    initialized from the standard normal distribution. With
    ``weight_norm="l2"``, every retrieved row is L2-normalized along ``dim=-1``
    (``eps=1e-12``, accumulated in ``float32`` for ``float16``/``bfloat16``
    stability) so all embeddings lie on the unit hypersphere without renaming
    ``weight`` or requiring a custom optimizer hook. Train and eval behave
    identically.
    """

    def __init__(self, num_embeddings, dim, weight_norm="none"):
        if weight_norm not in ("none", "l2"):
            raise HNDLError("E_ARGUMENT", f"embedding weight_norm must be 'none' or 'l2', got {weight_norm!r}")
        self.weight_norm = str(weight_norm)
        super().__init__(num_embeddings, dim)

    def effective_weight(self):
        """Return the effective embedding table after any active row L2 normalization."""
        if self.weight_norm == "l2":
            return _normalize_l2_rows(self.weight)
        return self.weight

    def forward(self, ids):
        out = super().forward(ids)
        if self.weight_norm == "l2":
            return _normalize_l2_rows(out)
        return out

    def extra_repr(self):
        base = super().extra_repr()
        if self.weight_norm != "none":
            return f"{base}, weight_norm={self.weight_norm!r}"
        return base
