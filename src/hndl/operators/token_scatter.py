"""Scatter processed active token representations back into a full sequence stream."""

import torch
from torch import nn
from torch.nn import functional as F

from ..errors import HNDLError
from ..operator import Arg, Example, operator

MODES = ("add", "replace")


def _relation(s):
    s.share_batch("base", "update", "indices", "out")
    base_s = s.shape("base")
    upd_s = s.shape("update")
    idx_s = s.shape("indices")
    out_s = s.shape("out")

    seq_len = None
    for sh in (base_s, out_s):
        if sh is not None and sh[1] is not None:
            seq_len = sh[1]
            break

    k = None
    for sh in (upd_s, idx_s):
        if sh is not None and sh[1] is not None:
            k = sh[1]
            break

    if "weights" in s.inputs:
        s.share_batch("base", "weights")
        w_s = s.shape("weights")
        if w_s is not None:
            if len(w_s) not in (2, 3):
                s.error(
                    "E_RANK",
                    f"token_scatter weights must have rank 3 [B, K, 1] or rank 2 [B, K], got rank {len(w_s)}",
                )
            if len(w_s) == 3:
                s.axis("weights", 2, 1)
            if w_s[1] is not None:
                if k is None:
                    k = w_s[1]
                elif k != w_s[1]:
                    s.error(
                        "E_CONSTRAINT",
                        f"token_scatter weights length {w_s[1]} conflicts with active token count K={k}",
                    )
        if k is not None:
            s.axis("update", 1, k)
            s.axis("indices", 1, k)
            if w_s is not None:
                s.axis("weights", 1, k)

    if k is not None and seq_len is not None and k > seq_len:
        s.error(
            "E_CONSTRAINT",
            f"token_scatter active token count K={k} cannot exceed base sequence length T={seq_len}",
        )


def _reference(module):
    """Independent one-hot projection reference validating scatter_add and scatter."""
    mode = module.mode

    def run(base, update, indices, weights=None):
        _, t, _ = base.shape
        if weights is not None:
            w = weights.unsqueeze(-1) if weights.ndim == 2 else weights
            if w.dtype != update.dtype:
                w = w.to(update.dtype)
            src = update * w
        else:
            src = update
        if src.dtype != base.dtype:
            src = src.to(base.dtype)
        one_hot = F.one_hot(indices, num_classes=t).to(src.dtype)
        scattered = torch.einsum("bkt,bkd->btd", one_hot, src)
        if mode == "add":
            return base + scattered
        written = one_hot.sum(dim=1).clamp_max(1.0).unsqueeze(-1)
        return base * (1.0 - written) + scattered

    return run


@operator(
    "token_scatter",
    summary="Scatter processed active tokens back into a full sequence via residual add or out-of-place replace.",
    shape="base[B, T, D], update[B, K, D], indices[B, K]:int64, weights? -> out[B, T, D]",
    relation=_relation,
    reference=_reference,
    shape_text="base[B, T, D], update[B, K, D], indices[B, K]:int64, optional weights[B, K, 1] or [B, K] -> out[B, T, D] with K <= T",
    args={
        "mode": Arg(
            str,
            "add",
            choices=MODES,
            positional=False,
            help="How scattered updates merge into base: 'add' (residual scatter-add) or 'replace' (overwrite selected slots).",
        ),
    },
    examples=[
        Example(
            "scores = linear(x, 1, bias=False)\n"
            "packed, idx, w = token_select(x, scores, 4)\n"
            "y = linear(packed, 16)\n"
            "token_scatter(x, y, idx, weights=w)",
            ("B", 8, 16),
            ("B", 8, 16),
            "Weighted residual scatter-add (Mixture-of-Depths / Mixture-of-Recursions pattern).",
        ),
        Example(
            "scores = linear(x, 1, bias=False)\n"
            "packed, idx, w = token_select(x, scores, 4, gate=\"none\")\n"
            "y = linear(packed, 16)\n"
            "token_scatter(x, y, idx)",
            ("B", 8, 16),
            ("B", 8, 16),
            "Unweighted residual scatter-add omitting the optional weights port.",
        ),
        Example(
            "scores = linear(x, 1, bias=False)\n"
            "packed, idx, w = token_select(x, scores, 1)\n"
            "y = linear(packed, 16)\n"
            "token_scatter(x, y, idx, weights=w, mode=\"replace\")",
            ("B", 8, 16),
            ("B", 8, 16),
            "Out-of-place overwrite of selected positions leaving unselected tokens unchanged.",
        ),
    ],
    category="sequence",
)
class TokenScatter(nn.Module):
    """Inverse of ``token_select``: merges a packed active token tensor
    ``update[B, K, D]`` back into the untouched residual stream
    ``base[B, T, D]`` at positions ``indices[B, K]:int64``.

    ```text
    weighted = update * weights if weights is bound else update
    out = base.scatter_add(1, indices, weighted)    # mode="add" (default)
    out = base.scatter(1, indices, weighted)        # mode="replace"
    ```

    When the optional ``weights`` port (shape ``[B, K, 1]`` or ``[B, K]``) is
    connected, ``update`` is scaled elementwise by ``weights`` before
    scattering, placing the router weight cleanly on the residual output path
    so gradients propagate into ``base``, ``update``, ``weights``, and upstream
    router logits.

    - ``mode="add"`` adds ``weighted`` into ``base`` at ``indices``, leaving
      unselected positions equal to ``base`` (Mixture-of-Depths and
      Mixture-of-Recursions residual routing).
    - ``mode="replace"`` overwrites the selected slots of ``base`` out of place
      with ``weighted`` while preserving all unselected positions of ``base``.
      Positions in ``indices`` should be unique per batch element in replace
      mode.

    The operator is stateless with zero learnable parameters and supports
    reverse-mode autograd, forward-mode AD (``fwAD``), ``torch.compile``,
    ``prepare_for_export``, and standalone PyTorch export.
    """

    def __init__(self, mode="add"):
        super().__init__()
        self.mode = str(mode)
        if self.mode not in MODES:
            raise HNDLError("E_ARGUMENT", f"token_scatter mode must be one of {MODES}, got {self.mode!r}")

    def forward(self, base, update, indices, weights=None):
        if base.ndim != 3:
            raise HNDLError("E_RANK", f"token_scatter base must have rank 3 [B, T, D], got rank {base.ndim}")
        if update.ndim != 3:
            raise HNDLError("E_RANK", f"token_scatter update must have rank 3 [B, K, D], got rank {update.ndim}")
        if indices.ndim != 2:
            raise HNDLError("E_RANK", f"token_scatter indices must have rank 2 [B, K], got rank {indices.ndim}")

        b, t, d = base.shape
        k = update.shape[1]
        if update.shape[0] != b or update.shape[2] != d:
            raise HNDLError(
                "E_CONSTRAINT",
                f"token_scatter update shape {tuple(update.shape)} does not match base (B={b}, D={d})",
            )
        if indices.shape[0] != b or indices.shape[1] != k:
            raise HNDLError(
                "E_CONSTRAINT",
                f"token_scatter indices shape {tuple(indices.shape)} does not match update (B={b}, K={k})",
            )
        if k > t:
            raise HNDLError(
                "E_CONSTRAINT",
                f"token_scatter active token count K={k} cannot exceed base sequence length T={t}",
            )

        if weights is not None:
            if weights.ndim == 2:
                if weights.shape[0] != b or weights.shape[1] != k:
                    raise HNDLError(
                        "E_CONSTRAINT",
                        f"token_scatter weights shape {tuple(weights.shape)} does not match (B={b}, K={k})",
                    )
                w = weights.unsqueeze(-1)
            elif weights.ndim == 3:
                if weights.shape[0] != b or weights.shape[1] != k or weights.shape[2] != 1:
                    raise HNDLError(
                        "E_CONSTRAINT",
                        f"token_scatter weights shape {tuple(weights.shape)} does not match (B={b}, K={k}, 1)",
                    )
                w = weights
            else:
                raise HNDLError(
                    "E_RANK",
                    f"token_scatter weights must have rank 3 [B, K, 1] or rank 2 [B, K], got rank {weights.ndim}",
                )
            if w.dtype != update.dtype:
                w = w.to(update.dtype)
            src = update * w
        else:
            src = update

        if src.dtype != base.dtype:
            src = src.to(base.dtype)

        idx_exp = indices.unsqueeze(-1).expand(-1, -1, d)
        if self.mode == "add":
            return base.scatter_add(1, idx_exp, src)
        return base.scatter(1, idx_exp, src)

    def extra_repr(self):
        return f"mode={self.mode!r}"
