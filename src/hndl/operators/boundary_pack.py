"""Dynamic boolean boundary packing with static chunk capacity and causal segment mapping."""

import torch
from torch import nn

from ..errors import HNDLError
from ..operator import Arg, Example, MAX_DIMENSION_LITERAL, operator


def _relation(s):
    s.share_batch("x", "probs", "packed", "packed_probs", "seg_ids", "valid_mask")
    x_s = s.shape("x")
    p_s = s.shape("probs")
    seg_s = s.shape("seg_ids")

    if p_s is not None:
        if len(p_s) not in (2, 3):
            s.error(
                "E_RANK",
                f"boundary_pack probs must have rank 3 [B, T, 1] or rank 2 [B, T], got rank {len(p_s)}",
            )
        if len(p_s) == 3:
            s.axis("probs", 2, 1)

    seq_len = None
    for sh in (x_s, p_s, seg_s):
        if sh is not None and sh[1] is not None:
            seq_len = sh[1]
            break

    if seq_len is not None:
        s.axis("x", 1, seq_len)
        s.axis("seg_ids", 1, seq_len)
        if p_s is not None:
            s.axis("probs", 1, seq_len)

    max_chunks = s.args.get("max_chunks")
    if max_chunks is not None and seq_len is not None and max_chunks > seq_len:
        s.error(
            "E_CONSTRAINT",
            f"boundary_pack max_chunks={max_chunks} cannot exceed sequence length T={seq_len}",
        )


def _reference(module):
    """Independent rank-match matrix reference validating causal packing, padding, and seg_ids."""
    k = module.max_chunks
    threshold = module.threshold
    force_first = module.force_first

    def run(x, probs):
        b, t, d = x.shape
        p = probs.squeeze(-1) if probs.ndim == 3 else probs
        p_cast = p if p.dtype == x.dtype else p.to(x.dtype)
        if b == 0:
            return (
                x[:, :k, :] * 0.0,
                p_cast[:, :k].unsqueeze(-1) * 0.0,
                torch.empty((0, t), device=x.device, dtype=torch.int64),
                torch.empty((0, k), device=x.device, dtype=torch.bool),
            )

        is_b = p.detach() >= threshold
        if force_first:
            is_b = torch.cat((torch.ones((b, 1), device=x.device, dtype=torch.bool), is_b[:, 1:]), dim=1)

        counts = is_b.to(torch.int64).cumsum(dim=1)
        seg_ids = (counts - 1).clamp(0, k - 1)
        slot_ids = torch.arange(k, device=x.device, dtype=torch.int64).view(1, k, 1)
        match = is_b.unsqueeze(1) & ((counts - 1).unsqueeze(1) == slot_ids)
        valid_mask = match.any(dim=2)
        match_f = match.to(x.dtype)
        packed = torch.matmul(match_f, x)
        packed_probs = torch.matmul(match_f, p_cast.unsqueeze(-1))
        return packed, packed_probs, seg_ids, valid_mask

    return run


@operator(
    "boundary_pack",
    summary="Pack tokens selected by a boolean boundary threshold into static capacity K with causal segment IDs and validity mask.",
    shape="x[B, T, D], probs -> packed[B, K, D], packed_probs[B, K, 1], seg_ids[B, T]:int64, valid_mask[B, K]:bool",
    relation=_relation,
    reference=_reference,
    shape_text="x[B, T, D], probs[B, T, 1] or [B, T] -> packed[B, max_chunks, D], packed_probs[B, max_chunks, 1], "
               "seg_ids[B, T]:int64, valid_mask[B, max_chunks]:bool with 1 <= max_chunks <= T",
    args={
        "max_chunks": Arg(
            int,
            min=1,
            max=MAX_DIMENSION_LITERAL,
            dim="K",
            help="Static compressed sequence capacity K per batch element (1 <= max_chunks <= T).",
        ),
        "threshold": Arg(
            float,
            0.5,
            positional=False,
            help="Boundary threshold: positions with probs >= threshold start a new chunk.",
        ),
        "force_first": Arg(
            bool,
            True,
            positional=False,
            help="Force position 0 to be a boundary (b_0 = 1), matching H-Net causal chunking.",
        ),
    },
    examples=[
        Example(
            "probs = sigmoid(linear(x, 1, bias=False))\n"
            "packed, p_probs, seg_ids, valid = boundary_pack(x, probs, 8)\n"
            "broadcast_mul(packed, p_probs)",
            ("B", 16, 32),
            ("B", 8, 32),
            "Compress a 16-token sequence into up to 8 dynamic chunks with force_first=True.",
        ),
        Example(
            "probs = sigmoid(mean(x, dim=2))\n"
            "packed, p_probs, seg_ids, valid = boundary_pack(x, probs, 6, threshold=0.4, force_first=False)\n"
            "broadcast_mul(packed, p_probs)",
            ("B", 12, 16),
            ("B", 6, 16),
            "Rank-2 [B, T] boundary probabilities with custom threshold and force_first=False.",
        ),
    ],
    category="sequence",
)
class BoundaryPack(nn.Module):
    """Dynamic boolean boundary compression under HNDL's static shape contract,
    generalizing ``token_select`` for hierarchical sequence architectures such
    as H-Net (arXiv:2507.07955) and Byte Latent Transformer (arXiv:2412.09871).

    Given a sequence ``x[B, T, D]`` and boundary probabilities ``probs[B, T, 1]``
    (or ``[B, T]``), marks boundary positions ``b_t = (probs_t >= threshold)``
    (forcing ``b_0 = True`` when ``force_first=True``) and returns four tensors:

    ```text
    packed       [B, K, D]      causal-ordered boundary tokens (zero-padded)
    packed_probs [B, K, 1]      boundary probabilities of packed tokens (zero-padded)
    seg_ids      [B, T]:int64   clamp(cumsum(b)[t] - 1, 0, K - 1)
    valid_mask   [B, K]:bool    True for real chunks, False for padding slots
    ```

    Selected boundary tokens are gathered in strictly ascending temporal order
    via a deterministic composite-key ``topk`` so downstream causal models
    (e.g. ``masked_attention`` using ``valid_mask`` and ``ema_scan`` using
    ``packed_probs``) never leak future tokens. Padded slots beyond the number
    of boundaries are explicitly zeroed so unused slots never leak values or
    spurious gradients into non-boundary positions.

    Gradients flow cleanly through ``packed`` into selected positions of ``x``
    and through ``packed_probs`` into selected positions of ``probs``. Pair
    with ``gather_axis(z_smooth, seg_ids, dim=1)`` for causal dechunking.
    """

    def __init__(self, max_chunks, threshold=0.5, force_first=True):
        super().__init__()
        self.max_chunks = int(max_chunks)
        if self.max_chunks < 1:
            raise HNDLError("E_ARGUMENT", f"boundary_pack max_chunks must be >= 1, got {self.max_chunks}")
        self.threshold = float(threshold)
        self.force_first = bool(force_first)

    def forward(self, x, probs):
        if x.ndim != 3:
            raise HNDLError("E_RANK", f"boundary_pack x must have rank 3 [B, T, D], got rank {x.ndim}")
        b, t, d = x.shape
        if probs.ndim == 3:
            if probs.shape[2] != 1:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"boundary_pack 3D probs last axis must be 1, got {probs.shape[2]}",
                )
            p = probs.squeeze(-1)
        elif probs.ndim == 2:
            p = probs
        else:
            raise HNDLError(
                "E_RANK",
                f"boundary_pack probs must have rank 3 [B, T, 1] or rank 2 [B, T], got rank {probs.ndim}",
            )
        if p.shape[0] != b or p.shape[1] != t:
            raise HNDLError(
                "E_CONSTRAINT",
                f"boundary_pack probs shape {tuple(probs.shape)} does not match x batch/length ({b}, {t})",
            )
        k = self.max_chunks
        if k > t:
            raise HNDLError(
                "E_CONSTRAINT",
                f"boundary_pack max_chunks={k} cannot exceed sequence length T={t}",
            )

        p_cast = p if p.dtype == x.dtype else p.to(x.dtype)
        if b == 0:
            return (
                x[:, :k, :] * 0.0,
                p_cast[:, :k].unsqueeze(-1) * 0.0,
                torch.empty((0, t), device=x.device, dtype=torch.int64),
                torch.empty((0, k), device=x.device, dtype=torch.bool),
            )

        is_boundary = p.detach() >= self.threshold
        if self.force_first:
            first_col = torch.ones((b, 1), device=x.device, dtype=torch.bool)
            is_boundary = torch.cat((first_col, is_boundary[:, 1:]), dim=1)

        seg_ids = (torch.cumsum(is_boundary.to(torch.int64), dim=1) - 1).clamp(0, k - 1)

        pos = torch.arange(t, device=x.device, dtype=torch.int64).unsqueeze(0).expand(b, t)
        sort_key = torch.where(is_boundary, pos, pos + t)
        _, selected_idx = torch.topk(sort_key, k, dim=1, largest=False, sorted=True)

        valid_mask = is_boundary.gather(1, selected_idx)
        mask_f = valid_mask.unsqueeze(-1).to(x.dtype)

        idx_exp = selected_idx.unsqueeze(-1).expand(-1, -1, d)
        packed = x.gather(1, idx_exp) * mask_f
        packed_probs = p_cast.gather(1, selected_idx).unsqueeze(-1) * mask_f
        return packed, packed_probs, seg_ids, valid_mask

    def extra_repr(self):
        return f"max_chunks={self.max_chunks}, threshold={self.threshold}, force_first={self.force_first}"
