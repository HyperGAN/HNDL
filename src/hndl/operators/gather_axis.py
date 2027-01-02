"""General non-batch axis index gather for sequence dechunking and N-D indexing."""

import torch
from torch import nn
from torch.nn import functional as F

from ..errors import HNDLError
from ..operator import Arg, Example, SUPPORTED_RANKS, operator


def _validate(args):
    if args["dim"] == 0:
        raise HNDLError("E_ARGUMENT", "gather_axis cannot gather along the batch axis (dim=0)")


def _relation(s):
    idx_dtype = s.dtype("indices")
    if idx_dtype is not None and idx_dtype != "int64":
        s.error("E_DTYPE", f"gather_axis indices must have dtype int64, got {idx_dtype}")

    s.share_batch("x", "indices", "out")
    x_s = s.shape("x")
    i_s = s.shape("indices")
    o_s = s.shape("out")

    rank = None
    if x_s is not None:
        rank = len(x_s)
    elif o_s is not None:
        rank = len(o_s)
    elif i_s is not None and len(i_s) > 2:
        rank = len(i_s)

    if rank is None:
        return

    s.rank("x", rank)
    s.rank("out", rank)
    x_s = s.shape("x")
    o_s = s.shape("out")

    dim = s.args["dim"]
    axis = dim + rank if dim < 0 else dim
    if axis < 0 or axis >= rank:
        s.error("E_ARGUMENT", f"gather_axis dim={dim} is out of range for rank-{rank} tensor")
    if axis == 0:
        s.error(
            "E_ARGUMENT",
            f"gather_axis cannot gather along the batch axis (dim={dim} resolves to axis 0 for rank {rank})",
        )

    for j in range(1, rank):
        if j == axis:
            continue
        extent = x_s[j] if x_s[j] is not None else o_s[j]
        if extent is not None:
            s.axis("x", j, extent)
            s.axis("out", j, extent)

    if i_s is None:
        return

    idx_rank = len(i_s)
    if idx_rank not in (2, rank):
        s.error(
            "E_RANK",
            f"gather_axis indices must have rank 2 [B, L] or match x rank {rank}, got rank {idx_rank}",
        )

    if idx_rank == 2:
        length = i_s[1] if i_s[1] is not None else o_s[axis]
        if length is not None:
            s.axis("indices", 1, length)
            s.axis("out", axis, length)
    else:
        for j in range(1, rank):
            cands = [sh[j] for sh in (i_s, o_s) if sh[j] is not None]
            if j != axis and x_s[j] is not None:
                cands.append(x_s[j])
            if cands:
                extent = cands[0]
                s.axis("indices", j, extent)
                s.axis("out", j, extent)
                if j != axis:
                    s.axis("x", j, extent)


def _reference(module):
    """Independent advanced-indexing / one-hot contraction reference without torch.gather."""
    dim = module.dim

    def run(x, indices):
        rank = x.ndim
        axis = dim + rank if dim < 0 else dim
        b = x.shape[0]
        if indices.ndim == 2 and rank > 2:
            moved = x.movedim(axis, 1)
            rows = torch.arange(b, device=x.device).unsqueeze(1)
            gathered = moved[rows, indices]
            return gathered.movedim(1, axis)
        one_hot = F.one_hot(indices, num_classes=x.shape[axis]).to(x.dtype)
        x_last = x.movedim(axis, -1)
        oh_moved = one_hot.movedim(axis, -2)
        out_last = (x_last.unsqueeze(-2) * oh_moved).sum(dim=-1)
        return out_last.movedim(-1, axis)

    return run


@operator(
    "gather_axis",
    summary="Gather slices or elements from x along a non-batch axis using int64 indices.",
    shape="x, indices:int64 -> out",
    relation=_relation,
    validate=_validate,
    shape_text="out has the rank and non-dim extents of x, with out[dim] == indices[1] for rank-2 indices [B, L], "
               "or out.shape == indices.shape for full-rank indices matching x on non-dim axes",
    args={
        "dim": Arg(
            int,
            1,
            min=-(max(SUPPORTED_RANKS) - 1),
            max=max(SUPPORTED_RANKS) - 1,
            positional=False,
            help="Non-batch axis along which to gather; supports negative indexing (default: 1).",
        ),
    },
    reference=_reference,
    examples=[
        Example(
            "probs = sigmoid(linear(x, 1, bias=False))\n"
            "packed, p_probs, seg_ids, valid = boundary_pack(x, probs, 8)\n"
            "gather_axis(packed, seg_ids, dim=1)",
            ("B", 16, 32),
            ("B", 16, 32),
            "H-Net causal dechunking: map packed chunks [B, 8, 32] back to token positions [B, 16, 32] via seg_ids.",
        ),
        Example(
            "h = embedding(x, 16, 12)\ngather_axis(h, x, dim=1)",
            ("B", 10),
            ("B", 10, 12),
            "Gather slices along axis 1 of a [B, 10, 12] sequence using [B, 10] int64 indices.",
            input_dtype="int64",
        ),
        Example(
            "h = embedding(x, 16, 12)\ngather_axis(h, x, dim=-1)",
            ("B", 10),
            ("B", 10, 10),
            "Gather along the feature axis (dim=-1) using negative axis indexing.",
            input_dtype="int64",
        ),
    ],
    category="shape",
)
class GatherAxis(nn.Module):
    """General batched index gather along a non-batch axis ``dim`` for tensors
    of rank 2 through 5.

    Supports two index layouts (both ``int64``):

    - **Axis-slice indices** ``indices[B, L]`` (rank 2): replaces axis ``dim``
      of ``x`` with length ``L``, broadcasting across all other non-batch axes::

          out[b, ..., l, ...] = x[b, ..., indices[b, l], ...]

      For example, H-Net causal dechunking gathers ``packed[B, K, D]`` by
      ``seg_ids[B, T]`` along ``dim=1`` to produce ``out[B, T, D]``.
    - **Full-rank indices** ``indices`` with ``indices.ndim == x.ndim`` matching
      ``x`` along every axis except ``dim``: performs elementwise
      ``torch.gather(x, dim=dim, index=indices)``.

    Zero learned parameters and zero floating-point arithmetic. Gradients
    scatter-add cleanly back into ``x`` (with duplicate index contributions
    summed exactly), and forward-mode AD (``fwAD``), ``torch.compile``,
    ``prepare_for_export``, and standalone PyTorch export are all supported.
    """

    def __init__(self, dim=1):
        super().__init__()
        self.dim = int(dim)
        if self.dim == 0:
            raise HNDLError("E_ARGUMENT", "gather_axis cannot gather along the batch axis (dim=0)")

    def forward(self, x, indices):
        rank = x.ndim
        if rank not in SUPPORTED_RANKS:
            raise HNDLError("E_RANK", f"gather_axis x rank must be in {SUPPORTED_RANKS}, got {rank}")
        axis = self.dim + rank if self.dim < 0 else self.dim
        if axis <= 0 or axis >= rank:
            raise HNDLError("E_ARGUMENT", f"gather_axis dim={self.dim} is invalid for rank-{rank} tensor")
        if indices.dtype != torch.int64:
            raise HNDLError("E_DTYPE", f"gather_axis indices must have dtype int64, got {indices.dtype}")

        b = x.shape[0]
        if indices.shape[0] != b:
            raise HNDLError(
                "E_CONSTRAINT",
                f"gather_axis batch mismatch: x has B={b}, indices has B={indices.shape[0]}",
            )

        if indices.ndim == 2 and rank > 2:
            out_len = indices.shape[1]
            view_shape = [b] + [1] * (rank - 1)
            view_shape[axis] = out_len
            exp_shape = list(x.shape)
            exp_shape[axis] = out_len
            idx_exp = indices.view(view_shape).expand(exp_shape)
            return torch.gather(x, dim=axis, index=idx_exp)

        if indices.ndim != rank:
            raise HNDLError(
                "E_RANK",
                f"gather_axis indices must have rank 2 [B, L] or rank {rank}, got rank {indices.ndim}",
            )
        for j in range(1, rank):
            if j != axis and indices.shape[j] != x.shape[j]:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"gather_axis indices shape {tuple(indices.shape)} conflicts with x shape {tuple(x.shape)} on axis {j}",
                )
        return torch.gather(x, dim=axis, index=indices)

    def extra_repr(self):
        return f"dim={self.dim}"
