"""Cumulative sum along a non-batch axis with incremental sequence streaming."""

import torch
from torch import nn

from ..errors import HNDLError
from ..operator import Arg, Example, SUPPORTED_RANKS, operator


def _validate(args):
    if args["dim"] == 0:
        raise HNDLError("E_ARGUMENT", "cumsum cannot accumulate along the batch axis (dim=0)")


def _relation(s):
    shape = s.shape("x") or s.shape("out")
    if shape is None:
        return
    rank = len(shape)
    dim = s.args["dim"]
    resolved = dim + rank if dim < 0 else dim
    if resolved < 0 or resolved >= rank:
        s.error("E_ARGUMENT", f"cumsum dim={dim} is out of range for rank-{rank} tensor")
    if resolved == 0:
        s.error(
            "E_ARGUMENT",
            f"cumsum cannot accumulate along the batch axis (dim={dim} resolves to axis 0 for rank {rank})",
        )


def _reference(module):
    def run(x):
        return torch.cumsum(x, dim=module.dim)
    return run


@operator(
    "cumsum",
    summary="Cumulative sum along one non-batch axis, with streaming accumulator support along axis 1.",
    shape="x[B, ...] -> out[B, ...]",
    relation=_relation,
    validate=_validate,
    args={
        "dim": Arg(
            int,
            1,
            min=-(max(SUPPORTED_RANKS) - 1),
            max=max(SUPPORTED_RANKS) - 1,
            help="Non-batch axis along which to accumulate; supports negative indexing (default: 1).",
        ),
    },
    reference=_reference,
    examples=[
        Example(
            "cumsum()",
            ("B", 8, 16),
            ("B", 8, 16),
            "Prefix sum along the sequence axis (dim=1) of a [B, T, D] sequence.",
        ),
        Example(
            "cumsum(dim=-1)",
            ("B", 8, 16),
            ("B", 8, 16),
            "Cumulative sum across the trailing feature axis using negative indexing.",
        ),
        Example(
            "cumsum(dim=2)",
            ("B", 4, 6, 8),
            ("B", 4, 6, 8),
            "Cumulative sum along the height axis of a rank-4 tensor.",
        ),
    ],
    category="arithmetic",
)
class Cumsum(nn.Module):
    """Cumulative sum ``torch.cumsum(x, dim=dim)`` over a non-batch axis for
    tensors of rank 2 through 5.

    ```text
    out[..., i, ...] = sum_{k <= i} x[..., k, ...]
    ```

    Positive and negative axis indices are accepted as long as the resolved axis
    is not the batch axis ``0`` (rejected with ``E_ARGUMENT``). Shape, rank,
    and dtype are preserved with zero learned parameters.

    **Incremental streaming.** On rank-3 ``[B, T, D]`` sequences with resolved
    ``dim == 1`` (sequence axis), ``Cumsum`` supports ``InferenceCache`` by
    retaining a running accumulator ``[B, 1, D]`` across chunks so prefill and
    token-by-token decoding match full-sequence ``cumsum`` identically. When
    operating on the feature axis (resolved ``dim == 2``), ``Cumsum`` is
    stateless and tokenwise.
    """

    _supports_inference_cache = True

    def __init__(self, dim=1, *, input_shapes=None):
        super().__init__()
        self.dim = int(dim)
        if self.dim == 0:
            raise HNDLError("E_ARGUMENT", "cumsum cannot accumulate along the batch axis (dim=0)")
        if input_shapes is not None and "x" in input_shapes:
            rank = len(input_shapes["x"])
            resolved = self.dim + rank if self.dim < 0 else self.dim
            if resolved <= 0 or resolved >= rank:
                raise HNDLError("E_ARGUMENT", f"cumsum dim={self.dim} is invalid for rank-{rank} tensor")
            self._supports_inference_cache = rank == 3 and resolved == 1
        else:
            self._supports_inference_cache = self.dim in (1, -2)

    def _forward_cached(self, x, cache, node_id):
        resolved = self.dim + x.ndim if self.dim < 0 else self.dim
        if x.ndim != 3 or resolved != 1:
            raise HNDLError("E_UNSUPPORTED", "incremental cumsum requires a rank-3 sequence with dim=1")
        state = cache._node(self, node_id, x, "cumsum")
        local = torch.cumsum(x, dim=1)
        running = state.tensors.get("running")
        out = local if running is None else (local + running)
        tail = out[:, -1:, :]
        if running is None:
            state.tensors["running"] = tail.detach().clone()
        else:
            running.copy_(tail)
        state.position += x.shape[1]
        return out

    def forward(self, x, *, cache=None, node_id=None):
        if cache is not None:
            return self._forward_cached(x, cache, node_id)
        resolved = self.dim + x.ndim if self.dim < 0 else self.dim
        if resolved <= 0 or resolved >= x.ndim:
            raise HNDLError("E_ARGUMENT", f"cumsum dim={self.dim} is invalid for rank-{x.ndim} tensor")
        return torch.cumsum(x, dim=resolved)

    def extra_repr(self):
        return f"dim={self.dim}"
