"""Causal sequence lag (right-shift with zero-padding) with streaming ring buffer."""

import torch
from torch import nn

from ..errors import HNDLError
from ..operator import Arg, Example, SUPPORTED_RANKS, operator


def _validate(args):
    if args["dim"] == 0:
        raise HNDLError("E_ARGUMENT", "shift cannot operate along the batch axis (dim=0)")


def _relation(s):
    shape = s.shape("x") or s.shape("out")
    if shape is None:
        return
    rank = len(shape)
    dim = s.args["dim"]
    resolved = dim + rank if dim < 0 else dim
    if resolved < 0 or resolved >= rank:
        s.error("E_ARGUMENT", f"shift dim={dim} is out of range for rank-{rank} tensor")
    if resolved == 0:
        s.error(
            "E_ARGUMENT",
            f"shift cannot operate along the batch axis (dim={dim} resolves to axis 0 for rank {rank})",
        )


def _reference(module):
    def run(x):
        axis = module.dim + x.ndim if module.dim < 0 else module.dim
        length = x.shape[axis]
        if module.steps >= length:
            return x * 0.0
        pad_shape = list(x.shape)
        pad_shape[axis] = module.steps
        zeros = torch.zeros(pad_shape, device=x.device, dtype=x.dtype)
        idx = [slice(None)] * x.ndim
        idx[axis] = slice(0, length - module.steps)
        return torch.cat((zeros, x[tuple(idx)]), dim=axis)
    return run


@operator(
    "shift",
    summary="Causal right-shift (lag) along a non-batch axis by steps positions, zero-padding the leading entries.",
    shape="x[B, ...] -> out[B, ...]",
    relation=_relation,
    validate=_validate,
    args={
        "steps": Arg(
            int,
            1,
            min=1,
            help="Positive number of positions to shift right along dim, zero-padding leading entries.",
        ),
        "dim": Arg(
            int,
            1,
            min=-(max(SUPPORTED_RANKS) - 1),
            max=max(SUPPORTED_RANKS) - 1,
            positional=False,
            help="Non-batch axis along which to lag; defaults to 1 (sequence axis) and supports negative indexing.",
        ),
    },
    reference=_reference,
    examples=[
        Example(
            "shift()",
            ("B", 8, 16),
            ("B", 8, 16),
            "1-step causal token shift along axis 1 (RWKV-7 token shift / temporal difference).",
        ),
        Example(
            "shift(3)",
            ("B", 8, 16),
            ("B", 8, 16),
            "3-step causal lag zero-padding positions 0..2 and shifting positions 0..4 to 3..7.",
        ),
        Example(
            "shift(2, dim=-1)",
            ("B", 4, 8, 6),
            ("B", 4, 8, 6),
            "Right-shift along the last axis of a rank-4 tensor.",
        ),
    ],
    category="sequence",
)
class Shift(nn.Module):
    """Causal right-shift (lag) along a non-batch axis ``dim`` by ``steps``
    positions, zero-padding the first ``steps`` positions and dropping the last
    ``steps`` positions so the tensor shape is preserved:

    ```text
    out[..., t, ...] = 0                 for t < steps
    out[..., t, ...] = x[..., t - steps, ...]   for t >= steps
    ```

    Supports ranks 2 through 5 with zero learned parameters. When
    ``steps >= x.shape[dim]``, returns zeros of the same shape and dtype while
    preserving autograd connectivity (zero input gradients).

    **Incremental streaming.** On rank-3 ``[B, T, D]`` sequences with resolved
    ``dim == 1`` (sequence axis), ``Shift`` supports ``InferenceCache`` by
    maintaining a ``steps``-token history buffer ``[B, steps, D]`` so arbitrary
    chunked prefill and token-by-token decoding match full-sequence ``shift``
    identically. When operating on the feature axis (resolved ``dim == 2``),
    ``Shift`` is stateless and tokenwise.
    """

    _supports_inference_cache = True

    def __init__(self, steps=1, dim=1, *, input_shapes=None):
        super().__init__()
        self.steps = int(steps)
        if self.steps < 1:
            raise HNDLError("E_ARGUMENT", f"shift steps must be >= 1, got {self.steps}")
        self.dim = int(dim)
        if self.dim == 0:
            raise HNDLError("E_ARGUMENT", "shift cannot operate along the batch axis (dim=0)")
        if input_shapes is not None and "x" in input_shapes:
            rank = len(input_shapes["x"])
            resolved = self.dim + rank if self.dim < 0 else self.dim
            if resolved <= 0 or resolved >= rank:
                raise HNDLError("E_ARGUMENT", f"shift dim={self.dim} is invalid for rank-{rank} tensor")
            self._supports_inference_cache = rank == 3 and resolved == 1
        else:
            self._supports_inference_cache = self.dim in (1, -2)

    def _forward_cached(self, x, cache, node_id):
        resolved = self.dim + x.ndim if self.dim < 0 else self.dim
        if x.ndim != 3 or resolved != 1:
            raise HNDLError("E_UNSUPPORTED", "incremental shift requires a rank-3 sequence with dim=1")
        state = cache._node(self, node_id, x, f"shift:{self.steps}")
        batch, count, width = x.shape
        history = state.tensors.get("history")
        if history is None:
            history = torch.zeros((batch, self.steps, width), device=x.device, dtype=x.dtype)
            state.tensors["history"] = history
        window = torch.cat((history, x), dim=1)
        out = window[:, :count, :].contiguous()
        history.copy_(window[:, -self.steps:, :])
        state.position += count
        return out

    def forward(self, x, *, cache=None, node_id=None):
        if cache is not None:
            return self._forward_cached(x, cache, node_id)
        resolved = self.dim + x.ndim if self.dim < 0 else self.dim
        if resolved <= 0 or resolved >= x.ndim:
            raise HNDLError("E_ARGUMENT", f"shift dim={self.dim} is invalid for rank-{x.ndim} tensor")
        length = x.shape[resolved]
        if self.steps >= length:
            return x * 0.0
        pad_shape = list(x.shape)
        pad_shape[resolved] = self.steps
        zeros = x.new_zeros(pad_shape)
        prefix = x.narrow(resolved, 0, length - self.steps)
        return torch.cat((zeros, prefix), dim=resolved)

    def extra_repr(self):
        return f"steps={self.steps}, dim={self.dim}"
