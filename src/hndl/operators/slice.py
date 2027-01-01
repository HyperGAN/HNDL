"""Static axis slicing along a single non-batch dimension."""

import torch
from torch import nn

from ..errors import HNDLError
from ..operator import Arg, Example, SUPPORTED_RANKS, operator


def _validate(args):
    if args["dim"] == 0:
        raise HNDLError("E_ARGUMENT", "slice cannot slice the batch axis (dim=0)")
    start, end = args["start"], args["end"]
    if start >= 0 and end > 0 and start >= end:
        raise HNDLError("E_ARGUMENT", f"slice start={start} must be strictly less than end={end}")
    if start < 0 and end < 0 and start >= end:
        raise HNDLError("E_ARGUMENT", f"slice start={start} must be strictly less than end={end}")


def _relation(s):
    known = s.shape("x") or s.shape("out")
    if known is None:
        return
    rank = len(known)
    dim = s.args["dim"]
    start = s.args["start"]
    end = s.args["end"]
    step = s.args["step"]

    resolved = dim + rank if dim < 0 else dim
    if resolved < 0 or resolved >= rank:
        s.error("E_ARGUMENT", f"slice dim={dim} is out of range for rank-{rank} tensor")
    if resolved == 0:
        s.error(
            "E_ARGUMENT",
            f"slice cannot slice the batch axis (dim={dim} resolves to axis 0 for rank {rank})",
        )

    s.rank("x", rank)
    s.rank("out", rank)
    a, b = s.shape("x"), s.shape("out")
    for axis in range(1, rank):
        if axis == resolved:
            continue
        extent = a[axis] if a[axis] is not None else b[axis]
        if extent is not None:
            s.axis("x", axis, extent)
            s.axis("out", axis, extent)

    in_len = a[resolved]
    out_len = b[resolved]

    # When output extent is uniquely fixed by (start, end, step) alone, emit it immediately.
    if start >= 0 and end > 0:
        s.axis("out", resolved, (end - start + step - 1) // step)
    elif start < 0 and end == 0:
        s.axis("out", resolved, (-start + step - 1) // step)
    elif start < 0 and end < 0:
        s.axis("out", resolved, (end - start + step - 1) // step)

    if in_len is not None:
        start_idx = start + in_len if start < 0 else start
        end_idx = in_len if end == 0 else (end + in_len if end < 0 else end)
        if start_idx < 0 or start_idx >= in_len:
            s.error(
                "E_CONSTRAINT",
                f"slice start={start} is out of bounds for dim {resolved} of extent {in_len}",
            )
        if end_idx <= 0 or end_idx > in_len:
            s.error(
                "E_CONSTRAINT",
                f"slice end={end} is out of bounds for dim {resolved} of extent {in_len}",
            )
        if start_idx >= end_idx:
            s.error(
                "E_CONSTRAINT",
                f"slice [{start}:{end}:{step}] produces an empty extent on dim {resolved} of extent {in_len}",
            )
        computed = (end_idx - start_idx + step - 1) // step
        s.axis("out", resolved, computed)
    elif out_len is not None:
        # Backward inference where input extent is uniquely determined or tightly bounded.
        if start >= 0 and end == 0:
            if step == 1:
                s.axis("x", resolved, start + out_len)
            else:
                s.interval("x", resolved, start + (out_len - 1) * step + 1, start + out_len * step)
        elif start >= 0 and end < 0:
            if step == 1:
                s.axis("x", resolved, start - end + out_len)
            else:
                s.interval("x", resolved, start - end + (out_len - 1) * step + 1, start - end + out_len * step)
        elif start < 0 and end > 0 and step == 1:
            inferred = end - start - out_len
            if inferred < max(-start, end):
                s.error(
                    "E_CONSTRAINT",
                    f"slice [{start}:{end}:1] cannot produce output extent {out_len} for any valid input extent",
                )
            s.axis("x", resolved, inferred)


def _reference(module):
    dim, start, end, step = module.dim, module.start, module.end, module.step

    def run(x):
        resolved = dim + x.ndim if dim < 0 else dim
        extent = x.shape[resolved]
        start_idx = start + extent if start < 0 else start
        end_idx = extent if end == 0 else (end + extent if end < 0 else end)
        idx = torch.arange(start_idx, end_idx, step, device=x.device, dtype=torch.long)
        return x.index_select(resolved, idx)

    return run


@operator(
    "slice",
    summary="Slice a contiguous or strided range along one non-batch axis.",
    shape="x -> out",
    relation=_relation,
    validate=_validate,
    reference=_reference,
    shape_text="out[dim] == ceil((end - start) / step) with end=0 meaning axis end; other axes equal",
    args={
        "dim": Arg(
            int,
            min=-(max(SUPPORTED_RANKS) - 1),
            max=max(SUPPORTED_RANKS) - 1,
            help="Non-batch axis to slice; supports negative indexing and forbids batch axis 0.",
        ),
        "start": Arg(
            int,
            0,
            help="Inclusive start index along dim (supports negative indices).",
        ),
        "end": Arg(
            int,
            0,
            help="Exclusive end index along dim (0 means end of axis; supports negative indices).",
        ),
        "step": Arg(
            int,
            1,
            min=1,
            help="Positive stride between selected elements along dim.",
        ),
    },
    examples=[
        Example(
            "slice(1, 5, 0)",
            ("B", 21, 16),
            ("B", 16, 16),
            "Drop 5 prefix tokens ([CLS] + 4 registers) to keep the 16 patch tokens.",
        ),
        Example(
            "slice(-1, 0, 8, 2)",
            ("B", 4, 16),
            ("B", 4, 4),
            "Take every second feature from the first 8 channels along the last axis.",
        ),
        Example(
            "linear()\nslice(2, 4, 0)",
            ("B", 6, 8),
            ("B", 6, 12),
            "Backward inference solves the linear output width 16 = 4 + 12.",
        ),
    ],
    category="shape",
)
class Slice(nn.Module):
    """Slices a non-batch axis ``dim`` over ``[start:end:step]`` with ``end=0``
    denoting the end of the axis (equivalent to Python's ``None`` stop).

    ```text
    out = x[..., start : (extent if end == 0 else end) : step, ...]
    ```

    Supports ranks 2 through 5 and negative indexing for ``dim``, ``start``, and
    ``end``, while rejecting the batch axis (``dim=0`` or a negative ``dim``
    resolving to axis 0). Stateless with zero parameters and zero FLOPs; returns
    a view sharing autograd with the input and preserves compute/index dtypes.

    Shape inference propagates bidirectionally on all non-sliced axes and along
    ``dim`` whenever the input extent is uniquely determined (e.g. ``start >= 0``
    with ``end <= 0`` and ``step == 1``). Tokenwise streaming-safe whenever
    ``dim`` does not select the sequence axis 1.
    """

    def __init__(self, dim, start=0, end=0, step=1):
        super().__init__()
        self.dim = int(dim)
        self.start = int(start)
        self.end = int(end)
        self.step = int(step)
        if self.dim == 0:
            raise HNDLError("E_ARGUMENT", "slice cannot slice the batch axis (dim=0)")
        if self.step < 1:
            raise HNDLError("E_ARGUMENT", f"slice step must be >= 1, got {self.step}")

    def forward(self, x):
        resolved = self.dim + x.ndim if self.dim < 0 else self.dim
        if resolved <= 0 or resolved >= x.ndim:
            raise HNDLError("E_ARGUMENT", f"slice dim={self.dim} is invalid for rank-{x.ndim} tensor")
        extent = x.shape[resolved]
        start_idx = self.start + extent if self.start < 0 else self.start
        end_idx = extent if self.end == 0 else (self.end + extent if self.end < 0 else self.end)
        if start_idx < 0 or end_idx > extent or start_idx >= end_idx:
            raise HNDLError(
                "E_RUNTIME",
                f"slice [{self.start}:{self.end}:{self.step}] is out of bounds for dim {resolved} of extent {extent}",
            )
        if self.step == 1:
            return x.narrow(resolved, start_idx, end_idx - start_idx)
        slices = [slice(None)] * x.ndim
        slices[resolved] = slice(start_idx, end_idx, self.step)
        return x[tuple(slices)]

    def extra_repr(self):
        return f"dim={self.dim}, start={self.start}, end={self.end}, step={self.step}"
