import torch
from torch import nn

from ..operator import Arg, Example, operator


def _reference(module):
    value, dtype = module.value, module.dtype

    def zeros_like(x):
        return torch.full_like(x, value, dtype=dtype)

    return zeros_like


@operator(
    "zeros_like",
    identity="zeros_like",
    version=1,
    summary="Emit a tensor of the same shape as the input filled with zeros (or a constant value).",
    shape="x[B, ...]:any -> out[B, ...]",
    args={
        "value": Arg(float, 0.0, positional=False, help="Scalar fill value (defaults to 0.0)."),
    },
    reference=_reference,
    examples=[
        Example(
            "z = zeros_like(x)\nadd(x, z)",
            ("B", 8),
            ("B", 8),
            "Emit a zero-filled tensor matching the rank-2 input shape.",
        ),
        Example(
            "h = linear(16)\nz = zeros_like(h, value=1.0)\nadd(h, z)",
            ("B", 6, 8),
            ("B", 6, 16),
            "Emit a constant tensor filled with 1.0 matching a rank-3 sequence shape.",
        ),
    ],
    category="arithmetic",
)
class ZerosLike(nn.Module):
    """``out = full_like(x, value, dtype=compute_dtype)``: emit a constant tensor
    matching the runtime shape and device of ``x``, with no parameters and no
    buffers.

    ```text
    out.shape == x.shape
    out[...]  =  value
    ```

    ``value`` defaults to ``0.0``, making ``zeros_like(x)`` a zero-initialized
    recurrent state or scratchpad that adapts to any rank (2, 3, 4, or 5) and
    any dynamic sequence length ``T`` at runtime.

    The input port accepts any dtype, including integer token ids or boolean
    masks, while the output always carries the plan's compute dtype
    (``float32``, ``float16``, or ``bfloat16``). The emitted tensor is created
    fresh on every call and detached from the autograd graph: it requires no
    gradient and passes no gradient back to ``x``. Behavior is deterministic
    and identical in train and eval mode.

    Because the shape relation preserves all axes identically, shapes propagate
    bidirectionally through ``zeros_like`` during resolution.
    """

    def __init__(self, value=0.0):
        super().__init__()
        self.value = float(value)
        # Unregistered so the node stays stateless; _apply keeps it in step
        # with the dtype and device the plan casts this module to.
        self._prototype = torch.empty(0)

    @property
    def dtype(self):
        """The compute dtype the plan built this node with."""
        return self._prototype.dtype

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self._prototype = fn(self._prototype)
        return self

    def forward(self, x):
        return torch.full_like(x, self.value, dtype=self._prototype.dtype)

    def extra_repr(self):
        return f"value={self.value}"
