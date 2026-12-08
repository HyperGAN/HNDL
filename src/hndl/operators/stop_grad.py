from torch import nn

from ..operator import Example, operator


def _reference(module):
    def stop_grad(x):
        return x.detach()

    return stop_grad


@operator(
    "stop_grad",
    identity="stop_grad",
    version=1,
    summary="Pass values through unchanged while stopping gradient flow (explicit detach for truncated BPTT).",
    shape="x[B, ...] -> out[B, ...]",
    args={},
    reference=_reference,
    examples=[
        Example(
            "h = linear(16)\nadd(h, stop_grad(h))",
            ("B", 8),
            ("B", 16),
            "Combine a live branch with a detached copy so gradients flow only through the live path.",
        ),
        Example(
            "h = linear(16)\ns = stop_grad(h)\nadd(h, linear(s, 16))",
            ("B", 6, 8),
            ("B", 6, 16),
            "Truncated BPTT boundary on a rank-3 sequence: detach the recurrent state before the next projection.",
        ),
    ],
    category="core",
)
class StopGrad(nn.Module):
    """Returns ``x.detach()``: identical values, shape, dtype, and device as
    ``x``, severed from the autograd graph so no gradient flows backward
    through this node.

    ```text
    forward:  out = x
    backward: dL/dx = 0
    ```

    Use ``stop_grad`` to express truncated backpropagation through time (BPTT)
    across recurrent or looped transformer iterations, target-network stops,
    or straight-through estimators. Shape, dtype, and device are preserved for
    every supported rank (2, 3, 4, or 5), and shape inference is bidirectional.
    The operator holds no parameters and no buffers, and behaves identically in
    train and eval mode.
    """

    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x.detach()
