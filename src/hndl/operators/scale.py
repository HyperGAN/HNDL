from torch import nn

from ..operator import Arg, Example, operator


@operator(
    "scale",
    summary="Multiply a tensor by a fixed scalar with an optional fixed scalar bias.",
    shape="x[B, ...] -> out[B, ...]",
    args={
        "factor": Arg(float, help="Constant every element is multiplied by; it is not learned."),
        "bias": Arg(
            float,
            0.0,
            positional=False,
            since="0.21.0",
            help="Constant scalar added after multiplication: out = factor * x + bias.",
        ),
    },
    reference=lambda module: (lambda x: x * module.factor if module.bias == 0.0 else x * module.factor + module.bias),
    examples=[
        Example('saved = x\nlinear(8, name="branch")\nrelu()\nh = linear(4)\ns = scale(h, 0.5)\nadd(s, saved)',
                ("B", 4), ("B", 4), "A residual whose branch is damped by 0.5 before the sum."),
        Example("linear(8)\nscale(2.0)\ntanh()", ("B", 5, 4), ("B", 5, 8),
                "Sequences: the factor applies to every position and feature."),
        Example("conv(4, kernel_size=3, padding=1)\nscale(0.1)\nrelu()", ("B", 3, 8, 8), ("B", 4, 8, 8),
                "Images: a constant gain on the convolution output."),
        Example("scale(1.0, bias=1.0)", ("B", 4, 8), ("B", 4, 8),
                "Add a fixed scalar offset of +1.0 (e.g. modulation scale 1 + gamma or AltUp correction + 1)."),
    ],
    category="arithmetic",
)
class Scale(nn.Module):
    """``out = factor * x + bias``: a shape-, rank-, and dtype-preserving
    constant affine scalar transform with no parameters and no buffers. Both
    ``factor`` and ``bias`` are plan constants, not learned values, so the
    gradient is ``factor * grad_out`` and behavior is identical in train and
    eval mode. With the default ``bias=0.0``, this reduces to ``factor * x``;
    with ``factor=1.0, bias=c`` it implements ``add_scalar``; and
    ``scale(relu(scale(x, -1.0, bias=c)), -1.0, bias=c)`` gives exact
    one-sided upper clipping ``min(x, c)``.
    """

    def __init__(self, factor, bias=0.0):
        super().__init__()
        self.factor = factor
        self.bias = float(bias)

    def forward(self, x):
        if self.bias == 0.0:
            return x * self.factor
        return x * self.factor + self.bias

    def extra_repr(self):
        if self.bias != 0.0:
            return f"factor={self.factor}, bias={self.bias}"
        return f"factor={self.factor}"
