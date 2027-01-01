"""Three-dimensional transposed volumetric convolution with optional causal temporal cropping."""

from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrizations

from ..errors import HNDLError
from ..operator import Arg, Example, INTS, MAX_DIMENSION_LITERAL, operator
from ..relations import conv_transpose_axis
from ._equalized import eval_weight


def _triple(value, name):
    if isinstance(value, int) and not isinstance(value, bool):
        return (value, value, value)
    if isinstance(value, (tuple, list)):
        if len(value) == 1:
            v = int(value[0])
            return (v, v, v)
        if len(value) == 3:
            return (int(value[0]), int(value[1]), int(value[2]))
    raise HNDLError("E_ARGUMENT", f"{name} must be an integer or a 3-tuple of integers (T, H, W), got {value!r}")


def _validate(args):
    k = _triple(args["kernel_size"], "kernel_size")
    st = _triple(args["stride"], "stride")
    pad = _triple(args["padding"], "padding")
    dil = _triple(args["dilation"], "dilation")
    opad = _triple(args["output_padding"], "output_padding")
    if any(o >= s and o >= d for o, s, d in zip(opad, st, dil)):
        raise HNDLError("E_ARGUMENT", "output_padding must be smaller than stride or dilation on each axis")
    if args.get("causal_temporal"):
        if pad[0] != 0:
            raise HNDLError(
                "E_ARGUMENT",
                f"causal_temporal=True requires temporal padding 0 (e.g. padding=(0, pH, pW)), got {pad!r}",
            )
        if dil[0] * (k[0] - 1) + opad[0] + 1 < st[0]:
            raise HNDLError(
                "E_ARGUMENT",
                "causal_temporal=True requires dilation_T * (kernel_T - 1) + output_padding_T + 1 >= stride_T",
            )


def _relation(s):
    args = s.args
    s.rank("x", 5)
    s.rank("out", 5)
    s.axis("x", 1, args.get("in_channels"))
    s.axis("out", 1, args.get("out_channels"))
    a, b = s.shape("x"), s.shape("out")
    s.arg("in_channels", a[1])
    s.arg("out_channels", b[1])
    for channels in (a[1], b[1]):
        if channels is not None and channels % args["groups"]:
            s.error("E_CONSTRAINT", f"groups={args['groups']} must divide input and output channels")

    k = _triple(args["kernel_size"], "kernel_size")
    st = _triple(args["stride"], "stride")
    pad = _triple(args["padding"], "padding")
    dil = _triple(args["dilation"], "dilation")
    opad = _triple(args["output_padding"], "output_padding")

    if args.get("causal_temporal"):
        stride_t = st[0]
        in_t, out_t = a[2], b[2]
        if in_t is not None:
            s.axis("out", 2, in_t * stride_t)
        if out_t is not None:
            if out_t % stride_t != 0:
                s.error(
                    "E_CONSTRAINT",
                    f"Causal deconv3d temporal output extent {out_t} must be divisible by temporal stride {stride_t}",
                )
            else:
                s.axis("x", 2, out_t // stride_t)
    else:
        conv_transpose_axis(s, 2, k[0], st[0], pad[0], dil[0], opad[0])

    conv_transpose_axis(s, 3, k[1], st[1], pad[1], dil[1], opad[1])
    conv_transpose_axis(s, 4, k[2], st[2], pad[2], dil[2], opad[2])


def _finalize(args, input_shapes, output_shapes):
    return {
        **args,
        "kernel_size": _triple(args["kernel_size"], "kernel_size"),
        "stride": _triple(args["stride"], "stride"),
        "padding": _triple(args["padding"], "padding"),
        "dilation": _triple(args["dilation"], "dilation"),
        "output_padding": _triple(args["output_padding"], "output_padding"),
    }


def _reference(module):
    def apply(x):
        weight = eval_weight(module)
        out = F.conv_transpose3d(
            x,
            weight,
            module.bias,
            stride=module.stride,
            padding=module.padding,
            output_padding=module.output_padding,
            groups=module.groups,
            dilation=module.dilation,
        )
        if module.causal_temporal:
            target_t = x.shape[2] * module.stride[0]
            out = out[:, :, :target_t, :, :]
        return out

    return apply


@operator(
    "deconv3d",
    param_roles={"weight": "projection_weight", "bias": "bias"},
    summary="Transposed three-dimensional convolution for volumetric upsampling with optional causal temporal cropping.",
    shape="x[B, C_in, T_in, H_in, W_in] -> out[B, C_out, T_out, H_out, W_out]",
    relation=_relation,
    validate=_validate,
    finalize=_finalize,
    reference=_reference,
    shape_text=(
        "Standard ConvTranspose3d arithmetic on (T, H, W); with causal_temporal=True, trailing temporal "
        "causal padding is cropped so T_out == T_in * stride_T exactly."
    ),
    args={
        "out_channels": Arg(
            int,
            inferable=True,
            min=1,
            max=MAX_DIMENSION_LITERAL,
            help="Output channels. Omit to infer from the consumer.",
        ),
        "in_channels": Arg(
            int,
            inferable=True,
            min=1,
            max=MAX_DIMENSION_LITERAL,
            positional=False,
            help="Input channels. Normally inferred from the incoming tensor.",
        ),
        "kernel_size": Arg(
            INTS,
            min=1,
            positional=False,
            help="Kernel depth, height, and width (kT, kH, kW); a single int applies to all three axes.",
        ),
        "stride": Arg(
            INTS,
            (1, 1, 1),
            min=1,
            positional=False,
            help="Upsampling step along (T, H, W); a single int applies to all three axes.",
        ),
        "padding": Arg(
            INTS,
            (0, 0, 0),
            min=0,
            positional=False,
            help="Implicit zero padding removed from each side of (T, H, W); temporal pad must be 0 when causal_temporal=True.",
        ),
        "dilation": Arg(
            INTS,
            (1, 1, 1),
            min=1,
            positional=False,
            help="Spacing between kernel taps along (T, H, W); a single int applies to all three axes.",
        ),
        "output_padding": Arg(
            INTS,
            (0, 0, 0),
            min=0,
            positional=False,
            help="Extra size added to one side of each output axis (T, H, W).",
        ),
        "groups": Arg(
            int,
            1,
            min=1,
            positional=False,
            help="Channel groups; must divide input and output channels.",
        ),
        "bias": Arg(bool, True, positional=False, help="Add a learned per-channel bias."),
        "causal_temporal": Arg(
            bool,
            False,
            positional=False,
            help="Crop trailing temporal causal padding so T_out == T_in * stride_T strictly causally.",
        ),
        "spectral_norm": Arg(
            bool,
            False,
            positional=False,
            help="Divide the weight by its largest singular value, estimated by power iteration.",
        ),
    },
    examples=[
        Example(
            "deconv3d(8, kernel_size=2, stride=2)",
            ("B", 16, 2, 4, 4),
            ("B", 8, 4, 8, 8),
            "Exact 2x volumetric upsampling along (T, H, W).",
        ),
        Example(
            "deconv3d(8, kernel_size=(4, 4, 4), stride=(2, 2, 2), padding=(0, 1, 1), causal_temporal=True)",
            ("B", 16, 2, 4, 4),
            ("B", 8, 4, 8, 8),
            "Temporally causal 2x upsampling cropping trailing causal excess symmetrically.",
        ),
        Example(
            "linear()\nreshape(8, 2, 2, 2)\ndeconv3d(4, kernel_size=4, stride=2, padding=1)",
            ("B", 16),
            ("B", 4, 4, 4, 4),
            "Backward shape inference solves the linear seed width through 3D transposed convolution.",
        ),
    ],
    category="convolution",
)
class ConvTranspose3d(nn.ConvTranspose3d):
    """Transposed three-dimensional convolution over ``[B, C, T, H, W]``
    volumetric tensors with parameters ``weight`` of shape
    ``[in_channels, out_channels / groups, kT, kH, kW]`` and optional ``bias``
    of shape ``[out_channels]``.

    With ``causal_temporal=True``, ``padding_T`` must be ``0`` and
    ``dilation_T * (kernel_T - 1) + output_padding_T + 1 >= stride_T``. Because
    every input frame ``t`` in a transposed convolution only scatters to output
    indices ``>= t * stride_T``, cropping the trailing temporal excess to
    ``out[:, :, :T_in * stride_T, :, :]`` is strictly temporally causal and
    establishes the exact bidirectional relation ``T_out == T_in * stride_T``.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=(1, 1, 1),
        padding=(0, 0, 0),
        dilation=(1, 1, 1),
        output_padding=(0, 0, 0),
        groups=1,
        bias=True,
        causal_temporal=False,
        spectral_norm=False,
    ):
        kernel_size = _triple(kernel_size, "kernel_size")
        stride = _triple(stride, "stride")
        padding = _triple(padding, "padding")
        dilation = _triple(dilation, "dilation")
        output_padding = _triple(output_padding, "output_padding")
        if any(o >= s and o >= d for o, s, d in zip(output_padding, stride, dilation)):
            raise HNDLError("E_ARGUMENT", "output_padding must be smaller than stride or dilation on each axis")
        if causal_temporal:
            if padding[0] != 0:
                raise HNDLError(
                    "E_ARGUMENT",
                    f"causal_temporal=True requires temporal padding 0 (e.g. padding=(0, pH, pW)), got {padding!r}",
                )
            if dilation[0] * (kernel_size[0] - 1) + output_padding[0] + 1 < stride[0]:
                raise HNDLError(
                    "E_ARGUMENT",
                    "causal_temporal=True requires dilation_T * (kernel_T - 1) + output_padding_T + 1 >= stride_T",
                )
        self.causal_temporal = bool(causal_temporal)
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            output_padding=output_padding,
            groups=groups,
            bias=bias,
            dilation=dilation,
        )
        if spectral_norm:
            parametrizations.spectral_norm(self)

    def forward(self, x):
        out = super().forward(x)
        if self.causal_temporal:
            target_t = x.shape[2] * self.stride[0]
            out = out[:, :, :target_t, :, :]
        return out

    def extra_repr(self):
        s = super().extra_repr()
        if self.causal_temporal:
            s += ", causal_temporal=True"
        return s
