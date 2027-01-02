"""Three-dimensional volumetric convolution with optional causal temporal padding and streaming."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrizations

from ..errors import HNDLError
from ..operator import Arg, Example, INTS, MAX_DIMENSION_LITERAL, operator
from ..relations import conv_axis
from ._equalized import eval_weight

PADDING_MODES = ("zeros", "reflect", "replicate", "circular")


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
    for key in ("kernel_size", "stride", "padding", "dilation"):
        _triple(args[key], key)
    padding = _triple(args["padding"], "padding")
    if args.get("causal_temporal") and padding[0] != 0:
        raise HNDLError(
            "E_ARGUMENT",
            f"causal_temporal=True requires temporal padding 0 (e.g. padding=(0, pH, pW)), got {padding!r}",
        )


def _relation(s):
    args = s.args
    s.rank("x", 5)
    s.rank("out", 5)
    if args.get("groups") == "depthwise":
        a, b = s.shape("x"), s.shape("out")
        in_ch = a[1] if a else None
        out_ch = b[1] if b else None
        ch = in_ch or out_ch or args.get("in_channels") or args.get("out_channels")
        if ch is not None:
            s.axis("x", 1, ch)
            s.axis("out", 1, ch)
            s.arg("in_channels", ch)
            s.arg("out_channels", ch)
            args["groups"] = ch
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

    if args.get("causal_temporal"):
        in_t, out_t = a[2], b[2]
        stride_t = st[0]
        if stride_t == 1:
            if in_t is not None:
                s.axis("out", 2, in_t)
            if out_t is not None:
                s.axis("x", 2, out_t)
        else:
            if in_t is not None:
                s.axis("out", 2, (in_t - 1) // stride_t + 1)
            elif out_t is not None:
                if out_t <= 0:
                    s.error("E_CONSTRAINT", "Causal conv3d temporal output extent must be positive")
                else:
                    s.interval("x", 2, (out_t - 1) * stride_t + 1, out_t * stride_t)
    else:
        conv_axis(s, 2, k[0], st[0], pad[0], dil[0])

    conv_axis(s, 3, k[1], st[1], pad[1], dil[1])
    conv_axis(s, 4, k[2], st[2], pad[2], dil[2])


def _finalize(args, input_shapes, output_shapes):
    result = {
        **args,
        "kernel_size": _triple(args["kernel_size"], "kernel_size"),
        "stride": _triple(args["stride"], "stride"),
        "padding": _triple(args["padding"], "padding"),
        "dilation": _triple(args["dilation"], "dilation"),
    }
    if result.get("groups") == "depthwise":
        sh = output_shapes.get("out") or input_shapes.get("x")
        ch = sh[1] if sh else result.get("out_channels")
        result["groups"] = int(ch)
    return result


def _reference(module):
    def apply(x):
        weight = eval_weight(module)
        if module.causal_temporal:
            left_pad = module.dilation[0] * (module.kernel_size[0] - 1)
            if left_pad > 0:
                x = F.pad(x, (0, 0, 0, 0, left_pad, 0))
        if module.padding_mode != "zeros":
            x = F.pad(x, module._reversed_padding_repeated_twice, mode=module.padding_mode)
            return F.conv3d(
                x,
                weight,
                module.bias,
                stride=module.stride,
                padding=(0, 0, 0),
                dilation=module.dilation,
                groups=module.groups,
            )
        return F.conv3d(
            x,
            weight,
            module.bias,
            stride=module.stride,
            padding=module.padding,
            dilation=module.dilation,
            groups=module.groups,
        )

    return apply


@operator(
    "conv3d",
    param_roles={"weight": "projection_weight", "bias": "bias"},
    summary="Three-dimensional volumetric convolution over [B, C, T, H, W] video tensors with optional causal temporal padding.",
    shape="x[B, C_in, T_in, H_in, W_in] -> out[B, C_out, T_out, H_out, W_out]",
    relation=_relation,
    validate=_validate,
    finalize=_finalize,
    reference=_reference,
    shape_text=(
        "Standard Conv3d arithmetic on (T, H, W); with causal_temporal=True, left-only temporal pad "
        "dilation_T * (kernel_T - 1) gives T_out = floor((T_in - 1) / stride_T) + 1 (bijective T_out == T_in when stride_T == 1)."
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
            help="Step along (T, H, W); a single int applies to all three axes.",
        ),
        "padding": Arg(
            INTS,
            (0, 0, 0),
            min=0,
            positional=False,
            help="Symmetric padding along (T, H, W); temporal padding must be 0 when causal_temporal=True.",
        ),
        "dilation": Arg(
            INTS,
            (1, 1, 1),
            min=1,
            positional=False,
            help="Spacing between kernel taps along (T, H, W); a single int applies to all three axes.",
        ),
        "groups": Arg(
            int,
            1,
            min=1,
            positional=False,
            help="Channel groups; must divide input and output channels. Supports 'depthwise'.",
        ),
        "bias": Arg(bool, True, positional=False, help="Add a learned per-channel bias."),
        "padding_mode": Arg(
            str,
            "zeros",
            choices=PADDING_MODES,
            positional=False,
            help="Padding fill rule: 'zeros', 'reflect', 'replicate', or 'circular'.",
        ),
        "causal_temporal": Arg(
            bool,
            False,
            positional=False,
            help="Apply left-only temporal zero padding of dilation_T * (kernel_T - 1) with zero right pad.",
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
            "conv3d(8, kernel_size=3, padding=1)",
            ("B", 3, 4, 8, 8),
            ("B", 8, 4, 8, 8),
            "Symmetric 3x3x3 volumetric convolution preserving (T, H, W).",
        ),
        Example(
            "conv3d(8, kernel_size=(3, 3, 3), padding=(0, 1, 1), causal_temporal=True)",
            ("B", 3, 5, 8, 8),
            ("B", 8, 5, 8, 8),
            "Wan-VAE style temporally causal 3D convolution preserving T bijectively.",
        ),
        Example(
            "conv3d(16, kernel_size=(2, 4, 4), stride=(2, 4, 4))",
            ("B", 3, 4, 16, 16),
            ("B", 16, 2, 4, 4),
            "V-JEPA 2 style 3D tubelet patchification stem.",
        ),
        Example(
            "conv3d(8, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(0, 1, 1), causal_temporal=True)",
            ("B", 4, 5, 8, 8),
            ("B", 8, 3, 4, 4),
            "Strided causal temporal downsampling mapping 1 + 4N frames (5 -> 3).",
        ),
    ],
    category="convolution",
)
class Conv3d(nn.Conv3d):
    """Three-dimensional cross-correlation over ``[B, C, T, H, W]`` volumetric
    tensors with learned kernels of shape ``[out_channels, in_channels / groups,
    kT, kH, kW]`` and optional per-channel ``bias`` of shape ``[out_channels]``.

    With ``causal_temporal=True``, the temporal axis ``T`` receives left-only
    zero padding of ``dilation_T * (kernel_T - 1)`` frames and zero right
    padding, matching Wan-VAE, Cosmos Tokenizer, HunyuanVideo, and MAGVIT-v2 so
    output frame ``t`` depends only on input frames ``<= t * stride_T``.

    ## Incremental Video Streaming (``feat_cache``)

    When ``causal_temporal=True`` and ``stride_T == 1``, ``Conv3d`` supports
    bounded-memory chunked/frame-by-frame streaming via :class:`InferenceCache`,
    retaining only the trailing ``dilation_T * (kernel_T - 1)`` input frames in
    ``state.tensors["feat_cache"]`` along axis 2 so chunked execution reproduces
    full-clip execution exactly.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=(1, 1, 1),
        padding=(0, 0, 0),
        dilation=(1, 1, 1),
        groups=1,
        bias=True,
        padding_mode="zeros",
        causal_temporal=False,
        spectral_norm=False,
    ):
        kernel_size = _triple(kernel_size, "kernel_size")
        stride = _triple(stride, "stride")
        padding = _triple(padding, "padding")
        dilation = _triple(dilation, "dilation")
        if causal_temporal and padding[0] != 0:
            raise HNDLError(
                "E_ARGUMENT",
                f"causal_temporal=True requires temporal padding 0 (e.g. padding=(0, pH, pW)), got {padding!r}",
            )
        self.causal_temporal = bool(causal_temporal)
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode,
        )
        if spectral_norm:
            parametrizations.spectral_norm(self)

    _supports_inference_cache = True

    def forward(self, x, *, cache=None, node_id=None):
        if cache is not None:
            if not self.causal_temporal or self.stride[0] != 1:
                raise HNDLError(
                    "E_UNSUPPORTED",
                    "incremental conv3d requires causal_temporal=True and temporal stride 1",
                )
            state = cache._node(self, node_id, x, "conv3d", sequence_axis=2)
            left_pad = self.dilation[0] * (self.kernel_size[0] - 1)
            if left_pad > 0:
                history = state.tensors.get("feat_cache")
                if history is None:
                    history = torch.zeros(
                        x.shape[0],
                        x.shape[1],
                        left_pad,
                        x.shape[3],
                        x.shape[4],
                        device=x.device,
                        dtype=x.dtype,
                    )
                    state.tensors["feat_cache"] = history
                window = torch.cat((history, x), dim=2)
                out = super().forward(window)
                history.copy_(window[:, :, -left_pad:, :, :])
            else:
                out = super().forward(x)
            state.position += x.shape[2]
            return out

        if self.causal_temporal:
            left_pad = self.dilation[0] * (self.kernel_size[0] - 1)
            if left_pad > 0:
                x = F.pad(x, (0, 0, 0, 0, left_pad, 0))
        return super().forward(x)

    def extra_repr(self):
        s = super().extra_repr()
        if self.causal_temporal:
            s += ", causal_temporal=True"
        return s
