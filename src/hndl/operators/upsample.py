from torch import nn

from ..errors import HNDLError
from ..operator import Arg, Example, INTS, operator

MODES = ("nearest", "bilinear", "bicubic", "trilinear")


def _relation(s):
    scale = s.args["scale_factor"]
    scale_factors = s.args.get("scale_factors", ())
    mode = s.args["mode"]

    known_x = s.shape("x")
    known_out = s.shape("out")
    for shape in (known_x, known_out):
        if shape is not None and len(shape) not in (4, 5):
            s.error("E_CONSTRAINT", f"upsample expects rank-4 [B, C, H, W] or rank-5 [B, C, T, H, W] tensors, got rank {len(shape)}")

    if known_x is not None:
        rank = len(known_x)
    elif known_out is not None:
        rank = len(known_out)
    elif scale_factors:
        rank = len(scale_factors) + 2
    elif mode == "trilinear":
        rank = 5
    else:
        rank = 4

    if rank == 4 and mode == "trilinear":
        s.error("E_ARGUMENT", "mode='trilinear' requires rank-5 [B, C, T, H, W] tensors")
    if rank == 5 and mode in ("bilinear", "bicubic"):
        s.error("E_ARGUMENT", f"mode={mode!r} applies to rank-4 [B, C, H, W] tensors; use 'nearest' or 'trilinear' for rank-5")
    if scale_factors and len(scale_factors) != rank - 2:
        s.error(
            "E_ARGUMENT",
            f"scale_factors of length {len(scale_factors)} requires rank-{len(scale_factors) + 2} tensors, got rank {rank}",
        )

    s.rank("x", rank)
    s.rank("out", rank)
    a, b = s.shape("x"), s.shape("out")
    if a[1] is not None:
        s.axis("out", 1, a[1])
    if b[1] is not None:
        s.axis("x", 1, b[1])

    factors = scale_factors if scale_factors else (scale,) * (rank - 2)
    for axis, factor in zip(range(2, rank), factors):
        extent, target = a[axis], b[axis]
        if extent is not None:
            s.axis("out", axis, extent * factor)
        if target is not None:
            if target % factor:
                s.error(
                    "E_CONSTRAINT",
                    f"Target extent {target} on axis {axis} is not a multiple of scale_factor={factor}",
                )
            s.axis("x", axis, target // factor)


def _validate(args):
    if args["mode"] == "nearest" and args["align_corners"]:
        raise HNDLError(
            "E_ARGUMENT",
            "align_corners applies to bilinear, bicubic, and trilinear only; nearest ignores it",
        )
    scale_factors = args.get("scale_factors", ())
    if scale_factors:
        if len(scale_factors) not in (2, 3):
            raise HNDLError(
                "E_ARGUMENT",
                f"scale_factors must have length 2 (sH, sW) or 3 (sT, sH, sW), got {scale_factors!r}",
            )
        if len(scale_factors) == 2 and args["mode"] == "trilinear":
            raise HNDLError("E_ARGUMENT", "mode='trilinear' requires 3 scale factors for rank-5 inputs")
        if len(scale_factors) == 3 and args["mode"] in ("bilinear", "bicubic"):
            raise HNDLError("E_ARGUMENT", f"mode={args['mode']!r} applies to rank-4 inputs with 2 scale factors")


def _reference(module):
    mode, align_corners = module.mode, module.align_corners
    scale_factors = getattr(module, "scale_factors", ())
    scalar_scale = getattr(module, "_int_scale_factor", None)
    if scalar_scale is None:
        scalar_scale = int(module.scale_factor)

    def apply(x):
        spatial_dims = x.ndim - 2
        factors = scale_factors if scale_factors else (scalar_scale,) * spatial_dims
        if mode == "nearest":
            out = x
            for offset, factor in enumerate(factors):
                if factor != 1:
                    out = out.repeat_interleave(factor, dim=2 + offset)
            return out
        sf = tuple(float(f) for f in factors) if scale_factors else float(scalar_scale)
        return nn.functional.interpolate(x, scale_factor=sf, mode=mode, align_corners=align_corners)

    return apply


@operator(
    "upsample",
    summary="Enlarge spatial or volumetric axes by integer factors with a fixed interpolation kernel.",
    shape="x -> out",
    relation=_relation,
    shape_text=(
        "x[B, C, H, W] -> out[B, C, H*sH, W*sW] or x[B, C, T, H, W] -> out[B, C, T*sT, H*sH, W*sW]; "
        "channels unchanged"
    ),
    args={
        "scale_factor": Arg(int, 2, min=1, help="Uniform integer factor applied to spatial/volumetric axes."),
        "mode": Arg(str, "nearest", choices=MODES, positional=False,
                    help="Interpolation kernel: nearest, bilinear, bicubic (rank-4), or trilinear (rank-5)."),
        "align_corners": Arg(bool, False, positional=False,
                             help="Align the corner pixels/voxels of input and output; bilinear, bicubic, and trilinear only."),
        "scale_factors": Arg(
            INTS,
            (),
            min=1,
            positional=False,
            since="0.21.0",
            help="Optional per-axis integer scale factors (sH, sW) for rank-4 or (sT, sH, sW) for rank-5; overrides scale_factor.",
        ),
    },
    validate=_validate,
    reference=_reference,
    examples=[
        Example("upsample(2)\nconv(3, kernel_size=3, padding=1)", ("B", 3, 8, 8), ("B", 3, 16, 16),
                "Nearest-neighbour doubling followed by a convolution that smooths the blocks."),
        Example('upsample(2, mode="bilinear")', ("B", 4, 8, 8), ("B", 4, 16, 16),
                "Bilinear doubling with align_corners=False, the PyTorch default."),
        Example("conv(8, kernel_size=3, padding=1)\nupsample(4)", ("B", 3, 4, 4), ("B", 8, 16, 16),
                "A single stage that quadruples both spatial axes."),
        Example("linear()\nreshape(16)\nupsample(2)", ("B", 32), ("B", 16, 8, 8),
                "The 4x4 seed and the projection width 256 are inferred backward through the upsampling."),
        Example('upsample(scale_factors=(1, 2, 2), mode="nearest")', ("B", 8, 5, 4, 4), ("B", 8, 5, 8, 8),
                "Wan-VAE style spatial-only 2x upsampling on 5D video preserving temporal length T."),
        Example('upsample(2, mode="trilinear")', ("B", 4, 2, 4, 4), ("B", 4, 4, 8, 8),
                "Trilinear 2x volumetric upsampling across (T, H, W)."),
    ],
    category="spatial",
)
class Upsample(nn.Upsample):
    """Resamples the spatial axes of a ``[B, C, H, W]`` image or the volumetric
    axes of a ``[B, C, T, H, W]`` video by exact integer factors. The channel
    axis is untouched and there are no parameters, so train and eval behave
    identically and the layer is a pure function of its input.

    Supply uniform ``scale_factor`` or per-axis ``scale_factors`` (``(sH, sW)``
    for rank-4, ``(sT, sH, sW)`` for rank-5). Modes:

    - ``nearest`` repeats each input pixel or voxel along each scaled axis.
    - ``bilinear`` and ``bicubic`` interpolate rank-4 ``[B, C, H, W]`` images.
    - ``trilinear`` interpolates rank-5 ``[B, C, T, H, W]`` volumes.

    ``align_corners`` is meaningful only for ``bilinear``, ``bicubic``, and
    ``trilinear``; with ``nearest`` it must stay ``False``, and the underlying
    PyTorch call receives ``None`` so no warning is emitted.

    Resolution is bidirectional: a known input extent fixes the output, and a
    known output extent fixes the input when it divides by the scale factor,
    otherwise ``E_CONSTRAINT`` is reported.
    """

    def __init__(self, scale_factor, mode, align_corners, scale_factors=()):
        self.scale_factors = tuple(int(s) for s in scale_factors)
        self._int_scale_factor = int(scale_factor)
        sf = tuple(float(s) for s in self.scale_factors) if self.scale_factors else float(scale_factor)
        super().__init__(scale_factor=sf, mode=mode,
                         align_corners=None if mode == "nearest" else align_corners)
