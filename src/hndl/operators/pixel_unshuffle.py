"""Space-to-channel (and spacetime-to-channel) pixel unshuffling operator."""

from torch import nn
from torch.nn import functional as F

from ..errors import HNDLError
from ..operator import Arg, Example, operator


def _relation(s):
    factor = s.args["downscale_factor"]
    tf = s.args["temporal_factor"]
    known = s.shape("x") or s.shape("out")
    if known is None:
        if tf > 1:
            s.rank("x", 5)
            s.rank("out", 5)
        return
    rank = len(known)
    if rank not in (4, 5):
        s.error(
            "E_CONSTRAINT",
            f"pixel_unshuffle requires a rank-4 [B, C, H, W] or rank-5 [B, C, T, H, W] tensor, got rank {rank}",
        )
    if rank == 4 and tf != 1:
        s.error(
            "E_CONSTRAINT",
            f"pixel_unshuffle temporal_factor={tf} requires a rank-5 [B, C, T, H, W] tensor, got rank 4",
        )
    s.rank("x", rank)
    s.rank("out", rank)
    a, b = s.shape("x"), s.shape("out")
    block = tf * factor * factor

    if a[1] is not None:
        s.axis("out", 1, a[1] * block)
    if b[1] is not None:
        if b[1] % block:
            s.error(
                "E_CONSTRAINT",
                f"Output channels {b[1]} are not divisible by temporal_factor * downscale_factor**2 = {block}",
            )
        s.axis("x", 1, b[1] // block)

    axis_factors = ((2, factor), (3, factor)) if rank == 4 else ((2, tf), (3, factor), (4, factor))
    for axis, f in axis_factors:
        extent, target = a[axis], b[axis]
        if extent is not None:
            if extent % f:
                s.error(
                    "E_CONSTRAINT",
                    f"Input extent {extent} on axis {axis} is not a multiple of factor={f}",
                )
            s.axis("out", axis, extent // f)
        if target is not None:
            s.axis("x", axis, target * f)


def _reference(module):
    r = module.downscale_factor
    tf = module.temporal_factor

    def call(x):
        if x.ndim == 4:
            b, c, h_in, w_in = x.shape
            h, w = h_in // r, w_in // r
            return x.reshape(b, c, h, r, w, r).permute(0, 1, 3, 5, 2, 4).reshape(b, c * r * r, h, w)
        b, c, t_in, h_in, w_in = x.shape
        t, h, w = t_in // tf, h_in // r, w_in // r
        return (
            x.reshape(b, c, t, tf, h, r, w, r)
            .permute(0, 1, 3, 5, 7, 2, 4, 6)
            .reshape(b, c * tf * r * r, t, h, w)
        )

    return call


@operator(
    "pixel_unshuffle",
    summary="Trade spatial (or spatiotemporal) resolution for channels: exact inverse of pixel_shuffle.",
    shape="x -> out",
    relation=_relation,
    shape_text="4D: [B, C, H*r, W*r] -> [B, C*r^2, H, W]; 5D: [B, C, T*tf, H*r, W*r] -> [B, C*tf*r^2, T, H, W]",
    args={
        "downscale_factor": Arg(
            int,
            min=1,
            help="Spatial downscale factor r: packs r x r spatial blocks into r^2 channels.",
        ),
        "temporal_factor": Arg(
            int,
            1,
            min=1,
            positional=False,
            help="Optional temporal downscale factor tf for rank-5 [B, C, T, H, W] video tensors.",
        ),
    },
    reference=_reference,
    examples=[
        Example(
            "pixel_unshuffle(2)",
            ("B", 3, 8, 8),
            ("B", 12, 4, 4),
            "2x spatial space-to-channel packing: exact inverse of pixel_shuffle(2).",
        ),
        Example(
            "pixel_unshuffle(2, temporal_factor=2)",
            ("B", 3, 4, 8, 8),
            ("B", 24, 2, 4, 4),
            "5D spatiotemporal unshuffle packing 2x2x2 video blocks into channels.",
        ),
        Example(
            "conv(kernel_size=3, padding=1)\npixel_unshuffle(2)",
            ("B", 3, 8, 8),
            ("B", 16, 4, 4),
            "Backward inference solves the preceding conv width 4 = 16 / 2^2.",
        ),
    ],
    category="spatial",
)
class PixelUnshuffle(nn.Module):
    """Exact inverse of ``pixel_shuffle`` (and its 5D spatiotemporal extension).

    - **4D image tensor** (``temporal_factor=1``): rearranges
      ``[B, C, H*r, W*r]`` into ``[B, C*r^2, H, W]`` using
      ``F.pixel_unshuffle(x, r)`` so that
      ``out[b, c*r^2 + i*r + j, h, w] == x[b, c, h*r + i, w*r + j]``.
    - **5D video tensor**: rearranges ``[B, C, T*tf, H*r, W*r]`` into
      ``[B, C*tf*r^2, T, H, W]`` so that
      ``out[b, c*tf*r^2 + k*r^2 + i*r + j, t, h, w] == x[b, c, t*tf + k, h*r + i, w*r + j]``.

    Pure view/permutation with zero parameters and zero FLOPs; preserves dtype,
    supports bidirectional shape inference, forward-mode AD (``fwAD``),
    ``torch.compile(fullgraph=True)``, and static ``torch.export``.
    """

    def __init__(self, downscale_factor, temporal_factor=1):
        super().__init__()
        self.downscale_factor = int(downscale_factor)
        self.temporal_factor = int(temporal_factor)
        if self.downscale_factor < 1:
            raise HNDLError("E_ARGUMENT", f"pixel_unshuffle downscale_factor must be >= 1, got {self.downscale_factor}")
        if self.temporal_factor < 1:
            raise HNDLError("E_ARGUMENT", f"pixel_unshuffle temporal_factor must be >= 1, got {self.temporal_factor}")

    def forward(self, x):
        r = self.downscale_factor
        tf = self.temporal_factor
        if x.ndim == 4:
            if tf != 1:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"pixel_unshuffle temporal_factor={tf} requires a rank-5 tensor, got rank 4",
                )
            if x.shape[2] % r != 0 or x.shape[3] % r != 0:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"pixel_unshuffle spatial dims {tuple(x.shape[2:])} must be divisible by downscale_factor={r}",
                )
            return F.pixel_unshuffle(x, r)
        if x.ndim == 5:
            b, c, t_in, h_in, w_in = x.shape
            if t_in % tf != 0 or h_in % r != 0 or w_in % r != 0:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"pixel_unshuffle dims {(t_in, h_in, w_in)} must be divisible by {(tf, r, r)}",
                )
            t, h, w = t_in // tf, h_in // r, w_in // r
            return (
                x.reshape(b, c, t, tf, h, r, w, r)
                .permute(0, 1, 3, 5, 7, 2, 4, 6)
                .reshape(b, c * tf * r * r, t, h, w)
            )
        raise HNDLError("E_CONSTRAINT", f"pixel_unshuffle requires rank 4 or 5, got rank {x.ndim}")

    def extra_repr(self):
        if self.temporal_factor != 1:
            return f"downscale_factor={self.downscale_factor}, temporal_factor={self.temporal_factor}"
        return f"downscale_factor={self.downscale_factor}"
