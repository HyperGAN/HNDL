"""Orthonormal 2D and 3D Haar Discrete Wavelet Transform (DWT)."""

import math
import torch
from torch import nn

from ..operator import Arg, Example, operator

_INV_SQRT2 = math.sqrt(0.5)


def _relation(s):
    dims = s.args["dims"]
    rank = dims + 2
    factor = 1 << dims
    s.rank("x", rank)
    s.rank("out", rank)
    a, b = s.shape("x"), s.shape("out")
    if a[1] is not None:
        s.axis("out", 1, a[1] * factor)
    if b[1] is not None:
        if b[1] % factor:
            s.error("E_CONSTRAINT", f"Output channels {b[1]} must be divisible by {factor} for {dims}D Haar DWT")
        s.axis("x", 1, b[1] // factor)
    for axis in range(2, rank):
        extent, target = a[axis], b[axis]
        if extent is not None:
            if extent % 2:
                s.error("E_CONSTRAINT", f"Input axis {axis} extent {extent} must be even for {dims}D Haar DWT")
            s.axis("out", axis, extent // 2)
        if target is not None:
            s.axis("x", axis, target * 2)


def _haar_matrix(dims, device, dtype):
    """Explicit orthonormal Kronecker Haar matrix H_{2^dims} for independent oracle checking."""
    h1 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], device=device, dtype=dtype) * _INV_SQRT2
    mat = h1
    for _ in range(dims - 1):
        mat = torch.kron(mat, h1)
    return mat


def _reference(module):
    dims = module.dims

    def apply(x):
        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        mat = _haar_matrix(dims, x.device, calc_dtype)
        xf = x.to(calc_dtype)
        if dims == 2:
            b, c, h2, w2 = xf.shape
            h, w = h2 // 2, w2 // 2
            patches = xf.reshape(b, c, h, 2, w, 2).permute(0, 1, 2, 4, 3, 5).reshape(b, c, h, w, 4)
            coeffs = torch.matmul(patches, mat.t())
            return coeffs.permute(0, 4, 1, 2, 3).reshape(b, 4 * c, h, w).to(x.dtype)
        b, c, t2, h2, w2 = xf.shape
        t, h, w = t2 // 2, h2 // 2, w2 // 2
        patches = xf.reshape(b, c, t, 2, h, 2, w, 2).permute(0, 1, 2, 4, 6, 3, 5, 7).reshape(b, c, t, h, w, 8)
        coeffs = torch.matmul(patches, mat.t())
        return coeffs.permute(0, 5, 1, 2, 3, 4).reshape(b, 8 * c, t, h, w).to(x.dtype)

    return apply


@operator(
    "haar_dwt",
    summary="Orthonormal invertible 2D or 3D Haar discrete wavelet transform.",
    shape="x -> out",
    relation=_relation,
    reference=_reference,
    shape_text=(
        "dims=2: x[B, C, 2H, 2W] -> out[B, 4C, H, W]; "
        "dims=3: x[B, C, 2T, 2H, 2W] -> out[B, 8C, T, H, W]. "
        "Subbands are ordered lexicographically along (H, W) or (T, H, W) with the low-pass band first."
    ),
    args={
        "dims": Arg(
            int,
            3,
            min=2,
            max=3,
            help="Number of transformed axes: 2 for 4D images [B, C, 2H, 2W], 3 for 5D video [B, C, 2T, 2H, 2W].",
        ),
    },
    examples=[
        Example(
            "haar_dwt(dims=3)",
            ("B", 3, 4, 8, 8),
            ("B", 24, 2, 4, 4),
            "Cosmos-style 3D Haar wavelet front-end trading 2x(T,H,W) resolution for 8x subband channels.",
        ),
        Example(
            "haar_dwt(dims=2)",
            ("B", 3, 8, 8),
            ("B", 12, 4, 4),
            "2D Haar wavelet decomposition mapping [B, C, 2H, 2W] to [B, 4C, H, W] (LL, LH, HL, HH).",
        ),
        Example(
            "haar_dwt(dims=3)\nhaar_idwt(dims=3)",
            ("B", 3, 4, 8, 8),
            ("B", 3, 4, 8, 8),
            "Exact orthonormal round-trip with haar_idwt.",
        ),
        Example(
            "conv(kernel_size=3, padding=1)\nhaar_dwt(dims=2)",
            ("B", 3, 8, 8),
            ("B", 16, 4, 4),
            "Backward inference fixes the preceding convolution output to 4 channels.",
        ),
    ],
    category="spatial",
)
class HaarDWT(nn.Module):
    """Parameter-free orthonormal 2D (``dims=2``) or 3D (``dims=3``) Haar
    Discrete Wavelet Transform (DWT).

    Applies the orthonormal 1D Haar filter bank ``L = (x_even + x_odd) / sqrt(2)``,
    ``H = (x_even - x_odd) / sqrt(2)`` separably across ``(H, W)`` for
    ``dims=2`` or ``(T, H, W)`` for ``dims=3``. Subbands are packed along the
    channel axis in lexicographic low/high order:

    - ``dims=2``: ``[LL, LH, HL, HH]`` of shape ``[B, 4*C, H, W]``.
    - ``dims=3``: ``[LLL, LLH, LHL, LHH, HLL, HLH, HHL, HHH]`` of shape
      ``[B, 8*C, T, H, W]``.

    The transform is strictly orthogonal (Parseval energy preservation
    ``||haar_dwt(x)||_2^2 == ||x||_2^2``) and exactly inverted by
    :class:`HaarIDWT` (``haar_idwt(haar_dwt(x)) == x``). It has no trainable
    parameters, identical train and eval behavior, and supports ``fwAD`` and
    ``torch.compile(fullgraph=True)``.
    """

    def __init__(self, dims=3):
        super().__init__()
        self.dims = int(dims)

    def forward(self, x):
        s = _INV_SQRT2
        if self.dims == 2:
            b, c, h2, w2 = x.shape
            h, w = h2 // 2, w2 // 2
            xw = x.reshape(b, c, h2, w, 2)
            lo_w = (xw[..., 0] + xw[..., 1]) * s
            hi_w = (xw[..., 0] - xw[..., 1]) * s
            y = torch.stack((lo_w, hi_w), dim=1).reshape(b, 2, c, h, 2, w)
            lo_h = (y[:, :, :, :, 0, :] + y[:, :, :, :, 1, :]) * s
            hi_h = (y[:, :, :, :, 0, :] - y[:, :, :, :, 1, :]) * s
            return torch.stack((lo_h, hi_h), dim=1).reshape(b, 4 * c, h, w)

        b, c, t2, h2, w2 = x.shape
        t, h, w = t2 // 2, h2 // 2, w2 // 2
        xw = x.reshape(b, c, t2, h2, w, 2)
        lo_w = (xw[..., 0] + xw[..., 1]) * s
        hi_w = (xw[..., 0] - xw[..., 1]) * s
        y = torch.stack((lo_w, hi_w), dim=1).reshape(b, 2, c, t2, h, 2, w)
        lo_h = (y[:, :, :, :, :, 0, :] + y[:, :, :, :, :, 1, :]) * s
        hi_h = (y[:, :, :, :, :, 0, :] - y[:, :, :, :, :, 1, :]) * s
        y = torch.stack((lo_h, hi_h), dim=1).reshape(b, 4, c, t, 2, h, w)
        lo_t = (y[:, :, :, :, 0, :, :] + y[:, :, :, :, 1, :, :]) * s
        hi_t = (y[:, :, :, :, 0, :, :] - y[:, :, :, :, 1, :, :]) * s
        return torch.stack((lo_t, hi_t), dim=1).reshape(b, 8 * c, t, h, w)

    def extra_repr(self):
        return f"dims={self.dims}"
