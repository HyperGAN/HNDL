"""Orthonormal 2D and 3D Inverse Haar Discrete Wavelet Transform (IDWT)."""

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
        if a[1] % factor:
            s.error("E_CONSTRAINT", f"Input channels {a[1]} must be divisible by {factor} for {dims}D Haar IDWT")
        s.axis("out", 1, a[1] // factor)
    if b[1] is not None:
        s.axis("x", 1, b[1] * factor)
    for axis in range(2, rank):
        extent, target = a[axis], b[axis]
        if extent is not None:
            s.axis("out", axis, extent * 2)
        if target is not None:
            if target % 2:
                s.error("E_CONSTRAINT", f"Output axis {axis} extent {target} must be even for {dims}D Haar IDWT")
            s.axis("x", axis, target // 2)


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
            b, c4, h, w = xf.shape
            c = c4 // 4
            coeffs = xf.reshape(b, 4, c, h, w).permute(0, 2, 3, 4, 1)
            patches = torch.matmul(coeffs, mat)
            return patches.reshape(b, c, h, w, 2, 2).permute(0, 1, 2, 4, 3, 5).reshape(b, c, h * 2, w * 2).to(x.dtype)
        b, c8, t, h, w = xf.shape
        c = c8 // 8
        coeffs = xf.reshape(b, 8, c, t, h, w).permute(0, 2, 3, 4, 5, 1)
        patches = torch.matmul(coeffs, mat)
        return (
            patches.reshape(b, c, t, h, w, 2, 2, 2)
            .permute(0, 1, 2, 5, 3, 6, 4, 7)
            .reshape(b, c, t * 2, h * 2, w * 2)
            .to(x.dtype)
        )

    return apply


@operator(
    "haar_idwt",
    summary="Orthonormal inverse 2D or 3D Haar discrete wavelet transform.",
    shape="x -> out",
    relation=_relation,
    reference=_reference,
    shape_text=(
        "dims=2: x[B, 4C, H, W] -> out[B, C, 2H, 2W]; "
        "dims=3: x[B, 8C, T, H, W] -> out[B, C, 2T, 2H, 2W]. "
        "Exact inverse of haar_dwt."
    ),
    args={
        "dims": Arg(
            int,
            3,
            min=2,
            max=3,
            help="Number of reconstructed axes: 2 for 4D images [B, 4C, H, W], 3 for 5D video [B, 8C, T, H, W].",
        ),
    },
    examples=[
        Example(
            "haar_idwt(dims=3)",
            ("B", 24, 2, 4, 4),
            ("B", 3, 4, 8, 8),
            "Cosmos-style 3D inverse Haar wavelet synthesis mapping 8 subbands back to [B, C, 2T, 2H, 2W].",
        ),
        Example(
            "haar_idwt(dims=2)",
            ("B", 12, 4, 4),
            ("B", 3, 8, 8),
            "2D inverse Haar wavelet transform reconstructing [B, C, 2H, 2W] from [LL, LH, HL, HH].",
        ),
        Example(
            "conv3d(kernel_size=3, padding=1)\nhaar_idwt(dims=3)",
            ("B", 8, 2, 4, 4),
            ("B", 3, 4, 8, 8),
            "Backward inference fixes the preceding conv3d output to 24 subband channels.",
        ),
    ],
    category="spatial",
)
class HaarIDWT(nn.Module):
    """Parameter-free orthonormal 2D (``dims=2``) or 3D (``dims=3``) Inverse
    Haar Discrete Wavelet Transform (IDWT).

    Reconstructs ``[B, C, 2H, 2W]`` from ``[B, 4*C, H, W]`` (``dims=2``) or
    ``[B, C, 2T, 2H, 2W]`` from ``[B, 8*C, T, H, W]`` (``dims=3``) by applying
    the separable 1D inverse Haar transform ``x_even = (L + H) / sqrt(2)``,
    ``x_odd = (L - H) / sqrt(2)`` in reverse axis order.

    Exact inverse of :class:`HaarDWT` satisfying ``haar_idwt(haar_dwt(x)) == x``
    and Parseval energy preservation ``||haar_idwt(y)||_2^2 == ||y||_2^2``.
    Implemented purely out-of-place for full compatibility with autograd,
    ``fwAD``, ``torch.compile(fullgraph=True)``, and static export.
    """

    def __init__(self, dims=3):
        super().__init__()
        self.dims = int(dims)

    def forward(self, x):
        s = _INV_SQRT2
        if self.dims == 2:
            b, c4, h, w = x.shape
            c = c4 // 4
            y = x.reshape(b, 2, 2, c, h, w)
            even_h = (y[:, 0] + y[:, 1]) * s
            odd_h = (y[:, 0] - y[:, 1]) * s
            y = torch.stack((even_h, odd_h), dim=4).reshape(b, 2, c, h * 2, w)
            even_w = (y[:, 0] + y[:, 1]) * s
            odd_w = (y[:, 0] - y[:, 1]) * s
            return torch.stack((even_w, odd_w), dim=4).reshape(b, c, h * 2, w * 2)

        b, c8, t, h, w = x.shape
        c = c8 // 8
        y = x.reshape(b, 2, 4, c, t, h, w)
        even_t = (y[:, 0] + y[:, 1]) * s
        odd_t = (y[:, 0] - y[:, 1]) * s
        y = torch.stack((even_t, odd_t), dim=4).reshape(b, 2, 2, c, t * 2, h, w)
        even_h = (y[:, 0] + y[:, 1]) * s
        odd_h = (y[:, 0] - y[:, 1]) * s
        y = torch.stack((even_h, odd_h), dim=5).reshape(b, 2, c, t * 2, h * 2, w)
        even_w = (y[:, 0] + y[:, 1]) * s
        odd_w = (y[:, 0] - y[:, 1]) * s
        return torch.stack((even_w, odd_w), dim=5).reshape(b, c, t * 2, h * 2, w * 2)

    def extra_repr(self):
        return f"dims={self.dims}"
