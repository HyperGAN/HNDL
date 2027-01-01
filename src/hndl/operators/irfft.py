"""Inverse real-valued N-dimensional Fast Fourier Transform from split (real, imag) tensors."""

import itertools

import torch
from torch import nn

from ..errors import HNDLError
from ..operator import Arg, Example, INTS, MAX_DIMENSION_LITERAL, SUPPORTED_RANKS, operator

NORMS = ("ortho", "forward", "backward")


def _resolve_dims(dims, rank, op_name):
    if rank < 2:
        raise HNDLError("E_RANK", f"{op_name} requires input rank >= 2, got rank {rank}")
    resolved = []
    seen = set()
    for d in dims:
        ax = d + rank if d < 0 else d
        if ax < 0 or ax >= rank:
            raise HNDLError("E_ARGUMENT", f"{op_name} dim={d} is out of range for rank-{rank} tensor")
        if ax == 0:
            raise HNDLError(
                "E_ARGUMENT",
                f"{op_name} cannot transform the batch axis (dim={d} resolves to axis 0 for rank {rank})",
            )
        if ax in seen:
            raise HNDLError(
                "E_ARGUMENT",
                f"{op_name} dims {tuple(dims)} resolve to duplicate axes for rank {rank}",
            )
        seen.add(ax)
        resolved.append(ax)
    return tuple(resolved)


def _validate(args):
    dims = args["dims"]
    sizes = args["sizes"]
    if not dims:
        raise HNDLError("E_ARGUMENT", "irfft dims must contain at least one non-batch axis")
    if len(dims) > max(SUPPORTED_RANKS) - 1:
        raise HNDLError(
            "E_ARGUMENT",
            f"irfft supports at most {max(SUPPORTED_RANKS) - 1} transformed axes, got {len(dims)}",
        )
    if any(d == 0 for d in dims):
        raise HNDLError("E_ARGUMENT", "irfft cannot transform the batch axis (dim=0)")
    if len(set(dims)) != len(dims):
        raise HNDLError("E_ARGUMENT", f"irfft dims must not contain duplicate axes, got {dims}")
    if len(sizes) != len(dims):
        raise HNDLError(
            "E_ARGUMENT",
            f"irfft sizes length ({len(sizes)}) must match dims length ({len(dims)})",
        )


def _relation(s):
    ports = ("real", "imag", "out")
    known = next((s.shape(port) for port in ports if s.shape(port) is not None), None)
    if known is None:
        return
    rank = len(known)
    dims = s.args["dims"]
    sizes = s.args["sizes"]
    try:
        rdims = _resolve_dims(dims, rank, "irfft")
    except HNDLError as exc:
        s.error(exc.code, exc.message)
        return

    for port in ports:
        s.rank(port, rank)
    s.equal("real", "imag")

    re_s, im_s, out_s = s.shape("real"), s.shape("imag"), s.shape("out")
    rdims_set = set(rdims)
    for axis in range(1, rank):
        if axis in rdims_set:
            continue
        extent = next((sh[axis] for sh in (re_s, im_s, out_s) if sh[axis] is not None), None)
        if extent is not None:
            for port in ports:
                s.axis(port, axis, extent)

    last_idx = len(rdims) - 1
    for j, (ax, sz) in enumerate(zip(rdims, sizes)):
        s.axis("out", ax, sz)
        max_spec = (sz // 2 + 1) if j == last_idx else sz
        spec_ext = re_s[ax] if re_s[ax] is not None else im_s[ax]
        if spec_ext is not None and spec_ext > max_spec:
            s.error(
                "E_CONSTRAINT",
                f"irfft input extent {spec_ext} on axis {ax} exceeds target spectrum extent {max_spec} "
                f"for sizes[{j}]={sz}",
            )
        if max_spec == 1:
            s.axis("real", ax, 1)
            s.axis("imag", ax, 1)
        elif spec_ext is None:
            s.interval("real", ax, 1, max_spec)
            s.interval("imag", ax, 1, max_spec)


def _reference(module):
    sizes = module.sizes
    dims = module.dims
    norm = module.norm

    def run(real, imag):
        rdims = _resolve_dims(dims, real.ndim, "irfft")
        orig_dtype = real.dtype
        re = real.to(torch.float32) if orig_dtype in (torch.float16, torch.bfloat16) else real
        im = imag.to(torch.float32) if orig_dtype in (torch.float16, torch.bfloat16) else imag
        spec = torch.complex(re, im)

        last_idx = len(rdims) - 1
        full_shape = list(spec.shape)
        axis_segments = []
        needs_pad = False
        for j, (ax, sz) in enumerate(zip(rdims, sizes)):
            target = (sz // 2 + 1) if j == last_idx else sz
            cur = spec.shape[ax]
            full_shape[ax] = target
            if cur < target:
                needs_pad = True
                if j == last_idx or cur == 1:
                    axis_segments.append(((slice(0, cur), slice(0, cur)),))
                else:
                    pos = (cur + 1) // 2
                    neg = cur // 2
                    axis_segments.append((
                        (slice(0, pos), slice(0, pos)),
                        (slice(pos, cur), slice(target - neg, target)),
                    ))
            else:
                axis_segments.append(((slice(0, cur), slice(0, cur)),))

        if needs_pad:
            padded = torch.zeros(full_shape, dtype=spec.dtype, device=spec.device)
            rank = spec.ndim
            for combo in itertools.product(*axis_segments):
                src_idx = [slice(None)] * rank
                dst_idx = [slice(None)] * rank
                for ax, (src_sl, dst_sl) in zip(rdims, combo):
                    src_idx[ax] = src_sl
                    dst_idx[ax] = dst_sl
                padded[tuple(dst_idx)] = spec[tuple(src_idx)]
            spec = padded

        out = torch.fft.irfftn(spec, s=sizes, dim=rdims, norm=norm)
        return out.to(orig_dtype) if out.dtype != orig_dtype else out

    return run


@operator(
    "irfft",
    summary="Inverse real-valued N-D Fast Fourier Transform from split (real, imag) tensors with automatic low-mode zero-padding.",
    shape="real, imag -> out",
    relation=_relation,
    validate=_validate,
    reference=_reference,
    shape_text="real, imag, and out share rank (2..5) and untransformed axes; along dims=(d_0, ..., d_{K-1}), "
               "out[d_j] == sizes[j], and real/imag extents must satisfy <= sizes[j] (j < K-1) and <= sizes[K-1]//2+1 (j == K-1)",
    args={
        "sizes": Arg(
            INTS,
            min=1,
            max=MAX_DIMENSION_LITERAL,
            help="Target output spatial extents along dims; must have the same length as dims.",
        ),
        "dims": Arg(
            INTS,
            (-1,),
            min=-(max(SUPPORTED_RANKS) - 1),
            max=max(SUPPORTED_RANKS) - 1,
            help="Non-batch axes to invert (supports negative indexing, no duplicates, none resolving to axis 0). "
                 "Matches the dims convention of rfft.",
        ),
        "norm": Arg(
            str,
            "ortho",
            choices=NORMS,
            positional=False,
            help="FFT normalization mode: 'ortho' (default, unitary), 'forward', or 'backward'.",
        ),
    },
    examples=[
        Example(
            "re, im = rfft(x)\nirfft(re, im, sizes=(16,))",
            ("B", 4, 16),
            ("B", 4, 16),
            "Exact 1D untruncated round-trip with rfft along the trailing axis.",
        ),
        Example(
            "re, im = rfft(x, dims=(-2, -1), modes=(8, 4))\nirfft(re, im, sizes=(16, 16), dims=(-2, -1))",
            ("B", 4, 16, 16),
            ("B", 4, 16, 16),
            "2D FNO low-frequency round-trip: irfft zero-pads the 8x4 truncated modes back to 16x9 before irfftn.",
        ),
        Example(
            "re, im = rfft(x, dims=(-2, -1))\nirfft(re, im, sizes=(16, 16), dims=(-2, -1))",
            ("B", 4, 8, 8),
            ("B", 4, 16, 16),
            "Fourier zero-padded upsampling from an 8x8 spatial field to a 16x16 grid.",
        ),
        Example(
            "re, im = rfft(x, dims=(-3, -2, -1), modes=(4, 4, 3))\n"
            "irfft(re, im, sizes=(6, 8, 8), dims=(-3, -2, -1))",
            ("B", 2, 6, 8, 8),
            ("B", 2, 6, 8, 8),
            "3D volumetric spectral transform and zero-padded inverse on a rank-5 [B, C, D, H, W] tensor.",
        ),
    ],
    category="spatial",
)
class IRFFT(nn.Module):
    """Inverse real-valued N-dimensional Fast Fourier Transform (`torch.fft.irfftn`)
    operating on split real-valued ``(real, imag)`` tensors, exact spectral
    inverse/adjoint of ``rfft``.

    Supports ranks 2 through 5 and arbitrary non-batch axes ``dims``. Before
    invoking ``torch.fft.irfftn(torch.complex(real, imag), s=sizes, dim=dims, norm=norm)``,
    any axis whose input extent ``m`` is smaller than the full ``rfftn``
    spectrum size (``sizes[j]`` for ``j < K - 1`` or ``sizes[-1] // 2 + 1`` for
    ``j == K - 1``) is zero-padded cleanly back to the full spectrum using the
    exact inverse of ``rfft``'s truncation layout:

    - Final axis ``dims[-1]``: appends ``(sizes[-1] // 2 + 1) - m`` zeros on the
      right.
    - Preceding axes ``dims[j]`` (``j < K - 1``): splits ``m`` into
      ``pos = (m + 1) // 2`` positive modes ``[:pos]`` and ``neg = m // 2``
      negative modes ``[pos:]``, inserting ``sizes[j] - m`` zeros in between so
      negative frequencies land at ``[-neg:]``.

    When paired with untruncated ``rfft(..., dims=dims, norm=norm)`` and
    matching ``sizes``, ``irfft(rfft(x)) == x`` to floating-point precision.
    Reduced-precision inputs (``float16`` / ``bfloat16``) are promoted internally
    to ``float32`` before ``torch.fft.irfftn`` and cast back to ``real.dtype``.
    Zero parameters, stateless, and compatible with reverse-mode autograd,
    forward-mode AD (``fwAD``), ``torch.compile``, ``prepare_for_export``, and
    standalone PyTorch export.
    """

    def __init__(self, sizes, dims=(-1,), norm="ortho"):
        super().__init__()
        self.sizes = tuple(int(sz) for sz in sizes)
        self.dims = tuple(int(d) for d in dims)
        self.norm = str(norm)
        if not self.dims:
            raise HNDLError("E_ARGUMENT", "irfft dims must contain at least one non-batch axis")
        if any(d == 0 for d in self.dims):
            raise HNDLError("E_ARGUMENT", "irfft cannot transform the batch axis (dim=0)")
        if len(set(self.dims)) != len(self.dims):
            raise HNDLError("E_ARGUMENT", f"irfft dims must not contain duplicate axes, got {self.dims}")
        if len(self.sizes) != len(self.dims):
            raise HNDLError(
                "E_ARGUMENT",
                f"irfft sizes length ({len(self.sizes)}) must match dims length ({len(self.dims)})",
            )
        if any(sz < 1 for sz in self.sizes):
            raise HNDLError("E_ARGUMENT", f"irfft sizes entries must be >= 1, got {self.sizes}")
        if self.norm not in NORMS:
            raise HNDLError("E_ARGUMENT", f"irfft norm must be one of {NORMS}, got {self.norm!r}")

    def forward(self, real, imag):
        if real.shape != imag.shape:
            raise HNDLError(
                "E_CONSTRAINT",
                f"irfft real shape {tuple(real.shape)} must match imag shape {tuple(imag.shape)}",
            )
        if real.dtype != imag.dtype:
            raise HNDLError(
                "E_DTYPE",
                f"irfft real dtype {real.dtype} must match imag dtype {imag.dtype}",
            )
        rdims = _resolve_dims(self.dims, real.ndim, "irfft")

        orig_dtype = real.dtype
        re = real.to(torch.float32) if orig_dtype in (torch.float16, torch.bfloat16) else real
        im = imag.to(torch.float32) if orig_dtype in (torch.float16, torch.bfloat16) else imag

        last_idx = len(rdims) - 1
        for j, (ax, sz) in enumerate(zip(rdims, self.sizes)):
            target = (sz // 2 + 1) if j == last_idx else sz
            cur = re.shape[ax]
            if cur > target:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"irfft input extent {cur} on axis {ax} exceeds target spectrum extent {target} "
                    f"for sizes[{j}]={sz}",
                )
            if cur < target:
                pad_shape = list(re.shape)
                pad_shape[ax] = target - cur
                zeros = re.new_zeros(pad_shape)
                if j == last_idx or cur == 1:
                    re = torch.cat((re, zeros), dim=ax)
                    im = torch.cat((im, zeros), dim=ax)
                else:
                    neg = cur // 2
                    re = torch.roll(torch.cat((torch.roll(re, neg, dims=ax), zeros), dim=ax), -neg, dims=ax)
                    im = torch.roll(torch.cat((torch.roll(im, neg, dims=ax), zeros), dim=ax), -neg, dims=ax)

        out = torch.fft.irfftn(torch.complex(re, im), s=self.sizes, dim=rdims, norm=self.norm)
        return out.to(orig_dtype) if out.dtype != orig_dtype else out

    def extra_repr(self):
        return f"sizes={self.sizes}, dims={self.dims}, norm={self.norm!r}"
