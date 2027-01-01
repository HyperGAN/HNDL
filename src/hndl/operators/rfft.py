"""Real-valued N-dimensional Fast Fourier Transform returning split (real, imag) tensors."""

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
    modes = args["modes"]
    if not dims:
        raise HNDLError("E_ARGUMENT", "rfft dims must contain at least one non-batch axis")
    if len(dims) > max(SUPPORTED_RANKS) - 1:
        raise HNDLError(
            "E_ARGUMENT",
            f"rfft supports at most {max(SUPPORTED_RANKS) - 1} transformed axes, got {len(dims)}",
        )
    if any(d == 0 for d in dims):
        raise HNDLError("E_ARGUMENT", "rfft cannot transform the batch axis (dim=0)")
    if len(set(dims)) != len(dims):
        raise HNDLError("E_ARGUMENT", f"rfft dims must not contain duplicate axes, got {dims}")
    if modes and len(modes) != len(dims):
        raise HNDLError(
            "E_ARGUMENT",
            f"rfft modes length ({len(modes)}) must match dims length ({len(dims)})",
        )


def _relation(s):
    ports = ("x", "real", "imag")
    known = next((s.shape(port) for port in ports if s.shape(port) is not None), None)
    if known is None:
        return
    rank = len(known)
    dims = s.args["dims"]
    modes = s.args["modes"]
    try:
        rdims = _resolve_dims(dims, rank, "rfft")
    except HNDLError as exc:
        s.error(exc.code, exc.message)
        return

    for port in ports:
        s.rank(port, rank)
    s.equal("real", "imag")

    x_s, re_s, im_s = s.shape("x"), s.shape("real"), s.shape("imag")
    rdims_set = set(rdims)
    for axis in range(1, rank):
        if axis in rdims_set:
            continue
        extent = next((sh[axis] for sh in (x_s, re_s, im_s) if sh[axis] is not None), None)
        if extent is not None:
            for port in ports:
                s.axis(port, axis, extent)

    last_idx = len(rdims) - 1
    for j, ax in enumerate(rdims):
        is_last = j == last_idx
        in_ext = x_s[ax]
        spec_ext = re_s[ax] if re_s[ax] is not None else im_s[ax]
        if modes:
            m = modes[j]
            s.axis("real", ax, m)
            s.axis("imag", ax, m)
            if in_ext is not None:
                max_m = (in_ext // 2 + 1) if is_last else in_ext
                if m > max_m:
                    s.error(
                        "E_CONSTRAINT",
                        f"rfft modes[{j}]={m} exceeds maximum spectrum extent {max_m} "
                        f"for input extent {in_ext} on axis {ax}",
                    )
        elif is_last:
            if in_ext is not None:
                s.axis("real", ax, in_ext // 2 + 1)
                s.axis("imag", ax, in_ext // 2 + 1)
            if spec_ext is not None:
                lower = max(1, 2 * (spec_ext - 1))
                upper = 2 * (spec_ext - 1) + 1
                s.interval("x", ax, lower, upper)
        else:
            if in_ext is not None:
                s.axis("real", ax, in_ext)
                s.axis("imag", ax, in_ext)
            if spec_ext is not None:
                s.axis("x", ax, spec_ext)


def _reference(module):
    dims = module.dims
    modes = module.modes
    norm = module.norm

    def run(x):
        rdims = _resolve_dims(dims, x.ndim, "rfft")
        orig_dtype = x.dtype
        work = x.to(torch.float32) if orig_dtype in (torch.float16, torch.bfloat16) else x
        spec = torch.fft.rfftn(work, dim=rdims, norm=norm)
        if modes:
            last_idx = len(rdims) - 1
            for j, (ax, m) in enumerate(zip(rdims, modes)):
                n = spec.shape[ax]
                if j == last_idx:
                    if m < n:
                        idx = torch.arange(0, m, device=spec.device)
                        spec = spec.index_select(ax, idx)
                elif m < n:
                    pos = (m + 1) // 2
                    neg = m // 2
                    parts = [torch.arange(0, pos, device=spec.device)]
                    if neg > 0:
                        parts.append(torch.arange(n - neg, n, device=spec.device))
                    spec = spec.index_select(ax, torch.cat(parts, dim=0))
        real, imag = spec.real, spec.imag
        if real.dtype != orig_dtype:
            real = real.to(orig_dtype)
            imag = imag.to(orig_dtype)
        return real, imag

    return run


@operator(
    "rfft",
    summary="Real-valued N-D Fast Fourier Transform returning split (real, imag) tensors with optional low-frequency mode truncation.",
    shape="x -> real, imag",
    relation=_relation,
    validate=_validate,
    reference=_reference,
    shape_text="real and imag share x's rank (2..5) and untransformed axes; along dims=(d_0, ..., d_{K-1}), "
               "extent is modes[j] when modes is set, else x[d_j]//2+1 for j==K-1 and x[d_j] for j<K-1",
    args={
        "dims": Arg(
            INTS,
            (-1,),
            min=-(max(SUPPORTED_RANKS) - 1),
            max=max(SUPPORTED_RANKS) - 1,
            help="Non-batch axes to transform (supports negative indexing, no duplicates, none resolving to axis 0). "
                 "The last axis in dims uses the half-spectrum real FFT layout.",
        ),
        "modes": Arg(
            INTS,
            (),
            min=1,
            max=MAX_DIMENSION_LITERAL,
            positional=False,
            help="Optional per-axis low-frequency mode counts matching len(dims). Empty keeps the full rfftn spectrum.",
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
            "re, im = rfft(x)\nadd(re, im)",
            ("B", 4, 16),
            ("B", 4, 9),
            "1D real FFT along the trailing length axis producing half-spectrum real and imaginary parts.",
        ),
        Example(
            "re, im = rfft(x, dims=(-2, -1))\nirfft(re, im, sizes=(8, 8), dims=(-2, -1))",
            ("B", 4, 8, 8),
            ("B", 4, 8, 8),
            "Exact 2D untruncated round-trip with irfft on a [B, C, H, W] spatial field.",
        ),
        Example(
            "re, im = rfft(x, dims=(-2, -1), modes=(8, 4))\nadd(re, im)",
            ("B", 4, 16, 16),
            ("B", 4, 8, 4),
            "2D FNO low-frequency truncation keeping 4 positive + 4 negative vertical modes and 4 horizontal modes.",
        ),
        Example(
            "conv(kernel_size=1)\nre, im = rfft(dims=(-2, -1))\nadd(re, im)",
            ("B", 3, 8, 8),
            ("B", 8, 8, 5),
            "Bidirectional shape inference propagates channel count 8 backward through rfft into conv.",
        ),
    ],
    category="spatial",
)
class RFFT(nn.Module):
    """Real-valued N-dimensional Fast Fourier Transform (`torch.fft.rfftn`) returning
    a pair of real tensors ``(real, imag)`` so HNDL graphs never introduce complex
    IR dtypes.

    Supports ranks 2 through 5 and arbitrary non-batch subsets ``dims`` (1D, 2D,
    3D, or 4D transforms). Along ``dims = (d_0, ..., d_{K-1})``:

    - **Untruncated (``modes=()``)**: keeps the full ``rfftn`` spectrum with
      extent ``x.shape[d_j]`` on preceding axes ``j < K - 1`` and
      ``x.shape[d_{K-1}] // 2 + 1`` on the final real-FFT axis ``d_{K-1}``.
    - **Truncated (``modes=(m_0, ..., m_{K-1})``)**: keeps the lowest ``m_j``
      frequency modes on each axis using the exact FNO two-sided convention:
      - Final axis ``d_{K-1}`` (non-negative half-spectrum): keeps ``[:m]``
        (frequencies ``0, +1, ..., m - 1``), requiring ``1 <= m <= N // 2 + 1``.
      - Preceding full-FFT axes ``d_j`` (``j < K - 1``): keeps
        ``pos = (m + 1) // 2`` non-negative modes ``[:pos]`` concatenated with
        ``neg = m // 2`` negative modes ``[-neg:]`` (frequencies
        ``0..+(pos-1)`` followed by ``-neg..-1``), requiring ``1 <= m <= N``.
        When ``m == N`` this is the exact identity; when ``m == 2 * modes1`` in
        2D FNO, ``[:modes1]`` and ``[-modes1:]`` are packed contiguously into
        one axis of length ``2 * modes1``.

    ``irfft`` inverts this layout exactly by zero-padding between ``[:pos]`` and
    ``[pos:]`` on preceding axes and on the right of the final axis.

    Reduced-precision inputs (``float16`` / ``bfloat16``) are promoted internally
    to ``float32`` before ``torch.fft.rfftn`` and cast back to ``x.dtype`` on
    exit, avoiding CUDA cuFFT's power-of-2 half-precision restriction while
    preserving exact dtype contracts. Stateless, zero parameters, compatible with
    reverse-mode autograd, forward-mode AD (``fwAD``), ``torch.compile``,
    ``prepare_for_export``, and standalone PyTorch export.
    """

    def __init__(self, dims=(-1,), modes=(), norm="ortho"):
        super().__init__()
        self.dims = tuple(int(d) for d in dims)
        self.modes = tuple(int(m) for m in modes)
        self.norm = str(norm)
        if not self.dims:
            raise HNDLError("E_ARGUMENT", "rfft dims must contain at least one non-batch axis")
        if any(d == 0 for d in self.dims):
            raise HNDLError("E_ARGUMENT", "rfft cannot transform the batch axis (dim=0)")
        if len(set(self.dims)) != len(self.dims):
            raise HNDLError("E_ARGUMENT", f"rfft dims must not contain duplicate axes, got {self.dims}")
        if self.modes:
            if len(self.modes) != len(self.dims):
                raise HNDLError(
                    "E_ARGUMENT",
                    f"rfft modes length ({len(self.modes)}) must match dims length ({len(self.dims)})",
                )
            if any(m < 1 for m in self.modes):
                raise HNDLError("E_ARGUMENT", f"rfft modes entries must be >= 1, got {self.modes}")
        if self.norm not in NORMS:
            raise HNDLError("E_ARGUMENT", f"rfft norm must be one of {NORMS}, got {self.norm!r}")

    def forward(self, x):
        rdims = _resolve_dims(self.dims, x.ndim, "rfft")
        last_idx = len(rdims) - 1
        if self.modes:
            for j, (ax, m) in enumerate(zip(rdims, self.modes)):
                max_m = (x.shape[ax] // 2 + 1) if j == last_idx else x.shape[ax]
                if m > max_m:
                    raise HNDLError(
                        "E_CONSTRAINT",
                        f"rfft modes[{j}]={m} exceeds maximum spectrum extent {max_m} "
                        f"for input extent {x.shape[ax]} on axis {ax}",
                    )

        orig_dtype = x.dtype
        work = x.to(torch.float32) if orig_dtype in (torch.float16, torch.bfloat16) else x
        spec = torch.fft.rfftn(work, dim=rdims, norm=self.norm)
        real, imag = spec.real, spec.imag

        if self.modes:
            for j, (ax, m) in enumerate(zip(rdims, self.modes)):
                n = real.shape[ax]
                if j == last_idx:
                    if m < n:
                        real = real.narrow(ax, 0, m)
                        imag = imag.narrow(ax, 0, m)
                elif m < n:
                    pos = (m + 1) // 2
                    neg = m // 2
                    if neg > 0:
                        real = torch.cat((real.narrow(ax, 0, pos), real.narrow(ax, n - neg, neg)), dim=ax)
                        imag = torch.cat((imag.narrow(ax, 0, pos), imag.narrow(ax, n - neg, neg)), dim=ax)
                    else:
                        real = real.narrow(ax, 0, pos)
                        imag = imag.narrow(ax, 0, pos)

        if real.dtype != orig_dtype:
            real = real.to(orig_dtype)
            imag = imag.to(orig_dtype)
        return real, imag

    def extra_repr(self):
        parts = [f"dims={self.dims}"]
        if self.modes:
            parts.append(f"modes={self.modes}")
        parts.append(f"norm={self.norm!r}")
        return ", ".join(parts)
