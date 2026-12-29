import math

import torch
from torch import nn

from ..errors import HNDLError
from ..operator import Arg, Example, MAX_DIMENSION_LITERAL, operator


def _relation(s):
    basis = s.args.get("basis", "fourier")
    num_freq = s.args["num_frequencies"]
    x_shape = s.shape("x")
    out_shape = s.shape("out")
    if basis == "fourier":
        if out_shape is not None:
            s.axis("out", len(out_shape) - 1, 2 * num_freq)
        return
    d = x_shape[-1] if x_shape is not None else None
    out_dim = out_shape[-1] if out_shape is not None else None
    if d is not None:
        if num_freq > 1 and d > 31:
            s.error(
                "E_CONSTRAINT",
                f"fourier_features basis='dct' width {num_freq}**{d} exceeds maximum supported dimension",
            )
        width = num_freq ** d
        if width > MAX_DIMENSION_LITERAL:
            s.error(
                "E_CONSTRAINT",
                f"fourier_features basis='dct' width {num_freq}**{d}={width} exceeds maximum supported dimension",
            )
        if out_shape is not None:
            s.axis("out", len(out_shape) - 1, width)
    elif out_dim is not None:
        if num_freq == 1:
            if out_dim != 1:
                s.error(
                    "E_CONSTRAINT",
                    f"fourier_features basis='dct' with num_frequencies=1 produces output width 1, got {out_dim}",
                )
        else:
            rem = out_dim
            inferred_d = 0
            while rem > 1 and rem % num_freq == 0:
                rem //= num_freq
                inferred_d += 1
            if rem != 1 or inferred_d < 1:
                s.error(
                    "E_CONSTRAINT",
                    f"fourier_features basis='dct' output width {out_dim} must be a positive power of "
                    f"num_frequencies={num_freq}",
                )
            if x_shape is not None:
                s.axis("x", len(x_shape) - 1, inferred_d)


def _reference(module):
    frequencies = module.frequencies
    basis = getattr(module, "basis", "fourier")
    d_in = module.D

    def fourier_features(x):
        if basis == "dct":
            # Explicit separable tensor product of cos(k * pi * x_d), k = 1..K.
            cos_axes = [torch.cos(x[..., d : d + 1] * frequencies) for d in range(d_in)]
            out = cos_axes[0]
            for d in range(1, d_in):
                out = (out.unsqueeze(-1) * cos_axes[d].unsqueeze(-2)).reshape(*x.shape[:-1], -1)
            return out
        p = x @ frequencies.t()
        return torch.cat((p.sin(), p.cos()), dim=-1)

    return fourier_features


@operator(
    "fourier_features",
    summary="Encode coordinates with random Fourier features or separable N-D DCT cosine harmonics.",
    shape="x[B, ..., D] -> out[B, ..., O]",
    relation=_relation,
    shape_text="O == 2 * num_frequencies when basis='fourier', or num_frequencies ** D when basis='dct'",
    args={
        "num_frequencies": Arg(
            int,
            min=1,
            max=MAX_DIMENSION_LITERAL // 2,
            help="Number of frequencies; output width is 2*num_frequencies for basis='fourier' or "
                 "num_frequencies**D for basis='dct'.",
        ),
        "scale": Arg(
            float,
            8.0,
            min=0,
            exclusive_min=True,
            positional=False,
            help="Standard deviation of the fixed normal frequency table (used when basis='fourier').",
        ),
        "basis": Arg(
            str,
            "fourier",
            choices=("fourier", "dct"),
            positional=False,
            since="0.20.0",
            help='Coordinate encoding basis: "fourier" (random Gaussian sin/cos) or "dct" '
                 "(separable N-D tensor-product DCT-Basis cosines cos(k*pi*x) for k=1..num_frequencies).",
        ),
    },
    reference=_reference,
    examples=[
        Example(
            "fourier_features(8, scale=8.0)",
            ("B", 16, 2),
            ("B", 16, 16),
            "Encode 2D coordinates with eight sine and eight cosine random Fourier features.",
        ),
        Example(
            'fourier_features(4, basis="dct")',
            ("B", 16, 2),
            ("B", 16, 16),
            "Encode 2D coordinates with separable 4x4 = 16 DCT-Basis cosine harmonics (PixNerd).",
        ),
    ],
    category="sequence",
)
class FourierFeatures(nn.Module):
    """Encode coordinates with either random Fourier features (``basis="fourier"``)
    or separable N-D DCT-Basis cosine harmonics (``basis="dct"``).

    With ``basis="fourier"`` (default): fixed ``frequencies ~ Normal(0, scale)`` of
    shape ``[F, D]`` compute ``p = x @ frequencies.T`` and ``concat(sin(p), cos(p), dim=-1)``
    with width ``2 * F`` (no extra ``2*pi`` factor).

    With ``basis="dct"`` (PixNerd DCT-Basis PE): deterministic harmonics
    ``k * pi`` for ``k = 1..F`` compute separable N-D tensor-product cosines
    ``prod_{d=0}^{D-1} cos(k_d * pi * x_d)`` in lexicographic order with width
    ``F ** D`` (1D: ``F``, 2D: ``F^2``, N-D: ``F^D``).

    Frequencies are a persistent buffer, not trainable parameters. Forward draws
    no randomness and gradients flow smoothly to the coordinates.
    """

    def __init__(self, num_frequencies, scale=8.0, basis="fourier", *, D):
        super().__init__()
        self.num_frequencies = int(num_frequencies)
        self.scale = float(scale)
        if basis not in ("fourier", "dct"):
            raise HNDLError("E_ARGUMENT", f"basis must be 'fourier' or 'dct', got {basis!r}")
        self.basis = str(basis)
        self.D = int(D)
        if self.basis == "dct":
            harmonics = torch.arange(1, self.num_frequencies + 1, dtype=torch.get_default_dtype()) * math.pi
            self.register_buffer("frequencies", harmonics)
        else:
            self.register_buffer("frequencies", torch.randn(self.num_frequencies, self.D) * self.scale)

    def forward(self, x):
        if self.basis == "dct":
            c = torch.cos(x.unsqueeze(-1) * self.frequencies)
            out = c[..., 0, :]
            for d in range(1, self.D):
                out = (out.unsqueeze(-1) * c[..., d, :].unsqueeze(-2)).reshape(*x.shape[:-1], -1)
            return out
        p = x @ self.frequencies.t()
        return torch.cat((p.sin(), p.cos()), dim=-1)

    def extra_repr(self):
        if self.basis == "dct":
            return f"num_frequencies={self.num_frequencies}, basis='dct'"
        return f"num_frequencies={self.num_frequencies}, scale={self.scale}"
