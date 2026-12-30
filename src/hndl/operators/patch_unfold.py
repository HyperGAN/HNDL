"""Lossless non-overlapping spatial patch unfolding from [B, C, H, W] to [B, T, C*p_h*p_w]."""

from torch import nn
from torch.nn import functional as F

from ..errors import HNDLError
from ..operator import Arg, Example, MAX_DIMENSION_LITERAL, PAIR, operator


def _relation(s):
    s.rank("x", 4)
    s.rank("out", 3)
    ph, pw = s.args["patch_size"]
    area = ph * pw
    x_s, out_s = s.shape("x"), s.shape("out")

    if x_s[1] is not None:
        s.axis("out", 2, x_s[1] * area)
    if out_s[2] is not None:
        if out_s[2] % area != 0:
            s.error(
                "E_CONSTRAINT",
                f"Output feature width {out_s[2]} is not divisible by patch area {ph}*{pw}={area}",
            )
        s.axis("x", 1, out_s[2] // area)

    height, width = x_s[2], x_s[3]
    if height is not None and height % ph != 0:
        s.error("E_CONSTRAINT", f"patch_size[0]={ph} must divide input height H={height}")
    if width is not None and width % pw != 0:
        s.error("E_CONSTRAINT", f"patch_size[1]={pw} must divide input width W={width}")

    tokens = out_s[1]
    if height is not None and width is not None:
        s.axis("out", 1, (height // ph) * (width // pw))
    elif tokens is not None and (height is not None or width is not None):
        if height is not None:
            gh = height // ph
            if tokens % gh != 0:
                s.error("E_CONSTRAINT", f"{tokens} tokens cannot be split into {gh} patch rows")
            s.axis("x", 3, (tokens // gh) * pw)
        else:
            gw = width // pw
            if tokens % gw != 0:
                s.error("E_CONSTRAINT", f"{tokens} tokens cannot be split into {gw} patch columns")
            s.axis("x", 2, (tokens // gw) * ph)


def _reference(module):
    ph, pw = module.patch_size

    def run(x):
        return F.unfold(x, kernel_size=(ph, pw), stride=(ph, pw)).transpose(1, 2)

    return run


@operator(
    "patch_unfold",
    summary="Unfold a [B, C, H, W] image into non-overlapping [B, T, C*p_h*p_w] patch tokens.",
    shape="x[B, C, H, W] -> out[B, T, D]",
    relation=_relation,
    reference=_reference,
    shape_text="T == (H // p_h) * (W // p_w), D == C * p_h * p_w; patch_size=(p_h, p_w) must divide H and W",
    args={
        "patch_size": Arg(
            PAIR,
            min=1,
            max=MAX_DIMENSION_LITERAL,
            help="Patch height and width (p_h, p_w); an int applies to both axes. Must divide H and W.",
        ),
    },
    examples=[
        Example(
            "patch_unfold(4)",
            ("B", 3, 16, 16),
            ("B", 16, 48),
            "Unfold a 16x16 RGB image into 4x4 = 16 patch tokens of width 3*4*4 = 48.",
        ),
        Example(
            "patch_unfold((2, 4))",
            ("B", 3, 8, 16),
            ("B", 16, 24),
            "Rectangular (2, 4) patches over an 8x16 image yield 4x4 = 16 tokens of width 24.",
        ),
        Example(
            "conv(kernel_size=3, padding=1)\npatch_unfold(2)",
            ("B", 3, 8, 8),
            ("B", 16, 32),
            "The convolution output width C=8 is inferred backward from the unfolded token width 32.",
        ),
    ],
    category="spatial",
)
class PatchUnfold(nn.Module):
    """Parameter-free lossless rearrangement from ``[B, C, H, W]`` images to
    ``[B, T, C * p_h * p_w]`` patch token sequences, exact spatial inverse of
    ``patch_fold``.

    Patches are ordered row-major over the ``(H // p_h) x (W // p_w)`` patch
    grid and elements within each patch follow ``(C, p_h, p_w)`` order, matching
    ``F.unfold(x, kernel_size=(p_h, p_w), stride=(p_h, p_w)).transpose(1, 2)``:

    ```text
    out[b, r * (W // p_w) + q, c * (p_h * p_w) + i * p_w + j] == x[b, c, r * p_h + i, q * p_w + j]
    ```

    Zero parameters, zero arithmetic, identical in train and eval mode, and
    fully compatible with forward-mode AD and ``torch.compile``.
    """

    def __init__(self, patch_size):
        super().__init__()
        ph, pw = (patch_size, patch_size) if type(patch_size) is int else tuple(patch_size)
        ph, pw = int(ph), int(pw)
        if ph < 1 or pw < 1:
            raise HNDLError("E_ARGUMENT", f"patch_size entries must be >= 1, got {(ph, pw)}")
        self.patch_size = (ph, pw)

    def forward(self, x):
        if x.ndim != 4:
            raise HNDLError("E_CONSTRAINT", f"patch_unfold expects rank-4 [B, C, H, W], got rank {x.ndim}")
        batch, channels, height, width = x.shape
        ph, pw = self.patch_size
        if height % ph != 0 or width % pw != 0:
            raise HNDLError(
                "E_CONSTRAINT",
                f"patch_size={self.patch_size} must divide input spatial shape ({height}, {width})",
            )
        gh, gw = height // ph, width // pw
        return (
            x.reshape(batch, channels, gh, ph, gw, pw)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(batch, gh * gw, channels * ph * pw)
        )

    def extra_repr(self):
        return f"patch_size={self.patch_size}"
