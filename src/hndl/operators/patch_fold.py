"""Lossless non-overlapping spatial patch folding from [B, T, C*p_h*p_w] to [B, C, H, W]."""

import math

from torch import nn
from torch.nn import functional as F

from ..errors import HNDLError
from ..operator import Arg, Example, MAX_DIMENSION_LITERAL, PAIR, operator


def _validate(args):
    sh, sw = args["spatial_shape"]
    if (sh == 0) != (sw == 0):
        raise HNDLError(
            "E_ARGUMENT",
            f"spatial_shape must be (0, 0) to infer or a pair of positive integers (H, W), got {(sh, sw)}",
        )
    if sh > 0:
        ph, pw = args["patch_size"]
        if sh % ph != 0:
            raise HNDLError("E_CONSTRAINT", f"patch_size[0]={ph} must divide spatial_shape[0]={sh}")
        if sw % pw != 0:
            raise HNDLError("E_CONSTRAINT", f"patch_size[1]={pw} must divide spatial_shape[1]={sw}")


def _relation(s):
    s.rank("x", 3)
    s.rank("out", 4)
    ph, pw = s.args["patch_size"]
    sh, sw = s.args["spatial_shape"]
    area = ph * pw
    x_s, out_s = s.shape("x"), s.shape("out")

    if x_s[2] is not None:
        if x_s[2] % area != 0:
            s.error(
                "E_CONSTRAINT",
                f"Input feature width {x_s[2]} is not divisible by patch area {ph}*{pw}={area}",
            )
        s.axis("out", 1, x_s[2] // area)
    if out_s[1] is not None:
        s.axis("x", 2, out_s[1] * area)

    if sh > 0:
        s.axis("out", 2, sh)
        s.axis("out", 3, sw)
        s.axis("x", 1, (sh // ph) * (sw // pw))
        return

    tokens = x_s[1]
    height, width = out_s[2], out_s[3]
    if height is not None and height % ph != 0:
        s.error("E_CONSTRAINT", f"patch_size[0]={ph} must divide output height H={height}")
    if width is not None and width % pw != 0:
        s.error("E_CONSTRAINT", f"patch_size[1]={pw} must divide output width W={width}")

    if height is not None and width is not None:
        s.axis("x", 1, (height // ph) * (width // pw))
    elif tokens is not None and (height is not None or width is not None):
        if height is not None:
            gh = height // ph
            if tokens % gh != 0:
                s.error("E_CONSTRAINT", f"{tokens} tokens cannot be folded into {gh} patch rows")
            s.axis("out", 3, (tokens // gh) * pw)
        else:
            gw = width // pw
            if tokens % gw != 0:
                s.error("E_CONSTRAINT", f"{tokens} tokens cannot be folded into {gw} patch columns")
            s.axis("out", 2, (tokens // gw) * ph)
    elif tokens == 1:
        # T == 1 has a unique positive integer factorization (1 x 1 patch grid).
        s.axis("out", 2, ph)
        s.axis("out", 3, pw)


def _reference(module):
    ph, pw = module.patch_size
    spatial = module.spatial_shape

    def run(x):
        batch, tokens, width = x.shape
        if spatial != (0, 0):
            height, out_width = spatial
        else:
            g = math.isqrt(tokens)
            height, out_width = g * ph, g * pw
        return F.fold(
            x.transpose(1, 2),
            output_size=(height, out_width),
            kernel_size=(ph, pw),
            stride=(ph, pw),
        )

    return run


@operator(
    "patch_fold",
    summary="Fold [B, T, C*p_h*p_w] patch tokens back into a [B, C, H, W] image.",
    shape="x[B, T, D] -> out[B, C, H, W]",
    relation=_relation,
    validate=_validate,
    reference=_reference,
    shape_text="D == C * p_h * p_w, T == (H // p_h) * (W // p_w); patch_size=(p_h, p_w) must divide H and W",
    args={
        "patch_size": Arg(
            PAIR,
            min=1,
            max=MAX_DIMENSION_LITERAL,
            help="Patch height and width (p_h, p_w); an int applies to both axes. Must divide H and W.",
        ),
        "spatial_shape": Arg(
            PAIR,
            0,
            min=0,
            max=MAX_DIMENSION_LITERAL,
            positional=False,
            help="Target output image size (H, W); (0, 0) infers (H, W) from the output contract.",
        ),
    },
    examples=[
        Example(
            "patch_fold(4)",
            ("B", 16, 48),
            ("B", 3, 16, 16),
            "Fold 16 patch tokens of width 48 into a 16x16 RGB image; (H, W) follows from the output contract.",
        ),
        Example(
            "patch_fold((2, 4), spatial_shape=(8, 16))",
            ("B", 16, 24),
            ("B", 3, 8, 16),
            "Explicit rectangular target spatial_shape=(8, 16) with (2, 4) patches.",
        ),
        Example(
            "linear()\npatch_fold(4)",
            ("B", 16, 32),
            ("B", 3, 16, 16),
            "The linear width 48 = 3 * 4 * 4 is inferred backward from the folded output.",
        ),
    ],
    category="spatial",
)
class PatchFold(nn.Module):
    """Parameter-free lossless rearrangement from ``[B, T, C * p_h * p_w]`` patch
    token sequences back to ``[B, C, H, W]`` images, exact spatial inverse of
    ``patch_unfold``.

    Token ``r * (W // p_w) + q`` populates spatial tile
    ``[r*p_h:(r+1)*p_h, q*p_w:(q+1)*p_w]`` with channels ordered ``(C, p_h, p_w)``,
    matching ``F.fold(x.transpose(1, 2), output_size=(H, W), kernel_size=(p_h, p_w), stride=(p_h, p_w))``:

    ```text
    out[b, c, r * p_h + i, q * p_w + j] == x[b, r * (W // p_w) + q, c * (p_h * p_w) + i * p_w + j]
    ```

    When ``spatial_shape=(0, 0)`` (the default), ``(H, W)`` is inferred from the
    output contract or any downstream spatial constraint; if neither spatial axis
    is constrained and ``T > 1``, the resolver reports ``E_AMBIGUOUS`` instead of
    guessing. Zero parameters, zero arithmetic, identical in train and eval mode,
    and fully compatible with forward-mode AD and ``torch.compile``.
    """

    def __init__(self, patch_size, spatial_shape=(0, 0), *, H=None, W=None):
        super().__init__()
        ph, pw = (patch_size, patch_size) if type(patch_size) is int else tuple(patch_size)
        ph, pw = int(ph), int(pw)
        if ph < 1 or pw < 1:
            raise HNDLError("E_ARGUMENT", f"patch_size entries must be >= 1, got {(ph, pw)}")
        self.patch_size = (ph, pw)

        if spatial_shape is None:
            sh, sw = 0, 0
        elif type(spatial_shape) is int:
            sh, sw = int(spatial_shape), int(spatial_shape)
        else:
            sh, sw = int(spatial_shape[0]), int(spatial_shape[1])

        if (sh == 0) != (sw == 0) or sh < 0 or sw < 0:
            raise HNDLError(
                "E_ARGUMENT",
                f"spatial_shape must be (0, 0) or a pair of positive integers (H, W), got {(sh, sw)}",
            )
        if sh == 0 and H is not None and W is not None:
            sh, sw = int(H), int(W)
        if sh > 0:
            if sh % ph != 0 or sw % pw != 0:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"patch_size={self.patch_size} must divide spatial_shape={(sh, sw)}",
                )
        self.spatial_shape = (sh, sw)

    def forward(self, x):
        if x.ndim != 3:
            raise HNDLError("E_CONSTRAINT", f"patch_fold expects rank-3 [B, T, D], got rank {x.ndim}")
        batch, tokens, width = x.shape
        ph, pw = self.patch_size
        area = ph * pw
        if width % area != 0:
            raise HNDLError(
                "E_CONSTRAINT",
                f"Input feature width {width} is not divisible by patch area {ph}*{pw}={area}",
            )
        channels = width // area
        if self.spatial_shape != (0, 0):
            height, out_width = self.spatial_shape
            gh, gw = height // ph, out_width // pw
            if gh * gw != tokens:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"spatial_shape={self.spatial_shape} with patch_size={self.patch_size} expects "
                    f"{gh * gw} tokens, got T={tokens}",
                )
        else:
            g = math.isqrt(tokens)
            if g * g != tokens:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"Cannot infer square patch grid from non-square token count T={tokens}; specify spatial_shape",
                )
            gh = gw = g
            height, out_width = gh * ph, gw * pw
        return (
            x.reshape(batch, gh, gw, channels, ph, pw)
            .permute(0, 3, 1, 4, 2, 5)
            .reshape(batch, channels, height, out_width)
        )

    def extra_repr(self):
        if self.spatial_shape != (0, 0):
            return f"patch_size={self.patch_size}, spatial_shape={self.spatial_shape}"
        return f"patch_size={self.patch_size}"
