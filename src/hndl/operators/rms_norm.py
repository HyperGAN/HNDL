import torch
from torch import nn
from torch.nn import functional as F

from ..errors import HNDLError
from ..kernels._dispatch import dispatch_kernel, has_kernel_dispatch
from ..operator import Arg, Example, operator


def _validate(args):
    if args.get("zero_centered") and not args.get("affine"):
        raise HNDLError("E_ARGUMENT", "zero_centered=True requires affine=True")


def _relation(s):
    if s.args.get("channel_first"):
        known = s.shape("x") or s.shape("out")
        if known is not None and len(known) not in (4, 5):
            s.error(
                "E_CONSTRAINT",
                f"rms_norm(channel_first=True) requires rank-4 [B, C, H, W] or rank-5 [B, C, T, H, W] tensors, "
                f"got rank {len(known)}",
            )


def _reference(module):
    """Explicit reciprocal-square-root mean square formula without fused kernel."""
    eps = module.eps
    weight = module.weight
    zero_centered = getattr(module, "zero_centered", False)
    channel_first = getattr(module, "channel_first", False)

    def rms_norm(x):
        if channel_first:
            x_last = x.movedim(1, -1)
            statistic = x_last.float() if x_last.dtype in (torch.float16, torch.bfloat16) else x_last
            scale = torch.rsqrt(statistic.square().mean(dim=-1, keepdim=True) + eps)
            out = (statistic * scale).to(x.dtype)
            if weight is not None:
                out = out * (1.0 + weight) if zero_centered else out * weight
            return out.movedim(-1, 1)
        statistic = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        scale = torch.rsqrt(statistic.square().mean(dim=-1, keepdim=True) + eps)
        out = (statistic * scale).to(x.dtype)
        if weight is None:
            return out
        if zero_centered:
            return out * (1.0 + weight)
        return out * weight

    return rms_norm


@operator(
    "rms_norm",
    param_roles={"weight": "norm_scale"},
    summary="Scale the last axis (or channel axis 1 when channel_first=True) by its root-mean-square, with a learned per-feature gain.",
    shape="x[B, ..., D] -> out[B, ..., D]",
    relation=_relation,
    args={
        "eps": Arg(float, 1e-6, min=0, exclusive_min=True, positional=False,
                   help="Added to the mean square before the reciprocal square root; must be positive."),
        "affine": Arg(bool, True, positional=False,
                      help="Learn a per-feature gain of width D (or C when channel_first=True). When false the layer has no parameters."),
        "zero_centered": Arg(bool, False, positional=False, since="0.9.0",
                             help="Initialize weight to 0.0 and evaluate as (1 + weight) * rms_norm(x)."),
        "channel_first": Arg(
            bool,
            False,
            positional=False,
            since="0.21.0",
            help="Normalize across channel axis 1 for rank-4 [B, C, H, W] or rank-5 [B, C, T, H, W] tensors (Wan-VAE spatial/volumetric RMSNorm).",
        ),
    },
    validate=_validate,
    reference=_reference,
    examples=[
        Example("linear(64)\nrms_norm()\nrelu()\nlinear()", ("B", 32), ("B", 10),
                "Pre-activation normalization without the mean subtraction of `layer_norm`."),
        Example("linear(64)\nrms_norm()\nlinear()", ("B", 12, 32), ("B", 12, 10),
                "On a [B, T, D] sequence each of the 12 positions is normalized independently."),
        Example("rms_norm(eps=0.0001, affine=False)\nlinear()", ("B", 16), ("B", 4),
                "A parameter-free variant, useful directly on the network input."),
        Example("linear(64)\nrms_norm(zero_centered=True)\nlinear()", ("B", 32), ("B", 10),
                "Gemma-style zero-centered RMSNorm with weight initialized to 0.0."),
        Example("rms_norm(channel_first=True)", ("B", 8, 5, 4, 4), ("B", 8, 5, 4, 4),
                "Wan-VAE volumetric channel-axis RMSNorm on [B, C, T, H, W] without temporal smearing."),
    ],
    category="normalization",
)
class RMSNorm(nn.Module):
    """Root-mean-square normalization of the last axis ``D`` (default) or the
    channel axis ``C`` (axis 1) when ``channel_first=True``: the cheaper half
    of `layer_norm` that rescales without re-centering.

    ```text
    out = x / sqrt(mean(x^2, dim=-1) + eps) * weight      # channel_first=False
    out = x / sqrt(mean(x^2, dim=1)  + eps) * weight      # channel_first=True (4D/5D)
    ```

    With ``channel_first=False`` (default), statistics are taken over the last
    axis only, so a ``[B, D]`` input normalizes each example and a
    ``[B, T, D]`` sequence normalizes each position independently.

    With ``channel_first=True``, statistics are taken over channel axis 1 for
    rank-4 ``[B, C, H, W]`` images and rank-5 ``[B, C, T, H, W]`` videos so
    each spatial or spatiotemporal voxel is normalized independently with zero
    temporal smearing — matching Wan-VAE's replacement for GroupNorm.

    The mean square and its reciprocal square root are accumulated in
    ``float32`` even when the plan's compute dtype is ``float16`` or
    ``bfloat16``, because squaring a half-precision activation overflows
    around 256; the normalized tensor is cast back to the input dtype before
    the gain is applied, so the layer's inputs, outputs and parameters stay
    in the plan dtype.

    The single parameter is ``weight`` of shape ``[D]`` (or ``[C]`` when
    ``channel_first=True``), initialized to ones (or zeros when
    ``zero_centered=True``) and present only when ``affine`` is true. There
    are no running statistics, so train and eval behave identically.
    """

    def __init__(self, eps, affine, *, D, zero_centered=False, channel_first=False, input_shapes=None):
        super().__init__()
        self.channel_first = bool(channel_first)
        if self.channel_first and input_shapes is not None and "x" in input_shapes:
            norm_dim = int(input_shapes["x"][1])
        else:
            norm_dim = int(D)
        self.normalized_shape = (norm_dim,)
        self.eps = float(eps)
        self.zero_centered = bool(zero_centered)
        if self.zero_centered and not affine:
            raise HNDLError("E_ARGUMENT", "zero_centered=True requires affine=True")
        if affine:
            if self.zero_centered:
                self.weight = nn.Parameter(torch.zeros(norm_dim))
            else:
                self.weight = nn.Parameter(torch.ones(norm_dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x):
        if has_kernel_dispatch("rms_norm", self):
            dispatched, out = dispatch_kernel(
                "rms_norm",
                self,
                tensors=(x, self.weight),
                kwargs={
                    "eps": self.eps,
                    "zero_centered": self.zero_centered,
                    "channel_first": self.channel_first,
                },
            )
            if dispatched:
                return out
        weight = 1.0 + self.weight if self.zero_centered else self.weight
        if not self.channel_first:
            return F.rms_norm(x, self.normalized_shape, weight, self.eps)
        calc = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        inv_rms = torch.rsqrt(calc.square().mean(dim=1, keepdim=True) + self.eps)
        out = (calc * inv_rms).to(x.dtype)
        if weight is not None:
            view_shape = (1, -1) + (1,) * (x.ndim - 2)
            out = out * weight.view(view_shape)
        return out

    def extra_repr(self):
        parts = [f"{self.normalized_shape[0]}", f"eps={self.eps}", f"affine={self.weight is not None}"]
        if self.zero_centered:
            parts.append("zero_centered=True")
        if self.channel_first:
            parts.append("channel_first=True")
        return ", ".join(parts)
