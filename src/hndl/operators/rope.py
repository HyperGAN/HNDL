"""Standalone rotary position embedding over a [B, T, D] or [B, H, T, D_h] sequence."""

import math
import torch
from torch import nn

from ..errors import HNDLError
from ..operator import PAIR, Arg, Example, operator


def _rotate_half(tensor):
    half = tensor.shape[-1] // 2
    left, right = tensor[..., :half], tensor[..., half:]
    return torch.cat((-right, left), dim=-1)


def compute_rope_tables(
    positions,
    head_dim,
    device,
    dtype,
    theta=10000.0,
    rope_scaling="none",
    rope_scale=1.0,
    spatial_shape=(0, 0),
):
    """Compute cos and sin rotary tables with optional scaling and 2D axial grid."""
    calc_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    sh = spatial_shape
    if isinstance(sh, int):
        sh = (sh, sh)
    h_grid, w_grid = int(sh[0]), int(sh[1])

    if h_grid > 0 and w_grid > 0:
        if head_dim % 4 != 0:
            raise HNDLError("E_CONSTRAINT", f"2D axial RoPE requires head_dim divisible by 4, got {head_dim}")
        d_axis = head_dim // 2
        exp = torch.arange(0, d_axis, 2, device=device, dtype=calc_dtype) / d_axis
        base_freq = float(theta) ** (-exp)
        if rope_scaling == "linear":
            base_freq = base_freq / float(rope_scale)
        elif rope_scaling == "ntk":
            theta_ntk = float(theta) * (float(rope_scale) ** (d_axis / max(d_axis - 2, 1)))
            base_freq = float(theta_ntk) ** (-exp)
        elif rope_scaling == "yarn":
            wavelength = 2.0 * math.pi / (base_freq + 1e-12)
            low_bound = float(positions) / 32.0
            high_bound = float(positions) / 1.0
            gamma = torch.clamp((high_bound - wavelength) / (high_bound - low_bound + 1e-8), 0.0, 1.0)
            base_freq = (1.0 - gamma) * (base_freq / float(rope_scale)) + gamma * base_freq
        elif rope_scaling == "llama3":
            wavelength = 2.0 * math.pi / (base_freq + 1e-12)
            low_bound = 8192.0 / 4.0
            high_bound = 8192.0 / 1.0
            gamma = torch.clamp((wavelength - low_bound) / (high_bound - low_bound + 1e-8), 0.0, 1.0)
            smooth = gamma * gamma * (3.0 - 2.0 * gamma)
            base_freq = (1.0 - smooth) * base_freq + smooth * (base_freq / float(rope_scale))

        token_indices = torch.arange(positions, device=device, dtype=calc_dtype)
        rows = token_indices // w_grid
        cols = token_indices % w_grid
        angles_h = rows[:, None] * base_freq[None, :]
        angles_w = cols[:, None] * base_freq[None, :]
        angles_2d = torch.cat((angles_h, angles_w), dim=-1)
        cos_half = angles_2d.cos().to(dtype)
        sin_half = angles_2d.sin().to(dtype)
        return (
            torch.cat((cos_half, cos_half), dim=-1)[None, None, :, :],
            torch.cat((sin_half, sin_half), dim=-1)[None, None, :, :],
        )

    exponent = torch.arange(0, head_dim, 2, device=device, dtype=calc_dtype) / head_dim
    base_freq = float(theta) ** (-exponent)
    if rope_scaling == "linear":
        base_freq = base_freq / float(rope_scale)
    elif rope_scaling == "ntk":
        theta_ntk = float(theta) * (float(rope_scale) ** (head_dim / max(head_dim - 2, 1)))
        base_freq = float(theta_ntk) ** (-exponent)
    elif rope_scaling == "yarn":
        wavelength = 2.0 * math.pi / (base_freq + 1e-12)
        low_bound = float(positions) / 32.0
        high_bound = float(positions) / 1.0
        gamma = torch.clamp((high_bound - wavelength) / (high_bound - low_bound + 1e-8), 0.0, 1.0)
        base_freq = (1.0 - gamma) * (base_freq / float(rope_scale)) + gamma * base_freq
    elif rope_scaling == "llama3":
        wavelength = 2.0 * math.pi / (base_freq + 1e-12)
        low_bound = 8192.0 / 4.0
        high_bound = 8192.0 / 1.0
        gamma = torch.clamp((wavelength - low_bound) / (high_bound - low_bound + 1e-8), 0.0, 1.0)
        smooth = gamma * gamma * (3.0 - 2.0 * gamma)
        base_freq = (1.0 - smooth) * base_freq + smooth * (base_freq / float(rope_scale))

    angles = torch.arange(positions, device=device, dtype=calc_dtype)[:, None] * base_freq[None, :]
    cos_half = angles.cos().to(dtype)
    sin_half = angles.sin().to(dtype)
    return (
        torch.cat((cos_half, cos_half), dim=-1)[None, None, :, :],
        torch.cat((sin_half, sin_half), dim=-1)[None, None, :, :],
    )


def _cached_rope_tables(cache, end, head_dim, device, dtype, theta, scaling, scale, spatial_shape,
                        *, start=0, capacity=None):
    """Return rotary rows [start:end], retaining one table per frequency configuration."""
    if torch.compiler.is_compiling():
        cos, sin = compute_rope_tables(end, head_dim, device, dtype, theta, scaling, scale, spatial_shape)
        if start > 0:
            return cos[..., start:end, :], sin[..., start:end, :]
        return cos, sin

    key = (head_dim, device, dtype, theta, scaling, scale, spatial_shape)
    tables = cache.get(key)
    length = tables[0].shape[-2] if tables is not None else -1
    if length < end or (scaling == "yarn" and length != end):
        # YaRN's frequencies depend on end. Incremental callers use only
        # length-independent schedules and can amortize growth across tokens.
        length = end if capacity is None or scaling == "yarn" else min(capacity, max(16, 2 * end))
        # Table storage outlives the caller's inference context. Later
        # training forwards must be able to save these constants for backward.
        with torch.inference_mode(False), torch.no_grad():
            tables = compute_rope_tables(length, head_dim, device, dtype, theta, scaling, scale, spatial_shape)
        cache[key] = tables
    if start == 0 and length == end:
        return tables
    cos, sin = tables
    return cos[..., start:end, :], sin[..., start:end, :]


def _relation(s):
    shape = s.shape("x") or s.shape("out")
    heads = s.args.get("heads", 1)
    sp = s.args.get("spatial_shape", (0, 0))
    if isinstance(sp, int):
        sp = (sp, sp)
    sh, sw = sp
    if shape is not None and len(shape) not in (3, 4):
        s.error(
            "E_CONSTRAINT",
            f"rope requires rank-3 [B, T, D] or rank-4 [B, H, T, D_h] tensor, got rank {len(shape)}",
        )

    if shape is not None and len(shape) == 4:
        s.rank("x", 4)
        s.rank("out", 4)
        a, b = s.shape("x"), s.shape("out")
        if a is not None:
            for i in range(1, 4):
                if a[i] is not None:
                    s.axis("out", i, a[i])
        if b is not None:
            for i in range(1, 4):
                if b[i] is not None:
                    s.axis("x", i, b[i])
        shape = s.shape("x") or s.shape("out")
        if shape is not None:
            if shape[1] is not None and heads > 1:
                s.axis("x", 1, heads)
                s.axis("out", 1, heads)
            if shape[3] is not None:
                dh = shape[3]
                if dh % 2 != 0:
                    s.error("E_CONSTRAINT", f"rope head_dim={dh} must be even")
                if (sh > 0 or sw > 0) and dh % 4 != 0:
                    s.error("E_CONSTRAINT", f"rope 2D axial requires head_dim divisible by 4 (got {dh})")
            if shape[2] is not None and (sh > 0 or sw > 0):
                t = shape[2]
                if sh <= 0 or sw <= 0:
                    s.error("E_ARGUMENT", "spatial_shape must have positive height and width")
                if t != sh * sw:
                    s.error("E_CONSTRAINT", f"rope spatial_shape={sp} covers {sh * sw} tokens, but sequence length is {t}")
    else:
        s.rank("x", 3)
        s.rank("out", 3)
        a, b = s.shape("x"), s.shape("out")
        if a is not None:
            if a[1] is not None:
                s.axis("out", 1, a[1])
            if a[2] is not None:
                s.axis("out", 2, a[2])
        if b is not None:
            if b[1] is not None:
                s.axis("x", 1, b[1])
            if b[2] is not None:
                s.axis("x", 2, b[2])
        shape = s.shape("x") or s.shape("out")
        if shape is not None:
            if shape[2] is not None:
                d = shape[2]
                if d % heads != 0:
                    s.error("E_CONSTRAINT", f"rope heads={heads} must divide width D={d}")
                head_dim = d // heads
                if head_dim % 2 != 0:
                    s.error("E_CONSTRAINT", f"rope head_dim={head_dim} (D // heads) must be even")
                if (sh > 0 or sw > 0) and head_dim % 4 != 0:
                    s.error("E_CONSTRAINT", f"rope 2D axial requires head_dim divisible by 4 (got {head_dim})")
            if shape[1] is not None and (sh > 0 or sw > 0):
                t = shape[1]
                if sh <= 0 or sw <= 0:
                    s.error("E_ARGUMENT", "spatial_shape must have positive height and width")
                if t != sh * sw:
                    s.error("E_CONSTRAINT", f"rope spatial_shape={sp} covers {sh * sw} tokens, but sequence length is {t}")


def _reference(module):
    heads = module.heads
    theta = module.theta
    rope_scaling = getattr(module, "rope_scaling", "none")
    rope_scale = getattr(module, "rope_scale", 1.0)
    spatial_shape = getattr(module, "spatial_shape", (0, 0))

    def run(x):
        if x.ndim == 4:
            b, h, t, dh = x.shape
            cos, sin = compute_rope_tables(
                t, dh, x.device, x.dtype,
                theta=theta, rope_scaling=rope_scaling, rope_scale=rope_scale, spatial_shape=spatial_shape,
            )
            return x * cos + _rotate_half(x) * sin
        b, t, d = x.shape
        dh = d // heads
        cos, sin = compute_rope_tables(
            t, dh, x.device, x.dtype,
            theta=theta, rope_scaling=rope_scaling, rope_scale=rope_scale, spatial_shape=spatial_shape,
        )
        xh = x.view(b, t, heads, dh)
        cos = cos.transpose(1, 2)
        sin = sin.transpose(1, 2)
        out = xh * cos + _rotate_half(xh) * sin
        return out.view(b, t, d)

    return run


@operator(
    "rope",
    summary="Standalone rotary position embedding over a [B, T, D] or [B, H, T, D_h] sequence.",
    shape="x[B, ...] -> out[B, ...]",
    relation=_relation,
    shape_text="D % heads == 0 and (D // heads) % 2 == 0; out matches x",
    args={
        "heads": Arg(int, 1, min=1, help="Number of heads to split D into before rotating."),
        "theta": Arg(
            float,
            10000.0,
            min=1.0,
            exclusive_min=True,
            positional=False,
            help="Base frequency for rotary embeddings.",
        ),
        "rope_scaling": Arg(
            str,
            "none",
            choices=("none", "linear", "ntk", "yarn", "llama3"),
            positional=False,
            since="0.10.0",
            help="Frequency scaling algorithm for RoPE context extension.",
        ),
        "rope_scale": Arg(
            float,
            1.0,
            min=0.0,
            exclusive_min=True,
            positional=False,
            since="0.10.0",
            help="Frequency scale factor for context extension.",
        ),
        "spatial_shape": Arg(
            PAIR,
            (0, 0),
            min=0,
            positional=False,
            since="0.10.0",
            help="Token grid (H, W) for 2D axial RoPE, row-major with H*W == T.",
        ),
    },
    examples=[
        Example(
            "linear(64)\nrope(4)\nlinear()",
            ("B", 16, 32),
            ("B", 16, 10),
            "Rotates 4 heads of dimension 16 along the length axis.",
        ),
    ],
    reference=_reference,
    category="sequence",
)
class RoPE(nn.Module):
    """Standalone rotary position embedding (RoPE) for [B, T, D] or [B, H, T, D_h] sequences.

    Applies rotary position embeddings independently to each head of dimension
    ``head_dim = D // heads`` along the sequence length axis:
    ``out = x * cos + rotate_half(x) * sin``.
    """

    def __init__(self, heads=1, theta=10000.0, rope_scaling="none", rope_scale=1.0, spatial_shape=(0, 0)):
        super().__init__()
        self.heads = int(heads)
        self.theta = float(theta)
        self.rope_scaling = str(rope_scaling)
        self.rope_scale = float(rope_scale)
        sh = spatial_shape
        if isinstance(sh, int):
            sh = (sh, sh)
        self.spatial_shape = (int(sh[0]), int(sh[1]))
        self._cache = {}

    def _apply(self, fn, recurse=True):
        res = super()._apply(fn, recurse=recurse)
        self._cache.clear()
        return res

    def _tables_4d(self, end, head_dim, device, dtype, *, start=0, capacity=None):
        frozen_cos = self._buffers.get("_frozen_rope_cos")
        frozen_sin = self._buffers.get("_frozen_rope_sin")
        if (
            frozen_cos is not None
            and frozen_sin is not None
            and frozen_cos.device == device
            and frozen_cos.shape[-1] == head_dim
            and (
                frozen_cos.shape[-2] == end
                if self.rope_scaling == "yarn"
                else frozen_cos.shape[-2] >= end
            )
        ):
            if start == 0 and frozen_cos.shape[-2] == end:
                cos, sin = frozen_cos, frozen_sin
            else:
                cos, sin = frozen_cos[..., start:end, :], frozen_sin[..., start:end, :]
            if cos.dtype != dtype:
                cos, sin = cos.to(dtype), sin.to(dtype)
            return cos, sin
        return _cached_rope_tables(self._cache, end, head_dim, device, dtype,
                                   self.theta, self.rope_scaling, self.rope_scale, self.spatial_shape,
                                   start=start, capacity=capacity)

    def _tables(self, end, head_dim, device, dtype, *, start=0, capacity=None):
        cos, sin = self._tables_4d(end, head_dim, device, dtype, start=start, capacity=capacity)
        return cos.transpose(1, 2), sin.transpose(1, 2)

    _supports_inference_cache = True

    def forward(self, x, *, cache=None, node_id=None):
        if cache is not None:
            if self.spatial_shape != (0, 0) or self.rope_scaling == "yarn":
                raise HNDLError("E_UNSUPPORTED", "incremental RoPE requires a length-independent, one-dimensional frequency schedule")
            axis = 2 if x.ndim == 4 else 1
            state = cache._node(self, node_id, x, "rope", sequence_axis=axis)
            end = state.position + x.shape[axis]
            dh = x.shape[-1] if x.ndim == 4 else x.shape[-1] // self.heads
            if x.ndim == 4:
                cos, sin = self._tables_4d(end, dh, x.device, x.dtype, start=state.position, capacity=cache.max_seq_len)
                result = x * cos + _rotate_half(x) * sin
            else:
                cos, sin = self._tables(end, dh, x.device, x.dtype, start=state.position, capacity=cache.max_seq_len)
                shaped = x.reshape(x.shape[0], x.shape[1], self.heads, dh)
                result = (shaped * cos + _rotate_half(shaped) * sin).reshape(x.shape)
            state.position = end
            return result
        if x.ndim == 4:
            b, h, t, dh = x.shape
            cos, sin = self._tables_4d(t, dh, x.device, x.dtype)
            rotated = x * cos + _rotate_half(x) * sin
            return rotated
        b, t, d = x.shape
        dh = d // self.heads
        cos, sin = self._tables(t, dh, x.device, x.dtype)
        xh = x.view(b, t, self.heads, dh)
        rotated = xh * cos + _rotate_half(xh) * sin
        return rotated.view(b, t, d)

    def extra_repr(self):
        extras = [f"heads={self.heads}", f"theta={self.theta}"]
        if self.rope_scaling != "none":
            extras.append(f"rope_scaling='{self.rope_scaling}'")
        if self.rope_scale != 1.0:
            extras.append(f"rope_scale={self.rope_scale}")
        if self.spatial_shape != (0, 0):
            extras.append(f"spatial_shape={self.spatial_shape}")
        return ", ".join(extras)

