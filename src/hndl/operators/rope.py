"""Standalone rotary position embedding (1D, N-D axial, RoPE-ViT Mixed, and ComRoPE Lie-group)."""

import math
import torch
from torch import nn

from ..errors import HNDLError
from ..kernels._dispatch import dispatch_kernel, has_kernel_dispatch
from ..operator import INTS, PAIR, Arg, Example, operator


def _rotate_half(tensor):
    half = tensor.shape[-1] // 2
    left, right = tensor[..., :half], tensor[..., half:]
    return torch.cat((-right, left), dim=-1)


def _resolve_rotary_dim(head_dim, partial_rotary_factor):
    if partial_rotary_factor == 1.0:
        return head_dim
    return int(head_dim * float(partial_rotary_factor) + 1e-9)


def _apply_rotary_partial(xh, cos, sin, rotary_dim):
    if rotary_dim == xh.shape[-1]:
        return xh * cos + _rotate_half(xh) * sin
    x_rot = xh[..., :rotary_dim]
    x_pass = xh[..., rotary_dim:]
    return torch.cat((x_rot * cos + _rotate_half(x_rot) * sin, x_pass), dim=-1)


def _apply_rope_scaling(base_freq, d_axis, positions, theta, rope_scaling, rope_scale):
    if rope_scaling == "linear":
        return base_freq / float(rope_scale)
    if rope_scaling == "ntk":
        exp = torch.arange(0, d_axis, 2, device=base_freq.device, dtype=base_freq.dtype) / d_axis
        theta_ntk = float(theta) * (float(rope_scale) ** (d_axis / max(d_axis - 2, 1)))
        return float(theta_ntk) ** (-exp)
    if rope_scaling == "yarn":
        wavelength = 2.0 * math.pi / (base_freq + 1e-12)
        low_bound = float(positions) / 32.0
        high_bound = float(positions) / 1.0
        gamma = torch.clamp((high_bound - wavelength) / (high_bound - low_bound + 1e-8), 0.0, 1.0)
        return (1.0 - gamma) * (base_freq / float(rope_scale)) + gamma * base_freq
    if rope_scaling == "llama3":
        wavelength = 2.0 * math.pi / (base_freq + 1e-12)
        low_bound = 8192.0 / 4.0
        high_bound = 8192.0 / 1.0
        gamma = torch.clamp((wavelength - low_bound) / (high_bound - low_bound + 1e-8), 0.0, 1.0)
        smooth = gamma * gamma * (3.0 - 2.0 * gamma)
        return (1.0 - smooth) * base_freq + smooth * (base_freq / float(rope_scale))
    return base_freq


def _static_nd_coords(positions, spatial_shape, grid_shape, device, calc_dtype):
    """Build row-major static coordinates of shape [1, T, N] in calc_dtype."""
    if grid_shape:
        axes = [torch.arange(int(g), device=device, dtype=calc_dtype) for g in grid_shape]
        mesh = torch.meshgrid(*axes, indexing="ij")
        coords = torch.stack([m.reshape(-1) for m in mesh], dim=-1)
        if coords.shape[0] != positions:
            coords = coords[:positions]
        return coords.unsqueeze(0)
    sh = spatial_shape
    if isinstance(sh, int):
        sh = (sh, sh)
    h_grid, w_grid = int(sh[0]), int(sh[1])
    if h_grid > 0 and w_grid > 0:
        token_indices = torch.arange(positions, device=device, dtype=calc_dtype)
        rows = token_indices // w_grid
        cols = token_indices % w_grid
        return torch.stack((rows, cols), dim=-1).unsqueeze(0)
    return torch.arange(positions, device=device, dtype=calc_dtype).view(1, positions, 1)


def compute_rope_tables(
    positions,
    head_dim,
    device,
    dtype,
    theta=10000.0,
    rope_scaling="none",
    rope_scale=1.0,
    spatial_shape=(0, 0),
    grid_shape=(),
    axes_dims=(),
):
    """Compute cos and sin rotary tables with optional scaling, 2D/N-D axial grid, and per-axis dim splits."""
    calc_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    gs = tuple(int(g) for g in grid_shape) if grid_shape else ()
    ad = tuple(int(d) for d in axes_dims) if axes_dims else ()
    if ad:
        if any(d < 2 or d % 2 != 0 for d in ad):
            raise HNDLError("E_ARGUMENT", f"rope axes_dims entries must be positive even integers, got {ad}")
        if sum(ad) != head_dim:
            raise HNDLError("E_CONSTRAINT", f"rope sum(axes_dims)={sum(ad)} must equal rotary_dim={head_dim}")
        coords = _static_nd_coords(positions, spatial_shape, gs, device, calc_dtype)[0]
        if coords.shape[-1] != len(ad):
            raise HNDLError(
                "E_CONSTRAINT",
                f"rope axes_dims={ad} has {len(ad)} axes, but coordinates have {coords.shape[-1]} axes",
            )
        angle_parts = []
        for axis_idx, d_axis in enumerate(ad):
            exp = torch.arange(0, d_axis, 2, device=device, dtype=calc_dtype) / d_axis
            base_freq = _apply_rope_scaling(
                float(theta) ** (-exp), d_axis, positions, theta, rope_scaling, rope_scale
            )
            angle_parts.append(coords[:, axis_idx : axis_idx + 1] * base_freq[None, :])
        angles_nd = torch.cat(angle_parts, dim=-1)
        cos_half = angles_nd.cos().to(dtype)
        sin_half = angles_nd.sin().to(dtype)
        return (
            torch.cat((cos_half, cos_half), dim=-1)[None, None, :, :],
            torch.cat((sin_half, sin_half), dim=-1)[None, None, :, :],
        )

    if gs:
        n_axes = len(gs)
        if head_dim % (2 * n_axes) != 0:
            raise HNDLError(
                "E_CONSTRAINT",
                f"{n_axes}D axial RoPE requires head_dim divisible by {2 * n_axes}, got {head_dim}",
            )
        d_axis = head_dim // n_axes
        exp = torch.arange(0, d_axis, 2, device=device, dtype=calc_dtype) / d_axis
        base_freq = _apply_rope_scaling(
            float(theta) ** (-exp), d_axis, positions, theta, rope_scaling, rope_scale
        )
        coords = _static_nd_coords(positions, (0, 0), gs, device, calc_dtype)[0]
        angles_nd = (coords.unsqueeze(-1) * base_freq.view(1, 1, -1)).reshape(positions, head_dim // 2)
        cos_half = angles_nd.cos().to(dtype)
        sin_half = angles_nd.sin().to(dtype)
        return (
            torch.cat((cos_half, cos_half), dim=-1)[None, None, :, :],
            torch.cat((sin_half, sin_half), dim=-1)[None, None, :, :],
        )

    sh = spatial_shape
    if isinstance(sh, int):
        sh = (sh, sh)
    h_grid, w_grid = int(sh[0]), int(sh[1])

    if h_grid > 0 and w_grid > 0:
        if head_dim % 4 != 0:
            raise HNDLError("E_CONSTRAINT", f"2D axial RoPE requires head_dim divisible by 4, got {head_dim}")
        d_axis = head_dim // 2
        exp = torch.arange(0, d_axis, 2, device=device, dtype=calc_dtype) / d_axis
        base_freq = _apply_rope_scaling(
            float(theta) ** (-exp), d_axis, positions, theta, rope_scaling, rope_scale
        )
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
    base_freq = _apply_rope_scaling(
        float(theta) ** (-exponent), head_dim, positions, theta, rope_scaling, rope_scale
    )
    angles = torch.arange(positions, device=device, dtype=calc_dtype)[:, None] * base_freq[None, :]
    cos_half = angles.cos().to(dtype)
    sin_half = angles.sin().to(dtype)
    return (
        torch.cat((cos_half, cos_half), dim=-1)[None, None, :, :],
        torch.cat((sin_half, sin_half), dim=-1)[None, None, :, :],
    )


def compute_rope_tables_from_coords(
    coords,
    head_dim,
    dtype,
    theta=10000.0,
    rope_scaling="none",
    rope_scale=1.0,
    axes_dims=(),
):
    """Compute [B, T, head_dim] cos and sin tables for arbitrary N-D coords [B, T, N]."""
    calc_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    b, positions, n_axes = coords.shape
    ad = tuple(int(d) for d in axes_dims) if axes_dims else ()
    if ad:
        if any(d < 2 or d % 2 != 0 for d in ad):
            raise HNDLError("E_ARGUMENT", f"rope axes_dims entries must be positive even integers, got {ad}")
        if len(ad) != n_axes:
            raise HNDLError(
                "E_CONSTRAINT",
                f"rope axes_dims={ad} has {len(ad)} axes, but coords have {n_axes} axes",
            )
        if sum(ad) != head_dim:
            raise HNDLError("E_CONSTRAINT", f"rope sum(axes_dims)={sum(ad)} must equal rotary_dim={head_dim}")
        c = coords.to(calc_dtype)
        angle_parts = []
        for axis_idx, d_axis in enumerate(ad):
            exp = torch.arange(0, d_axis, 2, device=coords.device, dtype=calc_dtype) / d_axis
            base_freq = _apply_rope_scaling(
                float(theta) ** (-exp), d_axis, positions, theta, rope_scaling, rope_scale
            )
            angle_parts.append(c[..., axis_idx : axis_idx + 1] * base_freq.view(1, 1, -1))
        angles = torch.cat(angle_parts, dim=-1)
        cos_half = angles.cos().to(dtype)
        sin_half = angles.sin().to(dtype)
        return (
            torch.cat((cos_half, cos_half), dim=-1),
            torch.cat((sin_half, sin_half), dim=-1),
        )
    if head_dim % (2 * n_axes) != 0:
        raise HNDLError(
            "E_CONSTRAINT",
            f"{n_axes}D axial RoPE requires head_dim divisible by {2 * n_axes}, got {head_dim}",
        )
    d_axis = head_dim // n_axes
    exp = torch.arange(0, d_axis, 2, device=coords.device, dtype=calc_dtype) / d_axis
    base_freq = _apply_rope_scaling(
        float(theta) ** (-exp), d_axis, positions, theta, rope_scaling, rope_scale
    )
    c = coords.to(calc_dtype)
    angles = (c.unsqueeze(-1) * base_freq.view(1, 1, 1, -1)).reshape(b, positions, head_dim // 2)
    cos_half = angles.cos().to(dtype)
    sin_half = angles.sin().to(dtype)
    return (
        torch.cat((cos_half, cos_half), dim=-1),
        torch.cat((sin_half, sin_half), dim=-1),
    )


def _cached_rope_tables(
    cache,
    end,
    head_dim,
    device,
    dtype,
    theta,
    scaling,
    scale,
    spatial_shape,
    *,
    grid_shape=(),
    axes_dims=(),
    start=0,
    capacity=None,
):
    """Return rotary rows [start:end], retaining one table per frequency configuration."""
    if torch.compiler.is_compiling():
        cos, sin = compute_rope_tables(
            end, head_dim, device, dtype, theta, scaling, scale, spatial_shape,
            grid_shape=grid_shape, axes_dims=axes_dims,
        )
        if start > 0:
            return cos[..., start:end, :], sin[..., start:end, :]
        return cos, sin

    key = (head_dim, device, dtype, theta, scaling, scale, spatial_shape, grid_shape, axes_dims)
    tables = cache.get(key)
    length = tables[0].shape[-2] if tables is not None else -1
    if length < end or (scaling == "yarn" and length != end) or (grid_shape and length != end):
        # YaRN's frequencies depend on end; grid_shape has fixed prod(grid_shape) positions.
        length = end if capacity is None or scaling == "yarn" or grid_shape else min(capacity, max(16, 2 * end))
        # Table storage outlives the caller's inference context. Later
        # training forwards must be able to save these constants for backward.
        with torch.inference_mode(False), torch.no_grad():
            tables = compute_rope_tables(
                length, head_dim, device, dtype, theta, scaling, scale, spatial_shape,
                grid_shape=grid_shape, axes_dims=axes_dims,
            )
        cache[key] = tables
    if start == 0 and length == end:
        return tables
    cos, sin = tables
    return cos[..., start:end, :], sin[..., start:end, :]


def _validate(args):
    sp = args.get("spatial_shape", (0, 0))
    if isinstance(sp, int):
        sp = (sp, sp)
    sh, sw = int(sp[0]), int(sp[1])
    has_spatial = sh > 0 or sw > 0
    if has_spatial and (sh <= 0 or sw <= 0):
        raise HNDLError("E_ARGUMENT", "spatial_shape must have positive height and width")

    grid_shape = tuple(args.get("grid_shape", ()))
    if has_spatial and grid_shape:
        raise HNDLError(
            "E_ARGUMENT",
            "rope cannot combine spatial_shape and grid_shape; use grid_shape for general N-D grids",
        )

    mode = str(args.get("mode", "axial"))
    block_size = int(args.get("block_size", 2))
    if mode in ("commuting_ap", "commuting_ld"):
        if block_size < 2 or block_size % 2 != 0:
            raise HNDLError("E_ARGUMENT", f"rope block_size must be an even integer >= 2, got {block_size}")
    elif block_size != 2:
        raise HNDLError("E_ARGUMENT", "rope block_size applies only to mode='commuting_ap' or 'commuting_ld'")

    if mode != "axial" and (args.get("rope_scaling", "none") != "none" or float(args.get("rope_scale", 1.0)) != 1.0):
        raise HNDLError("E_ARGUMENT", "rope_scaling and rope_scale apply only to mode='axial'")

    axes_dims = tuple(args.get("axes_dims", ()))
    if axes_dims:
        if mode != "axial":
            raise HNDLError("E_ARGUMENT", "rope axes_dims applies only to mode='axial'")
        if any(d < 2 or d % 2 != 0 for d in axes_dims):
            raise HNDLError(
                "E_ARGUMENT",
                f"rope axes_dims entries must be positive even integers, got {axes_dims}",
            )


def _relation(s):
    shape = s.shape("x") or s.shape("out")
    heads = s.args.get("heads", 1)
    sp = s.args.get("spatial_shape", (0, 0))
    if isinstance(sp, int):
        sp = (sp, sp)
    sh, sw = int(sp[0]), int(sp[1])
    has_spatial = sh > 0 or sw > 0
    grid_shape = tuple(s.args.get("grid_shape", ()))
    has_grid = len(grid_shape) > 0
    has_coords = "coords" in s.inputs
    mode = str(s.args.get("mode", "axial"))
    block_size = int(s.args.get("block_size", 2))
    axes_dims = tuple(s.args.get("axes_dims", ()))
    partial_rotary_factor = float(s.args.get("partial_rotary_factor", 1.0))
    skip_prefix = int(s.args.get("skip_prefix", 0))

    if has_spatial and (sh <= 0 or sw <= 0):
        s.error("E_ARGUMENT", "spatial_shape must have positive height and width")
    if has_spatial and has_grid:
        s.error("E_ARGUMENT", "rope cannot combine spatial_shape and grid_shape; use grid_shape for general N-D grids")
    if has_coords and (has_spatial or has_grid):
        s.error("E_ARGUMENT", "rope cannot combine dynamic coords input with static spatial_shape or grid_shape")
    if axes_dims and mode != "axial":
        s.error("E_ARGUMENT", "rope axes_dims applies only to mode='axial'")
    if axes_dims and any(d < 2 or d % 2 != 0 for d in axes_dims):
        s.error("E_ARGUMENT", f"rope axes_dims entries must be positive even integers, got {axes_dims}")

    if shape is not None and len(shape) not in (3, 4):
        s.error(
            "E_CONSTRAINT",
            f"rope requires rank-3 [B, T, D] or rank-4 [B, H, T, D_h] tensor, got rank {len(shape)}",
        )

    if has_coords:
        if s.dtype("coords") == "bool":
            s.error("E_DTYPE", "rope coords must be a floating-point or integer tensor, not bool")
        s.rank("coords", 3)

    t = None
    head_dim = None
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
            t = shape[2]
            head_dim = shape[3]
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
            t = shape[1]
            if shape[2] is not None:
                d = shape[2]
                if d % heads != 0:
                    s.error("E_CONSTRAINT", f"rope heads={heads} must divide width D={d}")
                head_dim = d // heads

    if t is not None and skip_prefix > 0 and t <= skip_prefix:
        s.error(
            "E_CONSTRAINT",
            f"rope skip_prefix={skip_prefix} must be smaller than sequence length {t}",
        )
    rot_t = None if t is None else (t - skip_prefix)

    n_axes = None
    if has_coords:
        c_shape = s.shape("coords")
        if c_shape is not None:
            if t is None and c_shape[1] is not None:
                t = c_shape[1] + skip_prefix
                rot_t = c_shape[1]
                seq_axis = 2 if (shape is not None and len(shape) == 4) else 1
                s.axis("x", seq_axis, t)
                s.axis("out", seq_axis, t)
            elif rot_t is not None:
                s.axis("coords", 1, rot_t)
            n_axes = c_shape[2]
    elif has_grid:
        n_axes = len(grid_shape)
        grid_tokens = math.prod(grid_shape)
        expected_t = grid_tokens + skip_prefix
        if t is not None and t != expected_t:
            s.error(
                "E_CONSTRAINT",
                f"rope grid_shape={grid_shape} (skip_prefix={skip_prefix}) expects {expected_t} tokens, "
                f"but sequence length is {t}",
            )
        elif t is None and shape is not None:
            seq_axis = 2 if len(shape) == 4 else 1
            s.axis("x", seq_axis, expected_t)
            s.axis("out", seq_axis, expected_t)
    elif has_spatial:
        n_axes = 2
        expected_t = sh * sw + skip_prefix
        if t is not None and t != expected_t:
            s.error(
                "E_CONSTRAINT",
                f"rope spatial_shape={sp} (skip_prefix={skip_prefix}) covers {expected_t} tokens, "
                f"but sequence length is {t}",
            )
    else:
        n_axes = 1

    if axes_dims and n_axes is not None and len(axes_dims) != n_axes:
        s.error(
            "E_CONSTRAINT",
            f"rope axes_dims={axes_dims} has {len(axes_dims)} entries, expected {n_axes} for {n_axes}D coordinates",
        )

    if head_dim is not None:
        if head_dim % 2 != 0:
            s.error("E_CONSTRAINT", f"rope head_dim={head_dim} must be even")
        rotary_dim = _resolve_rotary_dim(head_dim, partial_rotary_factor)
        if rotary_dim < 2 or rotary_dim % 2 != 0:
            s.error(
                "E_CONSTRAINT",
                f"rope rotary_dim={rotary_dim} (from head_dim={head_dim}, "
                f"partial_rotary_factor={partial_rotary_factor}) must be an even integer >= 2",
            )
        if mode == "axial":
            if axes_dims:
                if sum(axes_dims) != rotary_dim:
                    s.error(
                        "E_CONSTRAINT",
                        f"rope sum(axes_dims)={sum(axes_dims)} must equal rotary_dim={rotary_dim}",
                    )
            elif has_spatial and rotary_dim % 4 != 0:
                s.error("E_CONSTRAINT", f"rope 2D axial requires rotary_dim divisible by 4 (got {rotary_dim})")
            elif not has_spatial and n_axes is not None and n_axes > 1 and rotary_dim % (2 * n_axes) != 0:
                s.error(
                    "E_CONSTRAINT",
                    f"rope {n_axes}D axial requires rotary_dim divisible by {2 * n_axes} (got {rotary_dim})",
                )
        elif mode in ("commuting_ap", "commuting_ld"):
            if rotary_dim % block_size != 0:
                s.error(
                    "E_CONSTRAINT",
                    f"rope {mode} requires rotary_dim={rotary_dim} divisible by block_size={block_size}",
                )
            if mode == "commuting_ap" and n_axes is not None and (rotary_dim // block_size) < n_axes:
                s.error(
                    "E_CONSTRAINT",
                    f"rope commuting_ap requires rotary_dim // block_size ({rotary_dim // block_size}) >= coord_dim ({n_axes})",
                )


def _reference(module):
    """Independent reference implementation for all 4 RoPE modes.

    For commuting_ap and commuting_ld, constructs the full block-diagonal
    rotary_dim x rotary_dim skew-symmetric generators A_i explicitly and computes
    R(x) = matrix_exp(sum_i x_i A_i) over the full rotary_dim x rotary_dim matrix.
    """
    heads = module.heads
    theta = module.theta
    rope_scaling = getattr(module, "rope_scaling", "none")
    rope_scale = getattr(module, "rope_scale", 1.0)
    spatial_shape = getattr(module, "spatial_shape", (0, 0))
    grid_shape = getattr(module, "grid_shape", ())
    mode = getattr(module, "mode", "axial")
    axes_dims = getattr(module, "axes_dims", ())
    partial_rotary_factor = getattr(module, "partial_rotary_factor", 1.0)
    skip_prefix = getattr(module, "skip_prefix", 0)

    def _run_body(x, coords):
        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        if mode == "axial":
            if coords is not None:
                if x.ndim == 4:
                    b, h, t, dh = x.shape
                    rdim = _resolve_rotary_dim(dh, partial_rotary_factor)
                    cos, sin = compute_rope_tables_from_coords(
                        coords, rdim, x.dtype, theta=theta, rope_scaling=rope_scaling,
                        rope_scale=rope_scale, axes_dims=axes_dims,
                    )
                    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
                    return _apply_rotary_partial(x, cos, sin, rdim)
                b, t, d = x.shape
                dh = d // heads
                rdim = _resolve_rotary_dim(dh, partial_rotary_factor)
                cos, sin = compute_rope_tables_from_coords(
                    coords, rdim, x.dtype, theta=theta, rope_scaling=rope_scaling,
                    rope_scale=rope_scale, axes_dims=axes_dims,
                )
                xh = x.view(b, t, heads, dh)
                cos, sin = cos.unsqueeze(2), sin.unsqueeze(2)
                return _apply_rotary_partial(xh, cos, sin, rdim).view(b, t, d)
            if x.ndim == 4:
                b, h, t, dh = x.shape
                rdim = _resolve_rotary_dim(dh, partial_rotary_factor)
                cos, sin = compute_rope_tables(
                    t, rdim, x.device, x.dtype,
                    theta=theta, rope_scaling=rope_scaling, rope_scale=rope_scale,
                    spatial_shape=spatial_shape, grid_shape=grid_shape, axes_dims=axes_dims,
                )
                return _apply_rotary_partial(x, cos, sin, rdim)
            b, t, d = x.shape
            dh = d // heads
            rdim = _resolve_rotary_dim(dh, partial_rotary_factor)
            cos, sin = compute_rope_tables(
                t, rdim, x.device, x.dtype,
                theta=theta, rope_scaling=rope_scaling, rope_scale=rope_scale,
                spatial_shape=spatial_shape, grid_shape=grid_shape, axes_dims=axes_dims,
            )
            xh = x.view(b, t, heads, dh)
            cos = cos.transpose(1, 2)
            sin = sin.transpose(1, 2)
            return _apply_rotary_partial(xh, cos, sin, rdim).view(b, t, d)

        t = x.shape[2] if x.ndim == 4 else x.shape[1]
        dh = x.shape[3] if x.ndim == 4 else (x.shape[2] // heads)
        rdim = _resolve_rotary_dim(dh, partial_rotary_factor)
        c = (
            coords.to(calc_dtype)
            if coords is not None
            else _static_nd_coords(t, spatial_shape, grid_shape, x.device, calc_dtype)
        )  # [B_c, T, N]

        if mode == "mixed":
            freqs = module.freqs.to(calc_dtype)  # [H_p, K, N]
            angles = torch.einsum("btn,hkn->bhtk", c, freqs)
            cos_h = angles.cos().to(x.dtype)
            sin_h = angles.sin().to(x.dtype)
            cos = torch.cat((cos_h, cos_h), dim=-1)
            sin = torch.cat((sin_h, sin_h), dim=-1)
            if x.ndim == 4:
                return _apply_rotary_partial(x, cos, sin, rdim)
            b, _, d = x.shape
            xh = x.view(b, t, heads, dh)
            return _apply_rotary_partial(xh, cos.transpose(1, 2), sin.transpose(1, 2), rdim).view(b, t, d)

        # Commuting Lie-group reference via full rotary_dim x rotary_dim generator sum
        b_c, _, n_axes = c.shape
        skew_all = module.skew_bases.to(calc_dtype)
        skew_all = skew_all - skew_all.transpose(-1, -2)  # [H_p, m, b, b]
        h_p, m, blk, _ = skew_all.shape
        generators = torch.zeros((h_p, n_axes, rdim, rdim), device=x.device, dtype=calc_dtype)
        if mode == "commuting_ap":
            for j in range(m):
                i = j % n_axes
                s_idx = j * blk
                generators[:, i, s_idx : s_idx + blk, s_idx : s_idx + blk] = skew_all[:, j]
        else:
            scales = module.axis_scales.to(calc_dtype)  # [H_p, m, N]
            for j in range(m):
                s_idx = j * blk
                for i in range(n_axes):
                    generators[:, i, s_idx : s_idx + blk, s_idx : s_idx + blk] = (
                        scales[:, j, i : i + 1, None] * skew_all[:, j]
                    )
        mat = torch.einsum("btn,hnij->bhtij", c, generators).contiguous()
        rot = torch.matrix_exp(mat).to(x.dtype)
        if x.ndim == 4:
            if rdim == dh:
                return torch.matmul(rot, x.unsqueeze(-1)).squeeze(-1)
            x_rot = torch.matmul(rot, x[..., :rdim].unsqueeze(-1)).squeeze(-1)
            return torch.cat((x_rot, x[..., rdim:]), dim=-1)
        b, _, d = x.shape
        xh = x.view(b, t, heads, dh).transpose(1, 2)  # [B, H, T, dh]
        if rdim == dh:
            out = torch.matmul(rot, xh.unsqueeze(-1)).squeeze(-1)
        else:
            x_rot = torch.matmul(rot, xh[..., :rdim].unsqueeze(-1)).squeeze(-1)
            out = torch.cat((x_rot, xh[..., rdim:]), dim=-1)
        return out.transpose(1, 2).reshape(b, t, d)

    def run(x, coords=None):
        if skip_prefix > 0:
            seq_axis = 2 if x.ndim == 4 else 1
            x_prefix = x.narrow(seq_axis, 0, skip_prefix)
            x_body = x.narrow(seq_axis, skip_prefix, x.shape[seq_axis] - skip_prefix)
            return torch.cat((x_prefix, _run_body(x_body, coords)), dim=seq_axis)
        return _run_body(x, coords)

    return run


@operator(
    "rope",
    param_roles={
        "freqs": "operator_state",
        "skew_bases": "operator_state",
        "axis_scales": "operator_state",
    },
    summary="Standalone rotary position embedding supporting 1D, N-D axial, RoPE-ViT Mixed, and ComRoPE Lie-group modes.",
    shape="x[B, ...], coords?:any -> out[B, ...]",
    relation=_relation,
    validate=_validate,
    shape_text="D % heads == 0 and head_dim even; optional coords[B, T, N] float/int; out matches x",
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
        "grid_shape": Arg(
            INTS,
            (),
            min=1,
            positional=False,
            since="0.20.0",
            help="N-D static coordinate grid shape (e.g. (F, H, W) for 3D video/M-RoPE), row-major with prod(grid_shape) == T.",
        ),
        "mode": Arg(
            str,
            "axial",
            choices=("axial", "mixed", "commuting_ap", "commuting_ld"),
            positional=False,
            since="0.20.0",
            help="Rotary parameterization: 'axial' (N-D axial), 'mixed' (RoPE-ViT Mixed), "
                 "'commuting_ap' (ComRoPE-AP), or 'commuting_ld' (ComRoPE-LD).",
        ),
        "block_size": Arg(
            int,
            2,
            min=2,
            positional=False,
            since="0.20.0",
            help="Even skew-symmetric block dimension b for commuting_ap/commuting_ld Lie-group RoPE (must divide rotary_dim).",
        ),
        "axes_dims": Arg(
            INTS,
            (),
            min=2,
            positional=False,
            since="0.21.0",
            help="Non-uniform per-axis even rotary dimension splits for N-D axial RoPE "
                 "(e.g. (16, 56, 56) or (32, 32, 32, 32) for FLUX.1/2, Wan2.1, HunyuanVideo); sum must equal rotary_dim.",
        ),
        "partial_rotary_factor": Arg(
            float,
            1.0,
            min=0.0,
            exclusive_min=True,
            max=1.0,
            positional=False,
            since="0.21.0",
            help="Fraction of head_dim to rotate (e.g. 0.25 for Qwen3-Next/3.5); trailing dims pass through unchanged.",
        ),
        "skip_prefix": Arg(
            int,
            0,
            min=0,
            positional=False,
            since="0.21.0",
            help="Number of leading prefix tokens (e.g. [CLS] + register tokens in DINOv3) left unrotated; "
                 "grid_shape, spatial_shape, or coords cover the remaining T - skip_prefix tokens.",
        ),
    },
    examples=[
        Example(
            "linear(64)\nrope(4)\nlinear()",
            ("B", 16, 32),
            ("B", 16, 10),
            "Rotates 4 heads of dimension 16 along the length axis.",
        ),
        Example(
            "rope(2, grid_shape=(2, 2, 2))",
            ("B", 8, 24),
            ("B", 8, 24),
            "3D axial N-D RoPE (M-RoPE / video grid) splitting 12-dim heads across (F, H, W).",
        ),
        Example(
            "rope(2, spatial_shape=(2, 4), skip_prefix=3)",
            ("B", 11, 16),
            ("B", 11, 16),
            "DINOv3-style 2D axial RoPE keeping 3 prefix tokens ([CLS] + registers) unrotated.",
        ),
        Example(
            "rope(2, grid_shape=(2, 2, 2), axes_dims=(2, 6, 4))",
            ("B", 8, 24),
            ("B", 8, 24),
            "Non-uniform per-axis rotary split (FLUX/Wan2.1 style) across 3 axes summing to head_dim=12.",
        ),
        Example(
            "rope(2, partial_rotary_factor=0.5)",
            ("B", 8, 16),
            ("B", 8, 16),
            "Partial RoPE rotating the first half of each 8-dim head while passing trailing dims unchanged.",
        ),
        Example(
            'coords = linear(x, 3)\nrope(x, 2, coords=coords, mode="commuting_ap", block_size=4)',
            ("B", 6, 24),
            ("B", 6, 24),
            "ComRoPE-AP trainable commuting 4x4 Lie-group rotation driven by dynamic 3D coordinates.",
        ),
        Example(
            'rope(2, grid_shape=(2, 4), mode="commuting_ld", block_size=2)',
            ("B", 8, 16),
            ("B", 8, 16),
            "ComRoPE-LD linearly-dependent commuting Lie-group rotation over a 2D grid.",
        ),
        Example(
            'rope(2, grid_shape=(2, 4), mode="mixed")',
            ("B", 8, 16),
            ("B", 8, 16),
            "RoPE-ViT Mixed with learnable per-head 2D frequency vectors.",
        ),
    ],
    reference=_reference,
    category="sequence",
)
class RoPE(nn.Module):
    """Standalone rotary position embedding (RoPE) for ``[B, T, D]`` or
    ``[B, H, T, D_h]`` sequences, supporting 1D, N-D static ``grid_shape``,
    dynamic N-D ``coords[B, T, N]``, and four rotary parameterizations:

    - ``mode="axial"`` (default): fixed 1D/2D/N-D axial rotary embeddings
      splitting feature pairs evenly across the ``N`` coordinate axes (exact
      generalization to 3D M-RoPE / Wan2.1 / arbitrary N-D).
    - ``mode="mixed"`` (RoPE-ViT Mixed, arXiv:2403.13298): learnable per-head
      N-D frequency vectors ``freqs[H, D_h // 2, N]`` computing angle
      ``sum_i x_i * theta_{h, k, i}`` for each 2D rotation plane.
    - ``mode="commuting_ap"`` (ComRoPE-AP, arXiv:2506.03737): trainable
      commuting block-diagonal skew-symmetric Lie-algebra generators
      ``R(x) = exp(sum_i x_i A_i)`` with ``B_{ij} = P_j - P_j^T`` for
      ``j == i (mod N)`` and ``0`` otherwise, using ``b x b`` blocks
      (``block_size`` even, dividing ``head_dim``).
    - ``mode="commuting_ld"`` (ComRoPE-LD, arXiv:2506.03737): trainable
      linearly-dependent commuting generators ``B_{ij} = theta_{ij} (P_j - P_j^T)``
      with shared skew base per block so ``[A_i, A_k] = 0`` and exact relative
      invariance ``R(x)^T R(y) = R(y - x)`` hold identically.

    Matrix exponentials for commuting modes execute in float32 (float64 for
    float64 inputs) and cast back to the compute dtype.
    """

    def __init__(
        self,
        heads=1,
        theta=10000.0,
        rope_scaling="none",
        rope_scale=1.0,
        spatial_shape=(0, 0),
        grid_shape=(),
        mode="axial",
        block_size=2,
        axes_dims=(),
        partial_rotary_factor=1.0,
        skip_prefix=0,
        *,
        input_shapes=None,
    ):
        super().__init__()
        self.heads = int(heads)
        self.theta = float(theta)
        self.rope_scaling = str(rope_scaling)
        self.rope_scale = float(rope_scale)
        sh = spatial_shape
        if isinstance(sh, int):
            sh = (sh, sh)
        self.spatial_shape = (int(sh[0]), int(sh[1]))
        self.grid_shape = tuple(int(g) for g in grid_shape) if grid_shape else ()
        self.mode = str(mode)
        self.block_size = int(block_size)
        self.axes_dims = tuple(int(d) for d in axes_dims) if axes_dims else ()
        self.partial_rotary_factor = float(partial_rotary_factor)
        self.skip_prefix = int(skip_prefix)
        self._has_coords = input_shapes is not None and "coords" in input_shapes
        self._cache = {}

        if self.mode != "axial":
            if input_shapes is None or "x" not in input_shapes:
                raise HNDLError(
                    "E_ARGUMENT",
                    f"rope mode={self.mode!r} requires input_shapes to size learnable parameters",
                )
            x_shape = input_shapes["x"]
            self.head_dim = int(x_shape[3]) if len(x_shape) == 4 else (int(x_shape[2]) // self.heads)
            self.rotary_dim = _resolve_rotary_dim(self.head_dim, self.partial_rotary_factor)
            if "coords" in input_shapes:
                self.coord_dim = int(input_shapes["coords"][2])
            elif self.grid_shape:
                self.coord_dim = len(self.grid_shape)
            elif self.spatial_shape != (0, 0):
                self.coord_dim = 2
            else:
                self.coord_dim = 1

            default_dtype = torch.get_default_dtype()
            if self.mode == "mixed":
                num_pairs = self.rotary_dim // 2
                mag = float(self.theta) ** (-torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim)
                if self.coord_dim == 1:
                    init_freqs = mag.view(1, num_pairs, 1).repeat(self.heads, 1, 1)
                else:
                    dirs = torch.randn(self.heads, num_pairs, self.coord_dim, dtype=torch.float32)
                    dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    init_freqs = dirs * mag.view(1, num_pairs, 1)
                self.freqs = nn.Parameter(init_freqs.to(default_dtype))
            else:
                blk = self.block_size
                if blk < 2 or blk % 2 != 0 or self.rotary_dim % blk != 0:
                    raise HNDLError(
                        "E_CONSTRAINT",
                        f"rope {self.mode} requires even block_size={blk} dividing rotary_dim={self.rotary_dim}",
                    )
                num_blocks = self.rotary_dim // blk
                self._num_blocks = num_blocks
                if self.mode == "commuting_ap":
                    if num_blocks < self.coord_dim:
                        raise HNDLError(
                            "E_CONSTRAINT",
                            f"rope commuting_ap requires rotary_dim // block_size ({num_blocks}) >= coord_dim ({self.coord_dim})",
                        )
                    base = torch.zeros((num_blocks, blk, blk), dtype=torch.float32)
                    freq_list = []
                    for j in range(num_blocks):
                        axis_i = j % self.coord_dim
                        local_k = j // self.coord_dim
                        axis_blocks = (num_blocks - 1 - axis_i) // self.coord_dim + 1
                        f_j = float(self.theta) ** (-local_k / max(axis_blocks, 1))
                        freq_list.append(f_j)
                        for p in range(blk // 2):
                            base[j, 2 * p, 2 * p + 1] = 0.5 * f_j
                            base[j, 2 * p + 1, 2 * p] = -0.5 * f_j
                    init_p = base.unsqueeze(0).repeat(self.heads, 1, 1, 1)
                    if blk > 2:
                        freq_t = torch.tensor(freq_list, device=base.device, dtype=torch.float32).view(1, num_blocks, 1, 1)
                        init_p = init_p + 0.05 * torch.randn(self.heads, num_blocks, blk, blk, dtype=torch.float32) * freq_t
                    self.skew_bases = nn.Parameter(init_p.to(default_dtype))
                else:
                    base = torch.zeros((num_blocks, blk, blk), dtype=torch.float32)
                    for p in range(blk // 2):
                        base[:, 2 * p, 2 * p + 1] = 0.5
                        base[:, 2 * p + 1, 2 * p] = -0.5
                    init_p = base.unsqueeze(0).repeat(self.heads, 1, 1, 1)
                    if blk > 2:
                        init_p = init_p + 0.05 * torch.randn(self.heads, num_blocks, blk, blk, dtype=torch.float32)
                    self.skew_bases = nn.Parameter(init_p.to(default_dtype))

                    mag = float(self.theta) ** (-torch.arange(num_blocks, dtype=torch.float32) / max(num_blocks, 1))
                    if self.coord_dim == 1:
                        init_scales = mag.view(1, num_blocks, 1).repeat(self.heads, 1, 1)
                    else:
                        dirs = torch.randn(self.heads, num_blocks, self.coord_dim, dtype=torch.float32)
                        dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                        init_scales = dirs * mag.view(1, num_blocks, 1)
                    self.axis_scales = nn.Parameter(init_scales.to(default_dtype))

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
                if (self.rope_scaling == "yarn" or self.grid_shape)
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
        return _cached_rope_tables(
            self._cache,
            end,
            head_dim,
            device,
            dtype,
            self.theta,
            self.rope_scaling,
            self.rope_scale,
            self.spatial_shape,
            grid_shape=self.grid_shape,
            axes_dims=self.axes_dims,
            start=start,
            capacity=capacity,
        )

    def _tables(self, end, head_dim, device, dtype, *, start=0, capacity=None):
        cos, sin = self._tables_4d(end, head_dim, device, dtype, start=start, capacity=capacity)
        return cos.transpose(1, 2), sin.transpose(1, 2)

    def _static_coords(self, positions, device, calc_dtype):
        frozen = self._buffers.get("_frozen_rope_coords")
        if frozen is not None and frozen.device == device and frozen.shape[1] == positions:
            return frozen if frozen.dtype == calc_dtype else frozen.to(calc_dtype)
        if torch.compiler.is_compiling():
            return _static_nd_coords(positions, self.spatial_shape, self.grid_shape, device, calc_dtype)
        key = ("coords", positions, self.spatial_shape, self.grid_shape, device, calc_dtype)
        cached = self._cache.get(key)
        if cached is None:
            with torch.inference_mode(False), torch.no_grad():
                cached = _static_nd_coords(positions, self.spatial_shape, self.grid_shape, device, calc_dtype)
            self._cache[key] = cached
        return cached

    def _commuting_matrices(self, coords_calc):
        """Return block-diagonal orthogonal rotation matrices R(x) of shape [B_c, H, T, m, b, b]."""
        skew = self.skew_bases.to(coords_calc.dtype)
        skew = skew - skew.transpose(-1, -2)  # [H, m, b, b], exact skew-symmetric
        if self.mode == "commuting_ap":
            n_axes = coords_calc.shape[-1]
            num_blocks = skew.shape[1]
            axis_idx = torch.arange(num_blocks, device=coords_calc.device) % n_axes
            coords_sel = coords_calc.index_select(-1, axis_idx)  # [B_c, T, m]
            mat = coords_sel[:, None, :, :, None, None] * skew[None, :, None, :, :, :]
        else:
            scales = self.axis_scales.to(coords_calc.dtype)  # [H, m, N]
            alpha = torch.matmul(coords_calc.unsqueeze(1), scales.transpose(-1, -2))  # [B_c, H, T, m]
            mat = alpha[:, :, :, :, None, None] * skew[None, :, None, :, :, :]
        return torch.matrix_exp(mat.contiguous())

    _supports_inference_cache = True

    def _forward_body(self, x, coords=None):
        if self.mode == "axial":
            if coords is not None:
                if has_kernel_dispatch("rope", self):
                    dispatched, out = dispatch_kernel(
                        "rope",
                        self,
                        tensors=(x,),
                        kwargs={
                            "mode": self.mode,
                            "coords": coords,
                            "partial_rotary_factor": self.partial_rotary_factor,
                            "skip_prefix": self.skip_prefix,
                            "heads": x.shape[1] if x.ndim == 4 else self.heads,
                            "cache": None,
                        },
                    )
                    if dispatched:
                        return out
                if x.ndim == 4:
                    b, h, t, dh = x.shape
                    if b == 0 or t == 0:
                        return x.clone()
                    rdim = _resolve_rotary_dim(dh, self.partial_rotary_factor)
                    cos, sin = compute_rope_tables_from_coords(
                        coords, rdim, x.dtype,
                        theta=self.theta, rope_scaling=self.rope_scaling,
                        rope_scale=self.rope_scale, axes_dims=self.axes_dims,
                    )
                    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
                    return _apply_rotary_partial(x, cos, sin, rdim)
                b, t, d = x.shape
                if b == 0 or t == 0:
                    return x.clone()
                dh = d // self.heads
                rdim = _resolve_rotary_dim(dh, self.partial_rotary_factor)
                cos, sin = compute_rope_tables_from_coords(
                    coords, rdim, x.dtype,
                    theta=self.theta, rope_scaling=self.rope_scaling,
                    rope_scale=self.rope_scale, axes_dims=self.axes_dims,
                )
                xh = x.view(b, t, self.heads, dh)
                cos, sin = cos.unsqueeze(2), sin.unsqueeze(2)
                return _apply_rotary_partial(xh, cos, sin, rdim).view(b, t, d)

            if x.ndim == 4:
                b, h, t, dh = x.shape
                rdim = _resolve_rotary_dim(dh, self.partial_rotary_factor)
                cos, sin = self._tables_4d(t, rdim, x.device, x.dtype)
                if has_kernel_dispatch("rope", self):
                    dispatched, out = dispatch_kernel(
                        "rope",
                        self,
                        tensors=(x, cos, sin),
                        kwargs={
                            "mode": self.mode,
                            "coords": None,
                            "partial_rotary_factor": self.partial_rotary_factor,
                            "skip_prefix": self.skip_prefix,
                            "heads": h,
                            "cache": None,
                        },
                    )
                    if dispatched:
                        return out
                return _apply_rotary_partial(x, cos, sin, rdim)
            b, t, d = x.shape
            dh = d // self.heads
            rdim = _resolve_rotary_dim(dh, self.partial_rotary_factor)
            cos, sin = self._tables(t, rdim, x.device, x.dtype)
            if has_kernel_dispatch("rope", self):
                dispatched, out = dispatch_kernel(
                    "rope",
                    self,
                    tensors=(x, cos, sin),
                    kwargs={
                        "mode": self.mode,
                        "coords": None,
                        "partial_rotary_factor": self.partial_rotary_factor,
                        "skip_prefix": self.skip_prefix,
                        "heads": self.heads,
                        "cache": None,
                    },
                )
                if dispatched:
                    return out
            xh = x.view(b, t, self.heads, dh)
            return _apply_rotary_partial(xh, cos, sin, rdim).view(b, t, d)

        # Learnable modes: mixed, commuting_ap, commuting_ld
        if has_kernel_dispatch("rope", self):
            dispatched, out = dispatch_kernel(
                "rope",
                self,
                tensors=(x,),
                kwargs={
                    "mode": self.mode,
                    "coords": coords,
                    "partial_rotary_factor": self.partial_rotary_factor,
                    "skip_prefix": self.skip_prefix,
                    "heads": x.shape[1] if x.ndim == 4 else self.heads,
                    "cache": None,
                },
            )
            if dispatched:
                return out
        t = x.shape[2] if x.ndim == 4 else x.shape[1]
        if x.shape[0] == 0 or t == 0:
            return x.clone()
        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        coords_calc = (
            coords.to(calc_dtype)
            if coords is not None
            else self._static_coords(t, x.device, calc_dtype)
        )
        rdim = self.rotary_dim

        if self.mode == "mixed":
            freqs_calc = self.freqs.to(calc_dtype)  # [H_p, K, N]
            angles = torch.matmul(coords_calc.unsqueeze(1), freqs_calc.transpose(-1, -2))  # [B_c, H_p, T, K]
            cos_h = angles.cos().to(x.dtype)
            sin_h = angles.sin().to(x.dtype)
            cos = torch.cat((cos_h, cos_h), dim=-1)
            sin = torch.cat((sin_h, sin_h), dim=-1)
            if x.ndim == 4:
                return _apply_rotary_partial(x, cos, sin, rdim)
            b, _, d = x.shape
            dh = d // self.heads
            xh = x.view(b, t, self.heads, dh)
            return _apply_rotary_partial(xh, cos.transpose(1, 2), sin.transpose(1, 2), rdim).view(b, t, d)

        # commuting_ap / commuting_ld
        rot = self._commuting_matrices(coords_calc).to(x.dtype)  # [B_c, H_p, T, m, b, b]
        if x.ndim == 4:
            b, h, _, dh = x.shape
            if rdim == dh:
                xb = x.reshape(b, h, t, self._num_blocks, self.block_size, 1)
                return torch.matmul(rot, xb).squeeze(-1).reshape(b, h, t, dh)
            xb = x[..., :rdim].reshape(b, h, t, self._num_blocks, self.block_size, 1)
            x_rot = torch.matmul(rot, xb).squeeze(-1).reshape(b, h, t, rdim)
            return torch.cat((x_rot, x[..., rdim:]), dim=-1)
        b, _, d = x.shape
        dh = d // self.heads
        xh = x.view(b, t, self.heads, dh)
        if rdim == dh:
            xb = xh.reshape(b, t, self.heads, self._num_blocks, self.block_size).transpose(1, 2).unsqueeze(-1)
            return torch.matmul(rot, xb).squeeze(-1).transpose(1, 2).reshape(b, t, d)
        xb = xh[..., :rdim].reshape(b, t, self.heads, self._num_blocks, self.block_size).transpose(1, 2).unsqueeze(-1)
        x_rot = torch.matmul(rot, xb).squeeze(-1).transpose(1, 2).reshape(b, t, self.heads, rdim)
        return torch.cat((x_rot, xh[..., rdim:]), dim=-1).reshape(b, t, d)

    def forward(self, x, coords=None, *, cache=None, node_id=None):
        if cache is not None:
            if (
                self.spatial_shape != (0, 0)
                or self.grid_shape
                or self.axes_dims
                or self.skip_prefix > 0
                or self.mode != "axial"
                or self.rope_scaling == "yarn"
                or coords is not None
            ):
                raise HNDLError(
                    "E_UNSUPPORTED",
                    "incremental RoPE requires a length-independent, one-dimensional axial frequency schedule",
                )
            axis = 2 if x.ndim == 4 else 1
            state = cache._node(self, node_id, x, "rope", sequence_axis=axis)
            end = state.position + x.shape[axis]
            if has_kernel_dispatch("rope", self):
                dispatched, result = dispatch_kernel(
                    "rope",
                    self,
                    tensors=(x,),
                    kwargs={
                        "mode": self.mode,
                        "coords": coords,
                        "partial_rotary_factor": self.partial_rotary_factor,
                        "skip_prefix": self.skip_prefix,
                        "heads": x.shape[1] if x.ndim == 4 else self.heads,
                        "cache": cache,
                    },
                )
                if dispatched:
                    state.position = end
                    return result
            dh = x.shape[-1] if x.ndim == 4 else x.shape[-1] // self.heads
            rdim = _resolve_rotary_dim(dh, self.partial_rotary_factor)
            if x.ndim == 4:
                cos, sin = self._tables_4d(end, rdim, x.device, x.dtype, start=state.position, capacity=cache.max_seq_len)
                result = _apply_rotary_partial(x, cos, sin, rdim)
            else:
                cos, sin = self._tables(end, rdim, x.device, x.dtype, start=state.position, capacity=cache.max_seq_len)
                shaped = x.reshape(x.shape[0], x.shape[1], self.heads, dh)
                result = _apply_rotary_partial(shaped, cos, sin, rdim).reshape(x.shape)
            state.position = end
            return result

        if self.skip_prefix > 0:
            seq_axis = 2 if x.ndim == 4 else 1
            if x.shape[seq_axis] <= self.skip_prefix:
                raise HNDLError(
                    "E_RUNTIME",
                    f"rope skip_prefix={self.skip_prefix} must be smaller than sequence length {x.shape[seq_axis]}",
                )
            x_prefix = x.narrow(seq_axis, 0, self.skip_prefix)
            x_body = x.narrow(seq_axis, self.skip_prefix, x.shape[seq_axis] - self.skip_prefix)
            return torch.cat((x_prefix, self._forward_body(x_body, coords)), dim=seq_axis)
        return self._forward_body(x, coords)

    def extra_repr(self):
        extras = [f"heads={self.heads}", f"theta={self.theta}"]
        if self.rope_scaling != "none":
            extras.append(f"rope_scaling='{self.rope_scaling}'")
        if self.rope_scale != 1.0:
            extras.append(f"rope_scale={self.rope_scale}")
        if self.spatial_shape != (0, 0):
            extras.append(f"spatial_shape={self.spatial_shape}")
        if self.grid_shape:
            extras.append(f"grid_shape={self.grid_shape}")
        if self.axes_dims:
            extras.append(f"axes_dims={self.axes_dims}")
        if self.partial_rotary_factor != 1.0:
            extras.append(f"partial_rotary_factor={self.partial_rotary_factor}")
        if self.skip_prefix > 0:
            extras.append(f"skip_prefix={self.skip_prefix}")
        if self.mode != "axial":
            extras.append(f"mode='{self.mode}'")
        if self.block_size != 2:
            extras.append(f"block_size={self.block_size}")
        return ", ".join(extras)
