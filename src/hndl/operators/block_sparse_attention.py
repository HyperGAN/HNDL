"""Unified composable block-sparse attention (MoBA/NSA/DSA top-k, VAR/Infinity block-causal, MIT Radial 3D, BD3-LM staircase, GNA/NATTEN neighborhood)."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..errors import HNDLError
from ..operator import Arg, Example, INTS, operator
from ._attention_backend import clear_attention_cache, custom_block_attention


def _split_heads(tensor, heads, head_dim):
    batch, positions, _ = tensor.shape
    return tensor.view(batch, positions, heads, head_dim).transpose(1, 2)


def _radial_band_spans(height, width, max_band):
    """Halve the larger remaining spatial extent at each log-distance band (2^-b area decay)."""
    h_span, w_span = int(height), int(width)
    h_spans = [h_span]
    w_spans = [w_span]
    for _ in range(max_band):
        if h_span >= w_span:
            h_span = max(1, (h_span + 1) // 2)
        else:
            w_span = max(1, (w_span + 1) // 2)
        h_spans.append(h_span)
        w_spans.append(w_span)
    return h_spans, w_spans


def _block_causal_allowed(block_sizes, device):
    counts = torch.tensor(block_sizes, device=device, dtype=torch.int64)
    block_ids = torch.repeat_interleave(torch.arange(len(block_sizes), device=device, dtype=torch.int64), counts)
    return block_ids[None, :] <= block_ids[:, None]


def _radial_allowed(grid_shape, sink_frames, causal, device):
    frames, height, width = (int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2]))
    total = frames * height * width
    spatial = height * width
    max_band = int(math.floor(math.log2(max(frames - 1, 1))))
    h_spans_list, w_spans_list = _radial_band_spans(height, width, max_band)
    h_spans = torch.tensor(h_spans_list, device=device, dtype=torch.int64)
    w_spans = torch.tensor(w_spans_list, device=device, dtype=torch.int64)

    f_idx = torch.arange(frames, device=device, dtype=torch.int64)
    df = (f_idx[:, None] - f_idx[None, :]).abs().clamp_min(1)
    band_table = torch.floor(torch.log2(df.to(torch.float32))).to(torch.int64).clamp_max(max_band)

    idx = torch.arange(total, device=device, dtype=torch.int64)
    f = idx // spatial
    rem = idx % spatial
    r = rem // width
    c = rem % width

    b_ij = band_table[f[:, None], f[None, :]]
    hs_ij = h_spans[b_ij]
    ws_ij = w_spans[b_ij]

    spatial_ok = ((r[:, None] // hs_ij) == (r[None, :] // hs_ij)) & (
        (c[:, None] // ws_ij) == (c[None, :] // ws_ij)
    )
    allowed = (f[None, :] < sink_frames) | (f[:, None] == f[None, :]) | spatial_ok
    if causal:
        allowed = allowed & (idx[None, :] <= idx[:, None])
    return allowed


def _staircase_allowed(positions, block_size, device):
    half = positions // 2
    idx = torch.arange(positions, device=device, dtype=torch.int64)
    is_noisy = idx < half
    blk = (idx % half) // block_size
    qi = is_noisy[:, None]
    kj = is_noisy[None, :]
    bi = blk[:, None]
    bj = blk[None, :]
    m_bd = qi & kj & (bi == bj)
    m_obc = qi & (~kj) & (bj < bi)
    m_bc = (~qi) & (~kj) & (bj <= bi)
    return m_bd | m_obc | m_bc


def _neighborhood_axis_allowed(length, window, stride, dilation, device):
    idx = torch.arange(length, device=device, dtype=torch.int64)
    rem = idx % dilation
    sub = idx // dilation
    sub_len = (length - 1 - rem) // dilation + 1
    group = sub // stride
    raw_start = group * stride + (stride // 2) - (window // 2)
    start = torch.minimum(raw_start.clamp(min=0), sub_len - window)
    end = start + window
    same_rem = rem[:, None] == rem[None, :]
    in_win = (sub[None, :] >= start[:, None]) & (sub[None, :] < end[:, None])
    return same_rem & in_win


def _neighborhood_allowed(grid_shape, window_size, stride, dilation, causal, device):
    ndim = len(grid_shape)
    eff_stride = stride if stride else (1,) * ndim
    eff_dilation = dilation if dilation else (1,) * ndim
    axis_masks = [
        _neighborhood_axis_allowed(g, w, s, d, device)
        for g, w, s, d in zip(grid_shape, window_size, eff_stride, eff_dilation)
    ]
    total = math.prod(grid_shape)
    idx = torch.arange(total, device=device, dtype=torch.int64)
    coords = []
    rem = idx
    for axis in range(ndim):
        prod_after = math.prod(grid_shape[axis + 1 :]) if axis + 1 < ndim else 1
        coords.append(rem // prod_after)
        rem = rem % prod_after
    allowed = axis_masks[0][coords[0][:, None], coords[0][None, :]]
    for axis in range(1, ndim):
        allowed = allowed & axis_masks[axis][coords[axis][:, None], coords[axis][None, :]]
    if causal:
        allowed = allowed & (idx[None, :] <= idx[:, None])
    return allowed


def _static_bias_from_allowed(allowed, dtype):
    return torch.zeros(allowed.shape, device=allowed.device, dtype=dtype).masked_fill_(~allowed, float("-inf"))


def _block_causal_bias(block_sizes, device, dtype):
    return _static_bias_from_allowed(_block_causal_allowed(block_sizes, device), dtype)


def _radial_bias(grid_shape, sink_frames, causal, device, dtype):
    return _static_bias_from_allowed(_radial_allowed(grid_shape, sink_frames, causal, device), dtype)


def _staircase_bias(positions, block_size, device, dtype):
    return _static_bias_from_allowed(_staircase_allowed(positions, block_size, device), dtype)


def _neighborhood_bias(grid_shape, window_size, stride, dilation, causal, device, dtype):
    return _static_bias_from_allowed(
        _neighborhood_allowed(grid_shape, window_size, stride, dilation, causal, device), dtype
    )


def _validate_block_scores(block_scores, batch, heads, kv_heads, positions, n_blk):
    if block_scores.ndim != 4:
        raise HNDLError(
            "E_RANK",
            f"block_sparse_attention block_scores must have rank 4 [B, 1|H_kv|H, T, N_blk], got rank {block_scores.ndim}",
        )
    if (
        block_scores.shape[0] != batch
        or block_scores.shape[1] not in (1, kv_heads, heads)
        or block_scores.shape[2] != positions
        or block_scores.shape[3] != n_blk
    ):
        raise HNDLError(
            "E_CONSTRAINT",
            f"block_sparse_attention block_scores shape {tuple(block_scores.shape)} does not match "
            f"(B={batch}, 1|{kv_heads}|{heads}, T={positions}, N_blk={n_blk})",
        )


def _is_forward_ad_active(*tensors):
    if torch.compiler.is_compiling():
        return False
    for tensor in tensors:
        if tensor is not None and torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None:
            return True
    return False


def _compute_topk_group_scores(qh, kh, block_scores, heads, kv_heads, head_dim, block_size, positions):
    """Return GQA-aligned block scores [B, H_kv, T, N_blk] and padded block views of K."""
    batch = qh.shape[0]
    repeats = heads // kv_heads
    n_blk = (positions + block_size - 1) // block_size
    t_pad = n_blk * block_size
    pad = t_pad - positions
    score_dtype = torch.float64 if qh.dtype == torch.float64 else torch.float32

    k_pad = F.pad(kh, (0, 0, 0, pad)) if pad > 0 else kh
    k_blocks = k_pad.reshape(batch, kv_heads, n_blk, block_size, head_dim)

    if block_scores is not None:
        _validate_block_scores(block_scores, batch, heads, kv_heads, positions, n_blk)
        bs_val = block_scores.detach().to(score_dtype)
        if block_scores.shape[1] == 1 and kv_heads > 1:
            group_scores = bs_val.expand(batch, kv_heads, positions, n_blk)
        elif block_scores.shape[1] == heads and heads != kv_heads:
            group_scores = bs_val.reshape(batch, kv_heads, repeats, positions, n_blk).mean(dim=2)
        else:
            group_scores = bs_val
    else:
        counts = torch.full((n_blk,), float(block_size), device=kh.device, dtype=score_dtype)
        if pad > 0:
            counts[-1] = float(positions - (n_blk - 1) * block_size)
        k_centroids = k_blocks.detach().to(score_dtype).sum(dim=-2) / counts.view(1, 1, n_blk, 1)
        q_group = qh.detach().to(score_dtype).reshape(batch, kv_heads, repeats, positions, head_dim).mean(dim=2)
        group_scores = (q_group @ k_centroids.transpose(-2, -1)) * (1.0 / math.sqrt(head_dim))

    return group_scores, k_blocks, n_blk, pad


def _select_topk_blocks(group_scores, positions, block_size, top_k, causal, n_blk):
    """Select block indices [B, H_kv, T, K_tot] and per-slot key validity mask [B, H_kv, T, K_tot * B_sz]."""
    batch, kv_heads, _, _ = group_scores.shape
    device = group_scores.device
    t_idx = torch.arange(positions, device=device, dtype=torch.int64)
    blk_off = torch.arange(block_size, device=device, dtype=torch.int64)

    if causal:
        self_blk = t_idx // block_size  # [T]
        local_pos = t_idx % block_size  # [T]
        self_valid = blk_off[None, :] <= local_pos[:, None]  # [T, B_sz]
        self_blk_4d = self_blk.view(1, 1, positions, 1).expand(batch, kv_heads, positions, 1)

        k_past = min(top_k, n_blk - 1)
        if k_past > 0:
            blk_ids = torch.arange(n_blk, device=device, dtype=torch.int64)
            future_or_self = blk_ids.view(1, 1, 1, n_blk) >= self_blk.view(1, 1, positions, 1)
            past_scores = group_scores.masked_fill(future_or_self, float("-inf"))
            top_vals, top_idx = torch.topk(past_scores, k=k_past, dim=-1)
            past_valid = (top_idx < self_blk.view(1, 1, positions, 1)) & (~torch.isneginf(top_vals))

            sel_blocks = torch.cat([top_idx, self_blk_4d], dim=-1)  # [B, H_kv, T, k_past + 1]
            past_mask = past_valid.unsqueeze(-1).expand(batch, kv_heads, positions, k_past, block_size)
            self_mask = self_valid.view(1, 1, positions, 1, block_size).expand(
                batch, kv_heads, positions, 1, block_size
            )
            key_valid = torch.cat([past_mask, self_mask], dim=-2).reshape(
                batch, kv_heads, positions, (k_past + 1) * block_size
            )
        else:
            sel_blocks = self_blk_4d
            key_valid = self_valid.view(1, 1, positions, block_size).expand(batch, kv_heads, positions, block_size)
    else:
        k_sel = min(top_k, n_blk)
        _, sel_blocks = torch.topk(group_scores, k=k_sel, dim=-1)  # [B, H_kv, T, k_sel]
        key_pos = sel_blocks.unsqueeze(-1) * block_size + blk_off.view(1, 1, 1, 1, block_size)
        key_valid = (key_pos < positions).reshape(batch, kv_heads, positions, k_sel * block_size)

    return sel_blocks, key_valid


def _validate(args):
    heads = args["heads"]
    kv_heads = args.get("kv_heads", 0)
    if kv_heads > 0 and heads % kv_heads != 0:
        raise HNDLError(
            "E_CONSTRAINT",
            f"block_sparse_attention heads={heads} must be divisible by kv_heads={kv_heads}",
        )
    pattern = args.get("pattern", "topk")
    block_sizes = args.get("block_sizes", ())
    grid_shape = args.get("grid_shape", ())
    sink_frames = args.get("sink_frames", 1)
    causal = args.get("causal", True)
    block_size = args.get("block_size", 16)
    top_k = args.get("top_k", 2)
    window_size = args.get("window_size", ())
    stride = args.get("stride", ())
    dilation = args.get("dilation", ())

    if pattern != "neighborhood":
        if window_size:
            raise HNDLError("E_ARGUMENT", "window_size is only valid when pattern='neighborhood'")
        if stride:
            raise HNDLError("E_ARGUMENT", "stride is only valid when pattern='neighborhood'")
        if dilation:
            raise HNDLError("E_ARGUMENT", "dilation is only valid when pattern='neighborhood'")

    if pattern == "topk":
        if block_sizes:
            raise HNDLError("E_ARGUMENT", "block_sizes is only valid when pattern='block_causal'")
        if grid_shape:
            raise HNDLError("E_ARGUMENT", "grid_shape is only valid when pattern='radial' or 'neighborhood'")
        if sink_frames != 1:
            raise HNDLError("E_ARGUMENT", "sink_frames is only valid when pattern='radial'")
    elif pattern == "block_causal":
        if not block_sizes:
            raise HNDLError("E_ARGUMENT", "pattern='block_causal' requires a non-empty block_sizes tuple")
        if not causal:
            raise HNDLError("E_ARGUMENT", "pattern='block_causal' requires causal=True")
        if grid_shape:
            raise HNDLError("E_ARGUMENT", "grid_shape is only valid when pattern='radial' or 'neighborhood'")
        if sink_frames != 1:
            raise HNDLError("E_ARGUMENT", "sink_frames is only valid when pattern='radial'")
        if block_size != 16:
            raise HNDLError("E_ARGUMENT", "block_size is only valid when pattern='topk' or 'staircase'")
        if top_k != 2:
            raise HNDLError("E_ARGUMENT", "top_k is only valid when pattern='topk'")
    elif pattern == "radial":
        if len(grid_shape) != 3:
            raise HNDLError("E_ARGUMENT", f"pattern='radial' requires 3D grid_shape=(F, H, W), got {grid_shape!r}")
        if sink_frames > grid_shape[0]:
            raise HNDLError(
                "E_ARGUMENT",
                f"sink_frames={sink_frames} cannot exceed grid_shape frames F={grid_shape[0]}",
            )
        if block_sizes:
            raise HNDLError("E_ARGUMENT", "block_sizes is only valid when pattern='block_causal'")
        if block_size != 16:
            raise HNDLError("E_ARGUMENT", "block_size is only valid when pattern='topk' or 'staircase'")
        if top_k != 2:
            raise HNDLError("E_ARGUMENT", "top_k is only valid when pattern='topk'")
    elif pattern == "staircase":
        if not causal:
            raise HNDLError("E_ARGUMENT", "pattern='staircase' requires causal=True")
        if block_sizes:
            raise HNDLError("E_ARGUMENT", "block_sizes is only valid when pattern='block_causal'")
        if grid_shape:
            raise HNDLError("E_ARGUMENT", "grid_shape is only valid when pattern='radial' or 'neighborhood'")
        if sink_frames != 1:
            raise HNDLError("E_ARGUMENT", "sink_frames is only valid when pattern='radial'")
        if top_k != 2:
            raise HNDLError("E_ARGUMENT", "top_k is only valid when pattern='topk'")
    elif pattern == "neighborhood":
        if not 1 <= len(grid_shape) <= 3:
            raise HNDLError(
                "E_ARGUMENT",
                f"pattern='neighborhood' requires 1D, 2D, or 3D grid_shape, got {grid_shape!r}",
            )
        ndim = len(grid_shape)
        if len(window_size) != ndim:
            raise HNDLError(
                "E_ARGUMENT",
                f"pattern='neighborhood' requires window_size of length {ndim} matching grid_shape, got {window_size!r}",
            )
        eff_stride = stride if stride else (1,) * ndim
        eff_dilation = dilation if dilation else (1,) * ndim
        if len(eff_stride) != ndim:
            raise HNDLError(
                "E_ARGUMENT",
                f"pattern='neighborhood' requires stride of length {ndim} matching grid_shape, got {stride!r}",
            )
        if len(eff_dilation) != ndim:
            raise HNDLError(
                "E_ARGUMENT",
                f"pattern='neighborhood' requires dilation of length {ndim} matching grid_shape, got {dilation!r}",
            )
        for axis, (g, w, st, dl) in enumerate(zip(grid_shape, window_size, eff_stride, eff_dilation)):
            if st > w:
                raise HNDLError(
                    "E_ARGUMENT",
                    f"pattern='neighborhood' axis {axis} stride={st} cannot exceed window_size={w}",
                )
            if w * dl > g:
                raise HNDLError(
                    "E_ARGUMENT",
                    f"pattern='neighborhood' axis {axis} window_size*dilation={w}*{dl}={w * dl} exceeds grid extent {g}",
                )
        if block_sizes:
            raise HNDLError("E_ARGUMENT", "block_sizes is only valid when pattern='block_causal'")
        if sink_frames != 1:
            raise HNDLError("E_ARGUMENT", "sink_frames is only valid when pattern='radial'")
        if block_size != 16:
            raise HNDLError("E_ARGUMENT", "block_size is only valid when pattern='topk' or 'staircase'")
        if top_k != 2:
            raise HNDLError("E_ARGUMENT", "top_k is only valid when pattern='topk'")


def _relation(s):
    heads = s.args["heads"]
    kv_heads = s.args.get("kv_heads", 0)
    eff_kv = kv_heads if kv_heads > 0 else heads
    if heads % eff_kv != 0:
        s.error("E_CONSTRAINT", f"block_sparse_attention heads={heads} must be divisible by kv_heads={eff_kv}")

    head_dim_arg = s.args.get("head_dim", 0)
    v_head_dim_arg = s.args.get("v_head_dim", 0)
    pattern = s.args.get("pattern", "topk")
    block_size = int(s.args.get("block_size", 16))
    block_sizes = s.args.get("block_sizes", ())
    grid_shape = s.args.get("grid_shape", ())
    has_scores = "block_scores" in s.inputs

    if has_scores and pattern != "topk":
        s.error(
            "E_ARGUMENT",
            f"block_sparse_attention block_scores is only valid for pattern='topk', got pattern={pattern!r}",
        )

    q_s = s.shape("q")
    k_s = s.shape("k")
    v_s = s.shape("v")
    o_s = s.shape("out")

    t_val = None
    for sh in (q_s, k_s, v_s, o_s):
        if sh is not None and sh[1] is not None:
            if t_val is not None and t_val != sh[1]:
                s.error("E_CONSTRAINT", f"block_sparse_attention sequence length mismatch: {t_val} vs {sh[1]}")
            t_val = sh[1]

    if has_scores:
        s.rank("block_scores", 4)
        bs_s = s.shape("block_scores")
        if bs_s is not None:
            if bs_s[1] is not None and bs_s[1] not in (1, eff_kv, heads):
                s.error(
                    "E_CONSTRAINT",
                    f"block_sparse_attention block_scores head axis must be 1, kv_heads={eff_kv}, or heads={heads}, "
                    f"got {bs_s[1]}",
                )
            if bs_s[2] is not None:
                if t_val is not None and t_val != bs_s[2]:
                    s.error(
                        "E_CONSTRAINT",
                        f"block_sparse_attention block_scores length {bs_s[2]} conflicts with T={t_val}",
                    )
                t_val = bs_s[2]

    if pattern == "block_causal":
        expected_t = sum(block_sizes)
        if t_val is not None and t_val != expected_t:
            s.error(
                "E_CONSTRAINT",
                f"block_sparse_attention block_sizes={block_sizes} sums to {expected_t}, but sequence has T={t_val}",
            )
        t_val = expected_t
    elif pattern in ("radial", "neighborhood"):
        expected_t = math.prod(grid_shape)
        if t_val is not None and t_val != expected_t:
            s.error(
                "E_CONSTRAINT",
                f"block_sparse_attention grid_shape={grid_shape} covers {expected_t} tokens, but sequence has T={t_val}",
            )
        t_val = expected_t
    elif pattern == "staircase":
        if t_val is not None and (t_val < 2 or t_val % 2 != 0):
            s.error(
                "E_CONSTRAINT",
                f"block_sparse_attention pattern='staircase' requires even sequence length 2*T >= 2, got T={t_val}",
            )

    if t_val is not None:
        for port in ("q", "k", "v", "out"):
            s.axis(port, 1, t_val)
        if has_scores:
            s.axis("block_scores", 2, t_val)
            s.axis("block_scores", 3, math.ceil(t_val / block_size))

    # Q / K head_dim bidirectional inference.
    q_w = q_s[2] if q_s is not None else None
    k_w = k_s[2] if k_s is not None else None
    hd = None
    if head_dim_arg > 0:
        hd = head_dim_arg
        s.axis("q", 2, heads * hd)
        s.axis("k", 2, eff_kv * hd)
    else:
        hd_q = None
        hd_k = None
        if q_w is not None:
            if q_w % heads != 0:
                s.error("E_CONSTRAINT", f"block_sparse_attention q width {q_w} must be divisible by {heads}")
            hd_q = q_w // heads
        if k_w is not None:
            if k_w % eff_kv != 0:
                s.error("E_CONSTRAINT", f"block_sparse_attention k width {k_w} must be divisible by {eff_kv}")
            hd_k = k_w // eff_kv
        if hd_q is not None and hd_k is not None and hd_q != hd_k:
            s.error(
                "E_CONSTRAINT",
                f"block_sparse_attention query head_dim ({hd_q}) does not match key head_dim ({hd_k})",
            )
        hd = hd_q if hd_q is not None else hd_k

    # V / Out v_head_dim bidirectional inference (may differ from Q/K head_dim).
    v_w = v_s[2] if v_s is not None else None
    o_w = o_s[2] if o_s is not None else None
    vhd = None
    if v_head_dim_arg > 0:
        vhd = v_head_dim_arg
        s.axis("v", 2, eff_kv * vhd)
        s.axis("out", 2, heads * vhd)
    else:
        vhd_v = None
        vhd_o = None
        if v_w is not None:
            if v_w % eff_kv != 0:
                s.error("E_CONSTRAINT", f"block_sparse_attention v width {v_w} must be divisible by {eff_kv}")
            vhd_v = v_w // eff_kv
        if o_w is not None:
            if o_w % heads != 0:
                s.error("E_CONSTRAINT", f"block_sparse_attention out width {o_w} must be divisible by {heads}")
            vhd_o = o_w // heads
        if vhd_v is not None and vhd_o is not None and vhd_v != vhd_o:
            s.error(
                "E_CONSTRAINT",
                f"block_sparse_attention value head_dim ({vhd_v}) does not match output head_dim ({vhd_o})",
            )
        vhd = vhd_v if vhd_v is not None else vhd_o

    if hd is not None:
        s.axis("q", 2, heads * hd)
        s.axis("k", 2, eff_kv * hd)
    if vhd is not None:
        s.axis("v", 2, eff_kv * vhd)
        s.axis("out", 2, heads * vhd)


def _reference(module):
    """Explicit dense [B, H, T, T] masked matmul attention oracle for all sparsity patterns."""

    def run(q, k, v, block_scores=None):
        batch, positions, dq = q.shape
        heads = module.heads
        kv_heads = module.kv_heads
        head_dim = module.head_dim or (dq // heads)
        v_head_dim = getattr(module, "v_head_dim", 0) or (v.shape[-1] // kv_heads)
        scale = module.qk_scale if module.qk_scale > 0.0 else (1.0 / math.sqrt(head_dim))

        qh = _split_heads(q, heads, head_dim)
        kh = _split_heads(k, kv_heads, head_dim)
        vh = _split_heads(v, kv_heads, v_head_dim)

        if module.pattern == "topk":
            group_scores, _, n_blk, _ = _compute_topk_group_scores(
                qh, kh, block_scores, heads, kv_heads, head_dim, module.block_size, positions
            )
            sel_blocks, key_valid = _select_topk_blocks(
                group_scores, positions, module.block_size, module.top_k, module.causal, n_blk
            )
            # Materialize explicit dense [B, H_kv, T, T] boolean allowed mask from selected blocks.
            k_tot = sel_blocks.shape[-1]
            blk_off = torch.arange(module.block_size, device=q.device, dtype=torch.int64)
            key_pos = (sel_blocks.unsqueeze(-1) * module.block_size + blk_off.view(1, 1, 1, 1, -1)).reshape(
                batch, kv_heads, positions, k_tot * module.block_size
            )
            allowed_counts = torch.zeros((batch, kv_heads, positions, positions), device=q.device, dtype=torch.int64)
            safe_pos = key_pos.clamp(0, max(positions - 1, 0))
            allowed_counts.scatter_add_(-1, safe_pos, key_valid.to(torch.int64))
            allowed = allowed_counts > 0
            if kv_heads != heads:
                allowed = allowed.repeat_interleave(heads // kv_heads, dim=1)
        elif module.pattern == "block_causal":
            allowed = _block_causal_allowed(module.block_sizes, q.device).view(1, 1, positions, positions)
        elif module.pattern == "staircase":
            allowed = _staircase_allowed(positions, module.block_size, q.device).view(1, 1, positions, positions)
        elif module.pattern == "neighborhood":
            allowed = _neighborhood_allowed(
                module.grid_shape, module.window_size, module.stride, module.dilation, module.causal, q.device
            ).view(1, 1, positions, positions)
        else:
            allowed = _radial_allowed(module.grid_shape, module.sink_frames, module.causal, q.device).view(
                1, 1, positions, positions
            )

        if kv_heads != heads:
            repeats = heads // kv_heads
            kh_full = kh.repeat_interleave(repeats, dim=1)
            vh_full = vh.repeat_interleave(repeats, dim=1)
        else:
            kh_full, vh_full = kh, vh

        scores = (qh @ kh_full.transpose(-2, -1)) * scale
        if module.logit_softcap > 0.0:
            scores = module.logit_softcap * torch.tanh(scores / module.logit_softcap)
        scores = scores.masked_fill(~allowed, float("-inf"))
        if scores.dtype in (torch.float16, torch.bfloat16):
            weights = scores.softmax(dim=-1, dtype=torch.float32).to(scores.dtype)
        else:
            weights = scores.softmax(dim=-1)
        attended = weights @ vh_full
        return attended.transpose(1, 2).reshape(batch, positions, heads * v_head_dim)

    return run


@operator(
    "block_sparse_attention",
    summary="Unified composable block-sparse attention on pre-projected Q, K, V supporting MoBA/NSA/DSA top-k, VAR/Infinity block-causal, MIT Radial 3D, BD3-LM staircase, and GNA/NATTEN neighborhood patterns.",
    shape="q[B, T, D_q], k[B, T, D_k], v[B, T, D_v], block_scores? -> out[B, T, D_o]",
    relation=_relation,
    validate=_validate,
    shape_text="q[B, T, heads*head_dim], k[B, T, kv_heads*head_dim], v[B, T, kv_heads*v_head_dim], "
               "optional block_scores[B, 1|kv_heads|heads, T, ceil(T/block_size)] (pattern='topk' only) "
               "-> out[B, T, heads*v_head_dim]",
    args={
        "heads": Arg(int, min=1, positional=True, help="Number of query attention heads."),
        "kv_heads": Arg(
            int,
            0,
            min=0,
            positional=False,
            help="Number of key/value heads for GQA/MQA; 0 means kv_heads == heads. Must divide heads.",
        ),
        "head_dim": Arg(
            int,
            0,
            min=0,
            positional=False,
            help="Per-head Q/K dimension override; 0 infers from q/k widths.",
        ),
        "pattern": Arg(
            str,
            "topk",
            choices=("topk", "block_causal", "radial", "staircase", "neighborhood"),
            positional=False,
            help="Block sparsity mode: 'topk' (MoBA/NSA/DSA), 'block_causal' (VAR/Infinity), 'radial' (3D video), "
                 "'staircase' (BD3-LM block diffusion), or 'neighborhood' (GNA/NATTEN 1D/2D/3D).",
        ),
        "block_size": Arg(
            int,
            16,
            min=1,
            positional=False,
            help="Key/value block size for pattern='topk' or diffusion block length for pattern='staircase'.",
        ),
        "top_k": Arg(
            int,
            2,
            min=1,
            positional=False,
            help="Number of selected blocks per query for pattern='topk' (past blocks when causal=True).",
        ),
        "block_sizes": Arg(
            INTS,
            (),
            min=1,
            positional=False,
            help="Ordered token counts per block/scale summing to T for pattern='block_causal'.",
        ),
        "grid_shape": Arg(
            INTS,
            (),
            min=1,
            positional=False,
            help="Grid shape covering T tokens: 3D (F, H, W) for pattern='radial', or 1D/2D/3D for pattern='neighborhood'.",
        ),
        "sink_frames": Arg(
            int,
            1,
            min=0,
            positional=False,
            help="Number of leading attention-sink frames always attended to for pattern='radial'.",
        ),
        "causal": Arg(
            bool,
            True,
            positional=False,
            help="Enforce causal masking (past blocks + causal current block for 'topk'; "
                 "required True for 'block_causal' and 'staircase'; causal vs bidirectional for 'radial' and 'neighborhood').",
        ),
        "qk_scale": Arg(
            float,
            0.0,
            min=0.0,
            positional=False,
            help="Explicit dot-product scale overriding 1 / sqrt(head_dim); 0.0 uses 1 / sqrt(head_dim).",
        ),
        "logit_softcap": Arg(
            float,
            0.0,
            min=0.0,
            positional=False,
            help="Logit soft-capping value C applied before masking; 0.0 disables soft-capping.",
        ),
        "dropout": Arg(
            float,
            0.0,
            min=0.0,
            max=1.0,
            exclusive_max=True,
            positional=False,
            help="Dropout probability on attention weights, applied in training mode only.",
        ),
        "window_size": Arg(
            INTS,
            (),
            min=1,
            positional=False,
            since="0.21.0",
            help="Per-axis window sizes matching grid_shape for pattern='neighborhood' (GNA/NATTEN).",
        ),
        "stride": Arg(
            INTS,
            (),
            min=1,
            positional=False,
            since="0.21.0",
            help="Per-axis stride sizes (default: all 1s) for pattern='neighborhood'; each stride <= window_size.",
        ),
        "dilation": Arg(
            INTS,
            (),
            min=1,
            positional=False,
            since="0.21.0",
            help="Per-axis dilation factors (default: all 1s) for pattern='neighborhood'; requires window_size * dilation <= grid_shape.",
        ),
        "v_head_dim": Arg(
            int,
            0,
            min=0,
            positional=False,
            since="0.21.0",
            help="Per-head value/output dimension override; 0 infers from v/out widths (supports decoupled MLA QK/V dims).",
        ),
    },
    reference=_reference,
    examples=[
        Example(
            'q = linear(x, 32, bias=False)\nk = linear(x, 16, bias=False)\nv = linear(x, 16, bias=False)\n'
            'block_sparse_attention(q, k, v, 4, kv_heads=2, pattern="topk", block_size=4, top_k=2, causal=True)',
            ("B", 16, 32),
            ("B", 16, 32),
            "Moonshot MoBA causal top-k block-sparse GQA using mean-pooled key block centroids.",
        ),
        Example(
            'q = linear(x, 32, bias=False)\nk = linear(x, 16, bias=False)\nv = linear(x, 16, bias=False)\n'
            's = transpose(reshape(linear(x, 8, bias=False), 16, 2, 4), 1, 2)\n'
            'block_sparse_attention(q, k, v, 4, kv_heads=2, pattern="topk", block_size=4, top_k=2, causal=True, block_scores=s)',
            ("B", 16, 32),
            ("B", 16, 32),
            "DeepSeek NSA fine selection branch driven by external per-KV-group block scores [B, H_kv, T, N_blk].",
        ),
        Example(
            'q = linear(x, 32, bias=False)\nk = linear(x, 32, bias=False)\nv = linear(x, 32, bias=False)\n'
            'block_sparse_attention(q, k, v, 4, pattern="block_causal", block_sizes=(1, 4, 9, 16))',
            ("B", 30, 32),
            ("B", 30, 32),
            "VAR / Infinity multi-scale block-causal attention over scales 1x1, 2x2, 3x3, 4x4 (T=30).",
        ),
        Example(
            'q = linear(x, 32, bias=False)\nk = linear(x, 32, bias=False)\nv = linear(x, 32, bias=False)\n'
            'block_sparse_attention(q, k, v, 4, pattern="radial", grid_shape=(4, 2, 2), sink_frames=1, causal=False)',
            ("B", 16, 32),
            ("B", 16, 32),
            "MIT Radial Attention O(n log n) spatiotemporal 3D video DiT attention over (F=4, H=2, W=2).",
        ),
        Example(
            'q = linear(x, 32, bias=False)\nk = linear(x, 32, bias=False)\nv = linear(x, 32, bias=False)\n'
            'block_sparse_attention(q, k, v, 4, pattern="staircase", block_size=4)',
            ("B", 16, 32),
            ("B", 16, 32),
            "BD3-LM 2T=[x_noisy, x_clean] staircase block-diffusion attention with block_size=4.",
        ),
        Example(
            'q = linear(x, 32, bias=False)\nk = linear(x, 32, bias=False)\nv = linear(x, 32, bias=False)\n'
            'block_sparse_attention(q, k, v, 4, pattern="neighborhood", grid_shape=(4, 4), window_size=(3, 3), stride=(2, 2), causal=False)',
            ("B", 16, 32),
            ("B", 16, 32),
            "GNA / NATTEN 2D strided neighborhood attention on a 4x4 grid.",
        ),
    ],
    category="sequence",
)
class BlockSparseAttention(nn.Module):
    """Unified composable block-sparse attention on pre-projected sequences
    ``q[B, T, heads*head_dim]``, ``k[B, T, kv_heads*head_dim]``, and
    ``v[B, T, kv_heads*v_head_dim]`` (returning ``[B, T, heads*v_head_dim]``;
    ``v_head_dim`` may differ from ``head_dim`` for decoupled MLA projections).

    Supports five general block-sparsity patterns covering SOTA sparse
    attention families:

    - **``pattern="topk"`` (Moonshot MoBA arXiv:2502.13189, DeepSeek NSA arXiv:2502.11089,
      & DeepSeek-V3.2 DSA arXiv:2512.02556)**:
      partitions ``K, V`` into ``N_blk = ceil(T / block_size)`` blocks. When
      ``block_scores`` is omitted, computes mean-pooled block key centroids
      ``mean(K_b)`` (normalized by valid token count on non-divisible trailing
      blocks) and GQA-group-averaged query-centroid scores. When ``block_scores``
      is supplied (``[B, 1, T, N_blk]``, ``[B, kv_heads, T, N_blk]``, or
      ``[B, heads, T, N_blk]``), broadcasts shared single-head indexer scores or
      groups per-head scores across GQA head groups. With ``causal=True``, each
      query token ``t`` in block ``b_t = t // block_size`` masks future blocks
      ``b > b_t``, selects top-``min(top_k, b_t)`` completed past blocks
      ``b < b_t``, always includes its current block ``b_t`` with intra-block
      causal masking ``j <= t``, and executes true block-gathered sparse GQA
      attention without materializing a dense ``[T, T]`` matrix. With
      ``causal=False``, selects top-``min(top_k, N_blk)`` global blocks.
    - **``pattern="block_causal"`` (VAR arXiv:2404.02905 & Infinity arXiv:2412.04431)**:
      requires ``sum(block_sizes) == T`` and ``causal=True``. Applies the exact
      block-lower-triangular mask ``block(j) <= block(i)`` (bidirectional within
      each block/scale, causal across earlier blocks).
    - **``pattern="radial"`` (MIT Radial Attention arXiv:2506.19852)**:
      requires 3D ``grid_shape=(F, H, W)`` with ``F * H * W == T``. For frame
      pair ``(f_i, f_j)``, assigns log-distance band
      ``b = floor(log2(max(|f_i - f_j|, 1)))`` and attends whenever
      ``f_j < sink_frames`` (static attention sinks), ``f_i == f_j`` (full
      intra-frame), or ``(r_i, c_i)`` and ``(r_j, c_j)`` share the band's
      ``2^-b``-shrunk 2D spatial tile. Setting ``causal=True`` additionally
      masks future positions ``j > i``.
    - **``pattern="staircase"`` (BD3-LM Block Diffusion arXiv:2503.09573)**:
      requires even sequence length ``2 * T_half`` packed as
      ``[x_noisy, x_clean]`` and ``causal=True``. Applies the exact staircase
      mask ``M_BD | M_OBC | M_BC`` over blocks of size ``block_size``: noisy
      tokens attend bidirectionally within their own noisy block and strictly
      to earlier clean blocks (``b_k < b_q``), while clean tokens attend
      block-causally to clean blocks (``b_k <= b_q``) with zero leakage from
      noisy tokens.
    - **``pattern="neighborhood"`` (GNA / NATTEN arXiv:2504.16922)**:
      requires 1D/2D/3D ``grid_shape`` with ``prod(grid_shape) == T`` and
      matching ``window_size`` (plus optional ``stride <= window_size`` and
      ``dilation`` with ``window_size * dilation <= grid_shape``). Each token
      attends to its strided, dilated Cartesian neighborhood window; setting
      ``causal=True`` additionally enforces ``j <= i``.

    The operator is parameter-free and does not support incremental
    ``InferenceCache`` streaming.
    """

    def __init__(
        self,
        heads,
        kv_heads=0,
        head_dim=0,
        pattern="topk",
        block_size=16,
        top_k=2,
        block_sizes=(),
        grid_shape=(),
        sink_frames=1,
        causal=True,
        qk_scale=0.0,
        logit_softcap=0.0,
        dropout=0.0,
        window_size=(),
        stride=(),
        dilation=(),
        v_head_dim=0,
        *,
        input_shapes=None,
    ):
        super().__init__()
        self.heads = int(heads)
        if self.heads < 1:
            raise HNDLError("E_ARGUMENT", f"block_sparse_attention heads must be >= 1, got {self.heads}")
        kv_heads = 0 if kv_heads is None else int(kv_heads)
        self.kv_heads = kv_heads if kv_heads > 0 else self.heads
        if self.heads % self.kv_heads != 0:
            raise HNDLError(
                "E_CONSTRAINT",
                f"block_sparse_attention heads={self.heads} must be divisible by kv_heads={self.kv_heads}",
            )
        head_dim = 0 if head_dim is None else int(head_dim)
        v_head_dim = 0 if v_head_dim is None else int(v_head_dim)
        qk_scale = 0.0 if qk_scale is None else float(qk_scale)
        logit_softcap = 0.0 if logit_softcap is None else float(logit_softcap)

        self.pattern = str(pattern)
        if self.pattern not in ("topk", "block_causal", "radial", "staircase", "neighborhood"):
            raise HNDLError(
                "E_ARGUMENT",
                "block_sparse_attention pattern must be 'topk', 'block_causal', 'radial', 'staircase', "
                f"or 'neighborhood', got {self.pattern!r}",
            )
        self.block_size = int(block_size)
        self.top_k = int(top_k)
        self.block_sizes = tuple(int(v) for v in block_sizes)
        self.grid_shape = tuple(int(v) for v in grid_shape)
        self.sink_frames = int(sink_frames)
        self.causal = bool(causal)
        self.qk_scale = qk_scale
        self.logit_softcap = logit_softcap
        self.dropout = float(dropout)
        self.window_size = tuple(int(v) for v in window_size)
        self.stride = tuple(int(v) for v in stride)
        self.dilation = tuple(int(v) for v in dilation)

        _validate({
            "heads": self.heads,
            "kv_heads": self.kv_heads,
            "pattern": self.pattern,
            "block_size": self.block_size,
            "top_k": self.top_k,
            "block_sizes": self.block_sizes,
            "grid_shape": self.grid_shape,
            "sink_frames": self.sink_frames,
            "causal": self.causal,
            "window_size": self.window_size,
            "stride": self.stride,
            "dilation": self.dilation,
        })

        if input_shapes is not None:
            if "block_scores" in input_shapes and self.pattern != "topk":
                raise HNDLError(
                    "E_ARGUMENT",
                    f"block_sparse_attention block_scores is only valid for pattern='topk', got {self.pattern!r}",
                )
            dq = int(input_shapes["q"][2])
            dk = int(input_shapes["k"][2])
            dv = int(input_shapes["v"][2])
            self.head_dim = head_dim if head_dim > 0 else (dq // self.heads)
            self.v_head_dim = v_head_dim if v_head_dim > 0 else (dv // self.kv_heads)
            if dq != self.heads * self.head_dim or dk != self.kv_heads * self.head_dim:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"block_sparse_attention Q/K widths ({dq}, {dk}) conflict with "
                    f"heads={self.heads}, kv_heads={self.kv_heads}, head_dim={self.head_dim}",
                )
            if dv != self.kv_heads * self.v_head_dim:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"block_sparse_attention V width {dv} conflicts with "
                    f"kv_heads={self.kv_heads}, v_head_dim={self.v_head_dim}",
                )
        else:
            self.head_dim = head_dim
            self.v_head_dim = v_head_dim

        self._mask_cache = {}

    def _apply(self, fn, recurse=True):
        res = super()._apply(fn, recurse=recurse)
        self._mask_cache.clear()
        if getattr(self, "_hndl_flex_attention", False):
            clear_attention_cache(self)
        return res

    def _get_static_bias(self, positions, device, dtype):
        frozen = self._buffers.get("_frozen_attn_mask")
        if frozen is not None and frozen.device == device and frozen.shape == (positions, positions):
            return frozen if frozen.dtype == dtype else frozen.to(dtype=dtype)
        if torch.compiler.is_compiling():
            if self.pattern == "block_causal":
                return _block_causal_bias(self.block_sizes, device, dtype)
            if self.pattern == "staircase":
                return _staircase_bias(positions, self.block_size, device, dtype)
            if self.pattern == "neighborhood":
                return _neighborhood_bias(
                    self.grid_shape, self.window_size, self.stride, self.dilation, self.causal, device, dtype
                )
            return _radial_bias(self.grid_shape, self.sink_frames, self.causal, device, dtype)
        key = (
            self.pattern,
            positions if self.pattern == "staircase" else 0,
            self.block_size if self.pattern == "staircase" else 0,
            self.block_sizes,
            self.grid_shape,
            self.window_size,
            self.stride,
            self.dilation,
            self.sink_frames,
            self.causal,
            str(device),
            dtype,
        )
        cached = self._mask_cache.get(key)
        if cached is None:
            with torch.inference_mode(False), torch.no_grad():
                if self.pattern == "block_causal":
                    cached = _block_causal_bias(self.block_sizes, device, dtype)
                elif self.pattern == "staircase":
                    cached = _staircase_bias(positions, self.block_size, device, dtype)
                elif self.pattern == "neighborhood":
                    cached = _neighborhood_bias(
                        self.grid_shape, self.window_size, self.stride, self.dilation, self.causal, device, dtype
                    )
                else:
                    cached = _radial_bias(self.grid_shape, self.sink_frames, self.causal, device, dtype)
            self._mask_cache[key] = cached
        return cached

    def _flex_mask_spec(self, positions, device):
        if self.pattern == "block_causal":
            counts = torch.tensor(self.block_sizes, device=device, dtype=torch.int64)
            block_ids = torch.repeat_interleave(
                torch.arange(len(self.block_sizes), device=device, dtype=torch.int64), counts
            )

            def allowed(batch, head, q_idx, k_idx):
                return block_ids[k_idx] <= block_ids[q_idx]

            return allowed, ("block_causal", self.block_sizes)

        if self.pattern == "staircase":
            half = positions // 2
            block_size = self.block_size

            def allowed(batch, head, q_idx, k_idx):
                qi = q_idx < half
                kj = k_idx < half
                bi = (q_idx % half) // block_size
                bj = (k_idx % half) // block_size
                return (qi & kj & (bi == bj)) | (qi & (~kj) & (bj < bi)) | ((~qi) & (~kj) & (bj <= bi))

            return allowed, ("staircase", positions, block_size)

        if self.pattern == "neighborhood":
            grid = self.grid_shape
            ndim = len(grid)
            eff_stride = self.stride if self.stride else (1,) * ndim
            eff_dilation = self.dilation if self.dilation else (1,) * ndim
            total = math.prod(grid)
            idx = torch.arange(total, device=device, dtype=torch.int64)
            coords = []
            rem_t = idx
            for axis in range(ndim):
                prod_after = math.prod(grid[axis + 1 :]) if axis + 1 < ndim else 1
                coords.append(rem_t // prod_after)
                rem_t = rem_t % prod_after
            rems = []
            subs = []
            starts = []
            wins = tuple(self.window_size)
            for g, w, st, dl in zip(grid, wins, eff_stride, eff_dilation):
                ax = torch.arange(g, device=device, dtype=torch.int64)
                r = ax % dl
                sub = ax // dl
                sub_len = (g - 1 - r) // dl + 1
                grp = sub // st
                raw_start = grp * st + (st // 2) - (w // 2)
                start = torch.minimum(raw_start.clamp(min=0), sub_len - w)
                rems.append(r)
                subs.append(sub)
                starts.append(start)
            causal = self.causal

            if ndim == 1:
                c0, r0, s0, st0, w0 = coords[0], rems[0], subs[0], starts[0], wins[0]

                def allowed(batch, head, q_idx, k_idx):
                    qc0, kc0 = c0[q_idx], c0[k_idx]
                    ok = (r0[qc0] == r0[kc0]) & (s0[kc0] >= st0[qc0]) & (s0[kc0] < st0[qc0] + w0)
                    return (ok & (k_idx <= q_idx)) if causal else ok
            elif ndim == 2:
                c0, r0, s0, st0, w0 = coords[0], rems[0], subs[0], starts[0], wins[0]
                c1, r1, s1, st1, w1 = coords[1], rems[1], subs[1], starts[1], wins[1]

                def allowed(batch, head, q_idx, k_idx):
                    qc0, kc0 = c0[q_idx], c0[k_idx]
                    qc1, kc1 = c1[q_idx], c1[k_idx]
                    ok0 = (r0[qc0] == r0[kc0]) & (s0[kc0] >= st0[qc0]) & (s0[kc0] < st0[qc0] + w0)
                    ok1 = (r1[qc1] == r1[kc1]) & (s1[kc1] >= st1[qc1]) & (s1[kc1] < st1[qc1] + w1)
                    ok = ok0 & ok1
                    return (ok & (k_idx <= q_idx)) if causal else ok
            else:
                c0, r0, s0, st0, w0 = coords[0], rems[0], subs[0], starts[0], wins[0]
                c1, r1, s1, st1, w1 = coords[1], rems[1], subs[1], starts[1], wins[1]
                c2, r2, s2, st2, w2 = coords[2], rems[2], subs[2], starts[2], wins[2]

                def allowed(batch, head, q_idx, k_idx):
                    qc0, kc0 = c0[q_idx], c0[k_idx]
                    qc1, kc1 = c1[q_idx], c1[k_idx]
                    qc2, kc2 = c2[q_idx], c2[k_idx]
                    ok0 = (r0[qc0] == r0[kc0]) & (s0[kc0] >= st0[qc0]) & (s0[kc0] < st0[qc0] + w0)
                    ok1 = (r1[qc1] == r1[kc1]) & (s1[kc1] >= st1[qc1]) & (s1[kc1] < st1[qc1] + w1)
                    ok2 = (r2[qc2] == r2[kc2]) & (s2[kc2] >= st2[qc2]) & (s2[kc2] < st2[qc2] + w2)
                    ok = ok0 & ok1 & ok2
                    return (ok & (k_idx <= q_idx)) if causal else ok

            return allowed, ("neighborhood", grid, wins, eff_stride, eff_dilation, causal)

        frames, height, width = self.grid_shape
        total = frames * height * width
        spatial = height * width
        max_band = int(math.floor(math.log2(max(frames - 1, 1))))
        h_spans_list, w_spans_list = _radial_band_spans(height, width, max_band)
        h_spans = torch.tensor(h_spans_list, device=device, dtype=torch.int64)
        w_spans = torch.tensor(w_spans_list, device=device, dtype=torch.int64)
        f_idx = torch.arange(frames, device=device, dtype=torch.int64)
        df = (f_idx[:, None] - f_idx[None, :]).abs().clamp_min(1)
        band_table = torch.floor(torch.log2(df.to(torch.float32))).to(torch.int64).clamp_max(max_band)
        idx = torch.arange(total, device=device, dtype=torch.int64)
        f_of_t = idx // spatial
        rem = idx % spatial
        r_of_t = rem // width
        c_of_t = rem % width
        sink_frames = self.sink_frames
        causal = self.causal

        def allowed(batch, head, q_idx, k_idx):
            fq = f_of_t[q_idx]
            fk = f_of_t[k_idx]
            band = band_table[fq, fk]
            hs = h_spans[band]
            ws = w_spans[band]
            spatial_ok = ((r_of_t[q_idx] // hs) == (r_of_t[k_idx] // hs)) & (
                (c_of_t[q_idx] // ws) == (c_of_t[k_idx] // ws)
            )
            ok = (fk < sink_frames) | (fq == fk) | spatial_ok
            if causal:
                ok = ok & (k_idx <= q_idx)
            return ok

        return allowed, ("radial", self.grid_shape, self.sink_frames, self.causal)

    def _forward_topk(self, q, k, v, block_scores, head_dim, v_head_dim, scale):
        batch, positions, _ = q.shape
        heads = self.heads
        kv_heads = self.kv_heads
        repeats = heads // kv_heads
        block_size = self.block_size

        qh = _split_heads(q, heads, head_dim)
        kh = _split_heads(k, kv_heads, head_dim)
        vh = _split_heads(v, kv_heads, v_head_dim)

        group_scores, k_blocks, n_blk, pad = _compute_topk_group_scores(
            qh, kh, block_scores, heads, kv_heads, head_dim, block_size, positions
        )
        v_pad = F.pad(vh, (0, 0, 0, pad)) if pad > 0 else vh
        v_blocks = v_pad.reshape(batch, kv_heads, n_blk, block_size, v_head_dim)

        sel_blocks, key_valid = _select_topk_blocks(
            group_scores, positions, block_size, self.top_k, self.causal, n_blk
        )
        k_tot = sel_blocks.shape[-1]
        m_keys = k_tot * block_size

        bh = batch * kv_heads
        k_flat = k_blocks.reshape(bh, n_blk, block_size * head_dim)
        v_flat = v_blocks.reshape(bh, n_blk, block_size * v_head_dim)
        base_idx = sel_blocks.reshape(bh, positions * k_tot).unsqueeze(-1)
        k_gather_idx = base_idx.expand(bh, positions * k_tot, block_size * head_dim)
        v_gather_idx = k_gather_idx if v_head_dim == head_dim else base_idx.expand(
            bh, positions * k_tot, block_size * v_head_dim
        )
        k_gathered = torch.gather(k_flat, 1, k_gather_idx).reshape(batch, kv_heads, positions, m_keys, head_dim)
        v_gathered = torch.gather(v_flat, 1, v_gather_idx).reshape(batch, kv_heads, positions, m_keys, v_head_dim)

        # Group queries by KV head: [B, H_kv, T, G, D_h]
        q_grouped = q.view(batch, positions, kv_heads, repeats, head_dim).transpose(1, 2)
        scores = torch.matmul(q_grouped, k_gathered.transpose(-2, -1)) * scale  # [B, H_kv, T, G, M]
        if self.logit_softcap > 0.0:
            scores = self.logit_softcap * torch.tanh(scores / self.logit_softcap)
        scores = scores.masked_fill(~key_valid.unsqueeze(-2), float("-inf"))
        if scores.dtype in (torch.float16, torch.bfloat16):
            weights = scores.softmax(dim=-1, dtype=torch.float32).to(scores.dtype)
        else:
            weights = scores.softmax(dim=-1)
        if self.dropout > 0.0 and self.training:
            weights = F.dropout(weights, p=self.dropout)
        attended = torch.matmul(weights, v_gathered)  # [B, H_kv, T, G, D_v]
        return attended.transpose(1, 2).reshape(batch, positions, heads * v_head_dim)

    def _forward_static_mask(self, q, k, v, head_dim, v_head_dim, scale):
        batch, positions, _ = q.shape
        heads = self.heads
        kv_heads = self.kv_heads

        if self.pattern == "block_causal":
            expected_t = sum(self.block_sizes)
            if positions != expected_t:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"block_sparse_attention block_sizes={self.block_sizes} sums to {expected_t}, got T={positions}",
                )
        elif self.pattern == "staircase":
            if positions < 2 or positions % 2 != 0:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"block_sparse_attention pattern='staircase' requires even sequence length 2*T >= 2, got T={positions}",
                )
        else:
            expected_t = math.prod(self.grid_shape)
            if positions != expected_t:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"block_sparse_attention grid_shape={self.grid_shape} covers {expected_t} tokens, got T={positions}",
                )

        qh = _split_heads(q, heads, head_dim)
        kh = _split_heads(k, kv_heads, head_dim)
        vh = _split_heads(v, kv_heads, v_head_dim)
        fwad_active = _is_forward_ad_active(qh, kh, vh)

        if (
            self.qk_scale == 0.0
            and head_dim == v_head_dim
            and not fwad_active
            and getattr(self, "_hndl_flex_attention", False)
        ):
            mask_mod, mask_key = self._flex_mask_spec(positions, q.device)
            fused = custom_block_attention(
                qh,
                kh,
                vh,
                mask_mod=mask_mod,
                mask_key=mask_key,
                softcap=self.logit_softcap,
                dropout_p=self.dropout if self.training else 0.0,
                owner=self,
            )
            if fused is not None:
                return fused.transpose(1, 2).reshape(batch, positions, heads * v_head_dim)

        bias = self._get_static_bias(positions, q.device, qh.dtype)

        if self.logit_softcap > 0.0 or fwad_active:
            if kv_heads != heads:
                repeats = heads // kv_heads
                q_view = qh.view(batch, kv_heads, repeats, positions, head_dim)
                k_view = kh.unsqueeze(2).transpose(-2, -1)
                scores = (q_view @ k_view) * scale
                if self.logit_softcap > 0.0:
                    scores = self.logit_softcap * torch.tanh(scores / self.logit_softcap)
                scores = scores + bias.view(1, 1, 1, positions, positions)
                if scores.dtype in (torch.float16, torch.bfloat16):
                    weights = scores.softmax(dim=-1, dtype=torch.float32).to(scores.dtype)
                else:
                    weights = scores.softmax(dim=-1)
                if self.dropout > 0.0 and self.training:
                    weights = F.dropout(weights, p=self.dropout)
                attended = (weights @ vh.unsqueeze(2)).view(batch, heads, positions, v_head_dim)
            else:
                scores = (qh @ kh.transpose(-2, -1)) * scale
                if self.logit_softcap > 0.0:
                    scores = self.logit_softcap * torch.tanh(scores / self.logit_softcap)
                scores = scores + bias
                if scores.dtype in (torch.float16, torch.bfloat16):
                    weights = scores.softmax(dim=-1, dtype=torch.float32).to(scores.dtype)
                else:
                    weights = scores.softmax(dim=-1)
                if self.dropout > 0.0 and self.training:
                    weights = F.dropout(weights, p=self.dropout)
                attended = weights @ vh
        else:
            attended = F.scaled_dot_product_attention(
                qh,
                kh,
                vh,
                attn_mask=bias,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=False,
                scale=scale,
                enable_gqa=(kv_heads != heads),
            )
        return attended.transpose(1, 2).reshape(batch, positions, heads * v_head_dim)

    def forward(self, q, k, v, block_scores=None):
        batch, positions, dq = q.shape
        if k.shape[0] != batch or v.shape[0] != batch or k.shape[1] != positions or v.shape[1] != positions:
            raise HNDLError(
                "E_CONSTRAINT",
                f"block_sparse_attention requires matching (B, T) across q, k, v; "
                f"got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}",
            )
        if block_scores is not None and self.pattern != "topk":
            raise HNDLError(
                "E_ARGUMENT",
                f"block_sparse_attention block_scores is only valid for pattern='topk', got pattern={self.pattern!r}",
            )
        head_dim = self.head_dim or (dq // self.heads)
        v_head_dim = self.v_head_dim or (v.shape[2] // self.kv_heads)
        if dq != self.heads * head_dim or k.shape[2] != self.kv_heads * head_dim:
            raise HNDLError(
                "E_CONSTRAINT",
                f"block_sparse_attention Q/K widths ({dq}, {k.shape[2]}) conflict with "
                f"heads={self.heads}, kv_heads={self.kv_heads}, head_dim={head_dim}",
            )
        if v.shape[2] != self.kv_heads * v_head_dim:
            raise HNDLError(
                "E_CONSTRAINT",
                f"block_sparse_attention V width {v.shape[2]} conflicts with "
                f"kv_heads={self.kv_heads}, v_head_dim={v_head_dim}",
            )
        if not torch.compiler.is_compiling() and (batch == 0 or positions == 0):
            return q.new_zeros((batch, positions, self.heads * v_head_dim))

        scale = self.qk_scale if self.qk_scale > 0.0 else (1.0 / math.sqrt(head_dim))
        if self.pattern == "topk":
            return self._forward_topk(q, k, v, block_scores, head_dim, v_head_dim, scale)
        return self._forward_static_mask(q, k, v, head_dim, v_head_dim, scale)

    def extra_repr(self):
        parts = [f"heads={self.heads}", f"pattern={self.pattern!r}"]
        if self.kv_heads != self.heads:
            parts.append(f"kv_heads={self.kv_heads}")
        if self.head_dim:
            parts.append(f"head_dim={self.head_dim}")
        if self.v_head_dim and self.v_head_dim != self.head_dim:
            parts.append(f"v_head_dim={self.v_head_dim}")
        if self.pattern == "topk":
            parts.append(f"block_size={self.block_size}, top_k={self.top_k}")
        elif self.pattern == "block_causal":
            parts.append(f"block_sizes={self.block_sizes!r}")
        elif self.pattern == "staircase":
            parts.append(f"block_size={self.block_size}")
        elif self.pattern == "neighborhood":
            parts.append(f"grid_shape={self.grid_shape!r}, window_size={self.window_size!r}")
            if self.stride:
                parts.append(f"stride={self.stride!r}")
            if self.dilation:
                parts.append(f"dilation={self.dilation!r}")
        else:
            parts.append(f"grid_shape={self.grid_shape!r}, sink_frames={self.sink_frames}")
        parts.append(f"causal={self.causal}")
        if self.qk_scale > 0.0:
            parts.append(f"qk_scale={self.qk_scale}")
        if self.logit_softcap > 0.0:
            parts.append(f"logit_softcap={self.logit_softcap}")
        if self.dropout > 0.0:
            parts.append(f"dropout={self.dropout}")
        return ", ".join(parts)
