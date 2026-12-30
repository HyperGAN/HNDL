"""Unified composable block-sparse attention (MoBA/NSA top-k, VAR/Infinity block-causal, MIT Radial 3D)."""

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


def _static_bias_from_allowed(allowed, dtype):
    return torch.zeros(allowed.shape, device=allowed.device, dtype=dtype).masked_fill_(~allowed, float("-inf"))


def _block_causal_bias(block_sizes, device, dtype):
    return _static_bias_from_allowed(_block_causal_allowed(block_sizes, device), dtype)


def _radial_bias(grid_shape, sink_frames, causal, device, dtype):
    return _static_bias_from_allowed(_radial_allowed(grid_shape, sink_frames, causal, device), dtype)


def _validate_block_scores(block_scores, batch, heads, kv_heads, positions, n_blk):
    if block_scores.ndim != 4:
        raise HNDLError(
            "E_RANK",
            f"block_sparse_attention block_scores must have rank 4 [B, H_kv|H, T, N_blk], got rank {block_scores.ndim}",
        )
    if (
        block_scores.shape[0] != batch
        or block_scores.shape[1] not in (kv_heads, heads)
        or block_scores.shape[2] != positions
        or block_scores.shape[3] != n_blk
    ):
        raise HNDLError(
            "E_CONSTRAINT",
            f"block_sparse_attention block_scores shape {tuple(block_scores.shape)} does not match "
            f"(B={batch}, {kv_heads}|{heads}, T={positions}, N_blk={n_blk})",
        )


def _is_forward_ad_active(*tensors):
    if torch.compiler.is_compiling():
        return False
    for tensor in tensors:
        if torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None:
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
        if block_scores.shape[1] == heads and heads != kv_heads:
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

    if pattern == "topk":
        if block_sizes:
            raise HNDLError("E_ARGUMENT", "block_sizes is only valid when pattern='block_causal'")
        if grid_shape:
            raise HNDLError("E_ARGUMENT", "grid_shape is only valid when pattern='radial'")
        if sink_frames != 1:
            raise HNDLError("E_ARGUMENT", "sink_frames is only valid when pattern='radial'")
    elif pattern == "block_causal":
        if not block_sizes:
            raise HNDLError("E_ARGUMENT", "pattern='block_causal' requires a non-empty block_sizes tuple")
        if not causal:
            raise HNDLError("E_ARGUMENT", "pattern='block_causal' requires causal=True")
        if grid_shape:
            raise HNDLError("E_ARGUMENT", "grid_shape is only valid when pattern='radial'")
        if sink_frames != 1:
            raise HNDLError("E_ARGUMENT", "sink_frames is only valid when pattern='radial'")
        if block_size != 16:
            raise HNDLError("E_ARGUMENT", "block_size is only valid when pattern='topk'")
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
            raise HNDLError("E_ARGUMENT", "block_size is only valid when pattern='topk'")
        if top_k != 2:
            raise HNDLError("E_ARGUMENT", "top_k is only valid when pattern='topk'")


def _relation(s):
    heads = s.args["heads"]
    kv_heads = s.args.get("kv_heads", 0)
    eff_kv = kv_heads if kv_heads > 0 else heads
    if heads % eff_kv != 0:
        s.error("E_CONSTRAINT", f"block_sparse_attention heads={heads} must be divisible by kv_heads={eff_kv}")

    head_dim_arg = s.args.get("head_dim", 0)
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
            if bs_s[1] is not None and bs_s[1] not in (eff_kv, heads):
                s.error(
                    "E_CONSTRAINT",
                    f"block_sparse_attention block_scores head axis must be kv_heads={eff_kv} or heads={heads}, "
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
    elif pattern == "radial":
        expected_t = grid_shape[0] * grid_shape[1] * grid_shape[2]
        if t_val is not None and t_val != expected_t:
            s.error(
                "E_CONSTRAINT",
                f"block_sparse_attention grid_shape={grid_shape} covers {expected_t} tokens, but sequence has T={t_val}",
            )
        t_val = expected_t

    if t_val is not None:
        for port in ("q", "k", "v", "out"):
            s.axis(port, 1, t_val)
        if has_scores:
            s.axis("block_scores", 2, t_val)
            s.axis("block_scores", 3, math.ceil(t_val / block_size))

    # Bidirectional head_dim inference across q, k, v, out.
    if head_dim_arg > 0:
        hd = head_dim_arg
        s.axis("q", 2, heads * hd)
        s.axis("out", 2, heads * hd)
        s.axis("k", 2, eff_kv * hd)
        s.axis("v", 2, eff_kv * hd)
    else:
        inferred = []
        for port, count in (("q", heads), ("out", heads), ("k", eff_kv), ("v", eff_kv)):
            sh = s.shape(port)
            if sh is not None and sh[2] is not None:
                if sh[2] % count != 0:
                    s.error(
                        "E_CONSTRAINT",
                        f"block_sparse_attention {port} width {sh[2]} must be divisible by {count}",
                    )
                inferred.append(sh[2] // count)
        if len(set(inferred)) > 1:
            s.error("E_CONSTRAINT", f"block_sparse_attention inferred conflicting head_dim values: {inferred}")
        if inferred:
            hd = inferred[0]
            s.axis("q", 2, heads * hd)
            s.axis("out", 2, heads * hd)
            s.axis("k", 2, eff_kv * hd)
            s.axis("v", 2, eff_kv * hd)


def _reference(module):
    """Explicit dense [B, H, T, T] masked matmul attention oracle for all sparsity patterns."""

    def run(q, k, v, block_scores=None):
        batch, positions, dq = q.shape
        heads = module.heads
        kv_heads = module.kv_heads
        head_dim = module.head_dim or (dq // heads)
        scale = module.qk_scale if module.qk_scale > 0.0 else (1.0 / math.sqrt(head_dim))

        qh = _split_heads(q, heads, head_dim)
        kh = _split_heads(k, kv_heads, head_dim)
        vh = _split_heads(v, kv_heads, head_dim)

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
        return attended.transpose(1, 2).reshape(batch, positions, heads * head_dim)

    return run


@operator(
    "block_sparse_attention",
    summary="Unified composable block-sparse attention on pre-projected Q, K, V supporting MoBA/NSA top-k, VAR/Infinity block-causal, and MIT Radial 3D patterns.",
    shape="q[B, T, D_q], k[B, T, D_kv], v[B, T, D_kv], block_scores? -> out[B, T, D_q]",
    relation=_relation,
    validate=_validate,
    shape_text="q[B, T, heads*head_dim], k[B, T, kv_heads*head_dim], v[B, T, kv_heads*head_dim], "
               "optional block_scores[B, kv_heads|heads, T, ceil(T/block_size)] (pattern='topk' only) "
               "-> out[B, T, heads*head_dim]",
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
            help="Per-head dimension override; 0 infers from q/k/v widths.",
        ),
        "pattern": Arg(
            str,
            "topk",
            choices=("topk", "block_causal", "radial"),
            positional=False,
            help="Block sparsity mode: 'topk' (MoBA/NSA), 'block_causal' (VAR/Infinity), or 'radial' (3D video).",
        ),
        "block_size": Arg(
            int,
            16,
            min=1,
            positional=False,
            help="Key/value block size for pattern='topk'.",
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
            help="3D video grid (F, H, W) with F * H * W == T for pattern='radial'.",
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
                 "required True for 'block_causal'; causal vs bidirectional for 'radial').",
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
    ],
    category="sequence",
)
class BlockSparseAttention(nn.Module):
    """Unified composable block-sparse attention on pre-projected sequences
    ``q[B, T, heads*head_dim]``, ``k[B, T, kv_heads*head_dim]``, and
    ``v[B, T, kv_heads*head_dim]``.

    Supports three general block-sparsity patterns covering five SOTA families:

    - **``pattern="topk"`` (Moonshot MoBA arXiv:2502.13189 & DeepSeek NSA arXiv:2502.11089)**:
      partitions ``K, V`` into ``N_blk = ceil(T / block_size)`` blocks. When
      ``block_scores`` is omitted, computes mean-pooled block key centroids
      ``mean(K_b)`` (normalized by valid token count on non-divisible trailing
      blocks) and GQA-group-averaged query-centroid scores. When ``block_scores``
      is supplied (``[B, kv_heads, T, N_blk]`` or ``[B, heads, T, N_blk]``),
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
        qk_scale = 0.0 if qk_scale is None else float(qk_scale)
        logit_softcap = 0.0 if logit_softcap is None else float(logit_softcap)

        self.pattern = str(pattern)
        if self.pattern not in ("topk", "block_causal", "radial"):
            raise HNDLError(
                "E_ARGUMENT",
                f"block_sparse_attention pattern must be 'topk', 'block_causal', or 'radial', got {self.pattern!r}",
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
            if dq != self.heads * self.head_dim or dk != self.kv_heads * self.head_dim or dv != self.kv_heads * self.head_dim:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"block_sparse_attention Q/K/V widths ({dq}, {dk}, {dv}) conflict with "
                    f"heads={self.heads}, kv_heads={self.kv_heads}, head_dim={self.head_dim}",
                )
        else:
            self.head_dim = head_dim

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
            return _radial_bias(self.grid_shape, self.sink_frames, self.causal, device, dtype)
        key = (self.pattern, self.block_sizes, self.grid_shape, self.sink_frames, self.causal, str(device), dtype)
        cached = self._mask_cache.get(key)
        if cached is None:
            with torch.inference_mode(False), torch.no_grad():
                if self.pattern == "block_causal":
                    cached = _block_causal_bias(self.block_sizes, device, dtype)
                else:
                    cached = _radial_bias(self.grid_shape, self.sink_frames, self.causal, device, dtype)
            self._mask_cache[key] = cached
        return cached

    def _flex_mask_spec(self, device):
        if self.pattern == "block_causal":
            counts = torch.tensor(self.block_sizes, device=device, dtype=torch.int64)
            block_ids = torch.repeat_interleave(
                torch.arange(len(self.block_sizes), device=device, dtype=torch.int64), counts
            )

            def allowed(batch, head, q_idx, k_idx):
                return block_ids[k_idx] <= block_ids[q_idx]

            return allowed, ("block_causal", self.block_sizes)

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

    def _forward_topk(self, q, k, v, block_scores, head_dim, scale):
        batch, positions, _ = q.shape
        heads = self.heads
        kv_heads = self.kv_heads
        repeats = heads // kv_heads
        block_size = self.block_size

        qh = _split_heads(q, heads, head_dim)
        kh = _split_heads(k, kv_heads, head_dim)
        vh = _split_heads(v, kv_heads, head_dim)

        group_scores, k_blocks, n_blk, pad = _compute_topk_group_scores(
            qh, kh, block_scores, heads, kv_heads, head_dim, block_size, positions
        )
        v_pad = F.pad(vh, (0, 0, 0, pad)) if pad > 0 else vh
        v_blocks = v_pad.reshape(batch, kv_heads, n_blk, block_size, head_dim)

        sel_blocks, key_valid = _select_topk_blocks(
            group_scores, positions, block_size, self.top_k, self.causal, n_blk
        )
        k_tot = sel_blocks.shape[-1]
        m_keys = k_tot * block_size

        bh = batch * kv_heads
        k_flat = k_blocks.reshape(bh, n_blk, block_size * head_dim)
        v_flat = v_blocks.reshape(bh, n_blk, block_size * head_dim)
        gather_idx = sel_blocks.reshape(bh, positions * k_tot).unsqueeze(-1).expand(
            bh, positions * k_tot, block_size * head_dim
        )
        k_gathered = torch.gather(k_flat, 1, gather_idx).reshape(batch, kv_heads, positions, m_keys, head_dim)
        v_gathered = torch.gather(v_flat, 1, gather_idx).reshape(batch, kv_heads, positions, m_keys, head_dim)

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
        attended = torch.matmul(weights, v_gathered)  # [B, H_kv, T, G, D_h]
        return attended.transpose(1, 2).reshape(batch, positions, heads * head_dim)

    def _forward_static_mask(self, q, k, v, head_dim, scale):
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
        else:
            expected_t = self.grid_shape[0] * self.grid_shape[1] * self.grid_shape[2]
            if positions != expected_t:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"block_sparse_attention grid_shape={self.grid_shape} covers {expected_t} tokens, got T={positions}",
                )

        qh = _split_heads(q, heads, head_dim)
        kh = _split_heads(k, kv_heads, head_dim)
        vh = _split_heads(v, kv_heads, head_dim)

        if self.qk_scale == 0.0 and getattr(self, "_hndl_flex_attention", False):
            mask_mod, mask_key = self._flex_mask_spec(q.device)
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
                return fused.transpose(1, 2).reshape(batch, positions, heads * head_dim)

        bias = self._get_static_bias(positions, q.device, qh.dtype)

        if self.logit_softcap > 0.0 or _is_forward_ad_active(qh, kh, vh):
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
                attended = (weights @ vh.unsqueeze(2)).view(batch, heads, positions, head_dim)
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
        return attended.transpose(1, 2).reshape(batch, positions, heads * head_dim)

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
        if dq != self.heads * head_dim or k.shape[2] != self.kv_heads * head_dim or v.shape[2] != self.kv_heads * head_dim:
            raise HNDLError(
                "E_CONSTRAINT",
                f"block_sparse_attention Q/K/V widths ({dq}, {k.shape[2]}, {v.shape[2]}) conflict with "
                f"heads={self.heads}, kv_heads={self.kv_heads}, head_dim={head_dim}",
            )
        if not torch.compiler.is_compiling() and (batch == 0 or positions == 0):
            return q.new_zeros((batch, positions, self.heads * head_dim))

        scale = self.qk_scale if self.qk_scale > 0.0 else (1.0 / math.sqrt(head_dim))
        if self.pattern == "topk":
            return self._forward_topk(q, k, v, block_scores, head_dim, scale)
        return self._forward_static_mask(q, k, v, head_dim, scale)

    def extra_repr(self):
        parts = [f"heads={self.heads}", f"pattern={self.pattern!r}"]
        if self.kv_heads != self.heads:
            parts.append(f"kv_heads={self.kv_heads}")
        if self.head_dim:
            parts.append(f"head_dim={self.head_dim}")
        if self.pattern == "topk":
            parts.append(f"block_size={self.block_size}, top_k={self.top_k}")
        elif self.pattern == "block_causal":
            parts.append(f"block_sizes={self.block_sizes!r}")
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
