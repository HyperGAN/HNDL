import math

import torch
from torch import nn
from torch.nn import functional as F

from ..inference import _decode_mask, _get_kv_reuse, _kv_append
from ..kernels._dispatch import dispatch_kernel, has_kernel_dispatch
from ._attention_backend import clear_attention_cache, specialized_attention
from ._packing import clear_packed_cache, project
from ..errors import HNDLError
from ..operator import PAIR, Arg, Example, operator
from ._equalized import EqualLinear
from .rms_norm import RMSNorm
from .rope import _cached_rope_tables, compute_rope_tables

ROPE_BASE = 10000.0


def _validate(args):
    height, width = args["spatial_shape"]
    window_mode = args.get("window_mode", "1d")
    window_size = args.get("window_size", 0)
    chunk_size = args.get("chunk_size", 0)
    if window_size > 0 and chunk_size > 0:
        raise HNDLError("E_ARGUMENT", "attention chunk_size cannot be combined with window_size")
    if window_mode == "2d":
        if args.get("causal"):
            raise HNDLError("E_ARGUMENT", "window_mode='2d' cannot be combined with causal=True")
        if window_size <= 0:
            raise HNDLError("E_ARGUMENT", "window_mode='2d' requires window_size > 0")
        if height < 1 or width < 1:
            raise HNDLError("E_ARGUMENT",
                            "window_mode='2d' requires spatial_shape=(H, W) with positive H and W")
    if args["relative_position_bias"]:
        if height < 1 or width < 1:
            raise HNDLError("E_ARGUMENT",
                            "relative_position_bias=True needs spatial_shape=(H, W) with positive H and W")
    elif height or width:
        if not args.get("rope") and window_mode != "2d":
            raise HNDLError("E_ARGUMENT",
                            "spatial_shape describes the token grid of relative_position_bias=True, rope=True, "
                            "or window_mode='2d'; set one of them or drop spatial_shape")
        if height < 1 or width < 1:
            raise HNDLError("E_ARGUMENT", "spatial_shape must have positive height and width")
    if not args.get("rope"):
        if args.get("rope_theta") != 10000.0:
            raise HNDLError("E_ARGUMENT", "rope_theta is only valid when rope=True")
        if args.get("rope_scaling", "none") != "none":
            raise HNDLError("E_ARGUMENT", "rope_scaling is only valid when rope=True")
        if args.get("rope_scale", 1.0) != 1.0:
            raise HNDLError("E_ARGUMENT", "rope_scale is only valid when rope=True")


def _relation(s):
    heads = s.args["heads"]
    kv_heads = s.args.get("kv_heads", 0)
    head_dim = s.args.get("head_dim", 0)
    if kv_heads > 0 and heads % kv_heads != 0:
        s.error("E_CONSTRAINT", f"heads={heads} must be divisible by kv_heads={kv_heads}")

    width = None
    positions = None
    for port in ("x", "out"):
        shape = s.shape(port)
        if shape is None or len(shape) != 3:
            continue
        if width is None and shape[2] is not None:
            width = shape[2]
        if positions is None and shape[1] is not None:
            positions = shape[1]
    grid_height, grid_width = s.args.get("spatial_shape") or (0, 0)
    axial_2d_rope = (
        bool(s.args.get("rope"))
        and not bool(s.args.get("relative_position_bias"))
        and (grid_height > 0 or grid_width > 0)
    )
    spatial_2d_window = s.args.get("window_mode", "1d") == "2d"
    if s.args.get("relative_position_bias") or axial_2d_rope or spatial_2d_window:
        if grid_height > 0 and grid_width > 0:
            tokens = grid_height * grid_width
            if positions is not None and positions != tokens:
                s.error("E_CONSTRAINT",
                        f"spatial_shape=({grid_height}, {grid_width}) covers {tokens} tokens, "
                        f"but the sequence has T={positions}")
            else:
                for port in ("x", "out"):
                    s.axis(port, 1, tokens)
    if width is None:
        return
    if head_dim == 0:
        if width % heads:
            s.error("E_CONSTRAINT", f"heads={heads} must divide the model width D={width}")
        effective_head_dim = width // heads
    else:
        effective_head_dim = head_dim
    if s.args.get("rope") and effective_head_dim % 2:
        s.error("E_CONSTRAINT",
                f"rope needs an even head dimension, got {effective_head_dim}")
    if axial_2d_rope and effective_head_dim % 4 != 0:
        s.error("E_CONSTRAINT",
                f"2D axial rope needs a head dimension divisible by 4, got {effective_head_dim}")


def _split_heads(tensor, heads, head_dim):
    batch, positions, _ = tensor.shape
    return tensor.view(batch, positions, heads, head_dim).transpose(1, 2)


def _rotate_half(tensor):
    half = tensor.shape[-1] // 2
    left, right = tensor[..., :half], tensor[..., half:]
    return torch.cat((-right, left), dim=-1)


def _rope_tables(positions, head_dim, device, dtype, theta=ROPE_BASE, rope_scaling="none", rope_scale=1.0, spatial_shape=(0, 0)):
    """``cos``/``sin`` of shape ``[1, 1, T, head_dim]`` for the rotate-half convention."""
    return compute_rope_tables(
        positions, head_dim, device, dtype,
        theta=theta, rope_scaling=rope_scaling, rope_scale=rope_scale, spatial_shape=spatial_shape,
    )


def _apply_rope(tensor, cos, sin):
    return tensor * cos + _rotate_half(tensor) * sin


def _relative_position_index(height, width):
    """The ``[T, T]`` table row of every (query, key) pair on a row-major ``H x W`` grid."""
    tokens = torch.arange(height * width)
    rows, columns = tokens // width, tokens % width
    row_offset = rows[:, None] - rows[None, :] + (height - 1)
    column_offset = columns[:, None] - columns[None, :] + (width - 1)
    return row_offset * (2 * width - 1) + column_offset


def _window_bias(positions, device, dtype, window_size, causal):
    indices = torch.arange(positions, device=device)
    diff = indices[:, None] - indices[None, :]
    blocked = ((diff < 0) | (diff >= window_size)) if causal else diff.abs() >= window_size
    return torch.zeros((positions, positions), device=device, dtype=dtype).masked_fill_(blocked, float("-inf"))


def _window_bias_2d(height, width, device, dtype, window_size):
    positions = height * width
    tokens = torch.arange(positions, device=device)
    rows = tokens // width
    cols = tokens % width
    blocked = ((rows[:, None] - rows[None, :]).abs() >= window_size) | (
        (cols[:, None] - cols[None, :]).abs() >= window_size
    )
    return torch.zeros((positions, positions), device=device, dtype=dtype).masked_fill_(blocked, float("-inf"))


def _local_window_2d_tables(height, width, window_size, device):
    """Separable 2D local-window gather indices and border validity masks."""
    radius = window_size - 1
    rows = torch.arange(height, device=device, dtype=torch.int64)
    cols = torch.arange(width, device=device, dtype=torch.int64)
    offs = torch.arange(-radius, radius + 1, device=device, dtype=torch.int64)
    r_raw = rows[:, None] + offs[None, :]
    c_raw = cols[:, None] + offs[None, :]
    row_valid = (r_raw >= 0) & (r_raw < height)
    col_valid = (c_raw >= 0) & (c_raw < width)
    row_idx = r_raw.clamp(0, height - 1).reshape(-1)
    col_idx = c_raw.clamp(0, width - 1).reshape(-1)
    return row_idx, col_idx, row_valid, col_valid


def _local_window_2d_rel_pos_index(height, width, window_size, device):
    """Shift-invariant relative-position table indices in (col_offset, row_offset) order."""
    radius = window_size - 1
    offs = torch.arange(-radius, radius + 1, device=device, dtype=torch.int64)
    dy = ((-offs) + (height - 1)).clamp(0, 2 * height - 2)
    dx = ((-offs) + (width - 1)).clamp(0, 2 * width - 2)
    return (dy[None, :] * (2 * width - 1) + dx[:, None]).reshape(-1)


def _causal_bias(positions, device, dtype):
    return torch.full((positions, positions), float("-inf"), device=device, dtype=dtype).triu(1)


def _chunk_blocked(positions, device, chunk_size, causal):
    indices = torch.arange(positions, device=device)
    same_chunk = (indices[:, None] // chunk_size) == (indices[None, :] // chunk_size)
    if causal:
        return (~same_chunk) | (indices[None, :] > indices[:, None])
    return ~same_chunk


def _chunk_bias(positions, device, dtype, chunk_size, causal):
    blocked = _chunk_blocked(positions, device, chunk_size, causal)
    return torch.zeros((positions, positions), device=device, dtype=dtype).masked_fill_(blocked, float("-inf"))


def _is_forward_ad_active(*tensors):
    if torch.compiler.is_compiling():
        return False
    for tensor in tensors:
        if tensor is not None and torch.autograd.forward_ad.unpack_dual(tensor).tangent is not None:
            return True
    return False


def _softmax_with_optional_sinks(scores, sinks):
    if sinks is not None:
        if scores.ndim == 5:
            batch, kv_heads, repeats, t_q, _ = scores.shape
            sink_logits = sinks.to(dtype=scores.dtype).view(1, kv_heads, repeats, 1, 1).expand(
                batch, kv_heads, repeats, t_q, 1
            )
        else:
            batch, heads, t_q, _ = scores.shape
            sink_logits = sinks.to(dtype=scores.dtype).view(1, heads, 1, 1).expand(batch, heads, t_q, 1)
        combined = torch.cat((scores, sink_logits), dim=-1)
        if combined.dtype in (torch.float16, torch.bfloat16):
            return combined.softmax(dim=-1, dtype=torch.float32)[..., :-1].to(scores.dtype)
        return combined.softmax(dim=-1)[..., :-1]
    if scores.dtype in (torch.float16, torch.bfloat16):
        return scores.softmax(dim=-1, dtype=torch.float32).to(scores.dtype)
    return scores.softmax(dim=-1)


def _kv_append_chunk(cache, state, key, value, chunk_size):
    capacity = min(cache.max_seq_len, chunk_size)
    if "key" not in state.tensors:
        state.tensors["key"] = key.new_empty(*key.shape[:-2], capacity, key.shape[-1])
        state.tensors["value"] = value.new_empty(*value.shape[:-2], capacity, value.shape[-1])
    offset = state.position
    count = key.shape[-2]
    end = offset + count
    chunk_start = (offset // chunk_size) * chunk_size
    hist_len = offset - chunk_start
    if hist_len + count <= chunk_size:
        state.tensors["key"][..., hist_len : hist_len + count, :].copy_(key)
        state.tensors["value"][..., hist_len : hist_len + count, :].copy_(value)
        vis_k = state.tensors["key"][..., : hist_len + count, :]
        vis_v = state.tensors["value"][..., : hist_len + count, :]
    else:
        if hist_len > 0:
            vis_k = torch.cat((state.tensors["key"][..., :hist_len, :], key), dim=-2)
            vis_v = torch.cat((state.tensors["value"][..., :hist_len, :], value), dim=-2)
        else:
            vis_k, vis_v = key, value
        next_hist = end % chunk_size
        if next_hist > 0:
            state.tensors["key"][..., :next_hist, :].copy_(vis_k[..., -next_hist:, :])
            state.tensors["value"][..., :next_hist, :].copy_(vis_v[..., -next_hist:, :])
    return vis_k, vis_v, chunk_start


def _reference(module):
    """Explicit ``softmax(QK^T / sqrt(head_dim) + bias + mask) V`` without a fused kernel."""
    def run(x):
        batch, positions, width = x.shape
        heads, head_dim = module.heads, module.head_dim
        kv_heads = getattr(module, "kv_heads", heads)
        q = _split_heads(module.q_proj(x), heads, head_dim)
        k = _split_heads(module.k_proj(x), kv_heads, head_dim)
        v = _split_heads(module.v_proj(x), kv_heads, head_dim)
        qk_norm = getattr(module, "qk_norm", "none")
        if qk_norm == "rms_norm":
            q, k = module.q_norm(q), module.k_norm(k)
        elif qk_norm == "l2_norm":
            eps = getattr(module, "eps", 1e-6)
            q = F.normalize(q, p=2, dim=-1, eps=eps)
            k = F.normalize(k, p=2, dim=-1, eps=eps)
        if module.rope:
            theta = getattr(module, "rope_theta", ROPE_BASE)
            rope_scaling = getattr(module, "rope_scaling", "none")
            rope_scale = getattr(module, "rope_scale", 1.0)
            spatial_shape = (0, 0) if getattr(module, "relative_position_bias", False) else getattr(module, "spatial_shape", (0, 0))
            cos, sin = _rope_tables(
                positions, head_dim, x.device, x.dtype,
                theta=theta, rope_scaling=rope_scaling, rope_scale=rope_scale, spatial_shape=spatial_shape,
            )
            q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        if kv_heads != heads:
            repeats = heads // kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)
        scores = q @ k.transpose(-2, -1) / math.sqrt(head_dim)
        logit_softcap = getattr(module, "logit_softcap", 0.0)
        if logit_softcap > 0.0:
            scores = logit_softcap * torch.tanh(scores / logit_softcap)
        if module.relative_position_bias:
            scores = scores + module.position_bias()
        window_size = getattr(module, "window_size", 0)
        window_mode = getattr(module, "window_mode", "1d")
        chunk_size = getattr(module, "chunk_size", 0)
        if module.causal or window_size > 0 or chunk_size > 0:
            if chunk_size > 0:
                blocked = _chunk_blocked(positions, x.device, chunk_size, module.causal)
            elif window_size > 0 and window_mode == "2d":
                _, grid_width = module.spatial_shape
                tokens = torch.arange(positions, device=x.device)
                rows = tokens // grid_width
                cols = tokens % grid_width
                blocked = ((rows[:, None] - rows[None, :]).abs() >= window_size) | (
                    (cols[:, None] - cols[None, :]).abs() >= window_size
                )
            else:
                i = torch.arange(positions, device=x.device)[:, None]
                j = torch.arange(positions, device=x.device)[None, :]
                diff = i - j
                blocked = torch.zeros(positions, positions, dtype=torch.bool, device=x.device)
                if module.causal:
                    blocked = blocked | (diff < 0)
                if window_size > 0:
                    blocked = blocked | (diff >= window_size if module.causal else diff.abs() >= window_size)
            scores = scores.masked_fill(blocked, float("-inf"))
        sinks = module.sinks if getattr(module, "attention_sinks", False) else None
        weights = _softmax_with_optional_sinks(scores, sinks)
        out = (weights @ v).transpose(1, 2)
        output_gate = getattr(module, "output_gate", "none")
        if output_gate == "head":
            out = out * torch.sigmoid(module.gate_proj(x)).unsqueeze(-1)
        merged = out.reshape(batch, positions, heads * head_dim)
        if output_gate == "elementwise":
            merged = merged * torch.sigmoid(module.gate_proj(x))
        return module.o_proj(merged)
    return run


@operator(
    "attention",
    param_roles={"relative_position_bias_table": "embedding", "sinks": "operator_state"},
    summary="Multi-head self-attention over a [B, T, D] sequence.",
    shape="x[B, T, D] -> out[B, T, D]",
    relation=_relation,
    validate=_validate,
    args={
        "heads": Arg(int, min=1, help="Number of attention heads; must divide the model width D."),
        "causal": Arg(bool, False, positional=False,
                      help="Mask out future positions so each token attends only to itself and its past."),
        "dropout": Arg(float, 0.0, min=0, max=1, exclusive_max=True, positional=False,
                       help="Dropout probability on the attention weights, applied in training mode only."),
        "bias": Arg(bool, True, positional=False, help="Add a learned bias to each of the four projections."),
        "equalized": Arg(bool, False, positional=False, since="0.7.0",
                         help="Use runtime fan-in scaling and N(0,1) raw weights for all four linear projections."),
        "qkv_bias": Arg(bool, True, positional=False,
                        help="Narrow bias for the query, key and value projections; they carry a bias only "
                             "when both bias and qkv_bias are true."),
        "out_bias": Arg(bool, True, positional=False,
                        help="Narrow bias for the output projection; it carries a bias only when both bias "
                             "and out_bias are true."),
        "rope": Arg(bool, False, positional=False,
                    help="Apply rotary position embeddings to the queries and keys before attending."),
        "relative_position_bias": Arg(bool, False, positional=False,
                                      help="Learn a per-head 2D relative-position bias added to the attention "
                                           "logits; requires spatial_shape."),
        "spatial_shape": Arg(PAIR, 0, min=0, positional=False,
                             help="Token grid (H, W) behind the sequence, row-major, with H*W == T. Used by "
                                  "relative_position_bias=True, 2D axial rope=True, and window_mode='2d'; "
                                  "an int applies to both axes."),
        "kv_heads": Arg(int, 0, min=0, positional=False, since="0.9.0",
                        help="Number of key/value heads for GQA/MQA; 0 means kv_heads == heads. Must divide heads."),
        "head_dim": Arg(int, 0, min=0, positional=False, since="0.9.0",
                        help="Per-head dimension override; 0 means D // heads."),
        "qk_norm": Arg(str, "none", choices=("none", "rms_norm", "l2_norm"), positional=False, since="0.9.0",
                       help="Per-head query/key normalization before RoPE."),
        "rope_theta": Arg(float, 10000.0, min=1.0, exclusive_min=True, positional=False, since="0.9.0",
                          help="Base frequency for rotary position embeddings."),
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
        "window_size": Arg(int, 0, min=0, positional=False, since="0.9.0",
                           help="Sliding-window attention window size; 0 means full context."),
        "window_mode": Arg(
            str,
            "1d",
            choices=("1d", "2d"),
            positional=False,
            since="0.18.0",
            help="Sliding-window geometry when window_size > 0: '1d' raster distance abs(i - j) < window_size, "
                 "or '2d' Chebyshev spatial neighborhood max(abs(dr), abs(dc)) < window_size over spatial_shape=(H, W).",
        ),
        "logit_softcap": Arg(float, 0.0, min=0.0, positional=False, since="0.9.0",
                             help="Logit soft-capping value C; 0.0 means disabled."),
        "eps": Arg(float, 1e-6, min=0, exclusive_min=True, positional=False, since="0.9.0",
                   help="Epsilon for QK normalization."),
        "output_gate": Arg(
            str,
            "none",
            choices=("none", "head", "elementwise"),
            positional=False,
            since="0.20.0",
            help="Post-SDPA, pre-o_proj input-dependent sigmoid gate (arXiv:2505.06708 G1): "
                 "'none' disables gating, 'head' learns one gate per head, 'elementwise' learns one gate per output channel.",
        ),
        "attention_sinks": Arg(
            bool,
            False,
            positional=False,
            since="0.21.0",
            help="Learn a per-head sink logit sinks[heads] concatenated onto the softmax denominator with zero value (OpenAI gpt-oss).",
        ),
        "chunk_size": Arg(
            int,
            0,
            min=0,
            positional=False,
            since="0.21.0",
            help="Non-overlapping local attention chunk length (Llama 4 iRoPE); 0 disables chunking. Cannot combine with window_size.",
        ),
    },
    reference=_reference,
    examples=[
        Example("attention(4)", ("B", 8, 32), ("B", 8, 32),
                "Bidirectional self-attention with 4 heads of width 8."),
        Example("attention(4, equalized=True)", ("B", 8, 32), ("B", 8, 32),
                "Equalized Q/K/V/output projections; softmax and head scaling stay unchanged."),
        Example("attention(2, causal=True)", ("B", 6, 16), ("B", 6, 16),
                "Causal masking makes the layer autoregressive."),
        Example('attention(4, causal=True, output_gate="head")', ("B", 8, 32), ("B", 8, 32),
                "Gated Attention (arXiv:2505.06708): per-head sigmoid gate applied before o_proj."),
        Example("attention(4, causal=True, attention_sinks=True)", ("B", 8, 32), ("B", 8, 32),
                "OpenAI gpt-oss learnable softmax attention sinks on causal self-attention."),
        Example("attention(4, causal=True, rope=True, chunk_size=4)", ("B", 8, 32), ("B", 8, 32),
                "Llama 4 non-overlapping chunked local causal RoPE attention."),
        Example("linear(16)\nattention(4, rope=True)\nlinear()", ("B", 10, 8), ("B", 10, 8),
                "The model width 16 is set by the projection; rotary embeddings need an even head dimension."),
        Example("attention(2, spatial_shape=(4, 4), relative_position_bias=True)", ("B", 16, 16), ("B", 16, 16),
                "The 16 tokens are read as a 4x4 grid and each head learns a bias per (dy, dx) offset."),
        Example("attention(4, spatial_shape=(8, 8), relative_position_bias=True, qkv_bias=False, out_bias=True)",
                ("B", 64, 32), ("B", 64, 32),
                "TransGAN's generator block: no bias on q/k/v, a bias on the output projection, and a "
                "relative-position bias over the 8x8 token grid."),
        Example('attention(4, spatial_shape=(4, 4), window_size=2, window_mode="2d")',
                ("B", 16, 16), ("B", 16, 16),
                "2D local spatial attention: each token on the 4x4 grid attends to its 3x3 Chebyshev neighborhood."),
    ],
    category="sequence",
)
class Attention(nn.Module):
    """Multi-head self-attention on a ``[B, T, D]`` sequence: ``B`` examples of
    ``T`` positions with ``D`` features each. Queries, keys and values all come
    from the same tensor.

    ```text
    Q, K, V = x @ Wq.T + bq, x @ Wk.T + bk, x @ Wv.T + bv    # each [B, T, D]
    Q, K, V -> [B, heads, T, head_dim]                       # head_dim = D / heads
    A       = softmax(Q @ K.T / sqrt(head_dim) + bias + mask) # [B, heads, T, T]
    out     = (A @ V) -> [B, T, D] -> out @ Wo.T + bo
    ```

    ``heads`` must divide ``D``; the resolver reports ``E_CONSTRAINT`` when it
    does not. Submodules are ``q_proj``, ``k_proj``, ``v_proj`` and ``o_proj``,
    each an ``nn.Linear(D, D)``, so their parameters are ``q_proj.weight``,
    ``q_proj.bias`` and so on. The attention itself is computed by
    ``torch.nn.functional.scaled_dot_product_attention``, which picks a fused
    kernel when one is available.

    With ``equalized=True`` all four projections initialize raw weights N(0,1)
    and any biases at zero, applying ``weight / sqrt(D)`` at every forward.
    Gain and learning-rate multiplier are one. Relative-position tables and
    the attention-logit head scaling are unchanged. ``init=`` and checkpoints
    target raw projection weights, not their runtime-scaled values.

    **Biases.** ``bias`` is the one flag for all four projections. ``qkv_bias``
    and ``out_bias`` narrow it per projection: ``q_proj``, ``k_proj`` and
    ``v_proj`` carry a bias when ``bias and qkv_bias``, and ``o_proj`` when
    ``bias and out_bias``. Both narrow flags default to ``True``, so ``bias=``
    on its own behaves exactly as it always has, and
    ``attention(4, qkv_bias=False, out_bias=True)`` gives the unbiased
    projections with a biased output that ViT-style blocks use. A projection
    built without a bias has no ``bias`` parameter at all.

    **Masking.** With ``causal=True`` position ``t`` attends only to positions
    ``<= t``: the strictly upper triangle of the score matrix is set to
    ``-inf`` before the softmax. With ``causal=False`` every position attends
    to every other; there is no padding mask, so pad positions are attended to
    like any other position.

    **Sliding windows.** With ``window_size > 0`` attention is restricted to a
    local neighborhood around each query. Under the default ``window_mode="1d"``
    each token ``i`` attends to tokens ``j`` with ``|i - j| < window_size`` (or
    ``0 <= i - j < window_size`` when ``causal=True``). Under
    ``window_mode="2d"`` (requires ``window_size > 0``, positive
    ``spatial_shape=(H, W)`` with ``H * W == T``, and ``causal=False``), tokens
    are indexed on the row-major ``H x W`` grid at ``(r, c) = (t // W, t % W)``
    and each token attends to its symmetric ``(2*w - 1) x (2*w - 1)`` Chebyshev
    neighborhood ``max(|r_i - r_j|, |c_i - c_j|) < window_size``, clipped at
    grid borders without horizontal scanline wraparound.

    **Dropout.** ``dropout`` is applied to the attention weights and only in
    training mode (``module.train()``); in eval mode the layer is
    deterministic. At ``dropout=0`` the forward pass draws no random numbers in
    either mode.

    **Relative position bias.** With ``relative_position_bias=True`` the
    sequence is read as a row-major ``H x W`` grid given by
    ``spatial_shape=(H, W)``, so token ``t`` sits at ``row = t // W``,
    ``col = t % W`` and ``H*W`` must equal ``T`` — the resolver reports
    ``E_CONSTRAINT`` when it does not, and infers ``T`` from the grid when the
    sequence length is still open. Each head then learns one bias per possible
    query-minus-key offset:

    ```text
    dy = row(q) - row(k) + (H - 1)            # 0 .. 2H-2
    dx = col(q) - col(k) + (W - 1)            # 0 .. 2W-2
    row_of_table = dy * (2W - 1) + dx         # 0 .. (2H-1)*(2W-1) - 1
    bias[head, q, k] = table[row_of_table, head]
    ```

    ``relative_position_bias_table`` is the learned parameter, of shape
    ``[(2H-1)*(2W-1), heads]``, and ``relative_position_index`` is the
    precomputed ``[T, T]`` gather, a non-persistent int64 buffer rebuilt from
    ``spatial_shape`` on every construction rather than stored in a checkpoint.
    The table is constructed at ``0.0``, so the layer starts as ordinary
    attention and learns the bias from there; construction overrides target it
    by name, as ``attention(4, spatial_shape=(8, 8), relative_position_bias=True,
    init={"relative_position_bias_table": 0.02})`` or
    ``trainable={"relative_position_bias_table": False}``.

    The resulting ``[heads, T, T]`` bias is added to the scaled logits before
    the softmax, as an additive ``attn_mask`` so the fused kernels still apply.
    With ``causal=True`` as well, the causal ``-inf`` mask and the bias are
    summed into one additive mask rather than handed to the kernel separately.
    The operator carries no windowing or shifting of its own: partition a
    feature map into windows with `chunk` and reassemble it with `concat`, and
    give this node the ``(H, W)`` of one window.

    **Rotary embeddings.** With ``rope=True`` each query and key head is
    rotated by its absolute position before the scores are formed, which makes
    the scores depend on relative distance. The rotate-half convention over the
    full head dimension is used, with base 10000:

    ```text
    theta_i   = 10000 ** (-2i / head_dim)     # i = 0 .. head_dim/2 - 1
    angle     = t * theta_i                   # at position t
    rotate_half([a, b]) = [-b, a]             # a, b the two halves of the head
    q_rotated = q * cos(angle) + rotate_half(q) * sin(angle)
    ```

    The tables are recomputed from ``T`` on every forward pass, so there are no
    position buffers and no maximum sequence length. The angles are built in
    float32 and cast to the compute dtype, because ``10000 ** (-2i/head_dim)``
    underflows in float16. ``rope`` therefore needs an even ``head_dim``. At
    ``T == 1`` the only angle is zero, so the layer matches ``rope=False``.
    ``rope`` and ``relative_position_bias`` are independent and compose.

    **Output gating.** With ``output_gate="head"`` or ``"elementwise"``
    (Qwen Gated Attention, arXiv:2505.06708 G1), a learned linear projection
    ``gate_proj`` maps the pre-attention input ``x`` through ``sigmoid`` and
    gates the SDPA output before ``o_proj``: ``o_proj(sdpa_out * sigmoid(gate_proj(x)))``.
    ``gate_proj`` has width ``heads`` (broadcast across ``head_dim``) under
    ``"head"`` and ``heads * head_dim`` under ``"elementwise"``, and follows the
    same ``equalized`` and ``bias and qkv_bias`` settings as the Q/K/V
    projections.

    **Attention sinks & chunked local attention.** Setting
    ``attention_sinks=True`` (OpenAI ``gpt-oss``, arXiv:2508.10925) adds a
    learnable per-head sink logit parameter ``sinks[heads]`` (parameter role
    ``operator_state``) to the softmax denominator with a zero value term.
    Setting ``chunk_size > 0`` (Llama 4 iRoPE, mutually exclusive with
    ``window_size > 0``) restricts attention to non-overlapping blocks of length
    ``chunk_size`` (causal within each chunk when ``causal=True``) and uses an
    ``O(chunk_size)`` chunk-reset ``InferenceCache``.

    Everything else stays in the plan compute dtype.
    """

    def __init__(self, heads, causal, dropout, bias, rope, *, D,
                 qkv_bias=True, out_bias=True, relative_position_bias=False, spatial_shape=(0, 0),
                 equalized=False, kv_heads=0, head_dim=0, qk_norm="none",
                 rope_theta=10000.0, rope_scaling="none", rope_scale=1.0,
                 window_size=0, window_mode="1d", logit_softcap=0.0, eps=1e-6,
                 output_gate="none", attention_sinks=False, chunk_size=0):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads if kv_heads > 0 else heads
        if self.heads % self.kv_heads != 0:
            raise HNDLError("E_CONSTRAINT", f"heads={heads} must be divisible by kv_heads={self.kv_heads}")
        if head_dim == 0:
            if D % heads:
                raise HNDLError("E_CONSTRAINT", f"heads={heads} must divide the model width D={D}")
            self.head_dim = D // heads
        else:
            self.head_dim = head_dim
        if rope and self.head_dim % 2:
            raise HNDLError("E_CONSTRAINT", f"rope needs an even head dimension, got {self.head_dim}")
        self.causal = bool(causal)
        self.dropout = float(dropout)
        self.rope = bool(rope)
        self.rope_theta = float(rope_theta)
        self.rope_scaling = str(rope_scaling)
        self.rope_scale = float(rope_scale)
        if not self.rope and self.rope_theta != 10000.0:
            raise HNDLError("E_ARGUMENT", "rope_theta is only valid when rope=True")
        if not self.rope and self.rope_scaling != "none":
            raise HNDLError("E_ARGUMENT", "rope_scaling is only valid when rope=True")
        if not self.rope and self.rope_scale != 1.0:
            raise HNDLError("E_ARGUMENT", "rope_scale is only valid when rope=True")
        self.relative_position_bias = bool(relative_position_bias)
        self.equalized = bool(equalized)
        self.qk_norm = qk_norm
        self.window_size = int(window_size)
        self.chunk_size = int(chunk_size)
        if self.window_size > 0 and self.chunk_size > 0:
            raise HNDLError("E_ARGUMENT", "attention chunk_size cannot be combined with window_size")
        if window_mode not in ("1d", "2d"):
            raise HNDLError("E_ARGUMENT", f"window_mode must be '1d' or '2d', got {window_mode!r}")
        self.window_mode = str(window_mode)
        self.logit_softcap = float(logit_softcap)
        self.eps = float(eps)
        if output_gate not in ("none", "head", "elementwise"):
            raise HNDLError("E_ARGUMENT", f"output_gate must be 'none', 'head', or 'elementwise', got {output_gate!r}")
        self.output_gate = str(output_gate)
        self.attention_sinks = bool(attention_sinks)
        if self.attention_sinks:
            self.sinks = nn.Parameter(torch.zeros(self.heads))

        height, width = (spatial_shape, spatial_shape) if type(spatial_shape) is int else tuple(spatial_shape)
        self.spatial_shape = (int(height), int(width))
        if self.window_mode == "2d":
            if self.causal:
                raise HNDLError("E_ARGUMENT", "window_mode='2d' cannot be combined with causal=True")
            if self.window_size <= 0:
                raise HNDLError("E_ARGUMENT", "window_mode='2d' requires window_size > 0")
            if self.spatial_shape[0] < 1 or self.spatial_shape[1] < 1:
                raise HNDLError(
                    "E_ARGUMENT",
                    f"window_mode='2d' requires spatial_shape=(H, W) with positive H and W, got {self.spatial_shape}",
                )
        if self.rope and not self.relative_position_bias and self.spatial_shape != (0, 0):
            if self.spatial_shape[0] < 1 or self.spatial_shape[1] < 1:
                raise HNDLError("E_ARGUMENT",
                                f"spatial_shape must have positive height and width, got {self.spatial_shape}")
            if self.head_dim % 4 != 0:
                raise HNDLError("E_CONSTRAINT",
                                f"2D axial rope needs a head dimension divisible by 4, got {self.head_dim}")
        linear = EqualLinear if equalized else nn.Linear
        q_dim = self.heads * self.head_dim
        kv_dim = self.kv_heads * self.head_dim
        self.q_proj = linear(D, q_dim, bias=bias and qkv_bias)
        self.k_proj = linear(D, kv_dim, bias=bias and qkv_bias)
        self.v_proj = linear(D, kv_dim, bias=bias and qkv_bias)
        self.o_proj = linear(q_dim, D, bias=bias and out_bias)
        if self.output_gate == "head":
            self.gate_proj = linear(D, self.heads, bias=bias and qkv_bias)
        elif self.output_gate == "elementwise":
            self.gate_proj = linear(D, q_dim, bias=bias and qkv_bias)

        if self.qk_norm == "rms_norm":
            self.q_norm = RMSNorm(self.eps, affine=True, D=self.head_dim)
            self.k_norm = RMSNorm(self.eps, affine=True, D=self.head_dim)

        if self.relative_position_bias:
            height, width = self.spatial_shape
            if height < 1 or width < 1:
                raise HNDLError("E_ARGUMENT",
                                "relative_position_bias=True needs spatial_shape=(H, W) with positive H and W, "
                                f"got {self.spatial_shape}")
            self.positions = height * width
            self.relative_position_bias_table = nn.Parameter(
                torch.zeros((2 * height - 1) * (2 * width - 1), heads))
            self.register_buffer("relative_position_index", _relative_position_index(height, width),
                                 persistent=False)
        else:
            self.positions = None
        self._rope_cache = {}
        self._mask_cache = {}
        self._causal_cache = {}
        self._win2d_cache = {}
        self._window_2d_mode = "auto"

    def configure_window_2d(self, mode="auto"):
        """Select automatic, dense-masked, or 2-step separable local 2D window attention."""
        if mode not in ("auto", "dense", "local"):
            raise ValueError("window_2d mode must be 'auto', 'dense', or 'local'")
        self._window_2d_mode = mode
        return self

    def _apply(self, fn, recurse=True):
        res = super()._apply(fn, recurse=recurse)
        self._rope_cache.clear()
        self._mask_cache.clear()
        self._causal_cache.clear()
        self._win2d_cache.clear()
        if getattr(self, "_hndl_packing", False):
            clear_packed_cache(self)
        if getattr(self, "_hndl_flex_attention", False):
            clear_attention_cache(self)
        return res

    def position_bias(self):
        """The learned ``[heads, T, T]`` additive bias gathered from the table."""
        return self.relative_position_bias_table[self.relative_position_index].permute(2, 0, 1).contiguous()

    def _get_causal_bias(self, positions, device, dtype):
        if torch.compiler.is_compiling():
            return _causal_bias(positions, device, dtype)
        key = (str(device), dtype)
        cached = self._causal_cache.get(key)
        if cached is not None and cached.shape[0] >= positions:
            return cached[:positions, :positions]
        with torch.inference_mode(False), torch.no_grad():
            cached = _causal_bias(positions, device, dtype)
        self._causal_cache[key] = cached
        return cached

    def _get_rope_tables(self, end, device, dtype, *, start=0, capacity=None):
        frozen_cos = self._buffers.get("_frozen_rope_cos")
        frozen_sin = self._buffers.get("_frozen_rope_sin")
        if (
            frozen_cos is not None
            and frozen_sin is not None
            and frozen_cos.device == device
            and frozen_cos.shape[-1] == self.head_dim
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
        spatial_shape = (0, 0) if self.relative_position_bias else self.spatial_shape
        return _cached_rope_tables(self._rope_cache, end, self.head_dim, device, dtype, self.rope_theta,
                                   self.rope_scaling, self.rope_scale, spatial_shape,
                                   start=start, capacity=capacity)

    def _get_local_window_2d_tables(self, device):
        height, width = self.spatial_shape
        row_idx = self._buffers.get("_win2d_row_idx")
        col_idx = self._buffers.get("_win2d_col_idx")
        row_valid = self._buffers.get("_win2d_row_valid")
        col_valid = self._buffers.get("_win2d_col_valid")
        if (
            row_idx is not None
            and col_idx is not None
            and row_valid is not None
            and col_valid is not None
            and row_idx.device == device
        ):
            return row_idx, col_idx, row_valid, col_valid
        if torch.compiler.is_compiling():
            return _local_window_2d_tables(height, width, self.window_size, device)
        key = (height, width, self.window_size, str(device))
        cached = self._win2d_cache.get(key)
        if cached is None:
            with torch.inference_mode(False), torch.no_grad():
                cached = _local_window_2d_tables(height, width, self.window_size, device)
            self._win2d_cache[key] = cached
        return cached

    def _local_window_2d_attention(self, q, k, v):
        batch = q.shape[0]
        heads = self.heads
        kv_heads = self.kv_heads
        head_dim = self.head_dim
        height, width = self.spatial_shape
        positions = height * width
        k_size = 2 * self.window_size - 1
        k2 = k_size * k_size
        repeats = heads // kv_heads
        bh = batch * kv_heads

        row_idx, col_idx, row_valid, col_valid = self._get_local_window_2d_tables(q.device)

        def _gather_windows(tensor):
            # Rank <= 4 throughout: [BH, H, W, D] -> Gather H -> Transpose -> Gather W -> [BH*T, K*K, D]
            g = tensor.reshape(bh, height, width, head_dim)
            g = g.index_select(1, row_idx)
            g = g.reshape(bh * height, k_size, width, head_dim).transpose(1, 2)
            g = g.index_select(1, col_idx)
            return g.reshape(bh * positions, k2, head_dim)

        k_win = _gather_windows(k)
        if repeats == 1:
            q_3d = q.reshape(bh * positions, 1, head_dim)
        else:
            q_3d = q.reshape(bh, repeats, positions, head_dim).transpose(1, 2).reshape(
                bh * positions, repeats, head_dim
            )
        scores = torch.bmm(q_3d, k_win.transpose(1, 2)) * (1.0 / math.sqrt(head_dim))
        if self.logit_softcap > 0.0:
            scores = self.logit_softcap * torch.tanh(scores / self.logit_softcap)

        if repeats == 1:
            scores = scores.reshape(batch, heads, positions, k2)
        else:
            scores = scores.reshape(bh, positions, repeats, k2).transpose(1, 2).reshape(
                batch, heads, positions, k2
            )

        if self.relative_position_bias:
            frozen_rpb = self._buffers.get("_win2d_rel_pos_bias")
            if frozen_rpb is not None and frozen_rpb.device == scores.device:
                rpb = frozen_rpb if frozen_rpb.dtype == scores.dtype else frozen_rpb.to(scores.dtype)
            else:
                rel_idx = _local_window_2d_rel_pos_index(height, width, self.window_size, scores.device)
                rpb = self.relative_position_bias_table[rel_idx].transpose(0, 1).to(scores.dtype).reshape(
                    1, heads, 1, k2
                )
            scores = scores + rpb

        valid = (row_valid[:, None, None, :] & col_valid[None, :, :, None]).reshape(1, 1, positions, k2)
        scores = scores.masked_fill(~valid, float("-inf"))
        sinks = self.sinks if self.attention_sinks else None
        weights = _softmax_with_optional_sinks(scores, sinks)
        if self.dropout > 0.0 and self.training:
            weights = F.dropout(weights, p=self.dropout)

        v_win = _gather_windows(v)
        if repeats == 1:
            weights_3d = weights.reshape(bh * positions, 1, k2)
            attended = torch.bmm(weights_3d, v_win).reshape(batch, heads, positions, head_dim)
        else:
            weights_3d = weights.reshape(bh, repeats, positions, k2).transpose(1, 2).reshape(
                bh * positions, repeats, k2
            )
            attended = torch.bmm(weights_3d, v_win).reshape(bh, positions, repeats, head_dim).transpose(
                1, 2
            ).reshape(batch, heads, positions, head_dim)
        return attended

    def _output_project(self, x, attended):
        batch, _, positions, _ = attended.shape
        out = attended.transpose(1, 2)
        if self.output_gate == "head":
            out = out * torch.sigmoid(self.gate_proj(x)).unsqueeze(-1)
        merged = out.reshape(batch, positions, self.heads * self.head_dim)
        if self.output_gate == "elementwise":
            merged = merged * torch.sigmoid(self.gate_proj(x))
        return self.o_proj(merged)

    _supports_inference_cache = True

    def _forward_cached(self, x, cache, node_id):
        if not self.causal:
            raise HNDLError("E_UNSUPPORTED", "incremental attention requires causal=True")
        if self.relative_position_bias or self.spatial_shape != (0, 0):
            raise HNDLError("E_UNSUPPORTED", "spatial attention cannot use an incremental sequence cache")
        if self.rope and self.rope_scaling == "yarn":
            raise HNDLError("E_UNSUPPORTED", "incremental YaRN requires a fixed frequency context; use a length-independent RoPE scaling")
        reuse_ctx = _get_kv_reuse()
        batch, count, _ = x.shape
        chunk_start = 0
        if reuse_ctx is not None and reuse_ctx[0] == "reuse_cached":
            _, store, call_counts = reuse_ctx
            cidx = call_counts.get(id(self), 0)
            call_counts[id(self)] = cidx + 1
            rec = store[(id(self), cidx)]
            if len(rec) == 5:
                k, v, offset, end, chunk_start = rec
            else:
                k, v, offset, end = rec
            q = _split_heads(self.q_proj(x), self.heads, self.head_dim)
            if self.qk_norm == "rms_norm":
                q = self.q_norm(q)
            elif self.qk_norm == "l2_norm":
                q = F.normalize(q, p=2, dim=-1, eps=self.eps)
            if self.rope:
                cos, sin = self._get_rope_tables(end, x.device, q.dtype, start=offset, capacity=cache.max_seq_len)
                q = _apply_rope(q, cos, sin)
            state = None
        else:
            state = cache._node(
                self,
                node_id,
                x,
                f"attention:{self.window_size}:{self.chunk_size}:{self.attention_sinks}",
            )
            offset, end = state.position, state.position + count
            if getattr(self, "_hndl_packing", False):
                qp, kp, vp = project(self, x, ("q_proj", "k_proj", "v_proj"))
                q = _split_heads(qp, self.heads, self.head_dim)
                k = _split_heads(kp, self.kv_heads, self.head_dim)
                v = _split_heads(vp, self.kv_heads, self.head_dim)
            else:
                q = _split_heads(self.q_proj(x), self.heads, self.head_dim)
                k = _split_heads(self.k_proj(x), self.kv_heads, self.head_dim)
                v = _split_heads(self.v_proj(x), self.kv_heads, self.head_dim)
            if self.qk_norm == "rms_norm":
                q, k = self.q_norm(q), self.k_norm(k)
            elif self.qk_norm == "l2_norm":
                q = F.normalize(q, p=2, dim=-1, eps=self.eps)
                k = F.normalize(k, p=2, dim=-1, eps=self.eps)
            if self.rope:
                cos, sin = self._get_rope_tables(end, x.device, q.dtype, start=offset, capacity=cache.max_seq_len)
                q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
            if self.chunk_size > 0:
                k, v, chunk_start = _kv_append_chunk(cache, state, k, v, self.chunk_size)
            else:
                k, v = _kv_append(cache, state, k, v, self.window_size)
            if reuse_ctx is not None and reuse_ctx[0] == "record_cached":
                _, store, call_counts = reuse_ctx
                cidx = call_counts.get(id(self), 0)
                call_counts[id(self)] = cidx + 1
                store[(id(self), cidx)] = (k, v, offset, end, chunk_start)
        key_count = k.shape[-2]
        query_offset = key_count - count
        sinks = self.sinks if self.attention_sinks else None
        fwad_active = _is_forward_ad_active(q, k, v, sinks)
        if has_kernel_dispatch("attention", self):
            dispatched, fused = dispatch_kernel(
                "attention",
                self,
                tensors=(q, k, v),
                kwargs={
                    "causal": (count > 1),
                    "window_size": (0 if count == 1 else self.window_size),
                    "window_mode": self.window_mode,
                    "spatial_shape": self.spatial_shape,
                    "softcap": self.logit_softcap,
                    "dropout_p": 0.0,
                    "mask": None,
                    "query_offset": (0 if count == 1 else query_offset),
                    "qk_scale": 0.0,
                    "attention_sinks": self.attention_sinks,
                    "chunk_size": self.chunk_size,
                },
            )
            if dispatched:
                result = self._output_project(x, fused)
                if state is not None:
                    state.position = end
                return result
        if (
            not self.attention_sinks
            and self.chunk_size == 0
            and not fwad_active
            and getattr(self, "_hndl_flex_attention", False)
            and (count > 1 or self.logit_softcap > 0.0)
        ):
            fused = specialized_attention(
                q, k, v,
                causal=(count > 1),
                window_size=(0 if count == 1 else self.window_size),
                softcap=self.logit_softcap,
                query_offset=(0 if count == 1 else query_offset),
                owner=self,
            )
            if fused is not None:
                result = self._output_project(x, fused)
                if state is not None:
                    state.position = end
                return result
        # SDPA's rectangular is_causal mask is top-left aligned. A decoding
        # chunk needs absolute, bottom-right alignment instead.
        if self.chunk_size > 0:
            if count > 1:
                q_pos = torch.arange(offset, end, device=x.device)[:, None]
                k_pos = torch.arange(chunk_start, end, device=x.device)[None, :]
                mask = (k_pos <= q_pos) & ((k_pos // self.chunk_size) == (q_pos // self.chunk_size))
            else:
                mask = None
            is_causal = False
        else:
            mask = None
            is_causal = query_offset == 0 and count > 1
            if count > 1 and (self.window_size > 0 or query_offset > 0):
                mask = _decode_mask(query_offset, count, key_count, x.device, self.window_size)
                is_causal = False
        if self.logit_softcap > 0 or self.attention_sinks or fwad_active:
            repeats = self.heads // self.kv_heads
            qg = q.reshape(batch, self.kv_heads, repeats, count, self.head_dim)
            scores = qg @ k.unsqueeze(2).transpose(-2, -1) / math.sqrt(self.head_dim)
            if self.logit_softcap > 0:
                scores = self.logit_softcap * torch.tanh(scores / self.logit_softcap)
            if mask is None and is_causal:
                mask = _decode_mask(query_offset, count, key_count, x.device)
            if mask is not None:
                scores = scores.masked_fill(~mask, float("-inf"))
            weights = _softmax_with_optional_sinks(scores, sinks)
            attended = (weights @ v.unsqueeze(2)).reshape(batch, self.heads, count, self.head_dim)
        else:
            attended = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=is_causal,
                enable_gqa=self.kv_heads != self.heads,
            )
        result = self._output_project(x, attended)
        if state is not None:
            state.position = end
        return result

    def forward(self, x, *, cache=None, node_id=None):
        if cache is not None:
            return self._forward_cached(x, cache, node_id)
        batch, positions, width = x.shape
        if self.relative_position_bias:
            if positions != self.positions:
                raise HNDLError("E_CONSTRAINT",
                                f"spatial_shape={self.spatial_shape} covers {self.positions} tokens, "
                                f"but the input carries T={positions}")
        elif (self.rope or self.window_mode == "2d") and self.spatial_shape != (0, 0):
            expected_tokens = self.spatial_shape[0] * self.spatial_shape[1]
            if positions != expected_tokens:
                raise HNDLError("E_CONSTRAINT",
                                f"spatial_shape={self.spatial_shape} covers {expected_tokens} tokens, "
                                f"but the input carries T={positions}")

        is_2d_window = self.window_size > 0 and self.window_mode == "2d"
        window_2d_full = is_2d_window and self.window_size >= max(self.spatial_shape)
        use_local_2d = (
            is_2d_window
            and not window_2d_full
            and (
                self._window_2d_mode == "local"
                or (self._window_2d_mode == "auto" and torch.compiler.is_compiling())
            )
        )

        frozen_attn_mask = None
        if not use_local_2d:
            cand_mask = self._buffers.get("_frozen_attn_mask")
            if (
                cand_mask is not None
                and cand_mask.device == x.device
                and cand_mask.shape[-2] == positions
                and cand_mask.shape[-1] == positions
            ):
                frozen_attn_mask = cand_mask

        reuse_ctx = _get_kv_reuse()
        if reuse_ctx is not None and reuse_ctx[0] == "reuse":
            _, store, call_counts = reuse_ctx
            cidx = call_counts.get(id(self), 0)
            call_counts[id(self)] = cidx + 1
            k, v = store[(id(self), cidx)]
            q = _split_heads(self.q_proj(x), self.heads, self.head_dim)
            mask = None
            if frozen_attn_mask is not None:
                mask = frozen_attn_mask if frozen_attn_mask.dtype == q.dtype else frozen_attn_mask.to(dtype=q.dtype)
            elif self.relative_position_bias and not use_local_2d:
                frozen_pos = self._buffers.get("_frozen_pos_bias")
                if (
                    frozen_pos is not None
                    and frozen_pos.device == x.device
                    and frozen_pos.shape == (self.heads, positions, positions)
                ):
                    mask = frozen_pos if frozen_pos.dtype == q.dtype else frozen_pos.to(dtype=q.dtype)
                else:
                    mask = self.position_bias().to(dtype=q.dtype)
                if self.causal:
                    mask = mask + self._get_causal_bias(positions, x.device, mask.dtype)
            if self.qk_norm == "rms_norm":
                q = self.q_norm(q)
            elif self.qk_norm == "l2_norm":
                q = F.normalize(q, p=2, dim=-1, eps=self.eps)
            if self.rope:
                cos, sin = self._get_rope_tables(positions, x.device, q.dtype)
                q = _apply_rope(q, cos, sin)
        else:
            if getattr(self, "_hndl_packing", False):
                qp, kp, vp = project(self, x, ("q_proj", "k_proj", "v_proj"))
                q = _split_heads(qp, self.heads, self.head_dim)
                k = _split_heads(kp, self.kv_heads, self.head_dim)
                v = _split_heads(vp, self.kv_heads, self.head_dim)
            else:
                q = _split_heads(self.q_proj(x), self.heads, self.head_dim)
                k = _split_heads(self.k_proj(x), self.kv_heads, self.head_dim)
                v = _split_heads(self.v_proj(x), self.kv_heads, self.head_dim)

            mask = None
            if frozen_attn_mask is not None:
                mask = frozen_attn_mask if frozen_attn_mask.dtype == q.dtype else frozen_attn_mask.to(dtype=q.dtype)
            elif self.relative_position_bias and not use_local_2d:
                frozen_pos = self._buffers.get("_frozen_pos_bias")
                if (
                    frozen_pos is not None
                    and frozen_pos.device == x.device
                    and frozen_pos.shape == (self.heads, positions, positions)
                ):
                    mask = frozen_pos if frozen_pos.dtype == q.dtype else frozen_pos.to(dtype=q.dtype)
                else:
                    mask = self.position_bias().to(dtype=q.dtype)
                if self.causal:
                    mask = mask + self._get_causal_bias(positions, x.device, mask.dtype)

            if self.qk_norm == "rms_norm":
                q = self.q_norm(q)
                k = self.k_norm(k)
            elif self.qk_norm == "l2_norm":
                q = F.normalize(q, p=2, dim=-1, eps=self.eps)
                k = F.normalize(k, p=2, dim=-1, eps=self.eps)

            if self.rope:
                cos, sin = self._get_rope_tables(positions, x.device, q.dtype)
                q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)

            if reuse_ctx is not None and reuse_ctx[0] == "record":
                _, store, call_counts = reuse_ctx
                cidx = call_counts.get(id(self), 0)
                call_counts[id(self)] = cidx + 1
                store[(id(self), cidx)] = (k, v)

        sinks = self.sinks if self.attention_sinks else None
        fwad_active = _is_forward_ad_active(q, k, v, mask, sinks)

        if has_kernel_dispatch("attention", self):
            dispatched, fused = dispatch_kernel(
                "attention",
                self,
                tensors=(q, k, v),
                kwargs={
                    "causal": self.causal,
                    "window_size": self.window_size,
                    "window_mode": self.window_mode,
                    "spatial_shape": self.spatial_shape,
                    "softcap": self.logit_softcap,
                    "dropout_p": self.dropout if self.training else 0.0,
                    "mask": mask,
                    "query_offset": 0,
                    "qk_scale": 0.0,
                    "attention_sinks": self.attention_sinks,
                    "chunk_size": self.chunk_size,
                },
            )
            if dispatched:
                return self._output_project(x, fused)

        if (
            not self.attention_sinks
            and self.chunk_size == 0
            and not fwad_active
            and getattr(self, "_hndl_flex_attention", False)
            and not (is_2d_window and self._window_2d_mode == "local")
        ):
            fused = specialized_attention(
                q, k, v, causal=self.causal, window_size=self.window_size,
                softcap=self.logit_softcap, dropout_p=self.dropout if self.training else 0.0,
                mask=mask, owner=self,
                window_mode=self.window_mode, spatial_shape=self.spatial_shape,
            )
            if fused is not None:
                return self._output_project(x, fused)

        if use_local_2d:
            attended = self._local_window_2d_attention(q, k, v)
            return self._output_project(x, attended)

        if frozen_attn_mask is None and self.chunk_size > 0:
            if torch.compiler.is_compiling():
                c_mask = _chunk_bias(positions, x.device, q.dtype, self.chunk_size, self.causal)
            else:
                mask_key = ("chunk", self.chunk_size, self.causal, str(x.device), q.dtype)
                cached = self._mask_cache.get(mask_key)
                if cached is None or cached.shape[0] < positions:
                    with torch.inference_mode(False), torch.no_grad():
                        cached = _chunk_bias(positions, x.device, q.dtype, self.chunk_size, self.causal)
                    self._mask_cache[mask_key] = cached
                c_mask = cached if cached.shape[0] == positions else cached[:positions, :positions]
            mask = c_mask if mask is None else mask + c_mask
        elif frozen_attn_mask is None and self.window_size > 0 and not window_2d_full:
            if self.window_mode == "2d":
                height, width = self.spatial_shape
                if torch.compiler.is_compiling():
                    w_mask = _window_bias_2d(height, width, x.device, q.dtype, self.window_size)
                else:
                    mask_key = ("2d", height, width, self.window_size, str(x.device), q.dtype)
                    cached = self._mask_cache.get(mask_key)
                    if cached is None:
                        with torch.inference_mode(False), torch.no_grad():
                            cached = _window_bias_2d(height, width, x.device, q.dtype, self.window_size)
                        self._mask_cache[mask_key] = cached
                    w_mask = cached
            else:
                if torch.compiler.is_compiling():
                    w_mask = _window_bias(positions, x.device, q.dtype, self.window_size, self.causal)
                else:
                    mask_key = (self.window_size, self.causal, str(x.device), q.dtype)
                    cached = self._mask_cache.get(mask_key)
                    if cached is None or cached.shape[0] < positions:
                        with torch.inference_mode(False), torch.no_grad():
                            cached = _window_bias(positions, x.device, q.dtype, self.window_size, self.causal)
                        self._mask_cache[mask_key] = cached
                    w_mask = cached if cached.shape[0] == positions else cached[:positions, :positions]
            mask = w_mask if mask is None else mask + w_mask

        if self.logit_softcap > 0.0 or self.attention_sinks or fwad_active:
            if self.kv_heads != self.heads:
                repeats = self.heads // self.kv_heads
                q_view = q.view(batch, self.kv_heads, repeats, positions, self.head_dim)
                k_view = k.unsqueeze(2).transpose(-2, -1)
                scores = (q_view @ k_view) / math.sqrt(self.head_dim)
                if self.logit_softcap > 0.0:
                    scores = self.logit_softcap * torch.tanh(scores / self.logit_softcap)
                if mask is not None:
                    if mask.dim() == 2:
                        scores = scores + mask.view(1, 1, 1, positions, positions)
                    else:
                        scores = scores + mask.view(1, self.kv_heads, repeats, positions, positions)
                elif self.causal:
                    causal_bias = self._get_causal_bias(positions, x.device, scores.dtype)
                    scores = scores + causal_bias.view(1, 1, 1, positions, positions)
                weights = _softmax_with_optional_sinks(scores, sinks)
                if self.dropout > 0.0 and self.training:
                    weights = F.dropout(weights, p=self.dropout)
                attended = (weights @ v.unsqueeze(2)).view(batch, self.heads, positions, self.head_dim)
            else:
                scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
                if self.logit_softcap > 0.0:
                    scores = self.logit_softcap * torch.tanh(scores / self.logit_softcap)
                if mask is not None:
                    scores = scores + mask
                elif self.causal:
                    scores = scores + self._get_causal_bias(positions, x.device, scores.dtype)
                weights = _softmax_with_optional_sinks(scores, sinks)
                if self.dropout > 0.0 and self.training:
                    weights = F.dropout(weights, p=self.dropout)
                attended = weights @ v
        else:
            attended = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0,
                is_causal=(self.causal and mask is None),
                enable_gqa=(self.kv_heads != self.heads),
            )
        return self._output_project(x, attended)

    def extra_repr(self):
        grid = f", spatial_shape={self.spatial_shape}" if (
            self.relative_position_bias or self.window_mode == "2d"
        ) else ""
        opts = ""
        if self.kv_heads != self.heads:
            opts += f", kv_heads={self.kv_heads}"
        if self.qk_norm != "none":
            opts += f", qk_norm={self.qk_norm!r}"
        if self.rope_theta != 10000.0:
            opts += f", rope_theta={self.rope_theta}"
        if self.rope_scaling != "none":
            opts += f", rope_scaling='{self.rope_scaling}'"
        if self.rope_scale != 1.0:
            opts += f", rope_scale={self.rope_scale}"
        if self.window_size > 0:
            opts += f", window_size={self.window_size}"
            if self.window_mode != "1d":
                opts += f", window_mode={self.window_mode!r}"
        if self.chunk_size > 0:
            opts += f", chunk_size={self.chunk_size}"
        if self.attention_sinks:
            opts += ", attention_sinks=True"
        if self.logit_softcap > 0.0:
            opts += f", logit_softcap={self.logit_softcap}"
        if self.output_gate != "none":
            opts += f", output_gate={self.output_gate!r}"
        return (f"heads={self.heads}, head_dim={self.head_dim}, causal={self.causal}, "
                f"dropout={self.dropout}, equalized={self.equalized}, rope={self.rope}, "
                f"relative_position_bias={self.relative_position_bias}{grid}{opts}")
