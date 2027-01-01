"""Standalone composable Scaled Dot-Product Attention on pre-projected Q, K, V tensors."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..errors import HNDLError
from ..inference import _append_window, _decode_mask, _kv_append
from ..operator import Arg, Example, operator
from ._attention_backend import clear_attention_cache, specialized_attention


def _split_heads(tensor, heads, head_dim):
    batch, positions, _ = tensor.shape
    return tensor.view(batch, positions, heads, head_dim).transpose(1, 2)


def _window_blocked(positions, device, window_size, causal):
    indices = torch.arange(positions, device=device)
    diff = indices[:, None] - indices[None, :]
    if causal:
        return (diff < 0) | (diff >= window_size)
    return diff.abs() >= window_size


def _causal_blocked(positions, device):
    return torch.ones((positions, positions), device=device, dtype=torch.bool).triu(1)


def _window_bias(positions, device, dtype, window_size, causal):
    blocked = _window_blocked(positions, device, window_size, causal)
    return torch.zeros((positions, positions), device=device, dtype=dtype).masked_fill_(blocked, float("-inf"))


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


def _append_chunk_single(bank, chunk, offset, chunk_size):
    count = chunk.shape[-2]
    end = offset + count
    chunk_start = (offset // chunk_size) * chunk_size
    hist_len = offset - chunk_start
    if hist_len + count <= chunk_size:
        bank[..., hist_len : hist_len + count, :].copy_(chunk)
        return bank[..., : hist_len + count, :]
    vis = torch.cat((bank[..., :hist_len, :], chunk), dim=-2) if hist_len > 0 else chunk
    next_hist = end % chunk_size
    if next_hist > 0:
        bank[..., :next_hist, :].copy_(vis[..., -next_hist:, :])
    return vis


def _unpack_optional(extra_ports, extra, attn_bias, log_decay):
    if not extra:
        return attn_bias, log_decay
    if extra_ports:
        if len(extra) > len(extra_ports):
            raise TypeError(f"sdpa expected at most {3 + len(extra_ports)} positional inputs, got {3 + len(extra)}")
        for name, value in zip(extra_ports, extra):
            if name == "attn_bias":
                if attn_bias is not None:
                    raise TypeError("sdpa got multiple values for argument 'attn_bias'")
                attn_bias = value
            elif name == "log_decay":
                if log_decay is not None:
                    raise TypeError("sdpa got multiple values for argument 'log_decay'")
                log_decay = value
    else:
        if len(extra) > 2:
            raise TypeError(f"sdpa expected at most 5 positional inputs, got {3 + len(extra)}")
        if len(extra) >= 1:
            if attn_bias is not None:
                raise TypeError("sdpa got multiple values for argument 'attn_bias'")
            attn_bias = extra[0]
        if len(extra) >= 2:
            if log_decay is not None:
                raise TypeError("sdpa got multiple values for argument 'log_decay'")
            log_decay = extra[1]
    return attn_bias, log_decay


def _normalize_attn_bias(attn_bias, batch, heads, t_q, t_kv, dtype):
    if attn_bias.ndim == 3:
        if tuple(attn_bias.shape) != (batch, t_q, t_kv):
            raise HNDLError(
                "E_CONSTRAINT",
                f"sdpa 3D attn_bias shape {tuple(attn_bias.shape)} does not match (B={batch}, T={t_q}, T_kv={t_kv})",
            )
        bias = attn_bias.unsqueeze(1)
    elif attn_bias.ndim == 4:
        if (
            attn_bias.shape[0] != batch
            or attn_bias.shape[1] not in (1, heads)
            or attn_bias.shape[2] != t_q
            or attn_bias.shape[3] != t_kv
        ):
            raise HNDLError(
                "E_CONSTRAINT",
                f"sdpa 4D attn_bias shape {tuple(attn_bias.shape)} does not match "
                f"(B={batch}, 1|{heads}, T={t_q}, T_kv={t_kv})",
            )
        bias = attn_bias
    else:
        raise HNDLError(
            "E_RANK",
            f"sdpa attn_bias must have rank 3 [B, T, T_kv] or rank 4 [B, 1|H, T, T_kv], got rank {attn_bias.ndim}",
        )
    return bias if bias.dtype == dtype else bias.to(dtype=dtype)


def _validate(args):
    heads = args["heads"]
    kv_heads = args.get("kv_heads", 0)
    if kv_heads > 0 and heads % kv_heads != 0:
        raise HNDLError("E_CONSTRAINT", f"sdpa heads={heads} must be divisible by kv_heads={kv_heads}")
    if args.get("window_size", 0) > 0 and args.get("chunk_size", 0) > 0:
        raise HNDLError("E_ARGUMENT", "sdpa chunk_size cannot be combined with window_size")


def _relation(s):
    heads = s.args["heads"]
    kv_heads = s.args.get("kv_heads", 0)
    eff_kv = kv_heads if kv_heads > 0 else heads
    if heads % eff_kv != 0:
        s.error("E_CONSTRAINT", f"sdpa heads={heads} must be divisible by kv_heads={eff_kv}")

    head_dim_arg = s.args.get("head_dim", 0)
    v_head_dim_arg = s.args.get("v_head_dim", 0)
    causal = bool(s.args.get("causal", False))
    window_size = int(s.args.get("window_size", 0))
    chunk_size = int(s.args.get("chunk_size", 0))
    has_log_decay = "log_decay" in s.inputs
    has_attn_bias = "attn_bias" in s.inputs

    if window_size > 0 and chunk_size > 0:
        s.error("E_ARGUMENT", "sdpa chunk_size cannot be combined with window_size")

    if has_log_decay and not causal:
        s.error("E_ARGUMENT", "sdpa log_decay requires causal=True")

    q_s = s.shape("q")
    k_s = s.shape("k")
    v_s = s.shape("v")
    o_s = s.shape("out")

    # Sequence lengths: self-attention alignment when causal, windowed, or using log_decay.
    t_q = None
    for sh in (q_s, o_s):
        if sh is not None and sh[1] is not None:
            t_q = sh[1]
            break
    t_kv = None
    for sh in (k_s, v_s):
        if sh is not None and sh[1] is not None:
            t_kv = sh[1]
            break

    if has_log_decay:
        s.rank("log_decay", 3)
        ld_s = s.shape("log_decay")
        s.axis("log_decay", 2, heads)
        if ld_s is not None and ld_s[1] is not None:
            if t_q is None:
                t_q = ld_s[1]
            elif t_q != ld_s[1]:
                s.error("E_CONSTRAINT", f"sdpa log_decay sequence length {ld_s[1]} conflicts with query length {t_q}")

    if has_attn_bias:
        b_s = s.shape("attn_bias")
        if b_s is not None:
            if len(b_s) == 3:
                if b_s[1] is not None and t_q is None:
                    t_q = b_s[1]
                if b_s[2] is not None and t_kv is None:
                    t_kv = b_s[2]
            elif len(b_s) == 4:
                if b_s[1] is not None and b_s[1] not in (1, heads):
                    s.error(
                        "E_CONSTRAINT",
                        f"sdpa 4D attn_bias head axis must be 1 or heads={heads}, got {b_s[1]}",
                    )
                if b_s[2] is not None and t_q is None:
                    t_q = b_s[2]
                if b_s[3] is not None and t_kv is None:
                    t_kv = b_s[3]
            else:
                s.error(
                    "E_RANK",
                    f"sdpa attn_bias must have rank 3 [B, T, T_kv] or rank 4 [B, 1|H, T, T_kv], got rank {len(b_s)}",
                )

    if causal or window_size > 0 or chunk_size > 0 or has_log_decay:
        if t_q is not None and t_kv is not None and t_q != t_kv:
            s.error(
                "E_CONSTRAINT",
                f"sdpa with causal/window/chunk/log_decay requires T_kv == T, got T={t_q} and T_kv={t_kv}",
            )
        shared_t = t_q if t_q is not None else t_kv
        if shared_t is not None:
            t_q = shared_t
            t_kv = shared_t

    if t_q is not None:
        s.axis("q", 1, t_q)
        s.axis("out", 1, t_q)
        if has_log_decay:
            s.axis("log_decay", 1, t_q)
    if t_kv is not None:
        s.axis("k", 1, t_kv)
        s.axis("v", 1, t_kv)
    if has_attn_bias:
        b_s = s.shape("attn_bias")
        if b_s is not None:
            if len(b_s) == 3:
                if t_q is not None:
                    s.axis("attn_bias", 1, t_q)
                if t_kv is not None:
                    s.axis("attn_bias", 2, t_kv)
            elif len(b_s) == 4:
                if t_q is not None:
                    s.axis("attn_bias", 2, t_q)
                if t_kv is not None:
                    s.axis("attn_bias", 3, t_kv)

    # Q / K head_dim bidirectional inference.
    q_w = q_s[2] if q_s is not None else None
    k_w = k_s[2] if k_s is not None else None
    if head_dim_arg > 0:
        hd = head_dim_arg
        s.axis("q", 2, heads * hd)
        s.axis("k", 2, eff_kv * hd)
    else:
        hd_q = None
        hd_k = None
        if q_w is not None:
            if q_w % heads != 0:
                s.error("E_CONSTRAINT", f"sdpa heads={heads} must divide q width D_q={q_w}")
            hd_q = q_w // heads
        if k_w is not None:
            if k_w % eff_kv != 0:
                s.error("E_CONSTRAINT", f"sdpa kv_heads={eff_kv} must divide k width D_k={k_w}")
            hd_k = k_w // eff_kv
        if hd_q is not None and hd_k is not None and hd_q != hd_k:
            s.error(
                "E_CONSTRAINT",
                f"sdpa query head_dim ({hd_q}) does not match key head_dim ({hd_k})",
            )
        hd = hd_q if hd_q is not None else hd_k
        if hd is not None:
            s.axis("q", 2, heads * hd)
            s.axis("k", 2, eff_kv * hd)

    # V / Out v_head_dim bidirectional inference (may differ from Q/K head_dim).
    v_w = v_s[2] if v_s is not None else None
    o_w = o_s[2] if o_s is not None else None
    if v_head_dim_arg > 0:
        vhd = v_head_dim_arg
        s.axis("v", 2, eff_kv * vhd)
        s.axis("out", 2, heads * vhd)
    else:
        vhd_v = None
        vhd_o = None
        if v_w is not None:
            if v_w % eff_kv != 0:
                s.error("E_CONSTRAINT", f"sdpa kv_heads={eff_kv} must divide v width D_v={v_w}")
            vhd_v = v_w // eff_kv
        if o_w is not None:
            if o_w % heads != 0:
                s.error("E_CONSTRAINT", f"sdpa heads={heads} must divide out width D_o={o_w}")
            vhd_o = o_w // heads
        if vhd_v is not None and vhd_o is not None and vhd_v != vhd_o:
            s.error(
                "E_CONSTRAINT",
                f"sdpa value head_dim ({vhd_v}) does not match output head_dim ({vhd_o})",
            )
        vhd = vhd_v if vhd_v is not None else vhd_o
        if vhd is not None:
            s.axis("v", 2, eff_kv * vhd)
            s.axis("out", 2, heads * vhd)


def _reference(module):
    """Explicit ``softmax(scale * QK^T + bias + log_decay + mask) V`` without a fused kernel."""
    def run(q, k, v, *extra, attn_bias=None, log_decay=None):
        attn_bias, log_decay = _unpack_optional(module._extra_ports, extra, attn_bias, log_decay)
        batch, t_q, _ = q.shape
        t_kv = k.shape[1]
        heads = module.heads
        kv_heads = module.kv_heads
        head_dim = module.head_dim or (q.shape[-1] // heads)
        v_head_dim = module.v_head_dim or (v.shape[-1] // kv_heads)
        scale = module.qk_scale if module.qk_scale > 0.0 else (1.0 / math.sqrt(head_dim))

        qh = _split_heads(q, heads, head_dim)
        kh = _split_heads(k, kv_heads, head_dim)
        vh = _split_heads(v, kv_heads, v_head_dim)
        if kv_heads != heads:
            repeats = heads // kv_heads
            kh = kh.repeat_interleave(repeats, dim=1)
            vh = vh.repeat_interleave(repeats, dim=1)

        scores = (qh @ kh.transpose(-2, -1)) * scale
        if module.logit_softcap > 0.0:
            scores = module.logit_softcap * torch.tanh(scores / module.logit_softcap)

        if attn_bias is not None:
            scores = scores + _normalize_attn_bias(attn_bias, batch, heads, t_q, t_kv, scores.dtype)

        if log_decay is not None:
            calc_dtype = torch.float64 if scores.dtype == torch.float64 else torch.float32
            c = torch.cumsum(log_decay.to(calc_dtype), dim=1).transpose(1, 2)
            decay = (c.unsqueeze(-1) - c.unsqueeze(-2)).to(scores.dtype)
            scores = scores + decay

        if module.causal or module.window_size > 0 or getattr(module, "chunk_size", 0) > 0:
            if getattr(module, "chunk_size", 0) > 0:
                blocked = _chunk_blocked(t_q, q.device, module.chunk_size, module.causal)
            elif module.window_size > 0:
                blocked = _window_blocked(t_q, q.device, module.window_size, module.causal)
            else:
                blocked = _causal_blocked(t_q, q.device)
            scores = scores.masked_fill(blocked, float("-inf"))

        sinks = module.sinks if getattr(module, "attention_sinks", False) else None
        weights = _softmax_with_optional_sinks(scores, sinks)
        attended = weights @ vh
        return attended.transpose(1, 2).reshape(batch, t_q, heads * v_head_dim)

    return run


@operator(
    "sdpa",
    param_roles={"sinks": "operator_state"},
    summary="Standalone scaled dot-product attention on pre-projected Q, K, V sequences with optional bias and causal log-decay.",
    shape="q[B, T, D_q], k[B, T_kv, D_k], v[B, T_kv, D_v], attn_bias?, log_decay? -> out[B, T, D_o]",
    relation=_relation,
    validate=_validate,
    shape_text="q[B, T, heads*head_dim], k[B, T_kv, kv_heads*head_dim], v[B, T_kv, kv_heads*v_head_dim], "
               "optional attn_bias[B, (1|heads), T, T_kv] or [B, T, T_kv], optional log_decay[B, T, heads] "
               "-> out[B, T, heads*v_head_dim]",
    args={
        "heads": Arg(int, min=1, help="Number of query attention heads."),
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
        "v_head_dim": Arg(
            int,
            0,
            min=0,
            positional=False,
            help="Per-head value/output dimension override; 0 infers from v/out widths and may differ from head_dim.",
        ),
        "causal": Arg(
            bool,
            False,
            positional=False,
            help="Mask out future positions so each token attends only to positions <= its own; requires T_kv == T.",
        ),
        "window_size": Arg(
            int,
            0,
            min=0,
            positional=False,
            help="1D sliding-window size; 0 means full context. Requires T_kv == T.",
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
            help="Logit soft-capping value C applied before bias/masking; 0.0 disables soft-capping.",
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
        Example(
            "q = linear(x, 32, bias=False)\nk = linear(x, 16, bias=False)\nv = linear(x, 16, bias=False)\n"
            "sdpa(q, k, v, 4, kv_heads=2, causal=True)",
            ("B", 8, 32),
            ("B", 8, 32),
            "Composable causal GQA with pre-projected Q, K, V tensors.",
        ),
        Example(
            "q = linear(x, 32, bias=False)\nk = linear(x, 32, bias=False)\nv = linear(x, 32, bias=False)\n"
            "f = linear(x, 4)\nlog_f = scale(softplus(scale(f, -1.0)), -1.0)\n"
            "sdpa(q, k, v, 4, log_decay=log_f, causal=True)",
            ("B", 8, 32),
            ("B", 8, 32),
            "Forgetting Transformer (FoX) causal attention with factorized per-head log-decay bias.",
        ),
        Example(
            "q = linear(x, 16, bias=False)\nk = linear(x, 16, bias=False)\nv = linear(x, 32, bias=False)\n"
            "sdpa(q, k, v, 2, causal=True)",
            ("B", 8, 32),
            ("B", 8, 32),
            "Decoupled Q/K head_dim=8 and value v_head_dim=16 (Differential Attention / MLA pattern).",
        ),
        Example(
            "q = linear(x, 32, bias=False)\nk = linear(x, 16, bias=False)\nv = linear(x, 16, bias=False)\n"
            "sdpa(q, k, v, 4, kv_heads=2, causal=True, attention_sinks=True)",
            ("B", 8, 32),
            ("B", 8, 32),
            "OpenAI gpt-oss learnable softmax attention sinks on causal GQA.",
        ),
        Example(
            "q = linear(x, 32, bias=False)\nk = linear(x, 16, bias=False)\nv = linear(x, 16, bias=False)\n"
            "sdpa(q, k, v, 4, kv_heads=2, causal=True, chunk_size=4)",
            ("B", 8, 32),
            ("B", 8, 32),
            "Llama 4 non-overlapping chunked local causal attention (chunk_size=4).",
        ),
        Example(
            "q, kv = split(4)\nsdpa(q, kv, kv, 2)",
            ("B", 10, 16),
            ("B", 4, 16),
            "Cross-attention with different query (T=4) and key/value (T_kv=6) lengths.",
        ),
    ],
    category="sequence",
)
class SDPA(nn.Module):
    """Standalone Scaled Dot-Product Attention on pre-projected sequences
    ``q[B, T, heads*head_dim]``, ``k[B, T_kv, kv_heads*head_dim]``, and
    ``v[B, T_kv, kv_heads*v_head_dim]``.

    ```text
    Q -> [B, heads, T, head_dim]
    K -> [B, kv_heads, T_kv, head_dim]
    V -> [B, kv_heads, T_kv, v_head_dim]
    S = scale * (Q @ K^T)                                    # scale = qk_scale or 1/sqrt(head_dim)
    S = C * tanh(S / C)                                      # when logit_softcap > 0
    S = S + attn_bias + D(log_decay) + mask
    out = (softmax(S, dim=-1) @ V) -> [B, T, heads*v_head_dim]
    ```

    Decoupling SDPA from its surrounding projections unlocks composable
    attention architectures without specialized monoliths:

    - **Gated Attention (arXiv:2505.06708)**: apply a learned sigmoid gate
      between ``sdpa`` and the output projection.
    - **Forgetting Transformer / FoX (arXiv:2503.02130)**: connect per-head
      ``log_decay[B, T, heads]`` (with ``causal=True``) to inject the
      factorized causal log-forget bias ``D[i, j] = c[i] - c[j]`` where
      ``c[t] = sum_{tau <= t} log_decay[tau]``, accumulated in float32 (or
      float64 for float64 inputs) to avoid reduced-precision drift.
    - **Differential Transformer (arXiv:2410.05258)**: run two ``sdpa`` heads
      with half-width ``Q_1, K_1`` and ``Q_2, K_2`` sharing full-width ``V``
      (``v_head_dim = 2 * head_dim``) and subtract with a learned scale.
    - **Value Residual / ResFormer (arXiv:2410.17897)**: blend current-layer
      and layer-0 values before ``sdpa``.
    - **nGPT cosine attention (arXiv:2410.01131)**: L2-normalize and scale
      queries/keys and set ``qk_scale=1.0``.

    **Optional ports.** ``attn_bias`` adds an explicit additive logit bias of
    shape ``[B, T, T_kv]``, ``[B, 1, T, T_kv]``, or ``[B, heads, T, T_kv]``.
    ``log_decay`` requires ``causal=True`` and ``T_kv == T`` and accepts shape
    ``[B, T, heads]``.

    **Attention sinks & chunked local attention.** Setting
    ``attention_sinks=True`` (OpenAI ``gpt-oss``, arXiv:2508.10925) registers a
    learnable per-head sink logit parameter ``sinks[heads]`` (parameter role
    ``operator_state``) appended to the softmax denominator with a zero value
    vector so heads can shed excess probability mass without perturbing values.
    Setting ``chunk_size > 0`` (Llama 4 iRoPE, mutually exclusive with
    ``window_size > 0``) partitions queries and keys into non-overlapping chunks
    of length ``chunk_size`` (causal within each chunk when ``causal=True``).

    **Incremental decoding.** With ``causal=True`` and without ``attn_bias``,
    ``SDPA`` supports ``InferenceCache``, caching head-major ``(K, V)``
    (window-bounded when ``window_size > 0``, chunk-reset to ``O(chunk_size)``
    when ``chunk_size > 0``) plus the running scalar ``c_t[B, heads, 1]`` and
    per-key cumulative log-decay values when ``log_decay`` is connected.
    """

    _supports_inference_cache = True

    def __init__(
        self,
        heads,
        kv_heads=0,
        head_dim=0,
        v_head_dim=0,
        causal=False,
        window_size=0,
        qk_scale=0.0,
        logit_softcap=0.0,
        dropout=0.0,
        attention_sinks=False,
        chunk_size=0,
        *,
        input_shapes=None,
    ):
        super().__init__()
        self.heads = int(heads)
        self.kv_heads = int(kv_heads) if kv_heads > 0 else self.heads
        if self.heads % self.kv_heads != 0:
            raise HNDLError("E_CONSTRAINT", f"sdpa heads={self.heads} must be divisible by kv_heads={self.kv_heads}")
        self.causal = bool(causal)
        self.window_size = int(window_size)
        self.chunk_size = int(chunk_size)
        if self.window_size > 0 and self.chunk_size > 0:
            raise HNDLError("E_ARGUMENT", "sdpa chunk_size cannot be combined with window_size")
        self.qk_scale = float(qk_scale)
        self.logit_softcap = float(logit_softcap)
        self.dropout = float(dropout)
        self.attention_sinks = bool(attention_sinks)
        if self.attention_sinks:
            self.sinks = nn.Parameter(torch.zeros(self.heads))
        if input_shapes is not None:
            self._extra_ports = tuple(port for port in ("attn_bias", "log_decay") if port in input_shapes)
            if "log_decay" in input_shapes and not self.causal:
                raise HNDLError("E_ARGUMENT", "sdpa log_decay requires causal=True")
            dq = int(input_shapes["q"][2])
            dk = int(input_shapes["k"][2])
            dv = int(input_shapes["v"][2])
            self.head_dim = int(head_dim) if head_dim > 0 else (dq // self.heads)
            self.v_head_dim = int(v_head_dim) if v_head_dim > 0 else (dv // self.kv_heads)
            if dq != self.heads * self.head_dim or dk != self.kv_heads * self.head_dim:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"sdpa Q/K widths ({dq}, {dk}) conflict with heads={self.heads}, "
                    f"kv_heads={self.kv_heads}, head_dim={self.head_dim}",
                )
            if dv != self.kv_heads * self.v_head_dim:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"sdpa V width {dv} conflicts with kv_heads={self.kv_heads}, v_head_dim={self.v_head_dim}",
                )
        else:
            self._extra_ports = ()
            self.head_dim = int(head_dim)
            self.v_head_dim = int(v_head_dim)

        self._mask_cache = {}
        self._causal_cache = {}

    def _apply(self, fn, recurse=True):
        res = super()._apply(fn, recurse=recurse)
        self._mask_cache.clear()
        self._causal_cache.clear()
        if getattr(self, "_hndl_flex_attention", False):
            clear_attention_cache(self)
        return res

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

    def _get_window_bias(self, positions, device, dtype):
        if torch.compiler.is_compiling():
            return _window_bias(positions, device, dtype, self.window_size, self.causal)
        key = (self.window_size, self.causal, str(device), dtype)
        cached = self._mask_cache.get(key)
        if cached is None or cached.shape[0] < positions:
            with torch.inference_mode(False), torch.no_grad():
                cached = _window_bias(positions, device, dtype, self.window_size, self.causal)
            self._mask_cache[key] = cached
        return cached if cached.shape[0] == positions else cached[:positions, :positions]

    def _get_chunk_bias(self, positions, device, dtype):
        if torch.compiler.is_compiling():
            return _chunk_bias(positions, device, dtype, self.chunk_size, self.causal)
        key = ("chunk", self.chunk_size, self.causal, str(device), dtype)
        cached = self._mask_cache.get(key)
        if cached is None or cached.shape[0] < positions:
            with torch.inference_mode(False), torch.no_grad():
                cached = _chunk_bias(positions, device, dtype, self.chunk_size, self.causal)
            self._mask_cache[key] = cached
        return cached if cached.shape[0] == positions else cached[:positions, :positions]

    def _forward_cached(self, q, k, v, attn_bias, log_decay, cache, node_id):
        if not self.causal:
            raise HNDLError("E_UNSUPPORTED", "incremental sdpa requires causal=True")
        if attn_bias is not None:
            raise HNDLError("E_UNSUPPORTED", "incremental sdpa does not support explicit attn_bias")
        batch, count, dq = q.shape
        if k.shape[0] != batch or v.shape[0] != batch or k.shape[1] != count or v.shape[1] != count:
            raise HNDLError("E_CONSTRAINT", "incremental sdpa requires matching batch and chunk length across q, k, v")
        if log_decay is not None and tuple(log_decay.shape) != (batch, count, self.heads):
            raise HNDLError(
                "E_CONSTRAINT",
                f"sdpa log_decay shape {tuple(log_decay.shape)} does not match (B={batch}, T={count}, H={self.heads})",
            )

        head_dim = self.head_dim or (dq // self.heads)
        v_head_dim = self.v_head_dim or (v.shape[-1] // self.kv_heads)
        scale = self.qk_scale if self.qk_scale > 0.0 else (1.0 / math.sqrt(head_dim))

        state = cache._node(
            self,
            node_id,
            q,
            f"sdpa:{self.window_size}:{self.chunk_size}:{self.attention_sinks}:{log_decay is not None}",
        )
        offset, end = state.position, state.position + count

        qh = _split_heads(q, self.heads, head_dim)
        kh = _split_heads(k, self.kv_heads, head_dim)
        vh = _split_heads(v, self.kv_heads, v_head_dim)
        chunk_start = 0
        if self.chunk_size > 0:
            kh, vh, chunk_start = _kv_append_chunk(cache, state, kh, vh, self.chunk_size)
        else:
            kh, vh = _kv_append(cache, state, kh, vh, self.window_size)
        key_count = kh.shape[-2]
        query_offset = key_count - count

        chunk_allowed = None
        if self.chunk_size > 0 and count > 1:
            q_pos = torch.arange(offset, end, device=q.device)[:, None]
            k_pos = torch.arange(chunk_start, end, device=q.device)[None, :]
            chunk_allowed = (k_pos <= q_pos) & ((k_pos // self.chunk_size) == (q_pos // self.chunk_size))

        c_chunk = None
        decay_mask = None
        if log_decay is not None:
            calc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
            c_prev = state.tensors.get("c_prev")
            if c_prev is None:
                c_prev = torch.zeros((batch, self.heads, 1), device=q.device, dtype=calc_dtype)
            c_chunk = c_prev + torch.cumsum(log_decay.transpose(1, 2).to(calc_dtype), dim=-1)
            if self.chunk_size > 0:
                capacity = min(cache.max_seq_len, self.chunk_size)
            elif self.window_size:
                capacity = min(cache.max_seq_len, self.window_size)
            else:
                capacity = cache.max_seq_len
            if "log_decay_c" not in state.tensors:
                state.tensors["log_decay_c"] = torch.empty(
                    (batch, self.heads, capacity, 1), device=q.device, dtype=calc_dtype
                )
            if self.chunk_size > 0:
                key_c = _append_chunk_single(state.tensors["log_decay_c"], c_chunk.unsqueeze(-1), state.position, self.chunk_size)
            elif self.window_size:
                key_c = _append_window(state.tensors["log_decay_c"], c_chunk.unsqueeze(-1), state.position)
            else:
                state.tensors["log_decay_c"][..., offset:end, :].copy_(c_chunk.unsqueeze(-1))
                key_c = state.tensors["log_decay_c"][..., :end, :]
            decay_bias = c_chunk.unsqueeze(-1) - key_c.squeeze(-1).unsqueeze(-2)
            if chunk_allowed is not None:
                decay_bias = decay_bias.masked_fill(~chunk_allowed, float("-inf"))
            elif count > 1:
                allowed = _decode_mask(query_offset, count, key_count, q.device, self.window_size)
                decay_bias = decay_bias.masked_fill(~allowed, float("-inf"))
            decay_mask = decay_bias.to(q.dtype)

        sinks = self.sinks if self.attention_sinks else None
        fwad_active = _is_forward_ad_active(qh, kh, vh, decay_mask, sinks)

        if (
            decay_mask is None
            and not self.attention_sinks
            and self.chunk_size == 0
            and not fwad_active
            and self.qk_scale == 0.0
            and head_dim == v_head_dim
            and getattr(self, "_hndl_flex_attention", False)
            and (count > 1 or self.logit_softcap > 0.0)
        ):
            fused = specialized_attention(
                qh,
                kh,
                vh,
                causal=(count > 1),
                window_size=(0 if count == 1 else self.window_size),
                softcap=self.logit_softcap,
                query_offset=(0 if count == 1 else query_offset),
                owner=self,
            )
            if fused is not None:
                state.position = end
                return fused.transpose(1, 2).reshape(batch, count, self.heads * v_head_dim)

        if decay_mask is not None:
            mask = decay_mask
            is_causal = False
        elif chunk_allowed is not None:
            mask = chunk_allowed
            is_causal = False
        elif self.chunk_size > 0:
            mask = None
            is_causal = False
        else:
            mask = None
            is_causal = query_offset == 0 and count > 1
            if count > 1 and (self.window_size > 0 or query_offset > 0):
                mask = _decode_mask(query_offset, count, key_count, q.device, self.window_size)
                is_causal = False

        if self.logit_softcap > 0.0 or self.attention_sinks or fwad_active:
            repeats = self.heads // self.kv_heads
            qg = qh.reshape(batch, self.kv_heads, repeats, count, head_dim)
            scores = (qg @ kh.unsqueeze(2).transpose(-2, -1)) * scale
            if self.logit_softcap > 0.0:
                scores = self.logit_softcap * torch.tanh(scores / self.logit_softcap)
            if decay_mask is not None:
                scores = scores + decay_mask.reshape(batch, self.kv_heads, repeats, count, key_count)
            else:
                bool_mask = mask
                if bool_mask is None and is_causal:
                    bool_mask = _decode_mask(query_offset, count, key_count, q.device)
                if bool_mask is not None:
                    scores = scores.masked_fill(~bool_mask, float("-inf"))
            weights = _softmax_with_optional_sinks(scores, sinks)
            attended = (weights @ vh.unsqueeze(2)).reshape(batch, self.heads, count, v_head_dim)
        else:
            attended = F.scaled_dot_product_attention(
                qh,
                kh,
                vh,
                attn_mask=mask,
                is_causal=is_causal,
                scale=scale,
                enable_gqa=(self.kv_heads != self.heads),
            )

        if c_chunk is not None:
            if "c_prev" not in state.tensors:
                state.tensors["c_prev"] = c_chunk[..., -1:].detach().clone()
            else:
                state.tensors["c_prev"].copy_(c_chunk[..., -1:])
        state.position = end
        return attended.transpose(1, 2).reshape(batch, count, self.heads * v_head_dim)

    def forward(self, q, k, v, *extra, attn_bias=None, log_decay=None, cache=None, node_id=None):
        attn_bias, log_decay = _unpack_optional(self._extra_ports, extra, attn_bias, log_decay)
        if cache is not None:
            return self._forward_cached(q, k, v, attn_bias, log_decay, cache, node_id)

        batch, t_q, dq = q.shape
        t_kv = k.shape[1]
        head_dim = self.head_dim or (dq // self.heads)
        v_head_dim = self.v_head_dim or (v.shape[-1] // self.kv_heads)
        scale = self.qk_scale if self.qk_scale > 0.0 else (1.0 / math.sqrt(head_dim))

        if batch == 0 or t_q == 0:
            return q.new_zeros((batch, t_q, self.heads * v_head_dim))

        if log_decay is not None:
            if not self.causal:
                raise HNDLError("E_ARGUMENT", "sdpa log_decay requires causal=True")
            if t_q != t_kv:
                raise HNDLError("E_CONSTRAINT", f"sdpa log_decay requires T_kv == T, got T={t_q} and T_kv={t_kv}")
            if tuple(log_decay.shape) != (batch, t_q, self.heads):
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"sdpa log_decay shape {tuple(log_decay.shape)} does not match (B={batch}, T={t_q}, H={self.heads})",
                )
        if (self.causal or self.window_size > 0 or self.chunk_size > 0) and t_q != t_kv:
            raise HNDLError(
                "E_CONSTRAINT",
                f"sdpa with causal/window/chunk requires T_kv == T, got T={t_q} and T_kv={t_kv}",
            )

        qh = _split_heads(q, self.heads, head_dim)
        kh = _split_heads(k, self.kv_heads, head_dim)
        vh = _split_heads(v, self.kv_heads, v_head_dim)
        sinks = self.sinks if self.attention_sinks else None

        if (
            attn_bias is None
            and log_decay is None
            and not self.attention_sinks
            and self.chunk_size == 0
            and not _is_forward_ad_active(qh, kh, vh)
            and self.qk_scale == 0.0
            and head_dim == v_head_dim
            and getattr(self, "_hndl_flex_attention", False)
        ):
            fused = specialized_attention(
                qh,
                kh,
                vh,
                causal=self.causal,
                window_size=self.window_size,
                softcap=self.logit_softcap,
                dropout_p=self.dropout if self.training else 0.0,
                mask=None,
                owner=self,
            )
            if fused is not None:
                return fused.transpose(1, 2).reshape(batch, t_q, self.heads * v_head_dim)

        mask = None
        if attn_bias is not None:
            mask = _normalize_attn_bias(attn_bias, batch, self.heads, t_q, t_kv, qh.dtype)

        if log_decay is not None:
            calc_dtype = torch.float64 if qh.dtype == torch.float64 else torch.float32
            c = torch.cumsum(log_decay.to(calc_dtype), dim=1).transpose(1, 2)
            decay = (c.unsqueeze(-1) - c.unsqueeze(-2)).to(qh.dtype)
            mask = decay if mask is None else (mask + decay)

        frozen_attn_mask = self._buffers.get("_frozen_attn_mask")
        if (
            frozen_attn_mask is not None
            and frozen_attn_mask.device == q.device
            and frozen_attn_mask.shape[-2] == t_q
            and frozen_attn_mask.shape[-1] == t_kv
        ):
            if mask is None:
                mask = frozen_attn_mask if frozen_attn_mask.dtype == qh.dtype else frozen_attn_mask.to(dtype=qh.dtype)
            else:
                blocked = torch.isneginf(frozen_attn_mask)
                mask = mask.masked_fill(blocked, float("-inf"))
        elif self.chunk_size > 0:
            if mask is None:
                mask = self._get_chunk_bias(t_q, q.device, qh.dtype)
            else:
                blocked = _chunk_blocked(t_q, q.device, self.chunk_size, self.causal)
                mask = mask.masked_fill(blocked, float("-inf"))
        elif self.window_size > 0:
            if mask is None:
                mask = self._get_window_bias(t_q, q.device, qh.dtype)
            else:
                blocked = _window_blocked(t_q, q.device, self.window_size, self.causal)
                mask = mask.masked_fill(blocked, float("-inf"))
        elif self.causal and mask is not None:
            blocked = _causal_blocked(t_q, q.device)
            mask = mask.masked_fill(blocked, float("-inf"))

        fwad_active = _is_forward_ad_active(qh, kh, vh, mask, sinks)

        if self.logit_softcap > 0.0 or self.attention_sinks or fwad_active:
            if self.kv_heads != self.heads:
                repeats = self.heads // self.kv_heads
                q_view = qh.view(batch, self.kv_heads, repeats, t_q, head_dim)
                k_view = kh.unsqueeze(2).transpose(-2, -1)
                scores = (q_view @ k_view) * scale
                if self.logit_softcap > 0.0:
                    scores = self.logit_softcap * torch.tanh(scores / self.logit_softcap)
                if mask is not None:
                    if mask.ndim == 2:
                        scores = scores + mask.view(1, 1, 1, t_q, t_kv)
                    elif mask.shape[1] == 1:
                        scores = scores + mask.view(batch, 1, 1, t_q, t_kv)
                    else:
                        scores = scores + mask.view(batch, self.kv_heads, repeats, t_q, t_kv)
                elif self.causal:
                    causal_bias = self._get_causal_bias(t_q, q.device, scores.dtype)
                    scores = scores + causal_bias.view(1, 1, 1, t_q, t_kv)
                weights = _softmax_with_optional_sinks(scores, sinks)
                if self.dropout > 0.0 and self.training:
                    weights = F.dropout(weights, p=self.dropout)
                attended = (weights @ vh.unsqueeze(2)).view(batch, self.heads, t_q, v_head_dim)
            else:
                scores = (qh @ kh.transpose(-2, -1)) * scale
                if self.logit_softcap > 0.0:
                    scores = self.logit_softcap * torch.tanh(scores / self.logit_softcap)
                if mask is not None:
                    scores = scores + mask
                elif self.causal:
                    scores = scores + self._get_causal_bias(t_q, q.device, scores.dtype)
                weights = _softmax_with_optional_sinks(scores, sinks)
                if self.dropout > 0.0 and self.training:
                    weights = F.dropout(weights, p=self.dropout)
                attended = weights @ vh
        else:
            attended = F.scaled_dot_product_attention(
                qh,
                kh,
                vh,
                attn_mask=mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=(self.causal and mask is None),
                scale=scale,
                enable_gqa=(self.kv_heads != self.heads),
            )
        return attended.transpose(1, 2).reshape(batch, t_q, self.heads * v_head_dim)

    def extra_repr(self):
        opts = ""
        if self.kv_heads != self.heads:
            opts += f", kv_heads={self.kv_heads}"
        if self.head_dim:
            opts += f", head_dim={self.head_dim}"
        if self.v_head_dim and self.v_head_dim != self.head_dim:
            opts += f", v_head_dim={self.v_head_dim}"
        if self.window_size > 0:
            opts += f", window_size={self.window_size}"
        if self.chunk_size > 0:
            opts += f", chunk_size={self.chunk_size}"
        if self.attention_sinks:
            opts += ", attention_sinks=True"
        if self.qk_scale > 0.0:
            opts += f", qk_scale={self.qk_scale}"
        if self.logit_softcap > 0.0:
            opts += f", logit_softcap={self.logit_softcap}"
        if self.dropout > 0.0:
            opts += f", dropout={self.dropout}"
        return f"heads={self.heads}, causal={self.causal}{opts}"
