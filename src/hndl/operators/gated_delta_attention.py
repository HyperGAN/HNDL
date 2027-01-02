"""Kimi Delta Attention (KDA) and Gated DeltaNet with chunkwise parallel WY evaluation."""

import torch
from torch import nn
from torch.nn import functional as F

from ..errors import HNDLError
from ..inference import _causal_conv
from ..kernels import try_delta_scan
from ..kernels._dispatch import dispatch_kernel, has_kernel_dispatch
from ._packing import _global_call_hooks, _has_call_hooks, clear_packed_cache, project
from ..operator import Arg, Example, operator


def _plain_conv1d(module):
    return (
        type(module) is nn.Conv1d
        and "forward" not in module.__dict__
        and not _has_call_hooks(module)
        and not _global_call_hooks()
    )


def _channel_delta_gram_gda(q, k, cum_log_a, beta, *, subblock=8):
    """Zero-sync exact channel-decay Gram matrices for delta rule (all exponents <= 0)."""
    *lead, c_len, d_k = k.shape
    device = k.device
    if c_len <= subblock:
        diff = (cum_log_a.unsqueeze(-2) - cum_log_a.unsqueeze(-3)).clamp(max=0.0)
        decay = torch.exp(diff)
        beta_w = beta.unsqueeze(-2)
        inner_k = (k.unsqueeze(-2) * decay * k.unsqueeze(-3)).sum(-1) * beta_w
        inner_q = (q.unsqueeze(-2) * decay * k.unsqueeze(-3)).sum(-1) * beta_w
        return torch.tril(inner_k, diagonal=-1), torch.tril(inner_q, diagonal=0)

    rem = c_len % subblock
    if rem != 0:
        pad = subblock - rem
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        cum_log_a = torch.cat((cum_log_a, cum_log_a[..., -1:, :].expand(*lead, pad, d_k)), dim=-2)
        beta = F.pad(beta, (0, pad))
    c_pad = k.shape[-2]
    n_blk = c_pad // subblock

    qb = q.reshape(*lead, n_blk, subblock, d_k)
    kb = k.reshape(*lead, n_blk, subblock, d_k)
    gb = cum_log_a.reshape(*lead, n_blk, subblock, d_k)

    dec_diag = torch.exp((gb.unsqueeze(-2) - gb.unsqueeze(-3)).clamp(max=0.0))
    kk_diag = torch.tril((kb.unsqueeze(-2) * dec_diag * kb.unsqueeze(-3)).sum(-1), diagonal=-1)
    qk_diag = torch.tril((qb.unsqueeze(-2) * dec_diag * kb.unsqueeze(-3)).sum(-1), diagonal=0)

    g_start = gb[..., :1, :]
    g_end = gb[..., -1:, :]
    exp_from_start = torch.exp((gb - g_start).clamp(max=0.0))
    exp_to_end = torch.exp((g_end - gb).clamp(max=0.0))

    kq_u = torch.cat((kb * exp_from_start, qb * exp_from_start), dim=-2)
    k_v = kb * exp_to_end

    p_idx, q_idx = torch.tril_indices(n_blk, n_blk, offset=-1, device=device)
    bridge = torch.exp(
        (g_start.squeeze(-2)[..., p_idx, :] - g_end.squeeze(-2)[..., q_idx, :]).clamp(max=0.0)
    ).unsqueeze(-2)
    kq_off = torch.matmul(kq_u[..., p_idx, :, :] * bridge, k_v[..., q_idx, :, :].transpose(-2, -1))
    kk_off, qk_off = kq_off.split(subblock, dim=-2)

    kk_grid = kk_diag.new_zeros((*lead, n_blk, n_blk, subblock, subblock))
    qk_grid = qk_diag.new_zeros((*lead, n_blk, n_blk, subblock, subblock))
    diag_idx = torch.arange(n_blk, device=device)
    kk_grid[..., diag_idx, diag_idx, :, :] = kk_diag
    qk_grid[..., diag_idx, diag_idx, :, :] = qk_diag
    kk_grid[..., p_idx, q_idx, :, :] = kk_off
    qk_grid[..., p_idx, q_idx, :, :] = qk_off

    n_lead = len(lead)
    perm = (*range(n_lead), n_lead, n_lead + 2, n_lead + 1, n_lead + 3)
    beta_w = beta.unsqueeze(-2)
    a_mat = kk_grid.permute(perm).reshape(*lead, c_pad, c_pad) * beta_w
    b_mat = qk_grid.permute(perm).reshape(*lead, c_pad, c_pad) * beta_w
    if rem != 0:
        a_mat = a_mat[..., :c_len, :c_len]
        b_mat = b_mat[..., :c_len, :c_len]
    return a_mat, b_mat


def _channel_dplr_gram_gda(q, k, u, b_vec, cum_log_w, cum_log_w_prev, *, subblock=8):
    """Zero-sync exact channel-decay Gram matrices for RWKV-7 DPLR rule (all exponents <= 0)."""
    *lead, c_len, d_k = k.shape
    device = k.device
    if c_len <= subblock:
        dec_prev = torch.exp((cum_log_w_prev.unsqueeze(-2) - cum_log_w.unsqueeze(-3)).clamp(max=0.0))
        a_mat = torch.tril((u.unsqueeze(-2) * dec_prev * b_vec.unsqueeze(-3)).sum(-1), diagonal=-1)
        p_mat = torch.tril((u.unsqueeze(-2) * dec_prev * k.unsqueeze(-3)).sum(-1), diagonal=-1)
        dec_curr = torch.exp((cum_log_w.unsqueeze(-2) - cum_log_w.unsqueeze(-3)).clamp(max=0.0))
        q_k = torch.tril((q.unsqueeze(-2) * dec_curr * k.unsqueeze(-3)).sum(-1), diagonal=0)
        q_b = torch.tril((q.unsqueeze(-2) * dec_curr * b_vec.unsqueeze(-3)).sum(-1), diagonal=0)
        return a_mat, p_mat, q_k, q_b

    rem = c_len % subblock
    if rem != 0:
        pad = subblock - rem
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        u = F.pad(u, (0, 0, 0, pad))
        b_vec = F.pad(b_vec, (0, 0, 0, pad))
        last_w = cum_log_w[..., -1:, :].expand(*lead, pad, d_k)
        cum_log_w = torch.cat((cum_log_w, last_w), dim=-2)
        cum_log_w_prev = torch.cat((cum_log_w_prev, last_w), dim=-2)
    c_pad = k.shape[-2]
    n_blk = c_pad // subblock

    qb = q.reshape(*lead, n_blk, subblock, d_k)
    kb = k.reshape(*lead, n_blk, subblock, d_k)
    ub = u.reshape(*lead, n_blk, subblock, d_k)
    bb = b_vec.reshape(*lead, n_blk, subblock, d_k)
    gb = cum_log_w.reshape(*lead, n_blk, subblock, d_k)
    gpb = cum_log_w_prev.reshape(*lead, n_blk, subblock, d_k)

    dec_prev = torch.exp((gpb.unsqueeze(-2) - gb.unsqueeze(-3)).clamp(max=0.0))
    a_diag = torch.tril((ub.unsqueeze(-2) * dec_prev * bb.unsqueeze(-3)).sum(-1), diagonal=-1)
    p_diag = torch.tril((ub.unsqueeze(-2) * dec_prev * kb.unsqueeze(-3)).sum(-1), diagonal=-1)
    dec_curr = torch.exp((gb.unsqueeze(-2) - gb.unsqueeze(-3)).clamp(max=0.0))
    qk_diag = torch.tril((qb.unsqueeze(-2) * dec_curr * kb.unsqueeze(-3)).sum(-1), diagonal=0)
    qb_diag = torch.tril((qb.unsqueeze(-2) * dec_curr * bb.unsqueeze(-3)).sum(-1), diagonal=0)

    g_start = gb[..., :1, :]
    gp_start = gpb[..., :1, :]
    g_end = gb[..., -1:, :]
    u_left = ub * torch.exp((gpb - gp_start).clamp(max=0.0))
    q_left = qb * torch.exp((gb - g_start).clamp(max=0.0))
    exp_to_end = torch.exp((g_end - gb).clamp(max=0.0))
    bk_right = torch.cat((bb * exp_to_end, kb * exp_to_end), dim=-2)

    p_idx, q_idx = torch.tril_indices(n_blk, n_blk, offset=-1, device=device)
    bridge_prev = torch.exp(
        (gp_start.squeeze(-2)[..., p_idx, :] - g_end.squeeze(-2)[..., q_idx, :]).clamp(max=0.0)
    ).unsqueeze(-2)
    bridge_curr = torch.exp(
        (g_start.squeeze(-2)[..., p_idx, :] - g_end.squeeze(-2)[..., q_idx, :]).clamp(max=0.0)
    ).unsqueeze(-2)
    uq_left = torch.cat(
        (u_left[..., p_idx, :, :] * bridge_prev, q_left[..., p_idx, :, :] * bridge_curr),
        dim=-2,
    )
    prod = torch.matmul(uq_left, bk_right[..., q_idx, :, :].transpose(-2, -1))
    top, bot = prod.split(subblock, dim=-2)
    a_off, p_off = top.split(subblock, dim=-1)
    qb_off, qk_off = bot.split(subblock, dim=-1)

    n_lead = len(lead)
    perm = (*range(n_lead), n_lead, n_lead + 2, n_lead + 1, n_lead + 3)
    diag_idx = torch.arange(n_blk, device=device)

    def _assemble(diag, off):
        grid = diag.new_zeros((*lead, n_blk, n_blk, subblock, subblock))
        grid[..., diag_idx, diag_idx, :, :] = diag
        grid[..., p_idx, q_idx, :, :] = off
        mat = grid.permute(perm).reshape(*lead, c_pad, c_pad)
        return mat[..., :c_len, :c_len] if rem != 0 else mat

    return _assemble(a_diag, a_off), _assemble(p_diag, p_off), _assemble(qk_diag, qk_off), _assemble(qb_diag, qb_off)


def _relation(s):
    s.rank("x", 3)
    s.rank("out", 3)
    heads = s.args["heads"]
    v_heads = s.args.get("v_heads", 0)
    head_dim = s.args["head_dim"]
    if v_heads > 0 and v_heads % heads != 0:
        s.error(
            "E_CONSTRAINT",
            f"gated_delta_attention v_heads={v_heads} must be a positive multiple of heads={heads}",
        )
    eff_v_heads = v_heads if v_heads > 0 else heads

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
    if shape is not None and shape[2] is not None:
        d = shape[2]
        if head_dim == 0 and d % eff_v_heads != 0:
            if v_heads > 0:
                s.error(
                    "E_CONSTRAINT",
                    f"gated_delta_attention v_heads={v_heads} must divide width D={d} when head_dim=0",
                )
            else:
                s.error(
                    "E_CONSTRAINT",
                    f"gated_delta_attention heads={heads} must divide width D={d} when head_dim=0",
                )


def _reference(module):
    heads = module.heads
    v_heads = getattr(module, "v_heads", heads)
    head_dim = module.head_dim
    qk_inner_dim = heads * head_dim
    v_inner_dim = v_heads * head_dim
    repeat_factor = v_heads // heads
    conv_size = module.conv_size
    decay_kind = module.decay_kind
    rule = module.rule
    output_gate_act = getattr(module, "output_gate_act", "sigmoid")
    use_dt_bias = getattr(module, "use_dt_bias", False)
    eps = module.eps

    def run(x):
        b, t, _ = x.shape
        if t == 0 or b == 0:
            return x * 0.0
        q = F.linear(x, module.q_proj.weight, module.q_proj.bias)
        k = F.linear(x, module.k_proj.weight, module.k_proj.bias)
        v = F.linear(x, module.v_proj.weight, module.v_proj.bias)
        kappa = F.linear(x, module.kappa_proj.weight, module.kappa_proj.bias) if rule == "dplr" else None

        if conv_size > 0:
            pad = (conv_size - 1, 0)
            q = F.conv1d(
                F.pad(q.transpose(1, 2), pad),
                module.conv_q.weight,
                module.conv_q.bias,
                groups=qk_inner_dim,
            )[..., :t].transpose(1, 2)
            k = F.conv1d(
                F.pad(k.transpose(1, 2), pad),
                module.conv_k.weight,
                module.conv_k.bias,
                groups=qk_inner_dim,
            )[..., :t].transpose(1, 2)
            v = F.conv1d(
                F.pad(v.transpose(1, 2), pad),
                module.conv_v.weight,
                module.conv_v.bias,
                groups=v_inner_dim,
            )[..., :t].transpose(1, 2)
            q = F.silu(q)
            k = F.silu(k)
            v = F.silu(v)
            if rule == "dplr":
                kappa = F.conv1d(
                    F.pad(kappa.transpose(1, 2), pad),
                    module.conv_kappa.weight,
                    module.conv_kappa.bias,
                    groups=qk_inner_dim,
                )[..., :t].transpose(1, 2)
                kappa = F.silu(kappa)

        q = q.view(b, t, heads, head_dim).permute(0, 2, 1, 3)
        k = k.view(b, t, heads, head_dim).permute(0, 2, 1, 3)
        v = v.view(b, t, v_heads, head_dim).permute(0, 2, 1, 3)

        q = F.normalize(q, p=2.0, dim=-1, eps=eps)
        k = F.normalize(k, p=2.0, dim=-1, eps=eps)
        if repeat_factor > 1:
            q = q.repeat_interleave(repeat_factor, dim=1)
            k = k.repeat_interleave(repeat_factor, dim=1)

        if rule == "dplr":
            kappa = kappa.view(b, t, heads, head_dim).permute(0, 2, 1, 3)
            kappa = F.normalize(kappa, p=2.0, dim=-1, eps=eps)
            if repeat_factor > 1:
                kappa = kappa.repeat_interleave(repeat_factor, dim=1)
            a_down = F.linear(x, module.a_down.weight, module.a_down.bias)
            a_up = F.linear(F.silu(a_down), module.a_up.weight, module.a_up.bias)
            a_vec = torch.sigmoid(a_up).view(b, t, v_heads, head_dim).permute(0, 2, 1, 3)
        else:
            beta = torch.sigmoid(F.linear(x, module.b_proj.weight, module.b_proj.bias)).permute(0, 2, 1)

        calc_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        if decay_kind == "channel":
            a_down = F.linear(x, module.alpha_down.weight, module.alpha_down.bias)
            a_up = F.linear(F.silu(a_down), module.alpha_up.weight, module.alpha_up.bias)
            a_logits = a_up.view(b, t, v_heads, head_dim).permute(0, 2, 1, 3).to(calc_dtype)
            if use_dt_bias:
                a_logits = a_logits + module.dt_bias.to(calc_dtype).view(1, v_heads, 1, head_dim)
            rate = torch.exp(module.A_log.to(calc_dtype)).view(1, v_heads, 1, head_dim)
            log_alpha = -rate * F.softplus(a_logits)
        else:
            a_logits = (
                F.linear(x, module.alpha_proj.weight, module.alpha_proj.bias)
                .permute(0, 2, 1)
                .unsqueeze(-1)
                .to(calc_dtype)
            )
            if use_dt_bias:
                a_logits = a_logits + module.dt_bias.to(calc_dtype).view(1, v_heads, 1, 1)
            rate = torch.exp(module.A_log.to(calc_dtype)).view(1, v_heads, 1, 1)
            log_alpha = -rate * F.softplus(a_logits)
        alpha = torch.exp(log_alpha)

        g_down = F.linear(x, module.gate_down.weight, module.gate_down.bias)
        g_up = F.linear(F.silu(g_down), module.gate_up.weight, module.gate_up.bias)
        g_act = F.silu(g_up) if output_gate_act == "silu" else torch.sigmoid(g_up)
        g = g_act.view(b, t, v_heads, head_dim)

        out = []
        S = torch.zeros(b, v_heads, head_dim, head_dim, device=x.device, dtype=calc_dtype)
        q_c = q.to(calc_dtype)
        k_c = k.to(calc_dtype)
        v_c = v.to(calc_dtype)
        alpha_c = alpha.to(calc_dtype)
        if rule == "dplr":
            kappa_c = kappa.to(calc_dtype)
            a_c = a_vec.to(calc_dtype)
            for step in range(t):
                w_t = alpha_c[:, :, step, :, None]
                u_t = kappa_c[:, :, step]
                b_t = a_c[:, :, step] * u_t
                r_t = (S.transpose(-2, -1) @ u_t.unsqueeze(-1)).squeeze(-1)
                S = (
                    w_t * S
                    - b_t.unsqueeze(-1) @ r_t.unsqueeze(-2)
                    + k_c[:, :, step].unsqueeze(-1) @ v_c[:, :, step].unsqueeze(-2)
                )
                o_step = (S.transpose(-2, -1) @ q_c[:, :, step].unsqueeze(-1)).squeeze(-1)
                out.append(o_step)
        else:
            beta_c = beta.to(calc_dtype)
            for step in range(t):
                a_t = alpha_c[:, :, step, :, None]
                S_decay = a_t * S
                v_pred = (S_decay.transpose(-2, -1) @ k_c[:, :, step, :, None]).squeeze(-1)
                err = v_c[:, :, step] - v_pred
                S = S_decay + beta_c[:, :, step, None, None] * (k_c[:, :, step, :, None] @ err[:, :, None, :])
                o_step = (S.transpose(-2, -1) @ q_c[:, :, step, :, None]).squeeze(-1)
                out.append(o_step)

        out = torch.stack(out, dim=2)
        out = out.permute(0, 2, 1, 3)
        out = F.rms_norm(out, (head_dim,), eps=eps) * module.rms_norm_weight.to(calc_dtype)
        out = (out * g.to(calc_dtype)).to(x.dtype)
        out = out.reshape(b, t, v_inner_dim)
        return F.linear(out, module.o_proj.weight, module.o_proj.bias)

    return run


@operator(
    "gated_delta_attention",
    param_roles={"A_log": "operator_state", "dt_bias": "operator_state", "rms_norm_weight": "norm_scale"},
    summary="Kimi Delta Attention (KDA) and Gated DeltaNet with chunkwise parallel WY evaluation.",
    shape="x[B, T, D] -> out[B, T, D]",
    relation=_relation,
    args={
        "heads": Arg(
            int, min=1, help="Number of query/key attention heads; must divide width D when head_dim=0 and v_heads=0."
        ),
        "head_dim": Arg(
            int, 0, min=0, positional=False, help="Dimension per head; 0 defaults to D // (v_heads or heads)."
        ),
        "decay_kind": Arg(
            str,
            "channel",
            choices=("channel", "head"),
            positional=False,
            help='Decay granularity: "channel" for Kimi KDA, "head" for Gated DeltaNet.',
        ),
        "gate_rank": Arg(
            int,
            0,
            min=0,
            positional=False,
            help="Low-rank bottleneck rank for decay and output gates; 0 defaults to max(head_dim, D // 16).",
        ),
        "conv_size": Arg(
            int,
            4,
            min=0,
            max=16,
            positional=False,
            help="Causal depthwise 1D conv kernel size on Q/K/V; 0 disables convolution.",
        ),
        "chunk_size": Arg(
            int,
            64,
            min=1,
            max=512,
            positional=False,
            help="Chunk size for parallel WY/DPLR Tensor Core evaluation in forward().",
        ),
        "bias": Arg(bool, False, positional=False, help="Add learned bias to input and output projections."),
        "eps": Arg(
            float,
            1e-6,
            min=0,
            exclusive_min=True,
            positional=False,
            help="Epsilon for L2 norm and RMSNorm.",
        ),
        "rule": Arg(
            str,
            "delta",
            choices=("delta", "dplr"),
            positional=False,
            since="0.20.0",
            help='State transition rule: "delta" for Gated DeltaNet / KDA, "dplr" for RWKV-7 generalized diagonal-plus-low-rank (DPLR) evolution.',
        ),
        "v_heads": Arg(
            int,
            0,
            min=0,
            positional=False,
            since="0.21.0",
            help="Number of value and recurrent-state heads; 0 defaults to heads. When non-zero, must be a positive multiple of heads (Qwen3-Next / Qwen3.5 asymmetric GDN).",
        ),
        "output_gate_act": Arg(
            str,
            "sigmoid",
            choices=("sigmoid", "silu"),
            positional=False,
            since="0.21.0",
            help='Output gate activation: "sigmoid" (KDA / Gated DeltaNet default) or "silu" (Qwen3-Next / Qwen3.5).',
        ),
        "dt_bias": Arg(
            bool,
            False,
            positional=False,
            since="0.21.0",
            help="Add a learnable dt_bias parameter inside the softplus decay transform, matching Qwen3-Next / Qwen3.5.",
        ),
    },
    examples=[
        Example(
            'gated_delta_attention(4, decay_kind="channel", chunk_size=32)',
            ("B", 16, 64),
            ("B", 16, 64),
            "Kimi Delta Attention with channel-wise decay and chunk size 32.",
        ),
        Example(
            'gated_delta_attention(4, decay_kind="head", chunk_size=32)',
            ("B", 16, 64),
            ("B", 16, 64),
            "Gated DeltaNet with scalar head decay and chunk size 32.",
        ),
        Example(
            "gated_delta_attention(2, head_dim=16, conv_size=0, chunk_size=16)",
            ("B", 12, 32),
            ("B", 12, 32),
            "Gated delta attention with explicit head_dim and convolution disabled.",
        ),
        Example(
            'gated_delta_attention(4, decay_kind="channel", rule="dplr", conv_size=0, chunk_size=16)',
            ("B", 16, 64),
            ("B", 16, 64),
            "RWKV-7 generalized DPLR linear-RNN state evolution with decoupled removal/replacement keys and vector learning rate.",
        ),
        Example(
            'gated_delta_attention(2, v_heads=4, head_dim=16, decay_kind="head", output_gate_act="silu", dt_bias=True, chunk_size=16)',
            ("B", 16, 64),
            ("B", 16, 64),
            "Qwen3-Next / Qwen3.5 asymmetric-head Gated DeltaNet with SiLU output gating and learnable dt_bias.",
        ),
    ],
    reference=_reference,
    category="sequence",
)
class GatedDeltaAttention(nn.Module):
    """Kimi Delta Attention (KDA), Gated DeltaNet, and RWKV-7 DPLR associative memory.

    Under ``rule="delta"`` (default), evaluates associative memory updates with
    error-correction delta rule: residual error ``e_t = v_t - S_{t-1}^T k_t`` is
    written into memory state ``S_t``. Under ``rule="dplr"`` (RWKV-7 "Goose",
    arXiv:2503.14456), evaluates generalized diagonal-plus-low-rank state
    evolution with separate L2-normalized removal key ``kappa_t``, replacement
    key ``k_t``, bounded decay ``w_t = exp(-exp(A_log) * softplus(...))``, and
    per-channel vector in-context learning rate ``a_t = sigmoid(...)``:

    ``S_t = S_{t-1} (diag(w_t) - kappa_t^T (a_t * kappa_t)) + v_t^T k_t``

    In ``forward()``, native PyTorch Tensor Core chunkwise parallel WY
    representation evaluates intra-chunk dependencies via
    ``torch.linalg.solve_triangular``, while inter-chunk states are propagated
    across chunks.
    """

    def __init__(
        self,
        heads,
        head_dim=0,
        decay_kind="channel",
        gate_rank=0,
        conv_size=4,
        chunk_size=64,
        bias=False,
        eps=1e-6,
        rule="delta",
        v_heads=0,
        output_gate_act="sigmoid",
        dt_bias=False,
        *,
        D,
    ):
        super().__init__()
        self.heads = int(heads)
        self.v_heads = int(v_heads) if int(v_heads) > 0 else self.heads
        if self.v_heads % self.heads != 0:
            raise HNDLError(
                "E_CONSTRAINT",
                f"gated_delta_attention v_heads={self.v_heads} must be a positive multiple of heads={self.heads}",
            )
        self.D = int(D)
        if head_dim == 0:
            if self.D % self.v_heads != 0:
                if int(v_heads) > 0:
                    raise HNDLError(
                        "E_CONSTRAINT",
                        f"gated_delta_attention v_heads={self.v_heads} must divide width D={self.D} when head_dim=0",
                    )
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"gated_delta_attention heads={self.heads} must divide width D={self.D} when head_dim=0",
                )
            self.head_dim = self.D // self.v_heads
        else:
            self.head_dim = int(head_dim)
        self.decay_kind = str(decay_kind)
        self.gate_rank = (
            int(gate_rank) if gate_rank > 0 else max(self.head_dim, max(1, self.D // 16))
        )
        self.conv_size = int(conv_size)
        self.chunk_size = int(chunk_size)
        self.bias = bool(bias)
        self.eps = float(eps)
        self.rule = str(rule)
        if self.rule not in ("delta", "dplr"):
            raise HNDLError("E_ARGUMENT", f"rule must be 'delta' or 'dplr', got {self.rule!r}")
        self.output_gate_act = str(output_gate_act)
        if self.output_gate_act not in ("sigmoid", "silu"):
            raise HNDLError(
                "E_ARGUMENT", f"output_gate_act must be 'sigmoid' or 'silu', got {self.output_gate_act!r}"
            )
        self.use_dt_bias = bool(dt_bias)

        qk_inner_dim = self.heads * self.head_dim
        v_inner_dim = self.v_heads * self.head_dim
        self.q_proj = nn.Linear(self.D, qk_inner_dim, bias=self.bias)
        self.k_proj = nn.Linear(self.D, qk_inner_dim, bias=self.bias)
        self.v_proj = nn.Linear(self.D, v_inner_dim, bias=self.bias)
        if self.rule == "dplr":
            self.kappa_proj = nn.Linear(self.D, qk_inner_dim, bias=self.bias)

        if self.conv_size > 0:
            self.conv_q = nn.Conv1d(
                qk_inner_dim, qk_inner_dim, kernel_size=self.conv_size, groups=qk_inner_dim, bias=True
            )
            self.conv_k = nn.Conv1d(
                qk_inner_dim, qk_inner_dim, kernel_size=self.conv_size, groups=qk_inner_dim, bias=True
            )
            self.conv_v = nn.Conv1d(
                v_inner_dim, v_inner_dim, kernel_size=self.conv_size, groups=v_inner_dim, bias=True
            )
            if self.rule == "dplr":
                self.conv_kappa = nn.Conv1d(
                    qk_inner_dim, qk_inner_dim, kernel_size=self.conv_size, groups=qk_inner_dim, bias=True
                )
        else:
            self.conv_q = None
            self.conv_k = None
            self.conv_v = None
            if self.rule == "dplr":
                self.conv_kappa = None

        if self.rule == "dplr":
            self.a_down = nn.Linear(self.D, self.gate_rank, bias=False)
            self.a_up = nn.Linear(self.gate_rank, v_inner_dim, bias=True)
        else:
            self.b_proj = nn.Linear(self.D, self.v_heads, bias=self.bias)

        if self.decay_kind == "channel":
            self.alpha_down = nn.Linear(self.D, self.gate_rank, bias=False)
            self.alpha_up = nn.Linear(self.gate_rank, v_inner_dim, bias=True)
            self.A_log = nn.Parameter(torch.empty(self.v_heads, self.head_dim))
            if self.use_dt_bias:
                self.dt_bias = nn.Parameter(torch.ones(self.v_heads, self.head_dim))
        else:
            self.alpha_proj = nn.Linear(self.D, self.v_heads, bias=self.bias)
            self.A_log = nn.Parameter(torch.empty(self.v_heads))
            if self.use_dt_bias:
                self.dt_bias = nn.Parameter(torch.ones(self.v_heads))
        nn.init.uniform_(self.A_log, -2.5, -0.5)

        self.gate_down = nn.Linear(self.D, self.gate_rank, bias=False)
        self.gate_up = nn.Linear(self.gate_rank, v_inner_dim, bias=False)
        self.rms_norm_weight = nn.Parameter(torch.ones(self.v_heads, self.head_dim))
        self.o_proj = nn.Linear(v_inner_dim, self.D, bias=self.bias)

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        if getattr(self, "_hndl_packing", False):
            clear_packed_cache(self)
        return result

    def _prepare_inputs(self, x, state=None):
        b, t, _ = x.shape
        if getattr(self, "_hndl_packing", False):
            q, k, v = project(self, x, ("q_proj", "k_proj", "v_proj"))
        else:
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
        kappa = self.kappa_proj(x) if self.rule == "dplr" else None

        if self.conv_size > 0:
            pad = (self.conv_size - 1, 0)
            if self.rule == "dplr":
                convs = (self.conv_q, self.conv_k, self.conv_v, self.conv_kappa)
                tensors = [q, k, v, kappa]
            else:
                convs = (self.conv_q, self.conv_k, self.conv_v)
                tensors = [q, k, v]
            split_sizes = [tensor.shape[-1] for tensor in tensors]
            total_conv_dim = sum(split_sizes)
            biases = tuple(c.bias for c in convs)
            can_fuse = all(_plain_conv1d(c) for c in convs) and (
                all(b_t is None for b_t in biases) or all(b_t is not None for b_t in biases)
            )
            if can_fuse:
                raw = torch.cat(tensors, dim=-1).transpose(1, 2)
                conv_w = torch.cat([c.weight for c in convs], dim=0)
                conv_b = torch.cat(biases, dim=0) if biases[0] is not None else None
                if state is None:
                    convolved = F.conv1d(F.pad(raw, pad), conv_w, conv_b, groups=total_conv_dim)
                else:
                    convolved = _causal_conv(state, "conv", raw, conv_w, conv_b, total_conv_dim)
                conv_out = F.silu(convolved.transpose(1, 2))
                parts = conv_out.split(split_sizes, dim=-1)
                q, k, v = parts[0], parts[1], parts[2]
                if self.rule == "dplr":
                    kappa = parts[3]
            elif state is None:
                q = F.silu(self.conv_q(F.pad(q.transpose(1, 2), pad)).transpose(1, 2))
                k = F.silu(self.conv_k(F.pad(k.transpose(1, 2), pad)).transpose(1, 2))
                v = F.silu(self.conv_v(F.pad(v.transpose(1, 2), pad)).transpose(1, 2))
                if self.rule == "dplr":
                    kappa = F.silu(self.conv_kappa(F.pad(kappa.transpose(1, 2), pad)).transpose(1, 2))
            else:
                raw = torch.cat(tensors, dim=-1).transpose(1, 2)
                history_len = self.conv_size - 1
                if history_len > 0:
                    history = state.tensors.get("conv")
                    if history is None:
                        history = torch.zeros(
                            *raw.shape[:-1], history_len, device=raw.device, dtype=raw.dtype
                        )
                        state.tensors["conv"] = history
                    window = torch.cat((history, raw), dim=-1)
                    history.copy_(window[..., -history_len:])
                else:
                    window = raw
                windows = window.split(split_sizes, dim=1)
                q = F.silu(self.conv_q(windows[0]).transpose(1, 2))
                k = F.silu(self.conv_k(windows[1]).transpose(1, 2))
                v = F.silu(self.conv_v(windows[2]).transpose(1, 2))
                if self.rule == "dplr":
                    kappa = F.silu(self.conv_kappa(windows[3]).transpose(1, 2))

        q = q.view(b, t, self.heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.view(b, t, self.heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.view(b, t, self.v_heads, self.head_dim).permute(0, 2, 1, 3)

        q = F.normalize(q, p=2.0, dim=-1, eps=self.eps)
        k = F.normalize(k, p=2.0, dim=-1, eps=self.eps)
        repeat_factor = self.v_heads // self.heads
        if repeat_factor > 1:
            q = q.repeat_interleave(repeat_factor, dim=1)
            k = k.repeat_interleave(repeat_factor, dim=1)

        if self.rule == "dplr":
            kappa = kappa.view(b, t, self.heads, self.head_dim).permute(0, 2, 1, 3)
            kappa = F.normalize(kappa, p=2.0, dim=-1, eps=self.eps)
            if repeat_factor > 1:
                kappa = kappa.repeat_interleave(repeat_factor, dim=1)
            lr_or_beta = (
                torch.sigmoid(self.a_up(F.silu(self.a_down(x))))
                .view(b, t, self.v_heads, self.head_dim)
                .permute(0, 2, 1, 3)
            )
        else:
            lr_or_beta = torch.sigmoid(self.b_proj(x)).permute(0, 2, 1)

        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        if self.decay_kind == "channel":
            a_logits = (
                self.alpha_up(F.silu(self.alpha_down(x)))
                .view(b, t, self.v_heads, self.head_dim)
                .permute(0, 2, 1, 3)
                .to(calc_dtype)
            )
            if self.use_dt_bias:
                a_logits = a_logits + self.dt_bias.to(calc_dtype).view(1, self.v_heads, 1, self.head_dim)
            rate = torch.exp(self.A_log.to(calc_dtype)).view(1, self.v_heads, 1, self.head_dim)
            log_alpha = -rate * F.softplus(a_logits)
        else:
            a_logits = self.alpha_proj(x).permute(0, 2, 1).unsqueeze(-1).to(calc_dtype)
            if self.use_dt_bias:
                a_logits = a_logits + self.dt_bias.to(calc_dtype).view(1, self.v_heads, 1, 1)
            rate = torch.exp(self.A_log.to(calc_dtype)).view(1, self.v_heads, 1, 1)
            log_alpha = -rate * F.softplus(a_logits)

        g_up = self.gate_up(F.silu(self.gate_down(x)))
        g_act = F.silu(g_up) if self.output_gate_act == "silu" else torch.sigmoid(g_up)
        g = g_act.view(b, t, self.v_heads, self.head_dim)
        return q, k, v, kappa, lr_or_beta, log_alpha, g

    _supports_inference_cache = True

    def configure_scan_backend(self, backend="auto"):
        """Select scan execution backend: ``'auto'``, ``'triton'``, or ``'reference'``."""
        if backend not in ("auto", "triton", "reference"):
            raise ValueError(f"scan backend must be 'auto', 'triton', or 'reference', got {backend!r}")
        self._hndl_scan_backend = backend
        return self

    def _forward_dplr(self, q_f, k_f, v_f, u_f, a_f, log_w, S, calc_dtype):
        b, heads, t, head_dim = q_f.shape
        device = q_f.device
        if t == 1:
            w0 = torch.exp(log_w[:, :, 0]).unsqueeze(-1)
            u0 = u_f[:, :, 0]
            b0 = a_f[:, :, 0] * u0
            k0 = k_f[:, :, 0]
            v0 = v_f[:, :, 0]
            q0 = q_f[:, :, 0]
            r0 = torch.matmul(u0.unsqueeze(-2), S).squeeze(-2)
            S = w0 * S - b0.unsqueeze(-1) * r0.unsqueeze(-2) + k0.unsqueeze(-1) * v0.unsqueeze(-2)
            out = torch.matmul(q0.unsqueeze(-2), S).squeeze(-2).unsqueeze(2)
            return out, S

        out = torch.empty(b, heads, t, head_dim, device=device, dtype=calc_dtype)
        C = self.chunk_size
        N_full = t // C
        max_safe = 300.0 if calc_dtype == torch.float64 else 35.0
        d_w = log_w.shape[-1]

        if N_full > 0:
            full_len = N_full * C
            q_full = q_f[:, :, :full_len].view(b, heads, N_full, C, head_dim)
            k_full = k_f[:, :, :full_len].view(b, heads, N_full, C, head_dim)
            v_full = v_f[:, :, :full_len].view(b, heads, N_full, C, head_dim)
            u_full = u_f[:, :, :full_len].view(b, heads, N_full, C, head_dim)
            b_full = (a_f[:, :, :full_len] * u_f[:, :, :full_len]).view(b, heads, N_full, C, head_dim)
            log_w_full = log_w[:, :, :full_len].view(b, heads, N_full, C, d_w)

            cum_log_w = torch.cumsum(log_w_full, dim=3)
            zeros_w = torch.zeros(b, heads, N_full, 1, d_w, device=device, dtype=calc_dtype)
            cum_log_w_prev = torch.cat((zeros_w, cum_log_w[:, :, :, :-1, :]), dim=3)
            lambda_init = torch.exp(cum_log_w)
            lambda_prev = torch.exp(cum_log_w_prev)

            if C == 1:
                A = torch.zeros(b, heads, N_full, 1, 1, device=device, dtype=calc_dtype)
                P = A
                Q_K = torch.matmul(q_full, k_full.transpose(-2, -1))
                Q_B = torch.matmul(q_full, b_full.transpose(-2, -1))
            elif self.decay_kind == "head":
                diff_prev = (cum_log_w_prev - cum_log_w.transpose(-2, -1)).clamp(max=0.0)
                decay_prev = torch.exp(diff_prev)
                A = torch.tril(torch.matmul(u_full, b_full.transpose(-2, -1)) * decay_prev, diagonal=-1)
                P = torch.tril(torch.matmul(u_full, k_full.transpose(-2, -1)) * decay_prev, diagonal=-1)
                diff_curr = (cum_log_w - cum_log_w.transpose(-2, -1)).clamp(max=0.0)
                decay_curr = torch.exp(diff_curr)
                Q_K = torch.tril(torch.matmul(q_full, k_full.transpose(-2, -1)) * decay_curr, diagonal=0)
                Q_B = torch.tril(torch.matmul(q_full, b_full.transpose(-2, -1)) * decay_curr, diagonal=0)
            elif q_full.is_cuda or torch.compiler.is_compiling():
                A, P, Q_K, Q_B = _channel_dplr_gram_gda(
                    q_full, k_full, u_full, b_full, cum_log_w, cum_log_w_prev
                )
            else:
                max_span = (-cum_log_w[:, :, :, -1, :]).max()
                if bool(max_span <= 2.0 * max_safe):
                    m = 0.5 * cum_log_w[:, :, :, -1:, :]
                    u_pos = u_full * torch.exp(cum_log_w_prev - m)
                    q_pos = q_full * torch.exp(cum_log_w - m)
                    exp_neg = torch.exp(-(cum_log_w - m))
                    k_neg = k_full * exp_neg
                    b_neg = b_full * exp_neg
                    A = torch.tril(torch.matmul(u_pos, b_neg.transpose(-2, -1)), diagonal=-1)
                    P = torch.tril(torch.matmul(u_pos, k_neg.transpose(-2, -1)), diagonal=-1)
                    Q_K = torch.tril(torch.matmul(q_pos, k_neg.transpose(-2, -1)), diagonal=0)
                    Q_B = torch.tril(torch.matmul(q_pos, b_neg.transpose(-2, -1)), diagonal=0)
                else:
                    A_list, P_list, QK_list, QB_list = [], [], [], []
                    for c in range(N_full):
                        diff_prev = (cum_log_w_prev[:, :, c].unsqueeze(3) - cum_log_w[:, :, c].unsqueeze(2)).clamp(max=0.0)
                        decay_prev = torch.exp(diff_prev)
                        A_list.append(torch.tril((u_full[:, :, c].unsqueeze(3) * decay_prev * b_full[:, :, c].unsqueeze(2)).sum(-1), diagonal=-1))
                        P_list.append(torch.tril((u_full[:, :, c].unsqueeze(3) * decay_prev * k_full[:, :, c].unsqueeze(2)).sum(-1), diagonal=-1))
                        diff_curr = (cum_log_w[:, :, c].unsqueeze(3) - cum_log_w[:, :, c].unsqueeze(2)).clamp(max=0.0)
                        decay_curr = torch.exp(diff_curr)
                        QK_list.append(torch.tril((q_full[:, :, c].unsqueeze(3) * decay_curr * k_full[:, :, c].unsqueeze(2)).sum(-1), diagonal=0))
                        QB_list.append(torch.tril((q_full[:, :, c].unsqueeze(3) * decay_curr * b_full[:, :, c].unsqueeze(2)).sum(-1), diagonal=0))
                    A = torch.stack(A_list, dim=2)
                    P = torch.stack(P_list, dim=2)
                    Q_K = torch.stack(QK_list, dim=2)
                    Q_B = torch.stack(QB_list, dim=2)

            pv = torch.matmul(P, v_full)
            u_prev_decay = lambda_prev * u_full
            ru_solve = torch.linalg.solve_triangular(
                A, torch.cat((pv, u_prev_decay), dim=-1), upper=False, unitriangular=True
            )
            R_intra, U_solve = ru_solve.chunk(2, dim=-1)

            lambda_end = torch.exp(cum_log_w[:, :, :, -1])
            lambda_to_end = torch.exp((cum_log_w[:, :, :, -1:] - cum_log_w).clamp(max=0.0))
            K_end = lambda_to_end * k_full
            B_end = lambda_to_end * b_full
            Q_decay = q_full * lambda_init

            R_list = []
            S_list = []
            for c in range(N_full):
                S_list.append(S)
                R_c = R_intra[:, :, c] + torch.matmul(U_solve[:, :, c], S)
                R_list.append(R_c)
                S = (
                    lambda_end[:, :, c].unsqueeze(-1) * S
                    + torch.matmul(K_end[:, :, c].transpose(-2, -1), v_full[:, :, c])
                    - torch.matmul(B_end[:, :, c].transpose(-2, -1), R_c)
                )

            R_all = torch.stack(R_list, dim=2)
            S_all = torch.stack(S_list, dim=2)
            o_all = torch.matmul(Q_decay, S_all) + torch.matmul(Q_K, v_full) - torch.matmul(Q_B, R_all)
            out[:, :, :full_len] = o_all.reshape(b, heads, full_len, head_dim)

        rem_start = N_full * C
        if rem_start < t:
            rem_len = t - rem_start
            if rem_len == 1:
                w0 = torch.exp(log_w[:, :, rem_start]).unsqueeze(-1)
                u0 = u_f[:, :, rem_start]
                b0 = a_f[:, :, rem_start] * u0
                k0 = k_f[:, :, rem_start]
                v0 = v_f[:, :, rem_start]
                q0 = q_f[:, :, rem_start]
                r0 = torch.matmul(u0.unsqueeze(-2), S).squeeze(-2)
                S = w0 * S - b0.unsqueeze(-1) * r0.unsqueeze(-2) + k0.unsqueeze(-1) * v0.unsqueeze(-2)
                out[:, :, rem_start] = torch.matmul(q0.unsqueeze(-2), S).squeeze(-2)
            else:
                qc = q_f[:, :, rem_start:t]
                kc = k_f[:, :, rem_start:t]
                vc = v_f[:, :, rem_start:t]
                uc = u_f[:, :, rem_start:t]
                bc = a_f[:, :, rem_start:t] * uc
                log_wc = log_w[:, :, rem_start:t]

                cum_log_w = torch.cumsum(log_wc, dim=2)
                zeros_w = torch.zeros(b, heads, 1, d_w, device=device, dtype=calc_dtype)
                cum_log_w_prev = torch.cat((zeros_w, cum_log_w[:, :, :-1, :]), dim=2)
                lambda_init = torch.exp(cum_log_w)
                lambda_prev = torch.exp(cum_log_w_prev)

                if self.decay_kind == "head":
                    diff_prev = (cum_log_w_prev - cum_log_w.transpose(-2, -1)).clamp(max=0.0)
                    decay_prev = torch.exp(diff_prev)
                    A = torch.tril(torch.matmul(uc, bc.transpose(-2, -1)) * decay_prev, diagonal=-1)
                    P = torch.tril(torch.matmul(uc, kc.transpose(-2, -1)) * decay_prev, diagonal=-1)
                    diff_curr = (cum_log_w - cum_log_w.transpose(-2, -1)).clamp(max=0.0)
                    decay_curr = torch.exp(diff_curr)
                    Q_K = torch.tril(torch.matmul(qc, kc.transpose(-2, -1)) * decay_curr, diagonal=0)
                    Q_B = torch.tril(torch.matmul(qc, bc.transpose(-2, -1)) * decay_curr, diagonal=0)
                elif qc.is_cuda or torch.compiler.is_compiling():
                    A, P, Q_K, Q_B = _channel_dplr_gram_gda(
                        qc, kc, uc, bc, cum_log_w, cum_log_w_prev
                    )
                else:
                    max_span = (-cum_log_w[:, :, -1, :]).max()
                    if bool(max_span <= 2.0 * max_safe):
                        m = 0.5 * cum_log_w[:, :, -1:, :]
                        u_pos = uc * torch.exp(cum_log_w_prev - m)
                        q_pos = qc * torch.exp(cum_log_w - m)
                        exp_neg = torch.exp(-(cum_log_w - m))
                        k_neg = kc * exp_neg
                        b_neg = bc * exp_neg
                        A = torch.tril(torch.matmul(u_pos, b_neg.transpose(-2, -1)), diagonal=-1)
                        P = torch.tril(torch.matmul(u_pos, k_neg.transpose(-2, -1)), diagonal=-1)
                        Q_K = torch.tril(torch.matmul(q_pos, k_neg.transpose(-2, -1)), diagonal=0)
                        Q_B = torch.tril(torch.matmul(q_pos, b_neg.transpose(-2, -1)), diagonal=0)
                    else:
                        diff_prev = (cum_log_w_prev.unsqueeze(3) - cum_log_w.unsqueeze(2)).clamp(max=0.0)
                        decay_prev = torch.exp(diff_prev)
                        A = torch.tril((uc.unsqueeze(3) * decay_prev * bc.unsqueeze(2)).sum(-1), diagonal=-1)
                        P = torch.tril((uc.unsqueeze(3) * decay_prev * kc.unsqueeze(2)).sum(-1), diagonal=-1)
                        diff_curr = (cum_log_w.unsqueeze(3) - cum_log_w.unsqueeze(2)).clamp(max=0.0)
                        decay_curr = torch.exp(diff_curr)
                        Q_K = torch.tril((qc.unsqueeze(3) * decay_curr * kc.unsqueeze(2)).sum(-1), diagonal=0)
                        Q_B = torch.tril((qc.unsqueeze(3) * decay_curr * bc.unsqueeze(2)).sum(-1), diagonal=0)

                rhs = torch.matmul(P, vc) + torch.matmul(lambda_prev * uc, S)
                R = torch.linalg.solve_triangular(A, rhs, upper=False, unitriangular=True)

                out[:, :, rem_start:t] = (
                    torch.matmul(lambda_init * qc, S)
                    + torch.matmul(Q_K, vc)
                    - torch.matmul(Q_B, R)
                )

                lambda_end = torch.exp(cum_log_w[:, :, -1])
                lambda_to_end = torch.exp((cum_log_w[:, :, -1:] - cum_log_w).clamp(max=0.0))
                K_end = lambda_to_end * kc
                B_end = lambda_to_end * bc
                S = (
                    lambda_end.unsqueeze(-1) * S
                    + torch.matmul(K_end.transpose(-2, -1), vc)
                    - torch.matmul(B_end.transpose(-2, -1), R)
                )
        return out, S

    def forward(self, x, *, cache=None, node_id=None):
        kind = "gated_delta_attention" if self.rule == "delta" else "gated_delta_attention:dplr"
        state = cache._node(self, node_id, x, kind) if cache is not None else None
        b, t, _ = x.shape
        if t == 0 or b == 0:
            return x * 0.0
        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        q, k, v, kappa, lr_or_beta, log_alpha, g = self._prepare_inputs(x, state=state)
        v_heads = self.v_heads

        if self.rule == "delta":
            out_triton = try_delta_scan(
                self,
                q,
                k,
                v,
                lr_or_beta,
                log_alpha,
                decay_kind=self.decay_kind,
                has_cache=state is not None,
                check_fp64=False,
                out_fp32=True,
            )
            if out_triton is not None:
                out = F.rms_norm(out_triton, (self.head_dim,), eps=self.eps) * self.rms_norm_weight.to(calc_dtype)
                out = (out * g.to(calc_dtype)).to(x.dtype)
                out = out.reshape(b, t, v_heads * self.head_dim)
                return self.o_proj(out)

        q_f, k_f, v_f = q.to(calc_dtype), k.to(calc_dtype), v.to(calc_dtype)
        S = state.tensors.get("recurrent") if state is not None else None
        if S is None:
            S = torch.zeros(b, v_heads, self.head_dim, self.head_dim, device=x.device, dtype=calc_dtype)
            if state is not None:
                state.tensors["recurrent"] = S

        dispatched = False
        if has_kernel_dispatch("gated_delta_attention", self):
            dispatched, out = dispatch_kernel(
                "gated_delta_attention",
                self,
                tensors=(q, k, v, lr_or_beta, log_alpha),
                kwargs={
                    "rule": self.rule,
                    "decay_kind": self.decay_kind,
                    "head_dim": self.head_dim,
                    "v_heads": v_heads,
                    "chunk_size": self.chunk_size,
                    "cache": cache,
                    "calc_dtype": calc_dtype,
                },
            )
        if dispatched:
            pass
        elif self.rule == "dplr":
            out, S = self._forward_dplr(
                q_f, k_f, v_f, kappa.to(calc_dtype), lr_or_beta.to(calc_dtype), log_alpha, S, calc_dtype
            )
        elif t == 1:
            beta_f = lr_or_beta.to(calc_dtype)
            a_t = torch.exp(log_alpha[:, :, 0]).unsqueeze(-1)
            S_decay = a_t * S
            k0 = k_f[:, :, 0]
            v0 = v_f[:, :, 0]
            q0 = q_f[:, :, 0]
            beta0 = beta_f[:, :, 0]
            v_pred = torch.matmul(k0.unsqueeze(-2), S_decay).squeeze(-2)
            err = v0 - v_pred
            S = S_decay + (beta0.unsqueeze(-1) * k0).unsqueeze(-1) * err.unsqueeze(-2)
            out = torch.matmul(q0.unsqueeze(-2), S).squeeze(-2).unsqueeze(2)
        else:
            beta_f = lr_or_beta.to(calc_dtype)
            out = torch.empty(b, v_heads, t, self.head_dim, device=x.device, dtype=calc_dtype)
            C = self.chunk_size
            N_full = t // C
            max_safe = 300.0 if calc_dtype == torch.float64 else 35.0

            if N_full > 0:
                full_len = N_full * C
                q_full = q_f[:, :, :full_len].view(b, v_heads, N_full, C, self.head_dim)
                k_full = k_f[:, :, :full_len].view(b, v_heads, N_full, C, self.head_dim)
                v_full = v_f[:, :, :full_len].view(b, v_heads, N_full, C, self.head_dim)
                beta_full = beta_f[:, :, :full_len].view(b, v_heads, N_full, C)
                log_a_full = log_alpha[:, :, :full_len].view(
                    b, v_heads, N_full, C, log_alpha.shape[-1]
                )

                cum_log_a = torch.cumsum(log_a_full, dim=3)
                lambda_init = torch.exp(cum_log_a)

                if self.decay_kind == "head":
                    diff = (cum_log_a - cum_log_a.transpose(-2, -1)).clamp(max=0.0)
                    decay = torch.exp(diff) * beta_full.unsqueeze(-2)
                    inner_k = torch.matmul(k_full, k_full.transpose(-2, -1)) * decay
                    inner_q = torch.matmul(q_full, k_full.transpose(-2, -1)) * decay
                    A = torch.tril(inner_k, diagonal=-1)
                    B_mat = torch.tril(inner_q, diagonal=0)
                elif q_full.is_cuda or torch.compiler.is_compiling():
                    A, B_mat = _channel_delta_gram_gda(q_full, k_full, cum_log_a, beta_full)
                else:
                    use_factored = True
                    if C > 1:
                        max_span = (cum_log_a[:, :, :, 0, :] - cum_log_a[:, :, :, -1, :]).max()
                        use_factored = bool(max_span <= 2.0 * max_safe)
                    if use_factored:
                        m = 0.5 * (cum_log_a[:, :, :, :1, :] + cum_log_a[:, :, :, -1:, :])
                        g_shift = cum_log_a - m
                        exp_pos = torch.exp(g_shift)
                        exp_neg = torch.exp(-g_shift)
                        k_pos = k_full * exp_pos
                        k_neg = k_full * exp_neg
                        q_pos = q_full * exp_pos
                        beta_w = beta_full.unsqueeze(-2)
                        A = torch.tril(torch.matmul(k_pos, k_neg.transpose(-2, -1)) * beta_w, diagonal=-1)
                        B_mat = torch.tril(torch.matmul(q_pos, k_neg.transpose(-2, -1)) * beta_w, diagonal=0)
                    else:
                        A_list = []
                        B_list = []
                        for c in range(N_full):
                            diff_c = (cum_log_a[:, :, c].unsqueeze(3) - cum_log_a[:, :, c].unsqueeze(2)).clamp(max=0.0)
                            decay_c = torch.exp(diff_c)
                            beta_c = beta_full[:, :, c].unsqueeze(-2)
                            ik_c = (k_full[:, :, c].unsqueeze(3) * decay_c * k_full[:, :, c].unsqueeze(2)).sum(-1) * beta_c
                            iq_c = (q_full[:, :, c].unsqueeze(3) * decay_c * k_full[:, :, c].unsqueeze(2)).sum(-1) * beta_c
                            A_list.append(torch.tril(ik_c, diagonal=-1))
                            B_list.append(torch.tril(iq_c, diagonal=0))
                        A = torch.stack(A_list, dim=2)
                        B_mat = torch.stack(B_list, dim=2)

                k_decay_init = lambda_init * k_full
                vk_solve = torch.linalg.solve_triangular(
                    A, torch.cat((v_full, k_decay_init), dim=-1), upper=False, unitriangular=True
                )
                E_intra, K_solve = vk_solve.chunk(2, dim=-1)

                lambda_end = torch.exp(cum_log_a[:, :, :, -1])
                lambda_to_end = torch.exp((cum_log_a[:, :, :, -1:] - cum_log_a).clamp(max=0.0))
                W = beta_full.unsqueeze(-1) * (lambda_to_end * k_full)
                Q_decay = q_full * lambda_init

                E_list = []
                S_list = []
                for c in range(N_full):
                    S_list.append(S)
                    E_c = E_intra[:, :, c] - torch.matmul(K_solve[:, :, c], S)
                    E_list.append(E_c)
                    S = lambda_end[:, :, c].unsqueeze(-1) * S + torch.matmul(W[:, :, c].transpose(-2, -1), E_c)

                E_all = torch.stack(E_list, dim=2)
                S_all = torch.stack(S_list, dim=2)
                o_all = torch.matmul(B_mat, E_all) + torch.matmul(Q_decay, S_all)
                out[:, :, :full_len] = o_all.reshape(b, v_heads, full_len, self.head_dim)

            rem_start = N_full * C
            if rem_start < t:
                rem_len = t - rem_start
                if rem_len == 1:
                    a_t = torch.exp(log_alpha[:, :, rem_start]).unsqueeze(-1)
                    S_decay = a_t * S
                    k0 = k_f[:, :, rem_start]
                    v0 = v_f[:, :, rem_start]
                    q0 = q_f[:, :, rem_start]
                    beta0 = beta_f[:, :, rem_start]
                    v_pred = torch.matmul(k0.unsqueeze(-2), S_decay).squeeze(-2)
                    err = v0 - v_pred
                    S = S_decay + (beta0.unsqueeze(-1) * k0).unsqueeze(-1) * err.unsqueeze(-2)
                    out[:, :, rem_start] = torch.matmul(q0.unsqueeze(-2), S).squeeze(-2)
                else:
                    qc = q_f[:, :, rem_start:t]
                    kc = k_f[:, :, rem_start:t]
                    vc = v_f[:, :, rem_start:t]
                    betac = beta_f[:, :, rem_start:t]

                    log_alphac = log_alpha[:, :, rem_start:t]
                    cum_log_alpha = torch.cumsum(log_alphac, dim=2)
                    lambda_init = torch.exp(cum_log_alpha)

                    if self.decay_kind == "head":
                        diff = (cum_log_alpha - cum_log_alpha.transpose(-2, -1)).clamp(max=0.0)
                        decay = torch.exp(diff) * betac.unsqueeze(-2)
                        inner_k = torch.matmul(kc, kc.transpose(-2, -1)) * decay
                        inner_q = torch.matmul(qc, kc.transpose(-2, -1)) * decay
                        A = torch.tril(inner_k, diagonal=-1)
                        B_mat = torch.tril(inner_q, diagonal=0)
                    elif qc.is_cuda or torch.compiler.is_compiling():
                        A, B_mat = _channel_delta_gram_gda(qc, kc, cum_log_alpha, betac)
                    else:
                        max_span = (cum_log_alpha[:, :, 0, :] - cum_log_alpha[:, :, -1, :]).max()
                        if bool(max_span <= 2.0 * max_safe):
                            m = 0.5 * (cum_log_alpha[:, :, :1, :] + cum_log_alpha[:, :, -1:, :])
                            g_shift = cum_log_alpha - m
                            exp_pos = torch.exp(g_shift)
                            exp_neg = torch.exp(-g_shift)
                            k_pos = kc * exp_pos
                            k_neg = kc * exp_neg
                            q_pos = qc * exp_pos
                            beta_w = betac.unsqueeze(-2)
                            inner_k = torch.matmul(k_pos, k_neg.transpose(-2, -1)) * beta_w
                            inner_q = torch.matmul(q_pos, k_neg.transpose(-2, -1)) * beta_w
                        else:
                            diff = (cum_log_alpha.unsqueeze(3) - cum_log_alpha.unsqueeze(2)).clamp(max=0.0)
                            decay = torch.exp(diff)
                            inner_k = (kc.unsqueeze(3) * decay * kc.unsqueeze(2)).sum(-1) * betac.unsqueeze(-2)
                            inner_q = (qc.unsqueeze(3) * decay * kc.unsqueeze(2)).sum(-1) * betac.unsqueeze(-2)
                        A = torch.tril(inner_k, diagonal=-1)
                        B_mat = torch.tril(inner_q, diagonal=0)

                    k_decay_init = lambda_init * kc
                    v_pred_inter = torch.matmul(k_decay_init, S)
                    v_prime = vc - v_pred_inter

                    E = torch.linalg.solve_triangular(A, v_prime, upper=False, unitriangular=True)

                    o_intra = B_mat @ E
                    q_decay_init = lambda_init * qc
                    o_inter = torch.matmul(q_decay_init, S)
                    out[:, :, rem_start:t] = o_intra + o_inter

                    lambda_end = torch.exp(cum_log_alpha[:, :, -1])
                    S_init_decayed = lambda_end.unsqueeze(-1) * S

                    lambda_to_end = torch.exp((cum_log_alpha[:, :, -1:] - cum_log_alpha).clamp(max=0.0))
                    W = betac.unsqueeze(-1) * (lambda_to_end * kc)
                    S_update = W.transpose(-2, -1) @ E
                    S = S_init_decayed + S_update

        out = out.permute(0, 2, 1, 3)
        out = F.rms_norm(out, (self.head_dim,), eps=self.eps) * self.rms_norm_weight.to(calc_dtype)
        out = (out * g.to(calc_dtype)).to(x.dtype)
        out = out.reshape(b, t, v_heads * self.head_dim)
        result = self.o_proj(out)
        if state is not None:
            state.tensors["recurrent"].copy_(S)
            state.position += t
        return result

    def extra_repr(self):
        parts = [f"heads={self.heads}"]
        if self.v_heads != self.heads:
            parts.append(f"v_heads={self.v_heads}")
        parts.append(f"head_dim={self.head_dim}")
        parts.append(f"decay_kind={self.decay_kind!r}")
        if self.rule != "delta":
            parts.append(f"rule={self.rule!r}")
        if self.output_gate_act != "sigmoid":
            parts.append(f"output_gate_act={self.output_gate_act!r}")
        if self.use_dt_bias:
            parts.append("dt_bias=True")
        parts.append(f"chunk_size={self.chunk_size}")
        parts.append(f"conv_size={self.conv_size}")
        return ", ".join(parts)
