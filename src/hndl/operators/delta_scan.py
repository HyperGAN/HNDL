"""Composable pre-projected gated delta / Householder recurrence with chunkwise parallel WY evaluation."""

import torch
from torch import nn

from ..errors import HNDLError
from ..kernels import try_delta_scan
from ..kernels._dispatch import dispatch_kernel, has_kernel_dispatch
from ..operator import Arg, Example, operator


def _relation(s):
    heads = s.args["heads"]
    head_dim_arg = s.args.get("head_dim", 0)
    v_head_dim_arg = s.args.get("v_head_dim", 0)
    has_log_decay = "log_decay" in s.inputs

    s.share_batch("q", "k", "v", "beta", "out")
    if has_log_decay:
        s.share_batch("q", "log_decay")
        s.rank("log_decay", 3)

    s.axis("beta", 2, heads)

    q_s = s.shape("q")
    k_s = s.shape("k")
    v_s = s.shape("v")
    b_s = s.shape("beta")
    o_s = s.shape("out")
    ld_s = s.shape("log_decay") if has_log_decay else None

    seq_len = None
    for sh in (q_s, k_s, v_s, b_s, o_s, ld_s):
        if sh is not None and sh[1] is not None:
            seq_len = sh[1]
            break
    if seq_len is not None:
        for port in ("q", "k", "v", "beta", "out"):
            s.axis(port, 1, seq_len)
        if has_log_decay:
            s.axis("log_decay", 1, seq_len)

    # Bidirectional Q/K head_dim inference.
    q_w = q_s[2] if q_s is not None else None
    k_w = k_s[2] if k_s is not None else None
    ld_w = ld_s[2] if ld_s is not None else None

    if head_dim_arg > 0:
        hd = head_dim_arg
        s.axis("q", 2, heads * hd)
        s.axis("k", 2, heads * hd)
    else:
        hd_q = None
        hd_k = None
        if q_w is not None:
            if q_w % heads != 0:
                s.error("E_CONSTRAINT", f"delta_scan heads={heads} must divide q width D_q={q_w}")
            hd_q = q_w // heads
        if k_w is not None:
            if k_w % heads != 0:
                s.error("E_CONSTRAINT", f"delta_scan heads={heads} must divide k width D_k={k_w}")
            hd_k = k_w // heads
        if hd_q is not None and hd_k is not None and hd_q != hd_k:
            s.error(
                "E_CONSTRAINT",
                f"delta_scan query head_dim ({hd_q}) does not match key head_dim ({hd_k})",
            )
        hd = hd_q if hd_q is not None else hd_k
        if hd is None and ld_w is not None and ld_w != heads:
            if ld_w % heads != 0:
                s.error(
                    "E_CONSTRAINT",
                    f"delta_scan log_decay width {ld_w} must equal heads={heads} or heads * head_dim",
                )
            hd = ld_w // heads
        if hd is not None:
            s.axis("q", 2, heads * hd)
            s.axis("k", 2, heads * hd)

    if has_log_decay and hd is not None:
        if ld_w is not None:
            if ld_w not in (heads, heads * hd):
                s.error(
                    "E_CONSTRAINT",
                    f"delta_scan log_decay width must be heads={heads} or heads*head_dim={heads * hd}, got {ld_w}",
                )
        elif hd == 1:
            s.axis("log_decay", 2, heads)

    # Bidirectional V/Out v_head_dim inference (may differ from Q/K head_dim).
    v_w = v_s[2] if v_s is not None else None
    o_w = o_s[2] if o_s is not None else None
    if v_head_dim_arg > 0:
        vhd = v_head_dim_arg
        s.axis("v", 2, heads * vhd)
        s.axis("out", 2, heads * vhd)
    else:
        vhd_v = None
        vhd_o = None
        if v_w is not None:
            if v_w % heads != 0:
                s.error("E_CONSTRAINT", f"delta_scan heads={heads} must divide v width D_v={v_w}")
            vhd_v = v_w // heads
        if o_w is not None:
            if o_w % heads != 0:
                s.error("E_CONSTRAINT", f"delta_scan heads={heads} must divide out width D_o={o_w}")
            vhd_o = o_w // heads
        if vhd_v is not None and vhd_o is not None and vhd_v != vhd_o:
            s.error(
                "E_CONSTRAINT",
                f"delta_scan value head_dim ({vhd_v}) does not match output head_dim ({vhd_o})",
            )
        vhd = vhd_v if vhd_v is not None else vhd_o
        if vhd is not None:
            s.axis("v", 2, heads * vhd)
            s.axis("out", 2, heads * vhd)


def _needs_fp64_delta(q, k, beta, log_decay, heads):
    if q.dtype != torch.float32 or torch.compiler.is_compiling():
        return False
    if q.is_cuda:
        # Keep CUDA float32 training in float32 without blocking host syncs
        # (matching torch.compile, InferenceCache, and bf16/fp16). Only promote
        # tiny standalone float32 tensors (e.g., short check_reference inputs
        # with raw unbounded randn keys) where fp64 has negligible cost.
        return q.shape[1] <= 16 and q.numel() <= 4096
    b, t, dq = k.shape
    d_k = dq // heads
    k_sq = k.detach().view(b, t, heads, d_k).square().sum(dim=-1)
    if bool((beta.detach().abs() * k_sq > 2.5).any()):
        return True
    if log_decay is not None and bool((log_decay.detach() > 0.5).any()):
        return True
    return False


def _channel_decay_gram_delta(q, k, cum_rel, beta, *, subblock=8):
    """Compute channel-decayed intra-chunk Gram matrices without host syncs.

    Works for both 4D ``[B, H, C, D]`` and 5D ``[B, H, N, C, D]`` inputs.
    Diagonal sub-blocks use exact pairwise differences; strictly lower
    off-diagonal sub-blocks anchor at block boundaries so non-positive
    ``log_decay`` never produces positive exponents or overflow.
    """
    *lead, c_len, d_k = k.shape
    device = k.device
    if c_len <= subblock:
        tril_mask = torch.tril(torch.ones((c_len, c_len), device=device, dtype=torch.bool))
        raw_diff = cum_rel.unsqueeze(-2) - cum_rel.unsqueeze(-3)
        diff = torch.where(tril_mask.unsqueeze(-1), raw_diff, raw_diff.new_zeros(()))
        decay = torch.exp(diff)
        beta_w = beta.unsqueeze(-2)
        inner_k = (k.unsqueeze(-2) * decay * k.unsqueeze(-3)).sum(-1) * beta_w
        inner_q = (q.unsqueeze(-2) * decay * k.unsqueeze(-3)).sum(-1) * beta_w
        return torch.tril(inner_k, diagonal=-1), torch.tril(inner_q, diagonal=0)

    rem = c_len % subblock
    if rem != 0:
        pad = subblock - rem
        q = torch.nn.functional.pad(q, (0, 0, 0, pad))
        k = torch.nn.functional.pad(k, (0, 0, 0, pad))
        cum_rel = torch.cat((cum_rel, cum_rel[..., -1:, :].expand(*lead, pad, d_k)), dim=-2)
        beta = torch.nn.functional.pad(beta, (0, pad))
    c_pad = k.shape[-2]
    n_blk = c_pad // subblock

    qb = q.reshape(*lead, n_blk, subblock, d_k)
    kb = k.reshape(*lead, n_blk, subblock, d_k)
    gb = cum_rel.reshape(*lead, n_blk, subblock, d_k)

    tril_sub = torch.tril(torch.ones((subblock, subblock), device=device, dtype=torch.bool))
    raw_diag = gb.unsqueeze(-2) - gb.unsqueeze(-3)
    diff_diag = torch.where(tril_sub.unsqueeze(-1), raw_diag, raw_diag.new_zeros(()))
    dec_diag = torch.exp(diff_diag)
    kk_diag = torch.tril((kb.unsqueeze(-2) * dec_diag * kb.unsqueeze(-3)).sum(-1), diagonal=-1)
    qk_diag = torch.tril((qb.unsqueeze(-2) * dec_diag * kb.unsqueeze(-3)).sum(-1), diagonal=0)

    g_start = gb[..., :1, :]
    g_end = gb[..., -1:, :]
    exp_from_start = torch.exp(gb - g_start)
    exp_to_end = torch.exp(g_end - gb)

    kq_u = torch.cat((kb * exp_from_start, qb * exp_from_start), dim=-2)
    k_v = kb * exp_to_end

    p_idx, q_idx = torch.tril_indices(n_blk, n_blk, offset=-1, device=device)
    bridge = torch.exp(g_start.squeeze(-2)[..., p_idx, :] - g_end.squeeze(-2)[..., q_idx, :]).unsqueeze(-2)
    kqu_p = kq_u[..., p_idx, :, :] * bridge
    kv_q = k_v[..., q_idx, :, :]
    kq_off = torch.matmul(kqu_p, kv_q.transpose(-2, -1))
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


def _reference(module):
    """Independent step-by-step sequential delta/Householder recurrence reference."""
    heads = module.heads

    def run(q, k, v, beta, log_decay=None):
        b, t, dq = q.shape
        dv = v.shape[2]
        d_k = dq // heads
        d_v = dv // heads
        if b == 0 or t == 0:
            zero = (q.sum() + k.sum() + v.sum() + beta.sum() + (log_decay.sum() if log_decay is not None else 0.0)) * 0.0
            return q.new_zeros((b, t, dv)) + zero

        calc_dtype = (
            torch.float64
            if (q.dtype == torch.float64 or _needs_fp64_delta(q, k, beta, log_decay, heads))
            else torch.float32
        )
        qh = q.view(b, t, heads, d_k).permute(0, 2, 1, 3).to(calc_dtype)
        kh = k.view(b, t, heads, d_k).permute(0, 2, 1, 3).to(calc_dtype)
        vh = v.view(b, t, heads, d_v).permute(0, 2, 1, 3).to(calc_dtype)
        bh = beta.permute(0, 2, 1).to(calc_dtype)

        if log_decay is not None:
            if log_decay.shape[2] == heads:
                alpha = torch.exp(log_decay.permute(0, 2, 1).unsqueeze(-1).to(calc_dtype))
            else:
                alpha = torch.exp(log_decay.view(b, t, heads, d_k).permute(0, 2, 1, 3).to(calc_dtype))
        else:
            alpha = None

        S = torch.zeros((b, heads, d_k, d_v), device=q.device, dtype=calc_dtype)
        outs = []
        for step in range(t):
            S_decay = (alpha[:, :, step, :, None] * S) if alpha is not None else S
            k_t = kh[:, :, step]
            v_t = vh[:, :, step]
            q_t = qh[:, :, step]
            b_t = bh[:, :, step]
            v_pred = torch.matmul(k_t.unsqueeze(-2), S_decay).squeeze(-2)
            err = v_t - v_pred
            S = S_decay + (b_t.unsqueeze(-1) * k_t).unsqueeze(-1) * err.unsqueeze(-2)
            o_t = torch.matmul(q_t.unsqueeze(-2), S).squeeze(-2)
            outs.append(o_t)

        out = torch.stack(outs, dim=2).permute(0, 2, 1, 3).reshape(b, t, dv)
        return out.to(q.dtype)

    return run


@operator(
    "delta_scan",
    summary="Composable pre-projected gated delta / Householder recurrence with chunkwise parallel WY evaluation and O(1) state.",
    shape="q[B, T, D_q], k[B, T, D_k], v[B, T, D_v], beta[B, T, H], log_decay? -> out[B, T, D_o]",
    relation=_relation,
    shape_text="q[B, T, heads*head_dim], k[B, T, heads*head_dim], v[B, T, heads*v_head_dim], "
               "beta[B, T, heads], optional log_decay[B, T, heads] or [B, T, heads*head_dim] "
               "-> out[B, T, heads*v_head_dim]",
    args={
        "heads": Arg(int, min=1, help="Number of recurrence heads."),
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
        "chunk_size": Arg(
            int,
            64,
            min=1,
            max=512,
            positional=False,
            help="Chunk size for parallel WY triangular-solve evaluation.",
        ),
    },
    reference=_reference,
    examples=[
        Example(
            "q = l2_norm(linear(x, 32, bias=False))\n"
            "k = l2_norm(linear(x, 32, bias=False))\n"
            "v = linear(x, 32, bias=False)\n"
            "beta = scale(sigmoid(linear(x, 2)), 2.0)\n"
            "delta_scan(q, k, v, beta, 2, chunk_size=16)",
            ("B", 16, 32),
            ("B", 16, 32),
            "Un-decayed DeltaNet / Householder recurrence with beta in (0, 2) enabling negative eigenvalues.",
        ),
        Example(
            "q = l2_norm(linear(x, 16, bias=False))\n"
            "k = l2_norm(linear(x, 16, bias=False))\n"
            "v = linear(x, 32, bias=False)\n"
            "beta = scale(sigmoid(linear(x, 2)), 2.0)\n"
            "log_g = scale(softplus(linear(x, 2)), -1.0)\n"
            "delta_scan(q, k, v, beta, 2, log_decay=log_g, chunk_size=8)",
            ("B", 12, 32),
            ("B", 12, 32),
            "Gated delta scan with decoupled head_dim=8 and v_head_dim=16 plus head-wise log-decay.",
        ),
    ],
    category="sequence",
)
class DeltaScan(nn.Module):
    """Composable pre-projected gated delta / generalized Householder recurrence:

    ```text
    S_decay = diag(exp(log_decay_t)) @ S_{t-1}        (or S_{t-1} when log_decay omitted)
    S_t     = (I - beta_t k_t k_t^T) @ S_decay + beta_t k_t v_t^T
            = S_decay + beta_t k_t (v_t - S_decay^T k_t)^T
    o_t     = S_t^T q_t
    ```

    Decouples the associative matrix-memory recurrence from surrounding input
    projections, convolutions, normalizations, and gating so architectures such
    as **DeltaProduct** (arXiv:2502.10297, interleaving ``n_h`` Householder
    steps per token with ``beta in (0, 2)``) and negative-eigenvalue Gated
    DeltaNet compose directly in ``.hndl`` graphs without monolith operators.

    - Supports arbitrary real step sizes ``beta`` (including ``beta in (0, 2)``
      and exact orthogonal reflections at ``beta == 2`` with unit-norm keys).
    - Supports decoupled key/query width ``head_dim`` and value/output width
      ``v_head_dim``.
    - Optional ``log_decay`` supports both head-wise ``[B, T, heads]`` and
      channel-wise ``[B, T, heads * head_dim]`` decay schedules.
    - Evaluates in ``float32`` (or ``float64`` for ``float64`` inputs) using
      chunkwise parallel WY representation via ``torch.linalg.solve_triangular``
      and supports constant-memory ``O(1)`` ``InferenceCache`` streaming with
      state ``[B, heads, head_dim, v_head_dim]``.
    """

    _supports_inference_cache = True

    def configure_scan_backend(self, backend="auto"):
        """Select scan execution backend: ``'auto'``, ``'triton'``, or ``'reference'``."""
        if backend not in ("auto", "triton", "reference"):
            raise ValueError(f"scan backend must be 'auto', 'triton', or 'reference', got {backend!r}")
        self._hndl_scan_backend = backend
        return self

    def __init__(self, heads, head_dim=0, v_head_dim=0, chunk_size=64, *, input_shapes=None):
        super().__init__()
        self.heads = int(heads)
        if self.heads < 1:
            raise HNDLError("E_ARGUMENT", f"delta_scan heads must be >= 1, got {self.heads}")
        self.chunk_size = int(chunk_size)
        if not 1 <= self.chunk_size <= 512:
            raise HNDLError("E_ARGUMENT", f"delta_scan chunk_size must be in [1, 512], got {self.chunk_size}")
        if input_shapes is not None:
            dq = int(input_shapes["q"][2])
            dk = int(input_shapes["k"][2])
            dv = int(input_shapes["v"][2])
            self.head_dim = int(head_dim) if head_dim > 0 else (dq // self.heads)
            self.v_head_dim = int(v_head_dim) if v_head_dim > 0 else (dv // self.heads)
            if dq != self.heads * self.head_dim or dk != self.heads * self.head_dim:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"delta_scan Q/K widths ({dq}, {dk}) conflict with heads={self.heads}, head_dim={self.head_dim}",
                )
            if dv != self.heads * self.v_head_dim:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"delta_scan V width {dv} conflicts with heads={self.heads}, v_head_dim={self.v_head_dim}",
                )
        else:
            self.head_dim = int(head_dim)
            self.v_head_dim = int(v_head_dim)

    def _run_chunk(self, qc, kc, vc, betac, log_ac, decay_kind, S, calc_dtype):
        """Evaluate a single remainder chunk of length L >= 2."""
        b, heads, chunk_len, d_k = qc.shape
        device = qc.device
        max_safe = 300.0 if calc_dtype == torch.float64 else 35.0
        tril_mask = torch.tril(torch.ones((chunk_len, chunk_len), device=device, dtype=torch.bool))

        if decay_kind == "none":
            beta_w = betac.unsqueeze(-2)
            A = torch.tril(torch.matmul(kc, kc.transpose(-2, -1)) * beta_w, diagonal=-1)
            B_mat = torch.tril(torch.matmul(qc, kc.transpose(-2, -1)) * beta_w, diagonal=0)
            v_prime = vc - torch.matmul(kc, S)
            E = torch.linalg.solve_triangular(A, v_prime, upper=False, unitriangular=True)
            o_chunk = torch.matmul(B_mat, E) + torch.matmul(qc, S)
            W = betac.unsqueeze(-1) * kc
            S_next = S + torch.matmul(W.transpose(-2, -1), E)
            return o_chunk, S_next

        zeros_0 = log_ac.new_zeros((b, heads, 1, log_ac.shape[-1]))
        cum_rel = torch.cat((zeros_0, torch.cumsum(log_ac[:, :, 1:], dim=2)), dim=2)
        cum_log_a = log_ac[:, :, :1] + cum_rel
        lambda_init = torch.exp(cum_log_a)

        if decay_kind == "head":
            raw_diff = cum_rel - cum_rel.transpose(-2, -1)
            diff = torch.where(tril_mask, raw_diff, raw_diff.new_zeros(()))
            decay = torch.exp(diff) * betac.unsqueeze(-2)
            inner_k = torch.matmul(kc, kc.transpose(-2, -1)) * decay
            inner_q = torch.matmul(qc, kc.transpose(-2, -1)) * decay
            A = torch.tril(inner_k, diagonal=-1)
            B_mat = torch.tril(inner_q, diagonal=0)
        elif qc.is_cuda or torch.compiler.is_compiling():
            A, B_mat = _channel_decay_gram_delta(qc, kc, cum_rel, betac)
        else:
            max_span = (cum_rel.amax(dim=2) - cum_rel.amin(dim=2)).max()
            if bool(max_span <= 2.0 * max_safe):
                m = 0.5 * (cum_rel.amax(dim=2, keepdim=True) + cum_rel.amin(dim=2, keepdim=True))
                g_shift = cum_rel - m
                exp_pos = torch.exp(g_shift)
                exp_neg = torch.exp(-g_shift)
                k_pos = kc * exp_pos
                k_neg = kc * exp_neg
                q_pos = qc * exp_pos
                beta_w = betac.unsqueeze(-2)
                inner_k = torch.matmul(k_pos, k_neg.transpose(-2, -1)) * beta_w
                inner_q = torch.matmul(q_pos, k_neg.transpose(-2, -1)) * beta_w
            else:
                raw_diff = cum_rel.unsqueeze(3) - cum_rel.unsqueeze(2)
                diff = torch.where(tril_mask.unsqueeze(-1), raw_diff, raw_diff.new_zeros(()))
                decay = torch.exp(diff)
                inner_k = (kc.unsqueeze(3) * decay * kc.unsqueeze(2)).sum(-1) * betac.unsqueeze(-2)
                inner_q = (qc.unsqueeze(3) * decay * kc.unsqueeze(2)).sum(-1) * betac.unsqueeze(-2)
            A = torch.tril(inner_k, diagonal=-1)
            B_mat = torch.tril(inner_q, diagonal=0)

        k_decay_init = lambda_init * kc
        v_prime = vc - torch.matmul(k_decay_init, S)
        E = torch.linalg.solve_triangular(A, v_prime, upper=False, unitriangular=True)

        o_chunk = torch.matmul(B_mat, E) + torch.matmul(lambda_init * qc, S)

        lambda_end = torch.exp(cum_log_a[:, :, -1])
        lambda_to_end = torch.exp(cum_rel[:, :, -1:] - cum_rel)
        W = betac.unsqueeze(-1) * (lambda_to_end * kc)
        S_next = lambda_end.unsqueeze(-1) * S + torch.matmul(W.transpose(-2, -1), E)
        return o_chunk, S_next

    def forward(self, q, k, v, beta, log_decay=None, *, cache=None, node_id=None):
        for name, tensor in (("q", q), ("k", k), ("v", v), ("beta", beta)):
            if tensor.ndim != 3:
                raise HNDLError("E_RANK", f"delta_scan {name} must have rank 3, got rank {tensor.ndim}")

        b, t, dq = q.shape
        dv = v.shape[2]
        heads = self.heads
        if k.shape != (b, t, dq):
            raise HNDLError("E_CONSTRAINT", f"delta_scan k shape {tuple(k.shape)} must match q shape {(b, t, dq)}")
        if v.shape[0] != b or v.shape[1] != t:
            raise HNDLError("E_CONSTRAINT", f"delta_scan v shape {tuple(v.shape)} does not match (B={b}, T={t})")
        if beta.shape != (b, t, heads):
            raise HNDLError("E_CONSTRAINT", f"delta_scan beta shape {tuple(beta.shape)} must be {(b, t, heads)}")

        d_k = self.head_dim if self.head_dim > 0 else (dq // heads)
        d_v = self.v_head_dim if self.v_head_dim > 0 else (dv // heads)
        if dq != heads * d_k or dv != heads * d_v:
            raise HNDLError(
                "E_CONSTRAINT",
                f"delta_scan widths (D_q={dq}, D_v={dv}) conflict with heads={heads}, head_dim={d_k}, v_head_dim={d_v}",
            )

        if log_decay is not None:
            if log_decay.ndim != 3:
                raise HNDLError("E_RANK", f"delta_scan log_decay must have rank 3, got rank {log_decay.ndim}")
            if log_decay.shape[0] != b or log_decay.shape[1] != t:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"delta_scan log_decay shape {tuple(log_decay.shape)} does not match (B={b}, T={t})",
                )
            if log_decay.shape[2] == heads:
                decay_kind = "head"
            elif log_decay.shape[2] == heads * d_k:
                decay_kind = "channel"
            else:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"delta_scan log_decay width must be {heads} or {heads * d_k}, got {log_decay.shape[2]}",
                )
        else:
            decay_kind = "none"

        state = cache._node(self, node_id, q, f"delta_scan:{heads}:{d_k}:{d_v}") if cache is not None else None
        if b == 0 or t == 0:
            zero = (q.sum() + k.sum() + v.sum() + beta.sum() + (log_decay.sum() if log_decay is not None else 0.0)) * 0.0
            return q.new_zeros((b, t, dv)) + zero

        if has_kernel_dispatch("delta_scan", self):
            dispatched, out_kernel = dispatch_kernel(
                "delta_scan",
                self,
                tensors=(q, k, v, beta, log_decay),
                kwargs={
                    "heads": heads,
                    "head_dim": d_k,
                    "v_head_dim": d_v,
                    "decay_kind": decay_kind,
                    "chunk_size": self.chunk_size,
                    "cache": cache,
                },
            )
            if dispatched:
                return out_kernel

        qh_t = q.view(b, t, heads, d_k).transpose(1, 2)
        kh_t = k.view(b, t, heads, d_k).transpose(1, 2)
        vh_t = v.view(b, t, heads, d_v).transpose(1, 2)
        beta_t = beta.transpose(1, 2)
        if decay_kind == "head":
            log_a_t = log_decay.transpose(1, 2).unsqueeze(-1)
        elif decay_kind == "channel":
            log_a_t = log_decay.view(b, t, heads, d_k).transpose(1, 2)
        else:
            log_a_t = None
        out_t = try_delta_scan(
            self,
            qh_t,
            kh_t,
            vh_t,
            beta_t,
            log_a_t,
            decay_kind=decay_kind,
            has_cache=state is not None,
            check_fp64=True,
            out_fp32=False,
        )
        if out_t is not None:
            return out_t.reshape(b, t, dv)

        calc_dtype = (
            torch.float64
            if (q.dtype == torch.float64 or (state is None and _needs_fp64_delta(q, k, beta, log_decay, heads)))
            else torch.float32
        )
        qh = q.view(b, t, heads, d_k).permute(0, 2, 1, 3).to(calc_dtype)
        kh = k.view(b, t, heads, d_k).permute(0, 2, 1, 3).to(calc_dtype)
        vh = v.view(b, t, heads, d_v).permute(0, 2, 1, 3).to(calc_dtype)
        beta_h = beta.permute(0, 2, 1).to(calc_dtype)

        if decay_kind == "head":
            log_a = log_decay.permute(0, 2, 1).unsqueeze(-1).to(calc_dtype)
        elif decay_kind == "channel":
            log_a = log_decay.view(b, t, heads, d_k).permute(0, 2, 1, 3).to(calc_dtype)
        else:
            log_a = None

        S = state.tensors.get("recurrent") if state is not None else None
        if S is None:
            S = torch.zeros((b, heads, d_k, d_v), device=q.device, dtype=calc_dtype)
            if state is not None:
                state.tensors["recurrent"] = S

        if t == 1:
            S_decay = (torch.exp(log_a[:, :, 0]).unsqueeze(-1) * S) if log_a is not None else S
            k0 = kh[:, :, 0]
            v0 = vh[:, :, 0]
            q0 = qh[:, :, 0]
            b0 = beta_h[:, :, 0]
            v_pred = torch.matmul(k0.unsqueeze(-2), S_decay).squeeze(-2)
            err = v0 - v_pred
            S = S_decay + (b0.unsqueeze(-1) * k0).unsqueeze(-1) * err.unsqueeze(-2)
            out = torch.matmul(q0.unsqueeze(-2), S).squeeze(-2).unsqueeze(2)
        else:
            out = torch.empty((b, heads, t, d_v), device=q.device, dtype=calc_dtype)
            C = self.chunk_size
            N_full = t // C
            max_safe = 300.0 if calc_dtype == torch.float64 else 35.0

            if N_full > 0:
                full_len = N_full * C
                q_full = qh[:, :, :full_len].view(b, heads, N_full, C, d_k)
                k_full = kh[:, :, :full_len].view(b, heads, N_full, C, d_k)
                v_full = vh[:, :, :full_len].view(b, heads, N_full, C, d_v)
                beta_full = beta_h[:, :, :full_len].view(b, heads, N_full, C)

                if decay_kind == "none":
                    beta_w = beta_full.unsqueeze(-2)
                    A = torch.tril(torch.matmul(k_full, k_full.transpose(-2, -1)) * beta_w, diagonal=-1)
                    B_mat = torch.tril(torch.matmul(q_full, k_full.transpose(-2, -1)) * beta_w, diagonal=0)
                    vk_solve = torch.linalg.solve_triangular(
                        A, torch.cat((v_full, k_full), dim=-1), upper=False, unitriangular=True
                    )
                    E_intra, K_solve = vk_solve.split((d_v, d_k), dim=-1)
                    W = beta_full.unsqueeze(-1) * k_full
                    E_list = []
                    S_list = []
                    for c in range(N_full):
                        S_list.append(S)
                        E_c = E_intra[:, :, c] - torch.matmul(K_solve[:, :, c], S)
                        E_list.append(E_c)
                        S = S + torch.matmul(W[:, :, c].transpose(-2, -1), E_c)
                    o_all = torch.matmul(B_mat, torch.stack(E_list, dim=2)) + torch.matmul(
                        q_full, torch.stack(S_list, dim=2)
                    )
                else:
                    log_a_full = log_a[:, :, :full_len].view(b, heads, N_full, C, log_a.shape[-1])
                    zeros_0 = log_a_full.new_zeros((b, heads, N_full, 1, log_a.shape[-1]))
                    cum_rel = torch.cat((zeros_0, torch.cumsum(log_a_full[:, :, :, 1:], dim=3)), dim=3)
                    cum_log_a = log_a_full[:, :, :, :1] + cum_rel
                    lambda_init = torch.exp(cum_log_a)
                    tril_mask = torch.tril(torch.ones((C, C), device=q.device, dtype=torch.bool))

                    if decay_kind == "head":
                        raw_diff = cum_rel - cum_rel.transpose(-2, -1)
                        diff = torch.where(tril_mask, raw_diff, raw_diff.new_zeros(()))
                        decay = torch.exp(diff) * beta_full.unsqueeze(-2)
                        A = torch.tril(torch.matmul(k_full, k_full.transpose(-2, -1)) * decay, diagonal=-1)
                        B_mat = torch.tril(torch.matmul(q_full, k_full.transpose(-2, -1)) * decay, diagonal=0)
                    elif q_full.is_cuda or torch.compiler.is_compiling():
                        A, B_mat = _channel_decay_gram_delta(q_full, k_full, cum_rel, beta_full)
                    else:
                        use_factored = True
                        if C > 1:
                            max_span = (cum_rel.amax(dim=3) - cum_rel.amin(dim=3)).max()
                            use_factored = bool(max_span <= 2.0 * max_safe)
                        if use_factored:
                            m = 0.5 * (
                                cum_rel.amax(dim=3, keepdim=True) + cum_rel.amin(dim=3, keepdim=True)
                            )
                            g_shift = cum_rel - m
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
                                raw_diff = cum_rel[:, :, c].unsqueeze(3) - cum_rel[:, :, c].unsqueeze(2)
                                diff_c = torch.where(tril_mask.unsqueeze(-1), raw_diff, raw_diff.new_zeros(()))
                                decay_c = torch.exp(diff_c)
                                beta_c = beta_full[:, :, c].unsqueeze(-2)
                                ik_c = (
                                    k_full[:, :, c].unsqueeze(3) * decay_c * k_full[:, :, c].unsqueeze(2)
                                ).sum(-1) * beta_c
                                iq_c = (
                                    q_full[:, :, c].unsqueeze(3) * decay_c * k_full[:, :, c].unsqueeze(2)
                                ).sum(-1) * beta_c
                                A_list.append(torch.tril(ik_c, diagonal=-1))
                                B_list.append(torch.tril(iq_c, diagonal=0))
                            A = torch.stack(A_list, dim=2)
                            B_mat = torch.stack(B_list, dim=2)

                    k_decay_init = lambda_init * k_full
                    vk_solve = torch.linalg.solve_triangular(
                        A, torch.cat((v_full, k_decay_init), dim=-1), upper=False, unitriangular=True
                    )
                    E_intra, K_solve = vk_solve.split((d_v, d_k), dim=-1)

                    lambda_end = torch.exp(cum_log_a[:, :, :, -1])
                    lambda_to_end = torch.exp(cum_rel[:, :, :, -1:] - cum_rel)
                    W = beta_full.unsqueeze(-1) * (lambda_to_end * k_full)
                    Q_decay = q_full * lambda_init

                    E_list = []
                    S_list = []
                    for c in range(N_full):
                        S_list.append(S)
                        E_c = E_intra[:, :, c] - torch.matmul(K_solve[:, :, c], S)
                        E_list.append(E_c)
                        S = lambda_end[:, :, c].unsqueeze(-1) * S + torch.matmul(W[:, :, c].transpose(-2, -1), E_c)

                    o_all = torch.matmul(B_mat, torch.stack(E_list, dim=2)) + torch.matmul(
                        Q_decay, torch.stack(S_list, dim=2)
                    )

                out[:, :, :full_len] = o_all.reshape(b, heads, full_len, d_v)

            rem_start = N_full * C
            if rem_start < t:
                rem_len = t - rem_start
                if rem_len == 1:
                    S_decay = (torch.exp(log_a[:, :, rem_start]).unsqueeze(-1) * S) if log_a is not None else S
                    k0 = kh[:, :, rem_start]
                    v0 = vh[:, :, rem_start]
                    q0 = qh[:, :, rem_start]
                    b0 = beta_h[:, :, rem_start]
                    v_pred = torch.matmul(k0.unsqueeze(-2), S_decay).squeeze(-2)
                    err = v0 - v_pred
                    S = S_decay + (b0.unsqueeze(-1) * k0).unsqueeze(-1) * err.unsqueeze(-2)
                    out[:, :, rem_start] = torch.matmul(q0.unsqueeze(-2), S).squeeze(-2)
                else:
                    o_rem, S = self._run_chunk(
                        qh[:, :, rem_start:t],
                        kh[:, :, rem_start:t],
                        vh[:, :, rem_start:t],
                        beta_h[:, :, rem_start:t],
                        None if log_a is None else log_a[:, :, rem_start:t],
                        decay_kind,
                        S,
                        calc_dtype,
                    )
                    out[:, :, rem_start:t] = o_rem

        if state is not None:
            state.tensors["recurrent"].copy_(S)
            state.position += t

        return out.permute(0, 2, 1, 3).reshape(b, t, dv).to(q.dtype)

    def extra_repr(self):
        return f"heads={self.heads}, head_dim={self.head_dim}, v_head_dim={self.v_head_dim}, chunk_size={self.chunk_size}"
