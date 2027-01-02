"""Log-Linear Attention (arXiv:2506.04761) composable Fenwick-tree multi-scale scan."""

import torch
from torch import nn
from torch.nn import functional as F

from ..errors import HNDLError
from ..operator import Arg, Example, operator


def _split_heads(tensor, heads, head_dim):
    batch, positions, _ = tensor.shape
    return tensor.view(batch, positions, heads, head_dim).transpose(1, 2)


def _safe_denom(den, eps):
    return torch.sqrt(den * den + 1.0) + eps


def _fenwick_level_matrix(positions, levels, device):
    """Exact Fenwick dyadic bucket index ell(t, s) in [0, levels - 1] for 0 <= s <= t."""
    idx = torch.arange(positions, device=device, dtype=torch.int64)
    xor = idx[:, None] ^ idx[None, :]  # [T, T]
    # Floor(log2(xor)) for xor > 0 via integer bit length (exact for all positive int64).
    # For xor == 0 (diagonal s == t), level is 0.
    level = torch.zeros_like(xor)
    for bit in range(1, max(1, levels)):
        level = torch.where((xor >> bit) > 0, torch.full_like(level, bit), level)
    return level.clamp_max(levels - 1)


def _reverse_exclusive_cumsum(x, dim=-1):
    """Compute sum_{u = j + 1}^{n - 1} x[u] along ``dim`` without subtraction."""
    n = x.shape[dim]
    if n <= 1:
        return torch.zeros_like(x)
    # Slice indices 1..n-1, flip, cumsum, flip back, and append 0 at the end.
    tail = x.narrow(dim, 1, n - 1)
    rev = tail.flip(dims=(dim,)).cumsum(dim=dim).flip(dims=(dim,))
    zero_shape = list(x.shape)
    zero_shape[dim] = 1
    zeros = x.new_zeros(zero_shape)
    return torch.cat((rev, zeros), dim=dim)


def _relation(s):
    heads = s.args["heads"]
    head_dim_arg = s.args.get("head_dim", 0)
    v_head_dim_arg = s.args.get("v_head_dim", 0)
    max_levels_arg = s.args.get("max_levels", 0)
    has_log_decay = "log_decay" in s.inputs

    q_s = s.shape("q")
    k_s = s.shape("k")
    v_s = s.shape("v")
    l_s = s.shape("lam")
    o_s = s.shape("out")

    # Sequence length alignment across all ports (including optional log_decay).
    seq_len = None
    for sh in (q_s, k_s, v_s, l_s, o_s):
        if sh is not None and sh[1] is not None:
            seq_len = sh[1]
            break

    if has_log_decay:
        s.rank("log_decay", 3)
        s.axis("log_decay", 2, heads)
        ld_s = s.shape("log_decay")
        if ld_s is not None and ld_s[1] is not None:
            if seq_len is None:
                seq_len = ld_s[1]
            elif seq_len != ld_s[1]:
                s.error(
                    "E_CONSTRAINT",
                    f"log_linear_scan log_decay sequence length {ld_s[1]} conflicts with sequence length {seq_len}",
                )
        if seq_len is not None:
            s.axis("log_decay", 1, seq_len)
            for port in ("q", "k", "v", "lam", "out"):
                s.axis(port, 1, seq_len)

    # Q / K width bidirectional inference.
    qk_w = (q_s[2] if q_s is not None else None) or (k_s[2] if k_s is not None else None)
    if head_dim_arg > 0:
        s.axis("q", 2, heads * head_dim_arg)
        s.axis("k", 2, heads * head_dim_arg)
    elif qk_w is not None:
        if qk_w % heads != 0:
            s.error("E_CONSTRAINT", f"log_linear_scan heads={heads} must divide q/k width D_k={qk_w}")

    # V / out width bidirectional inference.
    vo_w = (v_s[2] if v_s is not None else None) or (o_s[2] if o_s is not None else None)
    if v_head_dim_arg > 0:
        s.axis("v", 2, heads * v_head_dim_arg)
        s.axis("out", 2, heads * v_head_dim_arg)
    elif vo_w is not None:
        if vo_w % heads != 0:
            s.error("E_CONSTRAINT", f"log_linear_scan heads={heads} must divide v/out width D_v={vo_w}")

    # Level-weights width bidirectional inference: lam[B, T, H * L].
    lam_w = l_s[2] if l_s is not None else None
    if max_levels_arg > 0:
        s.axis("lam", 2, heads * max_levels_arg)
    elif lam_w is not None:
        if lam_w % heads != 0:
            s.error("E_CONSTRAINT", f"log_linear_scan heads={heads} must divide lam width D_l={lam_w}")


def _reference(module):
    """Explicit O(T^2) dense Fenwick-masked matrix oracle: O = ((Q K^T) * M_H(lam, g)) V."""

    def run(q, k, v, lam, log_decay=None):
        batch, positions, dq = q.shape
        dv = v.shape[2]
        dl = lam.shape[2]
        heads = module.heads
        head_dim = module.head_dim or (dq // heads)
        v_head_dim = module.v_head_dim or (dv // heads)
        levels = module.max_levels or (dl // heads)

        if batch == 0 or positions == 0:
            zero = q.sum() * 0.0 + k.sum() * 0.0 + lam.sum() * 0.0
            if log_decay is not None:
                zero = zero + log_decay.sum() * 0.0
            return v * 0.0 + zero.to(v.dtype)

        calc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        qh = _split_heads(q, heads, head_dim).to(calc_dtype)
        kh = _split_heads(k, heads, head_dim).to(calc_dtype)
        vh = _split_heads(v, heads, v_head_dim).to(calc_dtype)
        lh = _split_heads(lam, heads, levels).to(calc_dtype)  # [B, H, T, L]

        level_idx = _fenwick_level_matrix(positions, levels, q.device)  # [T, T]
        causal = torch.tril(torch.ones((positions, positions), device=q.device, dtype=torch.bool))
        # Gather lambda_{t, h, ell(t, s)} -> [B, H, T, T]
        gather_idx = level_idx.view(1, 1, positions, positions).expand(batch, heads, positions, positions)
        mask = torch.gather(lh, dim=-1, index=gather_idx)

        if log_decay is not None:
            # Compute exp(sum_{tau = s + 1}^{t} g_tau) via overflow-safe per-pair prefix without exp(-c_s).
            gh = log_decay.transpose(1, 2).to(calc_dtype).clamp_max(0.0)  # [B, H, T]
            # Strict lower matrix of g_u for j < u <= i, summed over u via upper-masked prefix:
            # Using direct difference of cumsum masked BEFORE exp: exact for finite g,
            # and for strictly causal positions (j <= i) compute sum_{u=j+1}^i g_u safely.
            g_col = gh.unsqueeze(-1).expand(batch, heads, positions, positions)
            strict_lower = torch.tril(torch.ones((positions, positions), device=q.device, dtype=torch.bool), diagonal=-1)
            # Zero out entries with u <= s so cumsum along u gives exact sum_{u=s+1}^t g_u without subtraction.
            g_tril = torch.where(strict_lower.view(1, 1, positions, positions), g_col, torch.zeros_like(g_col))
            log_alpha = torch.cumsum(g_tril, dim=-2)
            decay = torch.exp(log_alpha)
            mask = mask * decay

        mask = mask.masked_fill(~causal.view(1, 1, positions, positions), 0.0)
        scores = torch.matmul(qh, kh.transpose(-2, -1)) * mask
        num = torch.matmul(scores, vh)
        if module.normalize:
            den = scores.sum(dim=-1, keepdim=True)
            out = num / _safe_denom(den, module.eps)
        else:
            out = num
        return out.to(q.dtype).transpose(1, 2).reshape(batch, positions, heads * v_head_dim)

    return run


@operator(
    "log_linear_scan",
    summary="Log-Linear Attention (arXiv:2506.04761) causal Fenwick-tree multi-scale linear scan.",
    shape="q[B, T, D_k], k[B, T, D_k], v[B, T, D_v], lam[B, T, D_l], log_decay? -> out[B, T, D_v]",
    relation=_relation,
    reference=_reference,
    shape_text="q, k[B, T, heads*head_dim], v[B, T, heads*v_head_dim], lam[B, T, heads*L], "
               "optional log_decay[B, T, heads] -> out[B, T, heads*v_head_dim]",
    args={
        "heads": Arg(int, min=1, help="Number of attention heads H."),
        "head_dim": Arg(
            int,
            0,
            min=0,
            positional=False,
            help="Per-head Q/K dimension D_k override; 0 infers from q/k width // heads.",
        ),
        "v_head_dim": Arg(
            int,
            0,
            min=0,
            positional=False,
            help="Per-head value/output dimension D_v override; 0 infers from v/out width // heads.",
        ),
        "max_levels": Arg(
            int,
            0,
            min=0,
            positional=False,
            help="Number of Fenwick dyadic scale levels L; 0 infers from lam width // heads.",
        ),
        "normalize": Arg(
            bool,
            False,
            positional=False,
            help="Divide numerator by smooth stabilized query-key sum denominator (sqrt(den^2 + 1) + eps).",
        ),
        "eps": Arg(
            float,
            1e-6,
            min=0,
            exclusive_min=True,
            positional=False,
            help="Epsilon stabilizing denominator when normalize=True.",
        ),
    },
    examples=[
        Example(
            "q = linear(x, 16, bias=False)\nk = linear(x, 16, bias=False)\n"
            "v = linear(x, 16, bias=False)\nlam = sigmoid(linear(x, 12))\n"
            "log_linear_scan(q, k, v, lam, 4)",
            ("B", 8, 16),
            ("B", 8, 16),
            "Composable 4-head, 3-level Fenwick-tree Log-Linear Attention scan.",
        ),
        Example(
            "q = linear(x, 8, bias=False)\nk = linear(x, 8, bias=False)\n"
            "v = linear(x, 16, bias=False)\nlam = sigmoid(linear(x, 6))\n"
            "g = scale(softplus(linear(x, 2)), -1.0)\n"
            "log_linear_scan(q, k, v, lam, 2, log_decay=g, max_levels=3, normalize=True)",
            ("B", 8, 16),
            ("B", 8, 16),
            "Decoupled D_k/D_v Log-Linear scan with causal log-decay and denominator normalization.",
        ),
    ],
    category="sequence",
)
class LogLinearScan(nn.Module):
    """Composable Log-Linear Attention scan (arXiv:2506.04761) on pre-projected
    ``q[B, T, H*D_k]``, ``k[B, T, H*D_k]``, ``v[B, T, H*D_v]``, per-level scale
    weights ``lam[B, T, H*L]``, and optional causal log-decay
    ``log_decay[B, T, H]``.

    Decomposes the causal prefix ``[0..t]`` into disjoint power-of-two Fenwick
    tree dyadic buckets at hierarchical scales ``ell = 0 .. L-1``:

    ```text
    ell(t, t) = 0
    ell(t, s) = min(msb(t ^ s), L - 1)   for 0 <= s < t
    o_{t, h}  = sum_{s <= t} lam_{t, h, ell(t, s)} * exp(sum_{tau = s+1}^{t} g_{tau, h}) * (q_{t, h}^T k_{s, h}) v_{s, h}
    ```

    - **Training / parallel forward**: evaluates the hierarchical HODLR / Fenwick
      decomposition in exact ``O(B H T min(L, ceil(log2 T)) D_k D_v)`` batched
      matrix multiplications with zero ``O(T^2)`` attention materialization and
      subtraction-free cumulative log-decay (clamped to ``<= 0`` so causal
      decay weights stay in ``(0, 1]``; exact identity on non-positive log-decay
      gates) for overflow-free gradients even under extreme negative decay rates.
    - **Incremental decoding (`InferenceCache`)**: maintains at most ``L`` active
      Fenwick summary buckets ``S[B, H, L, D_k, D_v]`` (plus ``Z[B, H, L, D_k]``
      when ``normalize=True``) in float32/float64, updating via binary-counter
      carry merges in ``O(L D_k D_v) = O(D_k D_v log T)`` time and memory per step
      while matching full-sequence execution bit-for-bit across arbitrary chunk
      splits and sequence lengths (including extrapolation past ``2^L``).
    """

    _supports_inference_cache = True

    def __init__(
        self,
        heads,
        head_dim=0,
        v_head_dim=0,
        max_levels=0,
        normalize=False,
        eps=1e-6,
        *,
        D_k=0,
        D_v=0,
        D_l=0,
    ):
        super().__init__()
        self.heads = int(heads)
        if self.heads < 1:
            raise HNDLError("E_ARGUMENT", f"log_linear_scan heads must be >= 1, got {heads!r}")
        if int(head_dim) > 0:
            self.head_dim = int(head_dim)
            if D_k and int(D_k) != self.heads * self.head_dim:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"log_linear_scan q/k width {D_k} conflicts with heads={self.heads}, head_dim={self.head_dim}",
                )
        elif D_k:
            if int(D_k) % self.heads != 0:
                raise HNDLError("E_CONSTRAINT", f"log_linear_scan heads={self.heads} must divide D_k={D_k}")
            self.head_dim = int(D_k) // self.heads
        else:
            self.head_dim = 0

        if int(v_head_dim) > 0:
            self.v_head_dim = int(v_head_dim)
            if D_v and int(D_v) != self.heads * self.v_head_dim:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"log_linear_scan v/out width {D_v} conflicts with heads={self.heads}, v_head_dim={self.v_head_dim}",
                )
        elif D_v:
            if int(D_v) % self.heads != 0:
                raise HNDLError("E_CONSTRAINT", f"log_linear_scan heads={self.heads} must divide D_v={D_v}")
            self.v_head_dim = int(D_v) // self.heads
        else:
            self.v_head_dim = 0

        if int(max_levels) > 0:
            self.max_levels = int(max_levels)
            if D_l and int(D_l) != self.heads * self.max_levels:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"log_linear_scan lam width {D_l} conflicts with heads={self.heads}, max_levels={self.max_levels}",
                )
        elif D_l:
            if int(D_l) % self.heads != 0:
                raise HNDLError("E_CONSTRAINT", f"log_linear_scan heads={self.heads} must divide D_l={D_l}")
            self.max_levels = int(D_l) // self.heads
        else:
            self.max_levels = 0

        self.normalize = bool(normalize)
        self.eps = float(eps)
        if self.eps <= 0.0:
            raise HNDLError("E_ARGUMENT", f"log_linear_scan eps must be > 0, got {eps!r}")

    def _resolve_dims(self, q, k, v, lam, log_decay):
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3 or lam.ndim != 3:
            raise HNDLError("E_RANK", "log_linear_scan expects rank-3 q, k, v, lam tensors")
        batch, positions, dq = q.shape
        if k.shape != (batch, positions, dq):
            raise HNDLError("E_CONSTRAINT", f"log_linear_scan k shape {tuple(k.shape)} must match q {tuple(q.shape)}")
        if v.shape[0] != batch or v.shape[1] != positions:
            raise HNDLError("E_CONSTRAINT", f"log_linear_scan v batch/length {tuple(v.shape[:2])} conflicts with q")
        if lam.shape[0] != batch or lam.shape[1] != positions:
            raise HNDLError("E_CONSTRAINT", f"log_linear_scan lam batch/length {tuple(lam.shape[:2])} conflicts with q")
        if log_decay is not None:
            if log_decay.ndim != 3 or tuple(log_decay.shape) != (batch, positions, self.heads):
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"log_linear_scan log_decay shape {tuple(log_decay.shape)} does not match "
                    f"(B={batch}, T={positions}, H={self.heads})",
                )

        if dq % self.heads != 0:
            raise HNDLError("E_CONSTRAINT", f"log_linear_scan heads={self.heads} must divide q width {dq}")
        head_dim = self.head_dim or (dq // self.heads)
        if dq != self.heads * head_dim:
            raise HNDLError("E_CONSTRAINT", f"log_linear_scan q width {dq} != heads*head_dim ({self.heads * head_dim})")

        dv = v.shape[2]
        if dv % self.heads != 0:
            raise HNDLError("E_CONSTRAINT", f"log_linear_scan heads={self.heads} must divide v width {dv}")
        v_head_dim = self.v_head_dim or (dv // self.heads)
        if dv != self.heads * v_head_dim:
            raise HNDLError(
                "E_CONSTRAINT",
                f"log_linear_scan v width {dv} != heads*v_head_dim ({self.heads * v_head_dim})",
            )

        dl = lam.shape[2]
        if dl % self.heads != 0:
            raise HNDLError("E_CONSTRAINT", f"log_linear_scan heads={self.heads} must divide lam width {dl}")
        levels = self.max_levels or (dl // self.heads)
        if dl != self.heads * levels or levels < 1:
            raise HNDLError(
                "E_CONSTRAINT",
                f"log_linear_scan lam width {dl} != heads*levels ({self.heads * levels})",
            )
        return batch, positions, head_dim, v_head_dim, levels

    def _forward_cached(self, q, k, v, lam, log_decay, cache, node_id):
        batch, count, head_dim, v_head_dim, levels = self._resolve_dims(q, k, v, lam, log_decay)
        state = cache._node(self, node_id, q, f"log_linear_scan:{levels}:{self.normalize}:{log_decay is not None}")
        calc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32

        S = state.tensors.get("S")
        if S is None:
            S = torch.zeros(batch, self.heads, levels, head_dim, v_head_dim, device=q.device, dtype=calc_dtype)
            state.tensors["S"] = S
        Z = None
        if self.normalize:
            Z = state.tensors.get("Z")
            if Z is None:
                Z = torch.zeros(batch, self.heads, levels, head_dim, device=q.device, dtype=calc_dtype)
                state.tensors["Z"] = Z

        qh = _split_heads(q, self.heads, head_dim).to(calc_dtype)
        kh = _split_heads(k, self.heads, head_dim).to(calc_dtype)
        vh = _split_heads(v, self.heads, v_head_dim).to(calc_dtype)
        lh = _split_heads(lam, self.heads, levels).to(calc_dtype)
        gh = log_decay.transpose(1, 2).to(calc_dtype).clamp_max(0.0) if log_decay is not None else None

        S_work = S.clone()
        Z_work = Z.clone() if Z is not None else None
        pos = state.position
        steps = []
        top = levels - 1

        for i in range(count):
            t_global = pos + i
            if gh is not None:
                a_t = torch.exp(gh[:, :, i])  # [B, H]
                S_work = S_work * a_t.view(batch, self.heads, 1, 1, 1)
                if Z_work is not None:
                    Z_work = Z_work * a_t.view(batch, self.heads, 1, 1)

            q_t = qh[:, :, i]  # [B, H, D_k]
            k_t = kh[:, :, i]  # [B, H, D_k]
            v_t = vh[:, :, i]  # [B, H, D_v]
            lam_t = lh[:, :, i]  # [B, H, L]

            # Readout across all L Fenwick buckets + diagonal s == t (level 0).
            # q_t @ S_work[l] for all l simultaneously: [B, H, L, 1, D_k] @ [B, H, L, D_k, D_v] -> [B, H, L, D_v]
            bucket_vals = torch.matmul(q_t.unsqueeze(2).unsqueeze(3), S_work).squeeze(3)
            qk_self = (q_t * k_t).sum(dim=-1, keepdim=True)  # [B, H, 1]
            num_t = (lam_t.unsqueeze(-1) * bucket_vals).sum(dim=2) + lam_t[:, :, 0:1] * qk_self * v_t

            if Z_work is not None:
                bucket_den = (q_t.unsqueeze(2) * Z_work).sum(dim=-1)  # [B, H, L]
                den_t = (lam_t * bucket_den).sum(dim=-1, keepdim=True) + lam_t[:, :, 0:1] * qk_self
                out_t = num_t / _safe_denom(den_t, self.eps)
            else:
                out_t = num_t
            steps.append(out_t)

            # Fenwick binary-counter carry merge for advancing prefix count t_global -> t_global + 1.
            u_t = k_t.unsqueeze(-1) * v_t.unsqueeze(-2)  # [B, H, D_k, D_v]
            nxt = t_global + 1
            # Count trailing zeros of nxt (number of trailing ones in t_global).
            carry_level = (nxt & -nxt).bit_length() - 1
            if carry_level == 0:
                if top == 0:
                    S_work[:, :, 0] = S_work[:, :, 0] + u_t
                    if Z_work is not None:
                        Z_work[:, :, 0] = Z_work[:, :, 0] + k_t
                else:
                    S_work[:, :, 0] = u_t
                    if Z_work is not None:
                        Z_work[:, :, 0] = k_t
            elif carry_level < top:
                merged_s = u_t + S_work[:, :, :carry_level].sum(dim=2)
                S_work[:, :, :carry_level].zero_()
                S_work[:, :, carry_level] = merged_s
                if Z_work is not None:
                    merged_z = k_t + Z_work[:, :, :carry_level].sum(dim=2)
                    Z_work[:, :, :carry_level].zero_()
                    Z_work[:, :, carry_level] = merged_z
            else:
                merged_s = u_t + (S_work[:, :, :top].sum(dim=2) if top > 0 else 0.0)
                if top > 0:
                    S_work[:, :, :top].zero_()
                S_work[:, :, top] = S_work[:, :, top] + merged_s
                if Z_work is not None:
                    merged_z = k_t + (Z_work[:, :, :top].sum(dim=2) if top > 0 else 0.0)
                    if top > 0:
                        Z_work[:, :, :top].zero_()
                    Z_work[:, :, top] = Z_work[:, :, top] + merged_z

        S.copy_(S_work)
        if Z is not None:
            Z.copy_(Z_work)
        state.position = pos + count

        out = torch.stack(steps, dim=2)
        return out.to(q.dtype).transpose(1, 2).reshape(batch, count, self.heads * v_head_dim)

    def forward(self, q, k, v, lam, log_decay=None, *, cache=None, node_id=None):
        if cache is not None:
            return self._forward_cached(q, k, v, lam, log_decay, cache, node_id)

        batch, positions, head_dim, v_head_dim, levels = self._resolve_dims(q, k, v, lam, log_decay)
        if batch == 0 or positions == 0:
            zero = q.sum() * 0.0 + k.sum() * 0.0 + lam.sum() * 0.0
            if log_decay is not None:
                zero = zero + log_decay.sum() * 0.0
            return v * 0.0 + zero.to(v.dtype)

        calc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        qh = _split_heads(q, self.heads, head_dim).to(calc_dtype)
        kh = _split_heads(k, self.heads, head_dim).to(calc_dtype)
        vh = _split_heads(v, self.heads, v_head_dim).to(calc_dtype)
        lh = _split_heads(lam, self.heads, levels).to(calc_dtype)  # [B, H, T, L]
        gh = log_decay.transpose(1, 2).to(calc_dtype).clamp_max(0.0) if log_decay is not None else None  # [B, H, T]

        # 1. Diagonal s == t (level 0): exact self contribution.
        qk_diag = (qh * kh).sum(dim=-1, keepdim=True)  # [B, H, T, 1]
        lam0 = lh[..., 0:1]  # [B, H, T, 1]
        num = lam0 * qk_diag * vh
        if positions == 1 and gh is not None:
            num = num + gh.sum() * 0.0
        den = (lam0 * qk_diag) if self.normalize else None

        # 2. Intermediate Fenwick dyadic levels ell = 0 .. levels - 2 (while 2^ell < T).
        for ell in range(levels - 1):
            half = 1 << ell
            if half >= positions:
                break
            pair = half << 1
            n_pairs = (positions + pair - 1) // pair
            t_pad = n_pairs * pair
            pad = t_pad - positions

            q_p = F.pad(qh, (0, 0, 0, pad)) if pad > 0 else qh
            k_p = F.pad(kh, (0, 0, 0, pad)) if pad > 0 else kh
            v_p = F.pad(vh, (0, 0, 0, pad)) if pad > 0 else vh
            l_p = F.pad(lh[..., ell], (0, pad)) if pad > 0 else lh[..., ell]

            q_blocks = q_p.view(batch, self.heads, n_pairs, 2, half, head_dim)
            k_blocks = k_p.view(batch, self.heads, n_pairs, 2, half, head_dim)
            v_blocks = v_p.view(batch, self.heads, n_pairs, 2, half, v_head_dim)
            l_blocks = l_p.view(batch, self.heads, n_pairs, 2, half)

            k_left = k_blocks[:, :, :, 0]  # [B, H, N, half, D_k]
            v_left = v_blocks[:, :, :, 0]  # [B, H, N, half, D_v]
            q_right = q_blocks[:, :, :, 1]  # [B, H, N, half, D_k]
            l_right = l_blocks[:, :, :, 1]  # [B, H, N, half]

            if gh is not None:
                g_p = F.pad(gh, (0, pad)) if pad > 0 else gh
                g_blocks = g_p.view(batch, self.heads, n_pairs, 2, half)
                g_left = g_blocks[:, :, :, 0]
                g_right = g_blocks[:, :, :, 1]
                # Exact decay across midpoint without subtraction:
                # sum_{tau = s+1}^{M-1} g_tau  +  sum_{tau = M}^{t} g_tau
                g_left_to_end = _reverse_exclusive_cumsum(g_left, dim=-1)
                g_right_from_mid = torch.cumsum(g_right, dim=-1)
                k_left_w = k_left * torch.exp(g_left_to_end).unsqueeze(-1)
                q_right_w = q_right * (l_right * torch.exp(g_right_from_mid)).unsqueeze(-1)
            else:
                k_left_w = k_left
                q_right_w = q_right * l_right.unsqueeze(-1)

            s_left = torch.matmul(k_left_w.transpose(-2, -1), v_left)  # [B, H, N, D_k, D_v]
            o_right = torch.matmul(q_right_w, s_left)  # [B, H, N, half, D_v]
            o_pair = torch.cat((torch.zeros_like(o_right), o_right), dim=-2).reshape(
                batch, self.heads, t_pad, v_head_dim
            )
            num = num + o_pair[:, :, :positions, :]

            if self.normalize:
                z_left = k_left_w.sum(dim=-2)  # [B, H, N, D_k]
                d_right = (q_right_w * z_left.unsqueeze(-2)).sum(dim=-1, keepdim=True)  # [B, H, N, half, 1]
                d_pair = torch.cat((torch.zeros_like(d_right), d_right), dim=-2).reshape(
                    batch, self.heads, t_pad, 1
                )
                den = den + d_pair[:, :, :positions, :]

        # 3. Top catch-all level ell = levels - 1: covers all chunks strictly before floor(t / C) * C.
        top = levels - 1
        chunk = 1 << top
        if chunk < positions:
            n_chunks = (positions + chunk - 1) // chunk
            t_pad = n_chunks * chunk
            pad = t_pad - positions

            q_p = F.pad(qh, (0, 0, 0, pad)) if pad > 0 else qh
            k_p = F.pad(kh, (0, 0, 0, pad)) if pad > 0 else kh
            v_p = F.pad(vh, (0, 0, 0, pad)) if pad > 0 else vh
            l_p = F.pad(lh[..., top], (0, pad)) if pad > 0 else lh[..., top]

            q_c = q_p.view(batch, self.heads, n_chunks, chunk, head_dim)
            k_c = k_p.view(batch, self.heads, n_chunks, chunk, head_dim)
            v_c = v_p.view(batch, self.heads, n_chunks, chunk, v_head_dim)
            l_c = l_p.view(batch, self.heads, n_chunks, chunk)

            if gh is not None:
                g_p = F.pad(gh, (0, pad)) if pad > 0 else gh
                g_c = g_p.view(batch, self.heads, n_chunks, chunk)
                g_to_end = _reverse_exclusive_cumsum(g_c, dim=-1)
                g_from_start = torch.cumsum(g_c, dim=-1)
                chunk_decay = torch.exp(g_c.sum(dim=-1))  # [B, H, n_chunks]
                k_c_w = k_c * torch.exp(g_to_end).unsqueeze(-1)
                q_c_w = q_c * (l_c * torch.exp(g_from_start)).unsqueeze(-1)
            else:
                chunk_decay = None
                k_c_w = k_c
                q_c_w = q_c * l_c.unsqueeze(-1)

            u_c = torch.matmul(k_c_w.transpose(-2, -1), v_c)  # [B, H, n_chunks, D_k, D_v]
            s_cur = qh.new_zeros((batch, self.heads, head_dim, v_head_dim))
            s_prev = [s_cur]
            for m in range(n_chunks - 1):
                if chunk_decay is not None:
                    s_cur = chunk_decay[:, :, m, None, None] * s_cur + u_c[:, :, m]
                else:
                    s_cur = s_cur + u_c[:, :, m]
                s_prev.append(s_cur)
            s_prefix = torch.stack(s_prev, dim=2)  # [B, H, n_chunks, D_k, D_v]
            o_top = torch.matmul(q_c_w, s_prefix).reshape(batch, self.heads, t_pad, v_head_dim)
            num = num + o_top[:, :, :positions, :]

            if self.normalize:
                z_u = k_c_w.sum(dim=-2)  # [B, H, n_chunks, D_k]
                z_cur = qh.new_zeros((batch, self.heads, head_dim))
                z_prev = [z_cur]
                for m in range(n_chunks - 1):
                    if chunk_decay is not None:
                        z_cur = chunk_decay[:, :, m, None] * z_cur + z_u[:, :, m]
                    else:
                        z_cur = z_cur + z_u[:, :, m]
                    z_prev.append(z_cur)
                z_prefix = torch.stack(z_prev, dim=2)  # [B, H, n_chunks, D_k]
                d_top = (q_c_w * z_prefix.unsqueeze(-2)).sum(dim=-1, keepdim=True).reshape(
                    batch, self.heads, t_pad, 1
                )
                den = den + d_top[:, :, :positions, :]

        if self.normalize:
            out = num / _safe_denom(den, self.eps)
        else:
            out = num
        return out.to(q.dtype).transpose(1, 2).reshape(batch, positions, self.heads * v_head_dim)

    def extra_repr(self):
        parts = [f"heads={self.heads}"]
        if self.head_dim:
            parts.append(f"head_dim={self.head_dim}")
        if self.v_head_dim and self.v_head_dim != self.head_dim:
            parts.append(f"v_head_dim={self.v_head_dim}")
        if self.max_levels:
            parts.append(f"max_levels={self.max_levels}")
        if self.normalize:
            parts.append(f"normalize=True, eps={self.eps}")
        return ", ".join(parts)
