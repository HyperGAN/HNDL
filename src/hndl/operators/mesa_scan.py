"""MesaNet (arXiv:2506.05233) causal exponentially-weighted ridge regression scan via Conjugate Gradient."""

import torch
from torch import nn
from torch.nn import functional as F

from ..errors import HNDLError
from ..operator import Arg, Example, operator


def _split_heads(tensor, heads, head_dim):
    batch, positions, _ = tensor.shape
    return tensor.view(batch, positions, heads, head_dim).transpose(1, 2)


def _strict_tril_mask(size, device):
    idx = torch.arange(size, device=device)
    return idx[:, None] > idx[None, :]


def _chunk_decay_factors(forget_c, strict_lower):
    """Compute exact branchless intra-chunk cumulative product decay factors.

    Given ``forget_c`` of shape ``[B, H, N_c, C]``, computes using only
    multiplications in ``O(log C)`` parallel doubling steps (no ``log``, no
    division — exact for positive, zero, and signed forget gates):

    - ``W``: ``[B, H, N_c, C, C]`` lower-triangular with ``W[..., i, j] = prod_{u=j+1}^{i} gamma_u`` for ``j <= i``
    - ``d_start``: ``[B, H, N_c, C]`` with ``d_start[..., i] = prod_{u=0}^{i} gamma_u``
    - ``d_end``: ``[B, H, N_c, C]`` with ``d_end[..., j] = prod_{u=j+1}^{C-1} gamma_u``
    - ``a_chunk``: ``[B, H, N_c]`` with ``a_chunk = prod_{u=0}^{C-1} gamma_u``
    """
    chunk = forget_c.shape[-1]
    if chunk == 1:
        ones = torch.ones_like(forget_c)
        return ones.unsqueeze(-1), forget_c, ones, forget_c[..., 0]

    # G[..., i, j] = gamma_i for j < i else 1.0; prefix product down rows (dim -2) yields prod_{u=j+1}^i gamma_u.
    g_col = forget_c.unsqueeze(-1).expand(*forget_c.shape, chunk)
    ones = torch.ones_like(g_col)
    W = torch.where(strict_lower, g_col, ones)
    step = 1
    while step < chunk:
        W = torch.cat((W[..., :step, :], W[..., step:, :] * W[..., :-step, :]), dim=-2)
        step <<= 1
    W = torch.tril(W)
    d_start = forget_c[..., 0:1] * W[..., :, 0]
    d_end = W[..., -1, :]
    a_chunk = d_start[..., -1]
    return W, d_start, d_end, a_chunk


def _relation(s):
    heads = s.args["heads"]
    head_dim_arg = s.args.get("head_dim", 0)
    v_head_dim_arg = s.args.get("v_head_dim", 0)

    q_s = s.shape("q")
    k_s = s.shape("k")
    v_s = s.shape("v")
    o_s = s.shape("out")

    qk_w = (q_s[2] if q_s is not None else None) or (k_s[2] if k_s is not None else None)
    if head_dim_arg > 0:
        s.axis("q", 2, heads * head_dim_arg)
        s.axis("k", 2, heads * head_dim_arg)
    elif qk_w is not None:
        if qk_w % heads != 0:
            s.error("E_CONSTRAINT", f"mesa_scan heads={heads} must divide q/k width D_k={qk_w}")

    vo_w = (v_s[2] if v_s is not None else None) or (o_s[2] if o_s is not None else None)
    if v_head_dim_arg > 0:
        s.axis("v", 2, heads * v_head_dim_arg)
        s.axis("out", 2, heads * v_head_dim_arg)
    elif vo_w is not None:
        if vo_w % heads != 0:
            s.error("E_CONSTRAINT", f"mesa_scan heads={heads} must divide v/out width D_v={vo_w}")


def _reference(module):
    """Explicit step-by-step sequential H_t / G_t recurrence + K-step CG oracle."""

    def run(q, k, v, forget, beta):
        batch, positions, dq = q.shape
        dv = v.shape[2]
        heads = module.heads
        head_dim = module.head_dim
        v_head_dim = module.v_head_dim or (dv // heads)
        steps = module.cg_steps

        if batch == 0 or positions == 0:
            zero = (
                q.sum() * 0.0
                + k.sum() * 0.0
                + forget.sum() * 0.0
                + beta.sum() * 0.0
                + module.lambda_raw.sum() * 0.0
            )
            return v * 0.0 + zero.to(v.dtype)

        calc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        qh = _split_heads(q, heads, head_dim).to(calc_dtype)
        kh = _split_heads(k, heads, head_dim).to(calc_dtype)
        vh = _split_heads(v, heads, v_head_dim).to(calc_dtype)
        fh = forget.transpose(1, 2).to(calc_dtype).clamp(0.0, 1.0)  # [B, H, T]
        bh = beta.transpose(1, 2).to(calc_dtype).clamp_min(0.0)  # [B, H, T]
        diag_reg = F.softplus(module.lambda_raw.to(calc_dtype))  # [H, D_k]
        eps = module.eps

        H = torch.zeros(batch, heads, head_dim, head_dim, device=q.device, dtype=calc_dtype)
        G = torch.zeros(batch, heads, v_head_dim, head_dim, device=q.device, dtype=calc_dtype)
        reg_eye = torch.diag_embed(diag_reg).unsqueeze(0)  # [1, H, D_k, D_k]
        outs = []

        for step in range(positions):
            g_t = fh[:, :, step].unsqueeze(-1).unsqueeze(-1)
            b_t = bh[:, :, step].unsqueeze(-1).unsqueeze(-1)
            k_t = kh[:, :, step]  # [B, H, D_k]
            v_t = vh[:, :, step]  # [B, H, D_v]
            q_t = qh[:, :, step]  # [B, H, D_k]

            H = g_t * H + b_t * (k_t.unsqueeze(-1) * k_t.unsqueeze(-2))
            G = g_t * G + b_t * (v_t.unsqueeze(-1) * k_t.unsqueeze(-2))
            A = H + reg_eye

            x = torch.zeros_like(q_t)
            r = q_t
            p = r
            rho = (r * r).sum(dim=-1, keepdim=True)
            for it in range(steps):
                w = torch.matmul(A, p.unsqueeze(-1)).squeeze(-1)
                delta = (p * w).sum(dim=-1, keepdim=True)
                alpha = rho / (delta + eps)
                x = x + alpha * p
                if it + 1 < steps:
                    r = r - alpha * w
                    rho_new = (r * r).sum(dim=-1, keepdim=True)
                    cg_beta = rho_new / (rho + eps)
                    p = r + cg_beta * p
                    rho = rho_new

            o_t = torch.matmul(G, x.unsqueeze(-1)).squeeze(-1)
            outs.append(o_t)

        out = torch.stack(outs, dim=2)
        return out.to(q.dtype).transpose(1, 2).reshape(batch, positions, heads * v_head_dim)

    return run


@operator(
    "mesa_scan",
    param_roles={"lambda_raw": "operator_state"},
    summary="MesaNet (arXiv:2506.05233) causal exponentially-weighted ridge regression scan solved via Conjugate Gradient.",
    shape="q[B, T, D_k], k[B, T, D_k], v[B, T, D_v], forget[B, T, H], beta[B, T, H] -> out[B, T, D_v]",
    relation=_relation,
    reference=_reference,
    shape_text="q, k[B, T, heads*head_dim], v[B, T, heads*v_head_dim], forget[B, T, heads], "
               "beta[B, T, heads] -> out[B, T, heads*v_head_dim]",
    args={
        "heads": Arg(int, min=1, dim="H", help="Number of attention heads H."),
        "cg_steps": Arg(
            int,
            4,
            min=1,
            max=128,
            positional=False,
            help="Default number of Conjugate Gradient iterations K (runtime-tunable via configure_cg_steps).",
        ),
        "init_lambda": Arg(
            float,
            0.0,
            positional=False,
            help="Initial value of raw per-head diagonal ridge parameter lambda_raw (regularization = softplus(lambda_raw)).",
        ),
        "eps": Arg(
            float,
            1e-6,
            min=0,
            exclusive_min=True,
            positional=False,
            help="Numerical epsilon stabilizing Conjugate Gradient divisions.",
        ),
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
        "chunk_size": Arg(
            int,
            64,
            min=1,
            max=512,
            positional=False,
            help="Chunk size C for parallel chunkwise CG matvec evaluation during forward().",
        ),
    },
    examples=[
        Example(
            "q = l2_norm(linear(x, 8, bias=False))\nk = l2_norm(linear(x, 8, bias=False))\n"
            "v = linear(x, 8, bias=False)\nforget = sigmoid(linear(x, 2))\nbeta = sigmoid(linear(x, 2))\n"
            "mesa_scan(q, k, v, forget, beta, 2, cg_steps=2, chunk_size=4)",
            ("B", 6, 8),
            ("B", 6, 8),
            "2-head causal MesaNet ridge-regression scan across multiple chunks.",
        ),
        Example(
            "q = l2_norm(linear(x, 16, bias=False))\nk = l2_norm(linear(x, 16, bias=False))\n"
            "v = linear(x, 32, bias=False)\nforget = sigmoid(linear(x))\nbeta = sigmoid(linear(x))\n"
            "mesa_scan(q, k, v, forget, beta, 4, cg_steps=3, init_lambda=1.0, chunk_size=4)",
            ("B", 6, 32),
            ("B", 6, 32),
            "Decoupled D_k=4 / D_v=8 MesaNet scan with inferred forget/beta head widths.",
        ),
    ],
    category="sequence",
)
class MesaScan(nn.Module):
    """Composable MesaNet scan (arXiv:2506.05233) solving causal
    exponentially-weighted ridge regression at every position via ``K``
    Conjugate Gradient (CG) iterations:

    ```text
    H_t = gamma_t * H_{t-1} + beta_t * k_t k_t^T          in R^{D_k x D_k}
    G_t = gamma_t * G_{t-1} + beta_t * v_t k_t^T          in R^{D_v x D_k}
    x_t = CG_K(H_t + diag(softplus(lambda_raw)), q_t)
    o_t = G_t x_t                                          in R^{D_v}
    ```

    - **Chunked parallel training forward**: avoids materializing ``O(T D_k^2)``
      per-token Hessian states by keeping only chunk-boundary states
      ``H_prev[B, H, N_c, D_k, D_k]`` and evaluating ``(H_t + Lambda) p_t`` via
      gated causal linear attention inside each of the ``K`` CG iterations.
      Intra-chunk decay factors are computed branchlessly in ``O(log C)``
      parallel multiplications (exact even at ``forget = 0``). Gates ``forget``
      and ``beta`` are clamped to ``[0, 1]`` and ``[0, +inf)`` respectively
      (exact identity on ``sigmoid`` / ``softplus`` gates) so ``H_t + Lambda``
      is always strictly symmetric positive definite.
    - **Runtime-tunable test-time compute**: call ``configure_cg_steps(K)`` (or
      pass ``cg_steps=K`` to ``forward``) to scale CG iterations smoothly at
      inference time; as ``K -> D_k``, ``x_t`` converges to the exact ridge
      solution ``torch.linalg.solve(H_t + diag(softplus(lambda_raw)), q_t)``.
    - **Constant-memory ``InferenceCache`` streaming**: stores exact ``O(1)``
      recurrent state ``H[B, H, D_k, D_k]`` and ``G[B, H, D_v, D_k]`` in
      float32/float64, matching full-sequence evaluation across arbitrary chunk
      splits.
    """

    _supports_inference_cache = True

    def __init__(
        self,
        heads,
        cg_steps=4,
        init_lambda=0.0,
        eps=1e-6,
        head_dim=0,
        v_head_dim=0,
        chunk_size=64,
        *,
        D_k=0,
        D_v=0,
    ):
        super().__init__()
        self.heads = int(heads)
        if self.heads < 1:
            raise HNDLError("E_ARGUMENT", f"mesa_scan heads must be >= 1, got {heads!r}")
        if type(cg_steps) is not int or cg_steps < 1 or cg_steps > 128:
            raise HNDLError("E_ARGUMENT", f"mesa_scan cg_steps must be an int in [1, 128], got {cg_steps!r}")
        self.cg_steps = cg_steps
        self.init_lambda = float(init_lambda)
        self.eps = float(eps)
        if self.eps <= 0.0:
            raise HNDLError("E_ARGUMENT", f"mesa_scan eps must be > 0, got {eps!r}")
        self.chunk_size = int(chunk_size)
        if self.chunk_size < 1:
            raise HNDLError("E_ARGUMENT", f"mesa_scan chunk_size must be >= 1, got {chunk_size!r}")

        if int(head_dim) > 0:
            self.head_dim = int(head_dim)
            if D_k and int(D_k) != self.heads * self.head_dim:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"mesa_scan q/k width {D_k} conflicts with heads={self.heads}, head_dim={self.head_dim}",
                )
        elif D_k:
            if int(D_k) % self.heads != 0:
                raise HNDLError("E_CONSTRAINT", f"mesa_scan heads={self.heads} must divide D_k={D_k}")
            self.head_dim = int(D_k) // self.heads
        else:
            raise HNDLError("E_ARGUMENT", "mesa_scan requires head_dim > 0 or resolved D_k")

        if int(v_head_dim) > 0:
            self.v_head_dim = int(v_head_dim)
            if D_v and int(D_v) != self.heads * self.v_head_dim:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"mesa_scan v/out width {D_v} conflicts with heads={self.heads}, v_head_dim={self.v_head_dim}",
                )
        elif D_v:
            if int(D_v) % self.heads != 0:
                raise HNDLError("E_CONSTRAINT", f"mesa_scan heads={self.heads} must divide D_v={D_v}")
            self.v_head_dim = int(D_v) // self.heads
        else:
            self.v_head_dim = 0

        self.lambda_raw = nn.Parameter(torch.full((self.heads, self.head_dim), self.init_lambda))
        self._strict_tril_cache = {}

    def _apply(self, fn, recurse=True):
        res = super()._apply(fn, recurse=recurse)
        self._strict_tril_cache.clear()
        return res

    def configure_cg_steps(self, cg_steps: int):
        """Update the number of Conjugate Gradient iterations at runtime."""
        if type(cg_steps) is not int or cg_steps < 1 or cg_steps > 128:
            raise HNDLError("E_ARGUMENT", f"mesa_scan cg_steps must be an int in [1, 128], got {cg_steps!r}")
        self.cg_steps = cg_steps
        return self

    def _get_strict_tril(self, size, device):
        frozen = self._buffers.get("_frozen_strict_tril")
        if frozen is not None and frozen.device == device and frozen.shape[0] >= size:
            return frozen[:size, :size]
        if torch.compiler.is_compiling():
            return _strict_tril_mask(size, device)
        key = str(device)
        cached = self._strict_tril_cache.get(key)
        if cached is None or cached.shape[0] < size:
            with torch.inference_mode(False), torch.no_grad():
                cached = _strict_tril_mask(size, device)
            self._strict_tril_cache[key] = cached
        return cached if cached.shape[0] == size else cached[:size, :size]

    def _resolve_inputs(self, q, k, v, forget, beta):
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3 or forget.ndim != 3 or beta.ndim != 3:
            raise HNDLError("E_RANK", "mesa_scan expects rank-3 q, k, v, forget, beta tensors")
        batch, positions, dq = q.shape
        expected_dq = self.heads * self.head_dim
        if dq != expected_dq:
            raise HNDLError("E_CONSTRAINT", f"mesa_scan q width {dq} != heads*head_dim ({expected_dq})")
        if k.shape != (batch, positions, dq):
            raise HNDLError("E_CONSTRAINT", f"mesa_scan k shape {tuple(k.shape)} must match q {tuple(q.shape)}")
        if v.shape[0] != batch or v.shape[1] != positions:
            raise HNDLError("E_CONSTRAINT", f"mesa_scan v batch/length {tuple(v.shape[:2])} conflicts with q")
        dv = v.shape[2]
        if dv % self.heads != 0:
            raise HNDLError("E_CONSTRAINT", f"mesa_scan heads={self.heads} must divide v width {dv}")
        v_head_dim = self.v_head_dim or (dv // self.heads)
        if dv != self.heads * v_head_dim:
            raise HNDLError(
                "E_CONSTRAINT",
                f"mesa_scan v width {dv} != heads*v_head_dim ({self.heads * v_head_dim})",
            )
        if tuple(forget.shape) != (batch, positions, self.heads):
            raise HNDLError(
                "E_CONSTRAINT",
                f"mesa_scan forget shape {tuple(forget.shape)} does not match (B={batch}, T={positions}, H={self.heads})",
            )
        if tuple(beta.shape) != (batch, positions, self.heads):
            raise HNDLError(
                "E_CONSTRAINT",
                f"mesa_scan beta shape {tuple(beta.shape)} does not match (B={batch}, T={positions}, H={self.heads})",
            )
        return batch, positions, v_head_dim

    def _run_chunked(self, qh, kh, vh, fh, bh, diag_reg, steps, H_init, G_init):
        batch, heads, positions, head_dim = qh.shape
        v_head_dim = vh.shape[-1]
        eps = self.eps

        # Fast O(1) single-step decode path.
        if positions == 1:
            g0 = fh[:, :, 0].unsqueeze(-1).unsqueeze(-1)
            b0 = bh[:, :, 0].unsqueeze(-1).unsqueeze(-1)
            k0 = kh[:, :, 0]  # [B, H, D_k]
            v0 = vh[:, :, 0]  # [B, H, D_v]
            q0 = qh[:, :, 0]  # [B, H, D_k]
            H_new = b0 * (k0.unsqueeze(-1) * k0.unsqueeze(-2))
            G_new = b0 * (v0.unsqueeze(-1) * k0.unsqueeze(-2))
            if H_init is not None:
                H_new = g0 * H_init + H_new
            else:
                H_new = H_new + g0.sum() * 0.0
            if G_init is not None:
                G_new = g0 * G_init + G_new

            reg_view = diag_reg.view(1, heads, head_dim)
            x = torch.zeros_like(q0)
            r = q0
            p = r
            rho = (r * r).sum(dim=-1, keepdim=True)
            for it in range(steps):
                w = torch.matmul(p.unsqueeze(-2), H_new.transpose(-2, -1)).squeeze(-2) + p * reg_view
                delta = (p * w).sum(dim=-1, keepdim=True)
                alpha = rho / (delta + eps)
                x = x + alpha * p
                if it + 1 < steps:
                    r = r - alpha * w
                    rho_new = (r * r).sum(dim=-1, keepdim=True)
                    cg_beta = rho_new / (rho + eps)
                    p = r + cg_beta * p
                    rho = rho_new
            o0 = torch.matmul(x.unsqueeze(-2), G_new.transpose(-2, -1)).squeeze(-2).unsqueeze(2)
            return o0, H_new, G_new

        eff_chunk = min(self.chunk_size, positions)
        n_chunks = (positions + eff_chunk - 1) // eff_chunk
        t_pad = n_chunks * eff_chunk
        pad = t_pad - positions

        q_p = F.pad(qh, (0, 0, 0, pad)) if pad > 0 else qh
        k_p = F.pad(kh, (0, 0, 0, pad)) if pad > 0 else kh
        v_p = F.pad(vh, (0, 0, 0, pad)) if pad > 0 else vh
        # Pad forget with 1.0 and beta with 0.0 so final chunk state equals exact state at t = positions - 1.
        f_p = F.pad(fh, (0, pad), value=1.0) if pad > 0 else fh
        b_p = F.pad(bh, (0, pad), value=0.0) if pad > 0 else bh

        q_c = q_p.view(batch, heads, n_chunks, eff_chunk, head_dim)
        k_c = k_p.view(batch, heads, n_chunks, eff_chunk, head_dim)
        v_c = v_p.view(batch, heads, n_chunks, eff_chunk, v_head_dim)
        f_c = f_p.view(batch, heads, n_chunks, eff_chunk)
        b_c = b_p.view(batch, heads, n_chunks, eff_chunk)
        kb_c = k_c * b_c.unsqueeze(-1)  # [B, H, N_c, C, D_k]

        strict_lower = self._get_strict_tril(eff_chunk, qh.device)
        W_c, d_start, d_end, a_chunk = _chunk_decay_factors(f_c, strict_lower)

        # Build chunk-boundary Hessian states H_prev[c] (only N_c = ceil(T / C) matrices, never T).
        need_inter = n_chunks > 1 or H_init is not None
        need_final_state = H_init is not None
        H_prev = None
        H_final = None
        if need_inter or need_final_state:
            kb_end = kb_c * d_end.unsqueeze(-1)  # [B, H, N_c, C, D_k]
            U_H = torch.matmul(kb_end.transpose(-2, -1), k_c)  # [B, H, N_c, D_k, D_k]
            H_cur = (
                H_init
                if H_init is not None
                else qh.new_zeros((batch, heads, head_dim, head_dim))
            )
            h_prev_list = []
            for c in range(n_chunks):
                h_prev_list.append(H_cur)
                if c + 1 < n_chunks or need_final_state:
                    H_cur = a_chunk[:, :, c, None, None] * H_cur + U_H[:, :, c]
            H_prev = torch.stack(h_prev_list, dim=2)  # [B, H, N_c, D_k, D_k]
            if need_final_state:
                H_final = H_cur

        # Parallel K-step Conjugate Gradient using gated causal linear attention for (H_t + Lambda) p_t.
        reg_view = diag_reg.view(1, heads, 1, 1, head_dim)
        d_start_exp = d_start.unsqueeze(-1)  # [B, H, N_c, C, 1]
        k_c_t = k_c.transpose(-2, -1)
        H_prev_t = H_prev.transpose(-2, -1) if H_prev is not None else None

        x_c = torch.zeros_like(q_c)
        r_c = q_c
        p_c = r_c
        rho = (r_c * r_c).sum(dim=-1, keepdim=True)  # [B, H, N_c, C, 1]

        for it in range(steps):
            intra_scores = torch.matmul(p_c, k_c_t) * W_c
            w_c = torch.matmul(intra_scores, kb_c) + p_c * reg_view
            if H_prev_t is not None:
                w_c = w_c + torch.matmul(p_c, H_prev_t) * d_start_exp
            delta = (p_c * w_c).sum(dim=-1, keepdim=True)
            alpha = rho / (delta + eps)
            x_c = x_c + alpha * p_c
            if it + 1 < steps:
                r_c = r_c - alpha * w_c
                rho_new = (r_c * r_c).sum(dim=-1, keepdim=True)
                cg_beta = rho_new / (rho + eps)
                p_c = r_c + cg_beta * p_c
                rho = rho_new

        # Final readout o_t = G_t x_t* via chunked gated linear attention.
        G_prev = None
        G_final = None
        if need_inter or need_final_state:
            v_end = v_c * d_end.unsqueeze(-1)  # [B, H, N_c, C, D_v]
            U_G = torch.matmul(v_end.transpose(-2, -1), kb_c)  # [B, H, N_c, D_v, D_k]
            G_cur = (
                G_init
                if G_init is not None
                else qh.new_zeros((batch, heads, v_head_dim, head_dim))
            )
            g_prev_list = []
            for c in range(n_chunks):
                g_prev_list.append(G_cur)
                if c + 1 < n_chunks or need_final_state:
                    G_cur = a_chunk[:, :, c, None, None] * G_cur + U_G[:, :, c]
            G_prev = torch.stack(g_prev_list, dim=2)  # [B, H, N_c, D_v, D_k]
            if need_final_state:
                G_final = G_cur

        o_scores = torch.matmul(x_c, kb_c.transpose(-2, -1)) * W_c
        o_c = torch.matmul(o_scores, v_c)
        if G_prev is not None:
            o_c = o_c + torch.matmul(x_c, G_prev.transpose(-2, -1)) * d_start_exp

        out = o_c.reshape(batch, heads, t_pad, v_head_dim)[:, :, :positions, :]
        return out, H_final, G_final

    def forward(self, q, k, v, forget, beta, *, cg_steps=None, cache=None, node_id=None):
        batch, positions, v_head_dim = self._resolve_inputs(q, k, v, forget, beta)
        steps = self.cg_steps if cg_steps is None else cg_steps
        if type(steps) is not int or steps < 1 or steps > 128:
            raise HNDLError("E_ARGUMENT", f"mesa_scan cg_steps must be an int in [1, 128], got {steps!r}")

        if batch == 0 or positions == 0:
            zero = (
                q.sum() * 0.0
                + k.sum() * 0.0
                + forget.sum() * 0.0
                + beta.sum() * 0.0
                + self.lambda_raw.sum() * 0.0
            )
            return v * 0.0 + zero.to(v.dtype)

        calc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        qh = _split_heads(q, self.heads, self.head_dim).to(calc_dtype)
        kh = _split_heads(k, self.heads, self.head_dim).to(calc_dtype)
        vh = _split_heads(v, self.heads, v_head_dim).to(calc_dtype)
        fh = forget.transpose(1, 2).to(calc_dtype).clamp(0.0, 1.0)
        bh = beta.transpose(1, 2).to(calc_dtype).clamp_min(0.0)
        diag_reg = F.softplus(self.lambda_raw.to(calc_dtype))

        state = cache._node(self, node_id, q, "mesa_scan") if cache is not None else None
        H_init = None
        G_init = None
        if state is not None:
            H_init = state.tensors.get("H")
            G_init = state.tensors.get("G")
            if H_init is None or G_init is None:
                H_init = torch.zeros(batch, self.heads, self.head_dim, self.head_dim, device=q.device, dtype=calc_dtype)
                G_init = torch.zeros(batch, self.heads, v_head_dim, self.head_dim, device=q.device, dtype=calc_dtype)
                state.tensors["H"] = H_init
                state.tensors["G"] = G_init

        out, H_final, G_final = self._run_chunked(qh, kh, vh, fh, bh, diag_reg, steps, H_init, G_init)
        if state is not None:
            state.tensors["H"].copy_(H_final)
            state.tensors["G"].copy_(G_final)
            state.position += positions

        return out.to(q.dtype).transpose(1, 2).reshape(batch, positions, self.heads * v_head_dim)

    def extra_repr(self):
        parts = [f"heads={self.heads}", f"head_dim={self.head_dim}"]
        if self.v_head_dim and self.v_head_dim != self.head_dim:
            parts.append(f"v_head_dim={self.v_head_dim}")
        parts.append(f"cg_steps={self.cg_steps}")
        if self.init_lambda != 0.0:
            parts.append(f"init_lambda={self.init_lambda}")
        if self.chunk_size != 64:
            parts.append(f"chunk_size={self.chunk_size}")
        parts.append(f"eps={self.eps}")
        return ", ".join(parts)
