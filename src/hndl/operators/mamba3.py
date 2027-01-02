"""Mamba-3 State Space Model (exponential-trapezoidal, 2x2 rotational state, rank-R MIMO)."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..errors import HNDLError
from ..kernels import try_mamba3_scan
from ..operator import Arg, Example, operator


def _apply_rotary_2x2(v, cos_p, sin_p, *, inverse=False):
    """Apply block-diagonal 2x2 rotation R(phi) (or R(-phi) if inverse) along dim -2.

    Args:
        v: Tensor of shape ``[..., N, R]`` with even ``N = 2 * M``.
        cos_p: Cosine table of shape ``[..., M]``.
        sin_p: Sine table of shape ``[..., M]``.
        inverse: When True, apply ``R(-phi) = R(phi)^T``.
    """
    v_pairs = v.unflatten(-2, (-1, 2))
    v0 = v_pairs[..., 0, :]
    v1 = v_pairs[..., 1, :]
    c = cos_p.unsqueeze(-1)
    s = sin_p.unsqueeze(-1)
    if inverse:
        r0 = v0 * c + v1 * s
        r1 = -v0 * s + v1 * c
    else:
        r0 = v0 * c - v1 * s
        r1 = v0 * s + v1 * c
    return torch.stack((r0, r1), dim=-2).flatten(-3, -2)


def _rotate_state_2x2(h, cos_p, sin_p):
    """Apply block-diagonal 2x2 rotation R(phi) along the state axis (last dim) of ``h``."""
    h_pairs = h.unflatten(-1, (-1, 2))
    h0 = h_pairs[..., 0]
    h1 = h_pairs[..., 1]
    c = cos_p.unsqueeze(-2)
    s = sin_p.unsqueeze(-2)
    r0 = h0 * c - h1 * s
    r1 = h0 * s + h1 * c
    return torch.stack((r0, r1), dim=-1).flatten(-2)


def _validate(args):
    if args["rotary_state"] and args["d_state"] % 2 != 0:
        raise HNDLError(
            "E_CONSTRAINT",
            f"mamba3 rotary_state=True requires even d_state, got {args['d_state']}",
        )


def _relation(s):
    s.rank("x", 3)
    s.rank("out", 3)
    d_model = s.args.get("d_model", 0)
    d_state = s.args.get("d_state", 16)
    expand = s.args.get("expand", 2)
    heads = s.args.get("heads", 4)
    head_dim = s.args.get("head_dim", 0)
    rotary_state = s.args.get("rotary_state", True)

    if rotary_state and d_state % 2 != 0:
        s.error("E_CONSTRAINT", f"mamba3 rotary_state=True requires even d_state, got {d_state}")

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
        if d_model == 0:
            d_model = shape[2]
            s.axis("x", 2, d_model)
            s.axis("out", 2, d_model)
        elif shape[2] != d_model:
            s.error("E_CONSTRAINT", f"mamba3 d_model={d_model} does not match tensor width {shape[2]}")

    if d_model > 0 and head_dim == 0:
        inner_dim = expand * d_model
        if inner_dim % heads != 0:
            s.error(
                "E_CONSTRAINT",
                f"mamba3 heads={heads} must divide expand * d_model ({expand} * {d_model} = {inner_dim}) when head_dim=0",
            )


def _reference(module):
    """Explicit step-by-step 2x2 rotational exponential-trapezoidal MIMO recurrence oracle."""

    def run(x):
        b, t, _ = x.shape
        if t == 0 or b == 0:
            return x * 0.0

        heads = module.heads
        head_dim = module.head_dim
        d_state = module.d_state
        rank = module.mimo_rank
        inner_dim = module.inner_dim
        x_dim = inner_dim * rank
        bc_dim = heads * d_state * rank

        proj = module.in_proj(x)
        offset = 0
        z = proj[..., offset : offset + inner_dim]
        offset += inner_dim
        x_ssm = proj[..., offset : offset + x_dim].view(b, t, heads, head_dim, rank)
        offset += x_dim
        b_ssm = proj[..., offset : offset + bc_dim].view(b, t, heads, d_state, rank)
        offset += bc_dim
        c_ssm = proj[..., offset : offset + bc_dim].view(b, t, heads, d_state, rank)
        offset += bc_dim
        dt_raw = proj[..., offset : offset + heads]
        offset += heads
        lam_raw = proj[..., offset : offset + heads]
        offset += heads
        theta_raw = (
            proj[..., offset : offset + heads * (d_state // 2)].view(b, t, heads, d_state // 2)
            if module.rotary_state
            else None
        )

        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        dt = F.softplus(dt_raw.to(calc_dtype) + module.dt_bias.to(calc_dtype))
        a_scaled = -torch.exp(module.A_log.to(calc_dtype))
        alpha = torch.exp(dt * a_scaled)
        lam = torch.sigmoid(lam_raw.to(calc_dtype) + module.lambda_bias.to(calc_dtype))
        beta = (1.0 - lam) * dt * alpha
        gamma = lam * dt

        if module.rotary_state:
            theta = theta_raw.to(calc_dtype) + module.theta_bias.to(calc_dtype)
            dphi = dt.unsqueeze(-1) * theta
            cos_step = torch.cos(dphi)
            sin_step = torch.sin(dphi)

        x_calc = x_ssm.to(calc_dtype)
        b_calc = b_ssm.to(calc_dtype)
        c_calc = c_ssm.to(calc_dtype)
        d_calc = module.D.to(calc_dtype)
        mimo_out_calc = module.mimo_out.to(calc_dtype) if module.mimo_out is not None else None

        h = torch.zeros(b, heads, head_dim, d_state, device=x.device, dtype=calc_dtype)
        u_prev = torch.zeros(b, heads, head_dim, d_state, device=x.device, dtype=calc_dtype)
        y_steps = []
        for step in range(t):
            xt = x_calc[:, step]
            bt = b_calc[:, step]
            ct = c_calc[:, step]
            ut = torch.matmul(xt, bt.transpose(-1, -2))
            a_t = alpha[:, step, :, None, None]
            b_t = beta[:, step, :, None, None]
            g_t = gamma[:, step, :, None, None]
            if module.rotary_state:
                cs = cos_step[:, step]
                sn = sin_step[:, step]
                h = a_t * _rotate_state_2x2(h, cs, sn) + b_t * _rotate_state_2x2(u_prev, cs, sn) + g_t * ut
            else:
                h = a_t * h + b_t * u_prev + g_t * ut
            u_prev = ut
            y_r = torch.matmul(h, ct) + xt * d_calc[None, :, None, None]
            if mimo_out_calc is not None:
                yt = (y_r * mimo_out_calc[None]).sum(dim=-1)
            else:
                yt = y_r.squeeze(-1)
            y_steps.append(yt.to(x.dtype))

        y = torch.stack(y_steps, dim=1).reshape(b, t, inner_dim)
        y = module.norm(y) * F.silu(z)
        return module.out_proj(y)

    return run


@operator(
    "mamba3",
    param_roles={
        "A_log": "operator_state",
        "dt_bias": "operator_state",
        "lambda_bias": "operator_state",
        "theta_bias": "operator_state",
        "D": "residual_gate",
        "mimo_out": "projection_weight",
    },
    summary="Mamba-3 SSM with exponential-trapezoidal discretization, 2x2 rotational state, and rank-R MIMO updates.",
    shape="x[B, T, D] -> out[B, T, D]",
    relation=_relation,
    validate=_validate,
    args={
        "d_model": Arg(int, inferable=True, dim="D", min=1, help="Model feature dimension D."),
        "d_state": Arg(
            int,
            16,
            min=1,
            positional=False,
            help="State space dimension N per head (must be even when rotary_state=True).",
        ),
        "expand": Arg(
            int,
            2,
            min=1,
            positional=False,
            help="Inner dimension expansion factor when head_dim=0.",
        ),
        "heads": Arg(int, 4, min=1, positional=False, help="Number of SSM heads H."),
        "head_dim": Arg(
            int,
            0,
            min=0,
            positional=False,
            help="Head dimension P; 0 defaults to (expand * d_model) // heads.",
        ),
        "mimo_rank": Arg(
            int,
            1,
            min=1,
            positional=False,
            help="Rank-R MIMO expansion factor (R=1 is SISO; R>1 updates the same P x N state with rank-R products).",
        ),
        "rotary_state": Arg(
            bool,
            True,
            positional=False,
            help="Use block-diagonal 2x2 rotational (complex) state transitions via absorbed cumulative phase.",
        ),
        "chunk_size": Arg(
            int,
            64,
            min=1,
            positional=False,
            help="Chunk size for parallel semi-separable evaluation.",
        ),
        "bias": Arg(bool, False, positional=False, help="Whether linear projections have bias."),
        "eps": Arg(
            float,
            1e-5,
            min=0,
            exclusive_min=True,
            positional=False,
            help="Epsilon for output RMSNorm.",
        ),
    },
    examples=[
        Example(
            "mamba3(d_model=32, d_state=16, heads=4, mimo_rank=1, rotary_state=True, chunk_size=16)",
            ("B", 16, 32),
            ("B", 16, 32),
            "Mamba-3 SISO rotational exponential-trapezoidal SSM block.",
        ),
        Example(
            "mamba3(d_state=16, heads=4, mimo_rank=2, rotary_state=True, chunk_size=8)",
            ("B", 16, 32),
            ("B", 16, 32),
            "Mamba-3 rank-2 MIMO rotational SSM with inferred d_model and head_dim.",
        ),
        Example(
            "mamba3(d_state=8, heads=4, head_dim=8, mimo_rank=2, rotary_state=False, chunk_size=8)",
            ("B", 12, 32),
            ("B", 12, 32),
            "Mamba-3 real-valued (non-rotational) MIMO SSM with explicit head_dim.",
        ),
    ],
    reference=_reference,
    category="sequence",
)
class Mamba3(nn.Module):
    """Mamba-3 state-space layer (arXiv:2603.15569).

    Combines three architectural advances over Mamba-2 in pure real arithmetic:

    1. **Exponential-trapezoidal discretization** with data-dependent blending
       ``lambda_t = sigmoid(...)`` in ``(0, 1)``, replacing an external short
       depthwise convolution:

       ``h_t = alpha_t * R(phi_t) h_{t-1} + beta_t * R(phi_t) (X_{t-1} B_{t-1}^T) + gamma_t * (X_t B_t^T)``

       with ``alpha_t = exp(dt_t * A)``, ``beta_t = (1 - lambda_t) * dt_t * alpha_t``,
       and ``gamma_t = lambda_t * dt_t``.
    2. **2x2 rotational complex state transitions ("RoPE trick")** when
       ``rotary_state=True``: data-dependent angle increments ``phi_t = dt_t * theta_t``
       are absorbed into ``B_t`` and ``C_t`` via cumulative phase ``Phi_t = sum_{tau<=t} phi_tau``
       so the chunked parallel SSD scan remains purely scalar real decay while
       matching the explicit step-by-step 2x2 rotational recurrence identically.
    3. **Rank-R MIMO updates** (``mimo_rank >= 1``) projecting ``X_t[P, R]``,
       ``B_t[N, R]``, ``C_t[N, R]`` to update the same constant-size ``[P, N]``
       recurrent state and combine rank outputs back to ``P`` before RMSNorm +
       SiLU gating and ``out_proj``.

    Supports O(1) incremental decoding via ``InferenceCache`` retaining
    ``recurrent [B, H, P, N]``, ``bx_prev [B, H, P, N]``, and (when
    ``rotary_state=True``) ``theta_acc [B, H, N // 2]`` in fp32/fp64.
    """

    def __init__(
        self,
        d_model=0,
        d_state=16,
        expand=2,
        heads=4,
        head_dim=0,
        mimo_rank=1,
        rotary_state=True,
        chunk_size=64,
        bias=False,
        eps=1e-5,
        *,
        D=0,
    ):
        super().__init__()
        actual_d_model = int(d_model) if d_model > 0 else int(D)
        self.d_model = actual_d_model
        self.d_state = int(d_state)
        self.expand = int(expand)
        self.heads = int(heads)
        self.mimo_rank = int(mimo_rank)
        self.rotary_state = bool(rotary_state)
        self.chunk_size = int(chunk_size)
        self.bias = bool(bias)
        self.eps = float(eps)

        if self.rotary_state and self.d_state % 2 != 0:
            raise HNDLError(
                "E_CONSTRAINT",
                f"mamba3 rotary_state=True requires even d_state, got {self.d_state}",
            )
        if int(head_dim) == 0:
            inner_dim = self.expand * self.d_model
            if inner_dim % self.heads != 0:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"mamba3 heads={self.heads} must divide expand * d_model "
                    f"({self.expand} * {self.d_model} = {inner_dim}) when head_dim=0",
                )
            self.head_dim = inner_dim // self.heads
        else:
            self.head_dim = int(head_dim)
        self.inner_dim = self.heads * self.head_dim

        x_dim = self.inner_dim * self.mimo_rank
        bc_dim = self.heads * self.d_state * self.mimo_rank
        theta_dim = self.heads * (self.d_state // 2) if self.rotary_state else 0
        in_proj_dim = self.inner_dim + x_dim + 2 * bc_dim + 2 * self.heads + theta_dim
        self.in_proj = nn.Linear(self.d_model, in_proj_dim, bias=self.bias)

        self.A_log = nn.Parameter(torch.empty(self.heads))
        nn.init.uniform_(self.A_log, 0.0, 2.0)

        self.dt_bias = nn.Parameter(torch.zeros(self.heads))
        self.lambda_bias = nn.Parameter(torch.zeros(self.heads))

        if self.rotary_state:
            half = self.d_state // 2
            freqs = torch.exp(
                torch.arange(half, dtype=torch.float32) * (-math.log(10000.0) / max(1, half))
            )
            self.theta_bias = nn.Parameter(freqs.unsqueeze(0).expand(self.heads, half).clone())
        else:
            self.register_parameter("theta_bias", None)

        self.D = nn.Parameter(torch.ones(self.heads))
        if self.mimo_rank > 1:
            self.mimo_out = nn.Parameter(
                torch.full((self.heads, self.head_dim, self.mimo_rank), 1.0 / self.mimo_rank)
            )
        else:
            self.register_parameter("mimo_out", None)

        self.norm = nn.RMSNorm(self.inner_dim, eps=self.eps)
        self.out_proj = nn.Linear(self.inner_dim, self.d_model, bias=self.bias)

    _supports_inference_cache = True

    def configure_scan_backend(self, backend="auto"):
        """Select scan execution backend: ``'auto'``, ``'triton'``, or ``'reference'``."""
        if backend not in ("auto", "triton", "reference"):
            raise ValueError(f"scan backend must be 'auto', 'triton', or 'reference', got {backend!r}")
        self._hndl_scan_backend = backend
        return self

    def forward(self, x, *, cache=None, node_id=None):
        state = cache._node(self, node_id, x, "mamba3") if cache is not None else None
        b, t, _ = x.shape
        if t == 0 or b == 0:
            return x * 0.0

        heads = self.heads
        head_dim = self.head_dim
        d_state = self.d_state
        rank = self.mimo_rank
        inner_dim = self.inner_dim
        x_dim = inner_dim * rank
        bc_dim = heads * d_state * rank

        proj = self.in_proj(x)
        offset = 0
        z = proj[..., offset : offset + inner_dim]
        offset += inner_dim
        x_h = proj[..., offset : offset + x_dim].view(b, t, heads, head_dim, rank)
        offset += x_dim
        b_h = proj[..., offset : offset + bc_dim].view(b, t, heads, d_state, rank)
        offset += bc_dim
        c_h = proj[..., offset : offset + bc_dim].view(b, t, heads, d_state, rank)
        offset += bc_dim
        dt_raw = proj[..., offset : offset + heads]
        offset += heads
        lam_raw = proj[..., offset : offset + heads]
        offset += heads
        theta_raw = (
            proj[..., offset : offset + heads * (d_state // 2)].view(b, t, heads, d_state // 2)
            if self.rotary_state
            else None
        )

        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        dt = F.softplus(dt_raw.to(calc_dtype) + self.dt_bias.to(calc_dtype))
        a_scaled = -torch.exp(self.A_log.to(calc_dtype))
        log_a = dt * a_scaled
        lam = torch.sigmoid(lam_raw.to(calc_dtype) + self.lambda_bias.to(calc_dtype))
        b_prev_scale = (1.0 - lam) * dt
        gamma = lam * dt

        dphi_triton = None
        if self.rotary_state:
            theta = theta_raw.to(calc_dtype) + self.theta_bias.to(calc_dtype)
            dphi_triton = dt.unsqueeze(-1) * theta

        d_calc = self.D.to(calc_dtype)
        mimo_out_calc = self.mimo_out.to(calc_dtype) if self.mimo_out is not None else None

        y_triton = try_mamba3_scan(
            self,
            x_h,
            b_h,
            c_h,
            log_a,
            gamma,
            b_prev_scale,
            dphi_triton,
            d_calc,
            mimo_out_calc,
            has_cache=state is not None,
        )
        if y_triton is not None:
            y = self.norm(y_triton.reshape(b, t, inner_dim)) * F.silu(z)
            return self.out_proj(y)

        x_calc = x_h.to(calc_dtype)
        b_calc = b_h.to(calc_dtype)
        c_calc = c_h.to(calc_dtype)

        if self.rotary_state:
            dphi = dphi_triton
            phi_init = state.tensors.get("theta_acc") if state is not None else None
            if phi_init is None:
                phi_init = torch.zeros(b, heads, d_state // 2, device=x.device, dtype=calc_dtype)
                if state is not None:
                    state.tensors["theta_acc"] = phi_init
            phi = phi_init.unsqueeze(1) + torch.cumsum(dphi, dim=1)
            cos_phi = torch.cos(phi)
            sin_phi = torch.sin(phi)
            b_rot = _apply_rotary_2x2(b_calc, cos_phi, sin_phi, inverse=True)
            c_rot = _apply_rotary_2x2(c_calc, cos_phi, sin_phi, inverse=True)
        else:
            phi = None
            b_rot = b_calc
            c_rot = c_calc

        h_prev = state.tensors.get("recurrent") if state is not None else None
        if h_prev is None:
            h_prev = torch.zeros(b, heads, head_dim, d_state, device=x.device, dtype=calc_dtype)
            if state is not None:
                state.tensors["recurrent"] = h_prev

        bx_prev = state.tensors.get("bx_prev") if state is not None else None
        if bx_prev is None:
            bx_prev = torch.zeros(b, heads, head_dim, d_state, device=x.device, dtype=calc_dtype)
            if state is not None:
                state.tensors["bx_prev"] = bx_prev

        # Effective initial state folds beta_0 * U_{-1} = alpha_0 * (b_prev_0 * U_{-1})
        h_curr = h_prev + b_prev_scale[:, 0, :, None, None] * bx_prev
        bx_last = None

        if t == 1:
            x0 = x_calc[:, 0]
            b0 = b_rot[:, 0]
            c0 = c_rot[:, 0]
            u0 = torch.matmul(x0, b0.transpose(-1, -2))
            decay0 = torch.exp(log_a[:, 0])
            h_curr = h_curr * decay0[:, :, None, None] + gamma[:, 0, :, None, None] * u0
            y_r = torch.matmul(h_curr, c0) + x0 * d_calc[None, :, None, None]
            if mimo_out_calc is not None:
                y0 = (y_r * mimo_out_calc[None]).sum(dim=-1)
            else:
                y0 = y_r.squeeze(-1)
            y = y0.to(x.dtype).reshape(b, 1, inner_dim)
            bx_last = u0
        else:
            b_prev_next = torch.cat(
                (b_prev_scale[:, 1:], torch.zeros(b, 1, heads, device=x.device, dtype=calc_dtype)),
                dim=1,
            )
            w_off = gamma + b_prev_next

            chunk_size = self.chunk_size
            n_full = t // chunk_size
            full_len = n_full * chunk_size
            y_parts = []

            if n_full > 0:
                cr = chunk_size * rank
                x_c = x_calc[:, :full_len].view(b, n_full, chunk_size, heads, head_dim, rank)
                b_c = b_rot[:, :full_len].view(b, n_full, chunk_size, heads, d_state, rank).permute(0, 3, 1, 2, 4, 5)
                c_c = c_rot[:, :full_len].view(b, n_full, chunk_size, heads, d_state, rank).permute(0, 3, 1, 2, 4, 5)

                x_flat = x_c.permute(0, 3, 1, 2, 5, 4).reshape(b, heads, n_full, cr, head_dim)
                b_flat = b_c.permute(0, 1, 2, 3, 5, 4).reshape(b, heads, n_full, cr, d_state)
                c_flat = c_c.permute(0, 1, 2, 3, 5, 4).reshape(b, heads, n_full, cr, d_state)

                log_a_c = log_a[:, :full_len].view(b, n_full, chunk_size, heads).permute(0, 3, 1, 2)
                gamma_c = gamma[:, :full_len].view(b, n_full, chunk_size, heads).permute(0, 3, 1, 2)
                w_off_c = w_off[:, :full_len].view(b, n_full, chunk_size, heads).permute(0, 3, 1, 2)

                cumsum_log_a = torch.cumsum(log_a_c, dim=-1)
                decay = torch.exp(cumsum_log_a)

                strict_mask = torch.tril(
                    torch.ones(chunk_size, chunk_size, device=x.device, dtype=torch.bool),
                    diagonal=-1,
                )
                eye_mask = torch.eye(chunk_size, device=x.device, dtype=torch.bool)
                log_decay_diff = (cumsum_log_a.unsqueeze(-1) - cumsum_log_a.unsqueeze(-2)).clamp(max=0.0)
                m_trapez = (
                    torch.exp(log_decay_diff) * strict_mask * w_off_c.unsqueeze(-2)
                    + gamma_c.unsqueeze(-2) * eye_mask
                )

                gram = torch.matmul(c_flat, b_flat.transpose(-1, -2)).view(
                    b, heads, n_full, chunk_size, rank, chunk_size, rank
                )
                gram_masked = (gram * m_trapez.unsqueeze(-2).unsqueeze(-1)).reshape(b, heads, n_full, cr, cr)
                y_intra_flat = torch.matmul(gram_masked, x_flat)

                last_log_a = cumsum_log_a[..., -1:]
                lambda_j = torch.exp((last_log_a - cumsum_log_a).clamp(max=0.0)) * w_off_c
                b_state_flat = (
                    (b_c * lambda_j.unsqueeze(-1).unsqueeze(-1))
                    .permute(0, 1, 2, 3, 5, 4)
                    .reshape(b, heads, n_full, cr, d_state)
                )
                s_chunks = torch.matmul(x_flat.transpose(-1, -2), b_state_flat)
                chunk_decay_log = last_log_a.squeeze(-1)

                c_scaled_flat = (
                    (c_c * decay.unsqueeze(-1).unsqueeze(-1))
                    .permute(0, 1, 2, 3, 5, 4)
                    .reshape(b, heads, n_full, cr, d_state)
                )
                if n_full == 1:
                    y_inter_flat = torch.matmul(c_scaled_flat, h_curr.unsqueeze(2).transpose(-1, -2))
                    h_curr = h_curr * torch.exp(chunk_decay_log[:, :, 0, None, None]) + s_chunks[:, :, 0]
                else:
                    states_in = torch.cat((h_curr.unsqueeze(2), s_chunks), dim=2)
                    zeros = torch.zeros(b, heads, 1, device=x.device, dtype=calc_dtype)
                    cum_d = torch.cumsum(torch.cat((zeros, chunk_decay_log), dim=-1), dim=-1)
                    d_diff = (cum_d.unsqueeze(-1) - cum_d.unsqueeze(-2)).clamp(max=0.0)
                    w_mask = torch.tril(torch.ones(n_full + 1, n_full + 1, device=x.device, dtype=torch.bool))
                    w_inter = torch.exp(d_diff) * w_mask
                    h_all = torch.matmul(
                        w_inter,
                        states_in.reshape(b, heads, n_full + 1, head_dim * d_state),
                    ).view(b, heads, n_full + 1, head_dim, d_state)
                    h_before = h_all[:, :, :-1]
                    h_curr = h_all[:, :, -1]
                    y_inter_flat = torch.matmul(c_scaled_flat, h_before.transpose(-1, -2))

                y_r = (
                    (y_intra_flat + y_inter_flat)
                    .view(b, heads, n_full, chunk_size, rank, head_dim)
                    .permute(0, 2, 3, 1, 5, 4)
                )
                y_r = y_r + x_c * d_calc[None, None, None, :, None, None]
                if mimo_out_calc is not None:
                    y_full = (y_r * mimo_out_calc[None, None, None]).sum(dim=-1)
                else:
                    y_full = y_r.squeeze(-1)
                y_parts.append(y_full.reshape(b, full_len, inner_dim).to(x.dtype))

            if full_len < t:
                rem_len = t - full_len
                if rem_len == 1:
                    x0 = x_calc[:, full_len]
                    b0 = b_rot[:, full_len]
                    c0 = c_rot[:, full_len]
                    u0 = torch.matmul(x0, b0.transpose(-1, -2))
                    h_curr = h_curr * torch.exp(log_a[:, full_len, :, None, None]) + gamma[:, full_len, :, None, None] * u0
                    y_r = torch.matmul(h_curr, c0) + x0 * d_calc[None, :, None, None]
                    if mimo_out_calc is not None:
                        y0 = (y_r * mimo_out_calc[None]).sum(dim=-1)
                    else:
                        y0 = y_r.squeeze(-1)
                    y_parts.append(y0.to(x.dtype).reshape(b, 1, inner_dim))
                    bx_last = u0
                else:
                    rr = rem_len * rank
                    x_rem = x_calc[:, full_len:]
                    b_rem = b_rot[:, full_len:].permute(0, 2, 1, 3, 4)
                    c_rem = c_rot[:, full_len:].permute(0, 2, 1, 3, 4)

                    x_flat = x_rem.permute(0, 2, 1, 4, 3).reshape(b, heads, rr, head_dim)
                    b_flat = b_rem.permute(0, 1, 2, 4, 3).reshape(b, heads, rr, d_state)
                    c_flat = c_rem.permute(0, 1, 2, 4, 3).reshape(b, heads, rr, d_state)

                    log_a_rem = log_a[:, full_len:].permute(0, 2, 1)
                    gamma_rem = gamma[:, full_len:].permute(0, 2, 1)
                    w_off_rem = w_off[:, full_len:].permute(0, 2, 1)

                    cumsum_log_a = torch.cumsum(log_a_rem, dim=-1)
                    decay = torch.exp(cumsum_log_a)

                    strict_mask = torch.tril(
                        torch.ones(rem_len, rem_len, device=x.device, dtype=torch.bool),
                        diagonal=-1,
                    )
                    eye_mask = torch.eye(rem_len, device=x.device, dtype=torch.bool)
                    log_decay_diff = (cumsum_log_a.unsqueeze(-1) - cumsum_log_a.unsqueeze(-2)).clamp(max=0.0)
                    m_trapez = (
                        torch.exp(log_decay_diff) * strict_mask * w_off_rem.unsqueeze(-2)
                        + gamma_rem.unsqueeze(-2) * eye_mask
                    )

                    gram = torch.matmul(c_flat, b_flat.transpose(-1, -2)).view(
                        b, heads, rem_len, rank, rem_len, rank
                    )
                    gram_masked = (gram * m_trapez.unsqueeze(-2).unsqueeze(-1)).reshape(b, heads, rr, rr)
                    y_intra_flat = torch.matmul(gram_masked, x_flat)

                    c_scaled_flat = (
                        (c_rem * decay.unsqueeze(-1).unsqueeze(-1))
                        .permute(0, 1, 2, 4, 3)
                        .reshape(b, heads, rr, d_state)
                    )
                    y_inter_flat = torch.matmul(c_scaled_flat, h_curr.transpose(-1, -2))

                    y_r = (
                        (y_intra_flat + y_inter_flat)
                        .view(b, heads, rem_len, rank, head_dim)
                        .permute(0, 2, 1, 4, 3)
                    )
                    y_r = y_r + x_rem * d_calc[None, None, :, None, None]
                    if mimo_out_calc is not None:
                        y_rem = (y_r * mimo_out_calc[None, None]).sum(dim=-1)
                    else:
                        y_rem = y_r.squeeze(-1)
                    y_parts.append(y_rem.reshape(b, rem_len, inner_dim).to(x.dtype))

                    last_log_a = cumsum_log_a[..., -1:]
                    lambda_j = torch.exp((last_log_a - cumsum_log_a).clamp(max=0.0)) * w_off_rem
                    b_state_flat = (
                        (b_rem * lambda_j.unsqueeze(-1).unsqueeze(-1))
                        .permute(0, 1, 2, 4, 3)
                        .reshape(b, heads, rr, d_state)
                    )
                    s_chunk = torch.matmul(x_flat.transpose(-1, -2), b_state_flat)
                    h_curr = h_curr * torch.exp(last_log_a.unsqueeze(-1)) + s_chunk

            y = y_parts[0] if len(y_parts) == 1 else torch.cat(y_parts, dim=1)

        y = self.norm(y) * F.silu(z)
        out = self.out_proj(y)

        if state is not None:
            if bx_last is None:
                bx_last = torch.matmul(x_calc[:, -1], b_rot[:, -1].transpose(-1, -2))
            state.tensors["recurrent"].copy_(h_curr)
            state.tensors["bx_prev"].copy_(bx_last)
            if self.rotary_state:
                state.tensors["theta_acc"].copy_(phi[:, -1])
            state.position += t
        return out

    def extra_repr(self):
        return (
            f"d_model={self.d_model}, d_state={self.d_state}, heads={self.heads}, "
            f"head_dim={self.head_dim}, mimo_rank={self.mimo_rank}, "
            f"rotary_state={self.rotary_state}, chunk_size={self.chunk_size}, expand={self.expand}"
        )
