"""State Space Duality (SSD / Mamba-2) operator."""

import torch
from torch import nn
from torch.nn import functional as F

from ..inference import _causal_conv
from ..kernels import try_mamba2_scan
from ..kernels._dispatch import dispatch_kernel, has_kernel_dispatch
from ._packing import _global_call_hooks, _has_call_hooks
from ..operator import Arg, Example, operator


def _plain_conv1d(module):
    return (
        type(module) is nn.Conv1d
        and "forward" not in module.__dict__
        and not _has_call_hooks(module)
        and not _global_call_hooks()
    )


def _relation(s):
    s.rank("x", 3)
    s.rank("out", 3)
    d_model = s.args.get("d_model", 0)
    expand = s.args.get("expand", 2)
    heads = s.args.get("heads", 8)
    head_dim = s.args.get("head_dim", 64)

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
            s.error("E_CONSTRAINT", f"mamba2 d_model={d_model} does not match tensor width {shape[2]}")

    if d_model > 0:
        inner_dim = expand * d_model
        if heads * head_dim != inner_dim:
            s.error(
                "E_CONSTRAINT",
                f"mamba2 heads * head_dim ({heads} * {head_dim} = {heads * head_dim}) "
                f"must equal inner_dim (expand * d_model = {expand} * {d_model} = {inner_dim})",
            )


def _reference(module):
    def run(x):
        b, t, d = x.shape
        inner_dim = module.heads * module.head_dim
        bc_dim = module.heads * module.d_state

        if t == 0 or b == 0:
            return torch.empty(b, t, module.d_model, device=x.device, dtype=x.dtype)

        # Input projection
        zxbcdt = module.in_proj(x)
        z = zxbcdt[..., :inner_dim]
        x_ssm = zxbcdt[..., inner_dim : 2 * inner_dim]
        b_proj = zxbcdt[..., 2 * inner_dim : 2 * inner_dim + bc_dim]
        c_proj = zxbcdt[
            ...,
            2 * inner_dim + bc_dim : 2 * inner_dim + 2 * bc_dim,
        ]
        dt_raw = zxbcdt[..., -module.heads :]

        # 1D causal depthwise conv jointly on [x_ssm, B, C]
        if module.d_conv > 0 and module.conv1d is not None:
            conv_in = torch.cat([x_ssm, b_proj, c_proj], dim=-1).transpose(1, 2)
            conv_out = F.silu(module.conv1d(conv_in)[..., :t]).transpose(1, 2)
            x_conv = conv_out[..., :inner_dim]
            b_conv = conv_out[..., inner_dim : inner_dim + bc_dim]
            c_conv = conv_out[..., inner_dim + bc_dim : inner_dim + 2 * bc_dim]
        else:
            x_conv, b_conv, c_conv = x_ssm, b_proj, c_proj

        # Reshape to heads
        x_h = x_conv.view(b, t, module.heads, module.head_dim)
        b_h = b_conv.view(b, t, module.heads, module.d_state)
        c_h = c_conv.view(b, t, module.heads, module.d_state)

        # SSD Recurrence Oracle (Independent step-by-step sequential reference)
        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        dt = F.softplus(dt_raw.to(calc_dtype) + module.dt_bias.to(calc_dtype))
        a_scaled = -torch.exp(module.A_log.to(calc_dtype))
        a_bar_calc = torch.exp(dt * a_scaled)  # [B, T, H]

        x_h_calc = x_h.to(calc_dtype)
        b_h_calc = b_h.to(calc_dtype)
        c_h_calc = c_h.to(calc_dtype)
        D_calc = module.D.to(calc_dtype) if module.D is not None else None

        state = torch.zeros(
            b, module.heads, module.head_dim, module.d_state, device=x.device, dtype=calc_dtype
        )
        y_list = []
        for i in range(t):
            xt = x_h_calc[:, i]  # [B, H, P]
            bt = b_h_calc[:, i]  # [B, H, N]
            ct = c_h_calc[:, i]  # [B, H, N]
            decay = a_bar_calc[:, i, :, None, None]  # [B, H, 1, 1]
            state = state * decay + xt[..., :, None] * bt[..., None, :]
            yt = (state * ct[..., None, :]).sum(dim=-1)  # [B, H, P]
            if D_calc is not None:
                yt = yt + xt * D_calc[None, :, None]
            y_list.append(yt.to(x.dtype))

        y = torch.stack(y_list, dim=1).view(b, t, inner_dim)
        y = module.norm(y) * F.silu(z)
        out = module.out_proj(y)
        return out

    return run


@operator(
    "mamba2",
    identity="ssd",
    param_roles={"A_log": "operator_state", "dt_bias": "operator_state", "D": "residual_gate"},
    summary="State Space Duality (SSD) block from Mamba-2.",
    shape="x[B, T, D] -> out[B, T, D]",
    relation=_relation,
    args={
        "d_model": Arg(int, inferable=True, dim="D", min=1, help="Model feature dimension D."),
        "d_state": Arg(int, 64, min=1, positional=False, help="State space dimension N per head."),
        "d_conv": Arg(int, 4, min=1, positional=False, help="1D depthwise convolution width."),
        "expand": Arg(int, 2, min=1, positional=False, help="Inner dimension expansion factor."),
        "heads": Arg(int, 8, min=1, positional=False, help="Number of heads."),
        "head_dim": Arg(int, 64, min=1, positional=False, help="Head dimension."),
        "chunk_size": Arg(int, 64, min=1, positional=False, help="Chunk size for semi-separable recurrence."),
        "bias": Arg(bool, False, positional=False, help="Whether linear projections have bias."),
        "conv_bias": Arg(bool, True, positional=False, help="Whether depthwise conv1d has bias."),
    },
    examples=[
        Example(
            "mamba2(d_model=32, d_state=16, heads=4, head_dim=16)",
            ("B", 8, 32),
            ("B", 8, 32),
            "Mamba-2 SSD sequence transformation block.",
        ),
    ],
    reference=_reference,
    category="sequence",
)
class Mamba2(nn.Module):
    """Mamba-2 State Space Duality (SSD) layer."""

    def __init__(
        self,
        d_model=0,
        d_state=64,
        d_conv=4,
        expand=2,
        heads=8,
        head_dim=64,
        chunk_size=64,
        bias=False,
        conv_bias=True,
        *,
        D=0,
    ):
        super().__init__()
        actual_d_model = int(d_model) if d_model > 0 else int(D)
        self.d_model = actual_d_model
        self.d_state = int(d_state)
        self.d_conv = int(d_conv)
        self.expand = int(expand)
        self.heads = int(heads)
        self.head_dim = int(head_dim)
        self.chunk_size = int(chunk_size)
        self.inner_dim = self.heads * self.head_dim
        self.bias = bool(bias)

        bc_dim = self.heads * self.d_state
        in_proj_dim = 2 * self.inner_dim + 2 * bc_dim + self.heads
        self.in_proj = nn.Linear(self.d_model, in_proj_dim, bias=self.bias)

        conv_dim = self.inner_dim + 2 * bc_dim
        if self.d_conv > 0:
            self.conv1d = nn.Conv1d(
                conv_dim,
                conv_dim,
                kernel_size=self.d_conv,
                groups=conv_dim,
                padding=self.d_conv - 1,
                bias=bool(conv_bias),
            )
        else:
            self.conv1d = None

        self.A_log = nn.Parameter(torch.empty(self.heads))
        nn.init.uniform_(self.A_log, 0.0, 3.0)

        self.dt_bias = nn.Parameter(torch.empty(self.heads))
        nn.init.constant_(self.dt_bias, 0.0)

        self.D = nn.Parameter(torch.ones(self.heads))
        self.norm = nn.RMSNorm(self.inner_dim, eps=1e-5)
        self.out_proj = nn.Linear(self.inner_dim, self.d_model, bias=self.bias)

    _supports_inference_cache = True

    def configure_scan_backend(self, backend="auto"):
        """Select scan execution backend: ``'auto'``, ``'triton'``, or ``'reference'``."""
        if backend not in ("auto", "triton", "reference"):
            raise ValueError(f"scan backend must be 'auto', 'triton', or 'reference', got {backend!r}")
        self._hndl_scan_backend = backend
        return self

    def forward(self, x, *, cache=None, node_id=None):
        state = cache._node(self, node_id, x, "mamba2") if cache is not None else None
        b, t, d = x.shape
        inner_dim = self.inner_dim
        bc_dim = self.heads * self.d_state

        if t == 0 or b == 0:
            return torch.empty(b, t, self.d_model, device=x.device, dtype=x.dtype)

        zxbcdt = self.in_proj(x)
        z = zxbcdt[..., :inner_dim]
        dt_raw = zxbcdt[..., -self.heads :]

        if self.d_conv > 0 and self.conv1d is not None:
            conv_in = zxbcdt[..., inner_dim : 2 * inner_dim + 2 * bc_dim].transpose(1, 2)
            if state is None:
                convolved = self.conv1d(conv_in)[..., :t]
            elif _plain_conv1d(self.conv1d):
                convolved = _causal_conv(
                    state, "conv", conv_in, self.conv1d.weight, self.conv1d.bias, self.conv1d.groups
                )
            else:
                history_len = self.conv1d.kernel_size[0] - 1
                if history_len == 0:
                    convolved = self.conv1d(conv_in)[..., :t]
                else:
                    history = state.tensors.get("conv")
                    if history is None:
                        history = torch.zeros(
                            *conv_in.shape[:-1], history_len, device=conv_in.device, dtype=conv_in.dtype
                        )
                        state.tensors["conv"] = history
                    window = torch.cat((history, conv_in), dim=-1)
                    convolved = self.conv1d(window)[..., history_len : history_len + t]
                    history.copy_(window[..., -history_len:])
            conv_out = F.silu(convolved).transpose(1, 2)
            x_conv = conv_out[..., :inner_dim]
            b_conv = conv_out[..., inner_dim : inner_dim + bc_dim]
            c_conv = conv_out[..., inner_dim + bc_dim : inner_dim + 2 * bc_dim]
        else:
            x_conv = zxbcdt[..., inner_dim : 2 * inner_dim]
            b_conv = zxbcdt[..., 2 * inner_dim : 2 * inner_dim + bc_dim]
            c_conv = zxbcdt[..., 2 * inner_dim + bc_dim : 2 * inner_dim + 2 * bc_dim]

        x_h = x_conv.view(b, t, self.heads, self.head_dim)
        b_h = b_conv.view(b, t, self.heads, self.d_state)
        c_h = c_conv.view(b, t, self.heads, self.d_state)

        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        dt = F.softplus(dt_raw.to(calc_dtype) + self.dt_bias.to(calc_dtype))
        a_scaled = -torch.exp(self.A_log.to(calc_dtype))
        log_a = dt * a_scaled

        H_prev = state.tensors.get("recurrent") if state is not None else None
        if H_prev is None:
            H_prev = torch.zeros(
                b, self.heads, self.head_dim, self.d_state, device=x.device, dtype=calc_dtype
            )
            if state is not None:
                state.tensors["recurrent"] = H_prev
        D_calc = self.D.to(calc_dtype) if self.D is not None else None

        dispatched = False
        if has_kernel_dispatch("mamba2", self):
            dispatched, y = dispatch_kernel(
                "mamba2",
                self,
                tensors=(x_h, b_h, c_h, log_a, D_calc),
                kwargs={
                    "chunk_size": self.chunk_size,
                    "cache": cache,
                    "calc_dtype": calc_dtype,
                    "out_dtype": x.dtype,
                },
            )
        if dispatched:
            pass
        else:
            y_triton = try_mamba2_scan(self, x_h, b_h, c_h, log_a, D_calc, has_cache=state is not None)
            if y_triton is not None:
                y = y_triton.reshape(b, t, inner_dim)
                dispatched = True
        if dispatched:
            pass
        elif t == 1:
            x0 = x_h[:, 0].to(calc_dtype)
            b0 = b_h[:, 0].to(calc_dtype)
            c0 = c_h[:, 0].to(calc_dtype)
            decay0 = torch.exp(log_a[:, 0])
            H_prev = H_prev * decay0[:, :, None, None] + x0.unsqueeze(-1) * b0.unsqueeze(-2)
            y0 = torch.matmul(H_prev, c0.unsqueeze(-1)).squeeze(-1)
            if D_calc is not None:
                y0 = y0 + x0 * D_calc[None, :, None]
            y = y0.to(x.dtype).reshape(b, 1, inner_dim)
        else:
            chunk_size = self.chunk_size
            N_full = t // chunk_size
            full_len = N_full * chunk_size
            y_parts = []

            if N_full > 0:
                X = (
                    x_h[:, :full_len]
                    .view(b, N_full, chunk_size, self.heads, self.head_dim)
                    .permute(0, 3, 1, 2, 4)
                    .to(calc_dtype)
                )
                B_mat = (
                    b_h[:, :full_len]
                    .view(b, N_full, chunk_size, self.heads, self.d_state)
                    .permute(0, 3, 1, 2, 4)
                    .to(calc_dtype)
                )
                C_mat = (
                    c_h[:, :full_len]
                    .view(b, N_full, chunk_size, self.heads, self.d_state)
                    .permute(0, 3, 1, 2, 4)
                    .to(calc_dtype)
                )
                log_a_full = (
                    log_a[:, :full_len]
                    .view(b, N_full, chunk_size, self.heads)
                    .permute(0, 3, 1, 2)
                )

                cumsum_log_a = torch.cumsum(log_a_full, dim=-1)
                decay = torch.exp(cumsum_log_a)

                mask = torch.tril(torch.ones(chunk_size, chunk_size, device=x.device, dtype=torch.bool))
                log_decay_diff = cumsum_log_a.unsqueeze(-1) - cumsum_log_a.unsqueeze(-2)
                decay_matrix = torch.exp(log_decay_diff.clamp(max=0.0)) * mask

                S = torch.matmul(C_mat, B_mat.transpose(-1, -2))
                y_intra = torch.matmul(S * decay_matrix, X)

                C_tilde = C_mat * decay.unsqueeze(-1)
                last_log_a = cumsum_log_a[..., -1:]
                lambda_j = torch.exp((last_log_a - cumsum_log_a).clamp(max=0.0))
                B_tilde = B_mat * lambda_j.unsqueeze(-1)
                S_chunks = torch.matmul(X.transpose(-1, -2), B_tilde)
                chunk_decay_log = last_log_a.squeeze(-1)

                if N_full == 1:
                    y_inter = torch.matmul(C_tilde, H_prev.unsqueeze(2).transpose(-1, -2))
                    H_prev = H_prev * torch.exp(chunk_decay_log[:, :, 0, None, None]) + S_chunks[:, :, 0]
                else:
                    states_in = torch.cat((H_prev.unsqueeze(2), S_chunks), dim=2)
                    zeros = torch.zeros(b, self.heads, 1, device=x.device, dtype=calc_dtype)
                    cum_d = torch.cumsum(torch.cat((zeros, chunk_decay_log), dim=-1), dim=-1)
                    d_diff = (cum_d.unsqueeze(-1) - cum_d.unsqueeze(-2)).clamp(max=0.0)
                    w_mask = torch.tril(torch.ones(N_full + 1, N_full + 1, device=x.device, dtype=torch.bool))
                    W = torch.exp(d_diff) * w_mask
                    H_all = torch.matmul(
                        W, states_in.reshape(b, self.heads, N_full + 1, self.head_dim * self.d_state)
                    ).view(b, self.heads, N_full + 1, self.head_dim, self.d_state)
                    H_before = H_all[:, :, :-1]
                    H_prev = H_all[:, :, -1]
                    y_inter = torch.matmul(C_tilde, H_before.transpose(-1, -2))

                y_full = y_intra + y_inter
                if D_calc is not None:
                    y_full = y_full + X * D_calc[None, :, None, None, None]
                y_parts.append(y_full.permute(0, 2, 3, 1, 4).reshape(b, full_len, inner_dim).to(x.dtype))

            if full_len < t:
                rem_len = t - full_len
                if rem_len == 1:
                    x0 = x_h[:, full_len].to(calc_dtype)
                    b0 = b_h[:, full_len].to(calc_dtype)
                    c0 = c_h[:, full_len].to(calc_dtype)
                    decay0 = torch.exp(log_a[:, full_len])
                    H_prev = H_prev * decay0[:, :, None, None] + x0.unsqueeze(-1) * b0.unsqueeze(-2)
                    y0 = torch.matmul(H_prev, c0.unsqueeze(-1)).squeeze(-1)
                    if D_calc is not None:
                        y0 = y0 + x0 * D_calc[None, :, None]
                    y_parts.append(y0.to(x.dtype).reshape(b, 1, inner_dim))
                else:
                    X = x_h[:, full_len:].permute(0, 2, 1, 3).to(calc_dtype)
                    B_mat = b_h[:, full_len:].permute(0, 2, 1, 3).to(calc_dtype)
                    C_mat = c_h[:, full_len:].permute(0, 2, 1, 3).to(calc_dtype)
                    log_a_rem = log_a[:, full_len:].permute(0, 2, 1)

                    cumsum_log_a = torch.cumsum(log_a_rem, dim=-1)
                    decay = torch.exp(cumsum_log_a)

                    mask = torch.tril(torch.ones(rem_len, rem_len, device=x.device, dtype=torch.bool))
                    log_decay_diff = cumsum_log_a.unsqueeze(-1) - cumsum_log_a.unsqueeze(-2)
                    decay_matrix = torch.exp(log_decay_diff.clamp(max=0.0)) * mask

                    S = torch.matmul(C_mat, B_mat.transpose(-1, -2))
                    y_intra = torch.matmul(S * decay_matrix, X)

                    C_tilde = C_mat * decay.unsqueeze(-1)
                    y_inter = torch.matmul(C_tilde, H_prev.transpose(-1, -2))

                    y_rem = y_intra + y_inter
                    if D_calc is not None:
                        y_rem = y_rem + X * D_calc[None, :, None, None]
                    y_parts.append(y_rem.permute(0, 2, 1, 3).reshape(b, rem_len, inner_dim).to(x.dtype))

                    last_log_a = cumsum_log_a[:, :, -1:]
                    lambda_j = torch.exp((last_log_a - cumsum_log_a).clamp(max=0.0))
                    B_tilde = B_mat * lambda_j.unsqueeze(-1)
                    S_chunk = torch.matmul(X.transpose(-1, -2), B_tilde)
                    H_prev = H_prev * torch.exp(last_log_a.unsqueeze(-1)) + S_chunk

            y = y_parts[0] if len(y_parts) == 1 else torch.cat(y_parts, dim=1)
        y = self.norm(y) * F.silu(z)
        out = self.out_proj(y)
        if state is not None:
            state.tensors["recurrent"].copy_(H_prev)
            state.position += t
        return out

    def extra_repr(self):
        return (
            f"d_model={self.d_model}, d_state={self.d_state}, heads={self.heads}, "
            f"head_dim={self.head_dim}, chunk_size={self.chunk_size}, expand={self.expand}"
        )
