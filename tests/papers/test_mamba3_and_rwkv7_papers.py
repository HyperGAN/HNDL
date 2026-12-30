"""Reference-PyTorch paper parity tests for Wave 3A breakthroughs:

1. Mamba-3 (arXiv:2603.15569, Lahoti, Dao, Gu et al., Mar 2026):
   Exponential-trapezoidal discretization + 2x2 rotational (complex) state
   transitions + rank-R MIMO updates with O(1) recurrent InferenceCache.
2. RWKV-7 "Goose" (arXiv:2503.14456, Peng et al., Mar 2025):
   Pure 100% attention-free RNN composing causal token-shift mixing, cross-layer
   v_first residual gating, generalized diagonal-plus-low-rank (DPLR) state
   evolution (with decoupled L2-normalized removal/replacement keys, bounded
   per-channel decay, and vector in-context learning rate), and Squared-ReLU
   channel-mixing blocks.

Each paper is verified against a clean, standalone PyTorch reference module
with identical copied weights for:
- Exact forward output numerical parity (CPU & CUDA)
- Exact backward parameter gradient AND continuous input gradient parity (CPU & CUDA)
- Paper-specific mathematical & architectural invariants:
  * Mamba-3: absorbed cumulative-phase RoPE chunked forward == explicit step-by-step
    complex/2x2 rotational exponential-trapezoidal MIMO recurrence; strict causality.
  * RWKV-7: exact paper [value, key] DPLR recurrence S_t = S_{t-1}(diag(w_t) -
    kappa_hat^T(a_t * kappa_hat)) + v_t^T k_tilde_t; negative-eigenvalue state-flipping
    expressivity (w - a < 0); zero attention; strict causality.
- Incremental InferenceCache streaming parity across chunk boundaries (T > chunk_size)
  with exact static `profile.kv_cache_bytes == cache.allocated_bytes` match
- Prepared execution (`model.prepare()`), static export preparation
  (`model.prepare_for_export()`), and standalone PyTorch export
  (`plan.to_python_source()`) parity.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hndl import resolve
from hndl.testing import available_devices
from hndl.torch import InferenceCache, build

DEVICES = available_devices()
NETWORKS_DIR = Path(__file__).resolve().parents[2] / "examples" / "networks"


# ---------------------------------------------------------------------------
# 1. Mamba-3 (arXiv:2603.15569) Standalone PyTorch Reference
# ---------------------------------------------------------------------------


def _ref_rotate_2x2_state(h: torch.Tensor, cos_p: torch.Tensor, sin_p: torch.Tensor) -> torch.Tensor:
    """Explicit block-diagonal 2x2 rotation R(phi) applied to each row of h[B, H, P, N]."""
    h0 = h[..., 0::2]
    h1 = h[..., 1::2]
    c = cos_p.unsqueeze(-2)
    s = sin_p.unsqueeze(-2)
    r0 = h0 * c - h1 * s
    r1 = h0 * s + h1 * c
    return torch.stack((r0, r1), dim=-1).flatten(-2)


class _RefMamba3Layer(nn.Module):
    """Standalone PyTorch reference for Mamba-3 (arXiv:2603.15569) using explicit
    step-by-step 2x2 rotational exponential-trapezoidal MIMO recurrence."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        expand: int = 2,
        heads: int = 4,
        mimo_rank: int = 2,
        rotary_state: bool = True,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.heads = heads
        self.head_dim = (expand * d_model) // heads
        self.inner_dim = self.heads * self.head_dim
        self.mimo_rank = mimo_rank
        self.rotary_state = rotary_state

        x_dim = self.inner_dim * mimo_rank
        bc_dim = heads * d_state * mimo_rank
        theta_dim = heads * (d_state // 2) if rotary_state else 0
        in_proj_dim = self.inner_dim + x_dim + 2 * bc_dim + 2 * heads + theta_dim

        self.in_proj = nn.Linear(d_model, in_proj_dim, bias=False)
        self.A_log = nn.Parameter(torch.zeros(heads))
        self.dt_bias = nn.Parameter(torch.zeros(heads))
        self.lambda_bias = nn.Parameter(torch.zeros(heads))
        self.theta_bias = nn.Parameter(torch.zeros(heads, d_state // 2)) if rotary_state else None
        self.D = nn.Parameter(torch.ones(heads))
        self.mimo_out = (
            nn.Parameter(torch.full((heads, self.head_dim, mimo_rank), 1.0 / mimo_rank))
            if mimo_rank > 1
            else None
        )
        self.norm = nn.RMSNorm(self.inner_dim, eps=eps)
        self.out_proj = nn.Linear(self.inner_dim, d_model, bias=False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        b, t, _ = u.shape
        H, P, N, R = self.heads, self.head_dim, self.d_state, self.mimo_rank
        x_dim = self.inner_dim * R
        bc_dim = H * N * R

        proj = self.in_proj(u)
        off = 0
        z = proj[..., off : off + self.inner_dim]
        off += self.inner_dim
        X = proj[..., off : off + x_dim].view(b, t, H, P, R)
        off += x_dim
        B_p = proj[..., off : off + bc_dim].view(b, t, H, N, R)
        off += bc_dim
        C_p = proj[..., off : off + bc_dim].view(b, t, H, N, R)
        off += bc_dim
        dt_raw = proj[..., off : off + H]
        off += H
        lam_raw = proj[..., off : off + H]
        off += H
        theta_raw = proj[..., off : off + H * (N // 2)].view(b, t, H, N // 2) if self.rotary_state else None

        dt = F.softplus(dt_raw.float() + self.dt_bias.float())
        A = -torch.exp(self.A_log.float())
        alpha = torch.exp(dt * A)
        lam = torch.sigmoid(lam_raw.float() + self.lambda_bias.float())
        beta = (1.0 - lam) * dt * alpha
        gamma = lam * dt

        if self.rotary_state:
            dphi = dt.unsqueeze(-1) * (theta_raw.float() + self.theta_bias.float())
            cos_step = torch.cos(dphi)
            sin_step = torch.sin(dphi)

        X_f, B_f, C_f = X.float(), B_p.float(), C_p.float()
        D_f = self.D.float()
        mimo_w = self.mimo_out.float() if self.mimo_out is not None else None

        # Explicit step-by-step recurrence:
        # h_t = alpha_t * R(dphi_t) h_{t-1} + beta_t * R(dphi_t) (X_{t-1} B_{t-1}^T) + gamma_t * (X_t B_t^T)
        h = torch.zeros(b, H, P, N, device=u.device, dtype=torch.float32)
        u_prev = torch.zeros(b, H, P, N, device=u.device, dtype=torch.float32)
        ys = []
        for step in range(t):
            u_t = torch.matmul(X_f[:, step], B_f[:, step].transpose(-1, -2))
            a_t = alpha[:, step, :, None, None]
            b_t = beta[:, step, :, None, None]
            g_t = gamma[:, step, :, None, None]
            if self.rotary_state:
                cs, sn = cos_step[:, step], sin_step[:, step]
                h = a_t * _ref_rotate_2x2_state(h, cs, sn) + b_t * _ref_rotate_2x2_state(u_prev, cs, sn) + g_t * u_t
            else:
                h = a_t * h + b_t * u_prev + g_t * u_t
            u_prev = u_t
            y_r = torch.matmul(h, C_f[:, step]) + X_f[:, step] * D_f[None, :, None, None]
            y_t = (y_r * mimo_w[None]).sum(dim=-1) if mimo_w is not None else y_r.squeeze(-1)
            ys.append(y_t.to(u.dtype))

        y = torch.stack(ys, dim=1).reshape(b, t, self.inner_dim)
        return self.out_proj(self.norm(y) * F.silu(z))


class _RefSwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class _RefMamba3LM(nn.Module):
    """Exact standalone PyTorch reference matching examples/networks/mamba3_tiny.hndl."""

    def __init__(self, vocab: int = 256, dim: int = 64, layers: int = 4, ffn_hidden: int = 192):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.ssm_norms = nn.ModuleList([nn.RMSNorm(dim, eps=1e-6) for _ in range(layers)])
        self.ssms = nn.ModuleList([
            _RefMamba3Layer(dim, d_state=16, expand=2, heads=4, mimo_rank=2, rotary_state=True, eps=1e-5)
            for _ in range(layers)
        ])
        self.ffn_norms = nn.ModuleList([nn.RMSNorm(dim, eps=1e-6) for _ in range(layers)])
        self.ffns = nn.ModuleList([_RefSwiGLU(dim, ffn_hidden) for _ in range(layers)])
        self.final_norm = nn.RMSNorm(dim, eps=1e-6)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(ids)
        for ssm_norm, ssm, ffn_norm, ffn in zip(self.ssm_norms, self.ssms, self.ffn_norms, self.ffns):
            h = h + ssm(ssm_norm(h))
            h = h + ffn(ffn_norm(h))
        return self.lm_head(self.final_norm(h))


def _copy_mamba3(ref: _RefMamba3Layer, hndl_mod: nn.Module, prefix: str) -> list[tuple[nn.Parameter, nn.Parameter, str]]:
    pairs = []
    for name in ("in_proj.weight", "A_log", "dt_bias", "lambda_bias", "theta_bias", "D", "mimo_out", "norm.weight", "out_proj.weight"):
        rp = ref.get_parameter(name) if name in dict(ref.named_parameters()) else None
        hp = hndl_mod.get_parameter(name) if name in dict(hndl_mod.named_parameters()) else None
        if rp is None and hp is None:
            continue
        assert rp is not None and hp is not None
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, f"{prefix}.{name}"))
    return pairs


@pytest.mark.parametrize("device", DEVICES)
def test_mamba3_recipe_forward_backward_streaming_and_export_parity(device):
    """Exact forward, backward (all params), causality, streaming, prepare, export parity for mamba3_tiny.hndl."""
    source = (NETWORKS_DIR / "mamba3_tiny.hndl").read_text(encoding="utf-8")
    t = 34  # Exceeds chunk_size=16 (2 full chunks + remainder=2)
    plan = resolve(source, input_shape=("B", t), output_shape=("B", t, 256), input_dtype="int64")
    hndl_model = build(plan, device=device, initialization_seed=43)

    ref = _RefMamba3LM(vocab=256, dim=64, layers=4, ffn_hidden=192).to(device)
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]] = []

    def bind(rp: nn.Parameter, hp: nn.Parameter, label: str) -> None:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, label))

    bind(ref.tok_emb.weight, hndl_model["tok_emb"].weight, "tok_emb")
    for idx in range(4):
        scope = f"mamba3_block_{idx}"
        bind(ref.ssm_norms[idx].weight, hndl_model[f"{scope}_ssm_norm{idx}"].weight, f"l{idx}.ssm_norm")
        pairs.extend(_copy_mamba3(ref.ssms[idx], hndl_model[f"{scope}_ssm{idx}"], f"l{idx}.ssm"))
        bind(ref.ffn_norms[idx].weight, hndl_model[f"{scope}_ffn_norm{idx}"].weight, f"l{idx}.ffn_norm")
        for fn in ("gate", "up", "down"):
            bind(getattr(ref.ffns[idx], fn).weight, getattr(hndl_model[f"{scope}_ffn{idx}"], fn).weight, f"l{idx}.ffn.{fn}")
    bind(ref.final_norm.weight, hndl_model["final_norm"].weight, "final_norm")
    bind(ref.lm_head.weight, hndl_model["lm_head"].weight, "lm_head")
    assert len(pairs) == len(list(ref.parameters())) == len(list(hndl_model.parameters()))

    gen = torch.Generator().manual_seed(1041)
    ids = torch.randint(0, 256, (2, t), generator=gen, dtype=torch.int64).to(device)
    y_hndl = hndl_model(ids)
    y_ref = ref(ids)
    torch.testing.assert_close(y_hndl, y_ref, atol=2e-4, rtol=2e-4)

    grad_out = torch.randn(y_hndl.shape, generator=gen, dtype=y_hndl.dtype).to(device) / (y_hndl.numel() ** 0.5)
    y_hndl.backward(grad_out)
    y_ref.backward(grad_out)
    for rp, hp, label in pairs:
        assert rp.grad is not None and hp.grad is not None, f"missing grad at {label}"
        torch.testing.assert_close(
            hp.grad, rp.grad, atol=5e-4, rtol=5e-4,
            msg=lambda m, lbl=label: f"Mamba-3 param grad mismatch at {lbl}:\n{m}",
        )

    # Strict causality + InferenceCache streaming across chunk boundaries + prepare + export
    hndl_model.eval()
    with torch.no_grad():
        base = hndl_model(ids)
        perturbed = ids.clone()
        perturbed[:, 19:] = (perturbed[:, 19:] + 11) % 256
        torch.testing.assert_close(hndl_model(perturbed)[:, :19], base[:, :19], atol=1e-6, rtol=1e-6)

        prof = plan.profile(batch_size=2, cache_capacity=t)
        for splits in ((1,) * t, (17, 1, 9, 7)):
            cache = InferenceCache(max_seq_len=t)
            streamed = torch.cat([hndl_model(chunk, cache=cache) for chunk in ids.split(splits, dim=1)], dim=1)
            torch.testing.assert_close(streamed, base, atol=2e-4, rtol=2e-4)
            assert prof.kv_cache_bytes == cache.allocated_bytes

        fast = hndl_model.prepare()
        torch.testing.assert_close(fast(ids), base, atol=1e-4, rtol=1e-4)

        exported = hndl_model.prepare_for_export(ids)
        torch.testing.assert_close(exported(ids), base, atol=1e-4, rtol=1e-4)

        ns = {}
        exec(plan.to_python_source(), ns)
        standalone = ns["Model"]().to(device).eval()
        standalone.load_state_dict(hndl_model.state_dict())
        torch.testing.assert_close(standalone(ids), base, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_mamba3_continuous_input_and_param_gradient_parity(device):
    """Verify exact continuous dL/dx + all parameter gradients through a 2-layer Mamba-3 stack."""
    source = """
h = add(x, mamba3(rms_norm(x, name="n0"), d_state=8, expand=2, heads=2, mimo_rank=2, rotary_state=True, chunk_size=7, name="m0"))
add(h, mamba3(rms_norm(h, name="n1"), d_state=8, expand=2, heads=2, mimo_rank=2, rotary_state=True, chunk_size=7, name="m1"))
"""
    b, t, d = 2, 18, 16
    plan = resolve(source, input_shape=("B", t, d), output_shape=("B", t, d))
    model = build(plan, device=device, initialization_seed=53)

    n0 = nn.RMSNorm(d, eps=1e-6).to(device)
    m0 = _RefMamba3Layer(d, d_state=8, expand=2, heads=2, mimo_rank=2, rotary_state=True).to(device)
    n1 = nn.RMSNorm(d, eps=1e-6).to(device)
    m1 = _RefMamba3Layer(d, d_state=8, expand=2, heads=2, mimo_rank=2, rotary_state=True).to(device)

    pairs = []
    with torch.no_grad():
        n0.weight.copy_(model["n0"].weight)
        n1.weight.copy_(model["n1"].weight)
    pairs.extend([(n0.weight, model["n0"].weight, "n0"), (n1.weight, model["n1"].weight, "n1")])
    pairs.extend(_copy_mamba3(m0, model["m0"], "m0"))
    pairs.extend(_copy_mamba3(m1, model["m1"], "m1"))

    gen = torch.Generator().manual_seed(1053)
    x_hndl = torch.randn((b, t, d), generator=gen).to(device).requires_grad_()
    x_ref = x_hndl.detach().clone().requires_grad_()

    y_hndl = model(x_hndl)
    h_ref = x_ref + m0(n0(x_ref))
    y_ref = h_ref + m1(n1(h_ref))
    torch.testing.assert_close(y_hndl, y_ref, atol=2e-4, rtol=2e-4)

    g = torch.randn(y_hndl.shape, generator=gen, dtype=y_hndl.dtype).to(device) / (y_hndl.numel() ** 0.5)
    y_hndl.backward(g)
    y_ref.backward(g)
    torch.testing.assert_close(x_hndl.grad, x_ref.grad, atol=3e-4, rtol=3e-4)
    for rp, hp, label in pairs:
        torch.testing.assert_close(hp.grad, rp.grad, atol=3e-4, rtol=3e-4, msg=f"grad mismatch at {label}")


# ---------------------------------------------------------------------------
# 2. RWKV-7 "Goose" (arXiv:2503.14456) Standalone PyTorch Reference
# ---------------------------------------------------------------------------


def _ref_token_shift(x: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """RWKV-7 causal 1-step token shift: x_t + mu * (x_{t-1} - x_t)."""
    zeros = torch.zeros_like(x[:, :1, :])
    x_prev = torch.cat((zeros, x[:, :-1, :]), dim=1)
    return x + mu * (x_prev - x)


class _RefRWKV7TimeMix(nn.Module):
    """Exact paper-orientation [value, key] DPLR recurrence for RWKV-7 (arXiv:2503.14456):

    S_t = S_{t-1} (diag(w_t) - kappa_hat_t^T (a_t * kappa_hat_t)) + v_t^T k_tilde_t
    o_t = S_t q_t^T
    """

    def __init__(self, dim: int, heads: int, gate_rank: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.eps = eps

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.kappa_proj = nn.Linear(dim, dim, bias=False)
        self.a_down = nn.Linear(dim, gate_rank, bias=False)
        self.a_up = nn.Linear(gate_rank, dim, bias=True)
        self.alpha_down = nn.Linear(dim, gate_rank, bias=False)
        self.alpha_up = nn.Linear(gate_rank, dim, bias=True)
        self.A_log = nn.Parameter(torch.zeros(heads, self.head_dim))
        self.gate_down = nn.Linear(dim, gate_rank, bias=False)
        self.gate_up = nn.Linear(gate_rank, dim, bias=False)
        self.rms_norm_weight = nn.Parameter(torch.ones(heads, self.head_dim))
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        H, dh = self.heads, self.head_dim

        q = F.normalize(self.q_proj(x).view(b, t, H, dh), p=2.0, dim=-1, eps=self.eps).float()
        k_tilde = F.normalize(self.k_proj(x).view(b, t, H, dh), p=2.0, dim=-1, eps=self.eps).float()
        v = self.v_proj(x).view(b, t, H, dh).float()
        kappa_hat = F.normalize(self.kappa_proj(x).view(b, t, H, dh), p=2.0, dim=-1, eps=self.eps).float()

        a = torch.sigmoid(self.a_up(F.silu(self.a_down(x)))).view(b, t, H, dh).float()
        rate = torch.exp(self.A_log.float()).view(1, 1, H, dh)
        w = torch.exp(-rate * F.softplus(self.alpha_up(F.silu(self.alpha_down(x))).view(b, t, H, dh).float()))
        g = torch.sigmoid(self.gate_up(F.silu(self.gate_down(x)))).view(b, t, H, dh).float()

        # Paper [value, key] state S[B, H, dh_v, dh_k]
        S = torch.zeros(b, H, dh, dh, device=x.device, dtype=torch.float32)
        outs = []
        for step in range(t):
            wt = w[:, step]            # [B, H, dh]
            kt = k_tilde[:, step]      # [B, H, dh]
            vt = v[:, step]            # [B, H, dh]
            kap = kappa_hat[:, step]   # [B, H, dh]
            at = a[:, step]            # [B, H, dh]
            qt = q[:, step]            # [B, H, dh]

            # Exact paper matrix transition: M_trans = diag(w_t) - kappa_hat^T (a_t * kappa_hat)
            trans = torch.diag_embed(wt) - kap.unsqueeze(-1) * (at * kap).unsqueeze(-2)
            S = torch.matmul(S, trans) + vt.unsqueeze(-1) * kt.unsqueeze(-2)
            o_t = torch.matmul(S, qt.unsqueeze(-1)).squeeze(-1)
            outs.append(o_t)

        out = torch.stack(outs, dim=1)  # [B, T, H, dh]
        out = F.rms_norm(out, (dh,), eps=self.eps) * self.rms_norm_weight.float()
        out = (out * g).to(x.dtype).reshape(b, t, self.dim)
        return self.o_proj(out)


class _RefRWKV7ChannelMix(nn.Module):
    """Exact RWKV-7 Squared-ReLU Channel-Mixing with causal token shift."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.mu = nn.Parameter(torch.full((1, 1, dim), 0.5))
        self.key = nn.Linear(dim, hidden, bias=False)
        self.val = nn.Linear(hidden, dim, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        xm = _ref_token_shift(self.norm(h), self.mu)
        k = F.relu(self.key(xm))
        return h + self.val(k * k)


class _RefRWKV7LM(nn.Module):
    """Exact standalone PyTorch reference matching examples/networks/rwkv7_tiny.hndl."""

    def __init__(self, vocab: int = 256, dim: int = 64, heads: int = 4, ffn_hidden: int = 192):
        super().__init__()
        gate_rank = max(dim // heads, dim // 16)
        self.tok_emb = nn.Embedding(vocab, dim)

        self.l0_tm_norm = nn.RMSNorm(dim, eps=1e-6)
        self.l0_tm_mu = nn.Parameter(torch.full((1, 1, dim), 0.5))
        self.v_first_proj = nn.Linear(dim, dim, bias=False)
        self.l0_tm = _RefRWKV7TimeMix(dim, heads, gate_rank)
        self.l0_cm = _RefRWKV7ChannelMix(dim, ffn_hidden)

        self.tm_norms = nn.ModuleList([nn.RMSNorm(dim, eps=1e-6) for _ in range(3)])
        self.tm_mus = nn.ParameterList([nn.Parameter(torch.full((1, 1, dim), 0.5)) for _ in range(3)])
        self.v_first_gates = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(3)])
        self.tms = nn.ModuleList([_RefRWKV7TimeMix(dim, heads, gate_rank) for _ in range(3)])
        self.cms = nn.ModuleList([_RefRWKV7ChannelMix(dim, ffn_hidden) for _ in range(3)])

        self.final_norm = nn.RMSNorm(dim, eps=1e-6)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(ids)

        x0_mix = _ref_token_shift(self.l0_tm_norm(h), self.l0_tm_mu)
        v_first = self.v_first_proj(x0_mix)
        h = h + self.l0_tm(x0_mix)
        h = self.l0_cm(h)

        for tm_norm, tm_mu, vf_gate, tm, cm in zip(self.tm_norms, self.tm_mus, self.v_first_gates, self.tms, self.cms):
            xl_mix = _ref_token_shift(tm_norm(h), tm_mu)
            vg = torch.sigmoid(vf_gate(xl_mix))
            xl_in = xl_mix + vg * (v_first - xl_mix)
            h = h + tm(xl_in)
            h = cm(h)

        return self.lm_head(self.final_norm(h))


def _copy_rwkv7_tm(ref: _RefRWKV7TimeMix, hndl_tm: nn.Module, prefix: str) -> list[tuple[nn.Parameter, nn.Parameter, str]]:
    pairs = []
    for name, rp in ref.named_parameters():
        hp = hndl_tm.get_parameter(name)
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, f"{prefix}.{name}"))
    return pairs


def _copy_rwkv7_cm(ref: _RefRWKV7ChannelMix, hndl_model: nn.Module, scope: str) -> list[tuple[nn.Parameter, nn.Parameter, str]]:
    pairs = []
    mapping = [
        (ref.norm.weight, hndl_model[f"{scope}_cm_norm"].weight, f"{scope}.norm"),
        (ref.mu, hndl_model[f"{scope}_cm_shift_mu"].gamma, f"{scope}.mu"),
        (ref.key.weight, hndl_model[f"{scope}_cm_key"].weight, f"{scope}.key"),
        (ref.val.weight, hndl_model[f"{scope}_cm_val"].weight, f"{scope}.val"),
    ]
    for rp, hp, label in mapping:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, label))
    return pairs


@pytest.mark.parametrize("device", DEVICES)
def test_rwkv7_goose_recipe_forward_backward_streaming_and_export_parity(device):
    """Exact forward, backward (all params), zero-attention, causality, streaming, prepare, export parity for rwkv7_tiny.hndl."""
    source = (NETWORKS_DIR / "rwkv7_tiny.hndl").read_text(encoding="utf-8")
    t = 34  # Exceeds chunk_size=16 (2 full chunks + remainder=2)
    plan = resolve(source, input_shape=("B", t), output_shape=("B", t, 256), input_dtype="int64")
    hndl_model = build(plan, device=device, initialization_seed=61)

    # Pure attention-free RNN invariant: no softmax attention nodes anywhere
    assert all(
        node.op not in ("attention@1", "sdpa@1", "latent_attention@1", "transformer_block@1")
        for node in plan.nodes
    )

    ref = _RefRWKV7LM(vocab=256, dim=64, heads=4, ffn_hidden=192).to(device)
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]] = []

    def bind(rp: nn.Parameter, hp: nn.Parameter, label: str) -> None:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, label))

    bind(ref.tok_emb.weight, hndl_model["tok_emb"].weight, "tok_emb")
    bind(ref.l0_tm_norm.weight, hndl_model["l0_tm_norm"].weight, "l0.tm_norm")
    bind(ref.l0_tm_mu, hndl_model["l0_tm_shift_mu"].gamma, "l0.tm_mu")
    bind(ref.v_first_proj.weight, hndl_model["v_first_proj"].weight, "v_first_proj")
    pairs.extend(_copy_rwkv7_tm(ref.l0_tm, hndl_model["l0_tm"], "l0.tm"))
    pairs.extend(_copy_rwkv7_cm(ref.l0_cm, hndl_model, "l0_cm"))

    for idx in range(3):
        bind(ref.tm_norms[idx].weight, hndl_model[f"tm_norm{idx}"].weight, f"l{idx + 1}.tm_norm")
        bind(ref.tm_mus[idx], hndl_model[f"tm_shift_{idx}_mu"].gamma, f"l{idx + 1}.tm_mu")
        bind(ref.v_first_gates[idx].weight, hndl_model[f"v_first_gate{idx}"].weight, f"l{idx + 1}.v_first_gate")
        pairs.extend(_copy_rwkv7_tm(ref.tms[idx], hndl_model[f"tm{idx}"], f"l{idx + 1}.tm"))
        pairs.extend(_copy_rwkv7_cm(ref.cms[idx], hndl_model, f"cm_{idx}"))

    bind(ref.final_norm.weight, hndl_model["final_norm"].weight, "final_norm")
    bind(ref.lm_head.weight, hndl_model["lm_head"].weight, "lm_head")
    assert len(pairs) == len(list(ref.parameters())) == len(list(hndl_model.parameters()))

    gen = torch.Generator().manual_seed(2061)
    ids = torch.randint(0, 256, (2, t), generator=gen, dtype=torch.int64).to(device)
    y_hndl = hndl_model(ids)
    y_ref = ref(ids)
    torch.testing.assert_close(y_hndl, y_ref, atol=2e-4, rtol=2e-4)

    grad_out = torch.randn(y_hndl.shape, generator=gen, dtype=y_hndl.dtype).to(device) / (y_hndl.numel() ** 0.5)
    y_hndl.backward(grad_out)
    y_ref.backward(grad_out)
    for rp, hp, label in pairs:
        assert rp.grad is not None and hp.grad is not None, f"missing grad at {label}"
        torch.testing.assert_close(
            hp.grad, rp.grad, atol=5e-4, rtol=5e-4,
            msg=lambda m, lbl=label: f"RWKV-7 param grad mismatch at {lbl}:\n{m}",
        )

    # Strict causality + InferenceCache streaming across chunk boundaries + prepare + export
    hndl_model.eval()
    with torch.no_grad():
        base = hndl_model(ids)
        perturbed = ids.clone()
        perturbed[:, 19:] = (perturbed[:, 19:] + 13) % 256
        torch.testing.assert_close(hndl_model(perturbed)[:, :19], base[:, :19], atol=1e-6, rtol=1e-6)

        prof = plan.profile(batch_size=2, cache_capacity=t)
        for splits in ((1,) * t, (17, 1, 9, 7)):
            cache = InferenceCache(max_seq_len=t)
            streamed = torch.cat([hndl_model(chunk, cache=cache) for chunk in ids.split(splits, dim=1)], dim=1)
            torch.testing.assert_close(streamed, base, atol=2e-4, rtol=2e-4)
            assert prof.kv_cache_bytes == cache.allocated_bytes

        fast = hndl_model.prepare()
        torch.testing.assert_close(fast(ids), base, atol=1e-4, rtol=1e-4)

        exported = hndl_model.prepare_for_export(ids)
        torch.testing.assert_close(exported(ids), base, atol=1e-4, rtol=1e-4)

        ns = {}
        exec(plan.to_python_source(), ns)
        standalone = ns["Model"]().to(device).eval()
        standalone.load_state_dict(hndl_model.state_dict())
        torch.testing.assert_close(standalone(ids), base, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_rwkv7_continuous_input_gradient_and_negative_eigenvalue_expressivity(device):
    """Verify exact continuous dL/dx + parameter gradients and DPLR negative-eigenvalue state flipping."""
    source = """
def token_shift(x):
    return add(x, learned_scale(sub(shift(x, steps=1, name="lag"), x), per_channel=True, init_value=0.5, name="mu"))

x0 = token_shift(rms_norm(x, name="n0"), name="s0")
v_first = linear(x0, 16, bias=False, name="vf")
h = add(x, gated_delta_attention(x0, 2, decay_kind="channel", rule="dplr", conv_size=0, chunk_size=7, name="tm0"))
x1 = token_shift(rms_norm(h, name="n1"), name="s1")
vg = sigmoid(linear(x1, 16, bias=False, name="vg"))
x1_in = add(x1, mul(vg, sub(v_first, x1)))
add(h, gated_delta_attention(x1_in, 2, decay_kind="channel", rule="dplr", conv_size=0, chunk_size=7, name="tm1"))
"""
    b, t, d = 2, 18, 16
    plan = resolve(source, input_shape=("B", t, d), output_shape=("B", t, d))
    model = build(plan, device=device, initialization_seed=71)

    n0 = nn.RMSNorm(d, eps=1e-6).to(device)
    mu0 = nn.Parameter(model["s0_mu"].gamma.detach().clone())
    vf = nn.Linear(d, d, bias=False).to(device)
    tm0 = _RefRWKV7TimeMix(d, 2, 8).to(device)
    n1 = nn.RMSNorm(d, eps=1e-6).to(device)
    mu1 = nn.Parameter(model["s1_mu"].gamma.detach().clone())
    vg = nn.Linear(d, d, bias=False).to(device)
    tm1 = _RefRWKV7TimeMix(d, 2, 8).to(device)

    pairs = []
    with torch.no_grad():
        n0.weight.copy_(model["n0"].weight)
        vf.weight.copy_(model["vf"].weight)
        n1.weight.copy_(model["n1"].weight)
        vg.weight.copy_(model["vg"].weight)
    pairs.extend([
        (n0.weight, model["n0"].weight, "n0"),
        (mu0, model["s0_mu"].gamma, "mu0"),
        (vf.weight, model["vf"].weight, "vf"),
        (n1.weight, model["n1"].weight, "n1"),
        (mu1, model["s1_mu"].gamma, "mu1"),
        (vg.weight, model["vg"].weight, "vg"),
    ])
    pairs.extend(_copy_rwkv7_tm(tm0, model["tm0"], "tm0"))
    pairs.extend(_copy_rwkv7_tm(tm1, model["tm1"], "tm1"))

    gen = torch.Generator().manual_seed(2071)
    x_hndl = torch.randn((b, t, d), generator=gen).to(device).requires_grad_()
    x_ref = x_hndl.detach().clone().requires_grad_()

    y_hndl = model(x_hndl)
    x0_r = _ref_token_shift(n0(x_ref), mu0)
    vf_r = vf(x0_r)
    h_r = x_ref + tm0(x0_r)
    x1_r = _ref_token_shift(n1(h_r), mu1)
    y_ref = h_r + tm1(x1_r + torch.sigmoid(vg(x1_r)) * (vf_r - x1_r))
    torch.testing.assert_close(y_hndl, y_ref, atol=2e-4, rtol=2e-4)

    g = torch.randn(y_hndl.shape, generator=gen, dtype=y_hndl.dtype).to(device) / (y_hndl.numel() ** 0.5)
    y_hndl.backward(g)
    y_ref.backward(g)
    torch.testing.assert_close(x_hndl.grad, x_ref.grad, atol=3e-4, rtol=3e-4)
    for rp, hp, label in pairs:
        torch.testing.assert_close(hp.grad, rp.grad, atol=3e-4, rtol=3e-4, msg=f"RWKV-7 grad mismatch at {label}")

    # Verify DPLR negative-eigenvalue state flipping (w < a => w - a < 0 flips sign of stored state!)
    tm = model["tm0"].eval()
    with torch.no_grad():
        dh = tm.head_dim
        S = torch.eye(dh, device=device).view(1, 1, dh, dh).expand(1, tm.heads, dh, dh).clone()
        u = torch.zeros(1, tm.heads, 1, dh, device=device)
        u[..., 0] = 1.0  # unit removal key along e_0
        a = torch.full((1, tm.heads, 1, dh), 0.95, device=device)  # high learning rate
        log_w = torch.full((1, tm.heads, 1, dh), -2.5, device=device)  # w = exp(-2.5) ~ 0.082 < 0.95
        k = torch.zeros_like(u)
        v = torch.zeros_like(u)
        q = u.clone()
        out_flip, S_next = tm._forward_dplr(q, k, v, u, a, log_w, S, torch.float32)
        expected_eig = torch.exp(log_w[0, 0, 0, 0]) - a[0, 0, 0, 0]
        assert expected_eig < -0.8
        torch.testing.assert_close(out_flip[0, 0, 0, 0], expected_eig, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(S_next[0, 0, 0, 0], expected_eig, atol=1e-5, rtol=1e-5)
