"""Exact forward, reverse-mode training backward, mathematical-invariant, PreparedNetwork,
prepare_for_export, and standalone-codegen parity tests against independent textbook
PyTorch ``nn.Module`` references for frontier one-step generative paradigms unlocked by
``jvp`` (``jvp_block@1``):

1. MeanFlow & Improved Mean Flows (iMF) — Geng et al., NeurIPS 2025 (arXiv:2505.13447 / arXiv:2512.02012)
2. Continuous-Time Consistency Models / TrigFlow (sCM) — Lu & Song, ICLR 2025 (arXiv:2410.11081)
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn
from torch.func import jvp as func_jvp
from torch.nn import functional as F

from hndl import prepare_for_export, resolve
from hndl.torch import build
from tests._network_examples import load as load_recipe

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _tol(device: str) -> dict[str, float]:
    return {"atol": 2e-4, "rtol": 2e-4} if device == "cuda:0" else {"atol": 1e-5, "rtol": 1e-4}


def _grad_tol(device: str) -> dict[str, float]:
    return {"atol": 5e-4, "rtol": 5e-4} if device == "cuda:0" else {"atol": 2e-5, "rtol": 2e-4}


def _compile_standalone(plan, reference_model: nn.Module, device: str) -> nn.Module:
    src = plan.to_python_source()
    assert "import hndl" not in src and "from hndl" not in src
    ns: dict = {}
    exec(compile(src, "<standalone>", "exec"), ns)
    gen = ns["Model"]().to(device=device)
    gen.load_state_dict(reference_model.state_dict(), strict=True)
    return gen


def _copy_linear(dst: nn.Linear, src: nn.Linear) -> None:
    with torch.no_grad():
        dst.weight.copy_(src.weight)
        if dst.bias is not None:
            dst.bias.copy_(src.bias)


def _copy_rms_norm(dst: nn.RMSNorm, src: nn.RMSNorm) -> None:
    with torch.no_grad():
        dst.weight.copy_(src.weight)


def _assert_linear_grads(dst: nn.Linear, src: nn.Linear, tol: dict[str, float]) -> None:
    assert dst.weight.grad is not None and src.weight.grad is not None
    torch.testing.assert_close(src.weight.grad, dst.weight.grad, **tol)
    if dst.bias is not None:
        assert dst.bias.grad is not None and src.bias.grad is not None
        torch.testing.assert_close(src.bias.grad, dst.bias.grad, **tol)


def _assert_rms_grads(dst: nn.RMSNorm, src: nn.RMSNorm, tol: dict[str, float]) -> None:
    assert dst.weight.grad is not None and src.weight.grad is not None
    torch.testing.assert_close(src.weight.grad, dst.weight.grad, **tol)


def _sinusoidal_embed(x: torch.Tensor, features: int, max_period: float = 10000.0) -> torch.Tensor:
    """Textbook log-spaced sinusoidal timestep embedding matching HNDL's sinusoidal_embed."""
    calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    d_per = features // (2 * x.shape[1])
    if d_per > 1:
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(d_per, device=x.device, dtype=calc_dtype) / (d_per - 1)
        )
    else:
        freqs = torch.ones(1, device=x.device, dtype=calc_dtype)
    angles = x.to(calc_dtype).unsqueeze(-1) * freqs.view(1, 1, -1)
    emb = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
    return emb.view(x.shape[0], features).to(x.dtype)


def _apply_rope_2d(x: torch.Tensor, height: int = 4, width: int = 4, base: float = 10000.0) -> torch.Tensor:
    """Textbook 2D axial RoPE matching HNDL's Attention(rope=True, spatial_shape=(H, W))."""
    # x: [B, H, T, Dh]
    t, dh = x.shape[2], x.shape[3]
    calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    d_axis = dh // 2
    exp = torch.arange(0, d_axis, 2, device=x.device, dtype=calc_dtype) / d_axis
    base_freq = float(base) ** (-exp)
    idx = torch.arange(t, device=x.device, dtype=calc_dtype)
    rows = idx // width
    cols = idx % width
    angles = torch.cat((rows[:, None] * base_freq[None, :], cols[:, None] * base_freq[None, :]), dim=-1)
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(x.dtype)[None, None, :, :]
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(x.dtype)[None, None, :, :]
    half = dh // 2
    x_rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + x_rot * sin


class _RefAdaLNZero(nn.Module):
    def __init__(self, dim: int = 32, cond_dim: int = 32, gate: bool = True, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.gate = gate
        self.eps = eps
        self.modulation = nn.Linear(cond_dim, (3 if gate else 2) * dim, bias=True)

    def forward(self, x: torch.Tensor, cond: torch.Tensor):
        params = self.modulation(F.silu(cond))
        normed = F.layer_norm(x, (self.dim,), eps=self.eps)
        if self.gate:
            shift, scale, gate = params.chunk(3, dim=-1)
            out = (1.0 + scale.unsqueeze(1)) * normed + shift.unsqueeze(1)
            return out, gate.unsqueeze(1).expand_as(x)
        shift, scale = params.chunk(2, dim=-1)
        return (1.0 + scale.unsqueeze(1)) * normed + shift.unsqueeze(1)


class _RefDiTBlock(nn.Module):
    """Independent textbook AdaLN-Zero + 2D-RoPE QK-RMSNorm Self-Attention + SwiGLU DiT block."""

    def __init__(self, dim: int = 32, heads: int = 4, ffn_hidden: int = 64, grid: tuple[int, int] = (4, 4)):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.grid = grid
        self.attn_adaln = _RefAdaLNZero(dim, dim, gate=True)
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.o_proj = nn.Linear(dim, dim, bias=True)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.ffn_adaln = _RefAdaLNZero(dim, dim, gate=True)
        self.w_gate = nn.Linear(dim, ffn_hidden, bias=False)
        self.w_up = nn.Linear(dim, ffn_hidden, bias=False)
        self.w_down = nn.Linear(ffn_hidden, dim, bias=False)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h, g_attn = self.attn_adaln(x, cond)
        q = self.q_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        q, k = self.q_norm(q), self.k_norm(k)
        q = _apply_rope_2d(q, self.grid[0], self.grid[1])
        k = _apply_rope_2d(k, self.grid[0], self.grid[1])
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        weights = scores.softmax(dim=-1)
        attn = (weights @ v).transpose(1, 2).reshape(b, t, d)
        x = x + self.o_proj(attn) * g_attn

        h2, g_ffn = self.ffn_adaln(x, cond)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2)) * g_ffn
        return x


def _copy_dit_block(ref_blk: _RefDiTBlock, fn_nodes, idx: int) -> None:
    _copy_linear(ref_blk.attn_adaln.modulation, fn_nodes[f"n_attn_adaln{idx}"].modulation)
    hndl_attn = fn_nodes[f"n_attn{idx}"]
    _copy_linear(ref_blk.q_proj, hndl_attn.q_proj)
    _copy_linear(ref_blk.k_proj, hndl_attn.k_proj)
    _copy_linear(ref_blk.v_proj, hndl_attn.v_proj)
    _copy_linear(ref_blk.o_proj, hndl_attn.o_proj)
    _copy_rms_norm(ref_blk.q_norm, hndl_attn.q_norm)
    _copy_rms_norm(ref_blk.k_norm, hndl_attn.k_norm)
    _copy_linear(ref_blk.ffn_adaln.modulation, fn_nodes[f"n_ffn_adaln{idx}"].modulation)
    hndl_ffn = fn_nodes[f"n_ffn{idx}"]
    _copy_linear(ref_blk.w_gate, hndl_ffn.gate)
    _copy_linear(ref_blk.w_up, hndl_ffn.up)
    _copy_linear(ref_blk.w_down, hndl_ffn.down)


def _assert_dit_block_grads(ref_blk: _RefDiTBlock, fn_nodes, idx: int, tol: dict[str, float]) -> None:
    _assert_linear_grads(ref_blk.attn_adaln.modulation, fn_nodes[f"n_attn_adaln{idx}"].modulation, tol)
    hndl_attn = fn_nodes[f"n_attn{idx}"]
    _assert_linear_grads(ref_blk.q_proj, hndl_attn.q_proj, tol)
    _assert_linear_grads(ref_blk.k_proj, hndl_attn.k_proj, tol)
    _assert_linear_grads(ref_blk.v_proj, hndl_attn.v_proj, tol)
    _assert_linear_grads(ref_blk.o_proj, hndl_attn.o_proj, tol)
    _assert_rms_grads(ref_blk.q_norm, hndl_attn.q_norm, tol)
    _assert_rms_grads(ref_blk.k_norm, hndl_attn.k_norm, tol)
    _assert_linear_grads(ref_blk.ffn_adaln.modulation, fn_nodes[f"n_ffn_adaln{idx}"].modulation, tol)
    hndl_ffn = fn_nodes[f"n_ffn{idx}"]
    _assert_linear_grads(ref_blk.w_gate, hndl_ffn.gate, tol)
    _assert_linear_grads(ref_blk.w_up, hndl_ffn.up, tol)
    _assert_linear_grads(ref_blk.w_down, hndl_ffn.down, tol)


def _init_nonzero_adaln(model: nn.Module, seed: int = 123) -> None:
    """Perturb zero-initialized AdaLN-Zero weights so time/cond gradients are non-trivial."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "adaln" in name and p.abs().max() == 0:
                noise = torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.1
                p.copy_(noise.to(device=p.device, dtype=p.dtype))


# ==============================================================================
# 1. MeanFlow (Geng et al., NeurIPS 2025, arXiv:2505.13447) & iMF (2512.02012)
# ==============================================================================


class _RefMeanFlowDiT(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        self.t_fc1 = nn.Linear(dim, dim)
        self.t_fc2 = nn.Linear(dim, dim)
        self.h_fc1 = nn.Linear(dim, dim)
        self.h_fc2 = nn.Linear(dim, dim)
        self.c_fc1 = nn.Linear(dim, dim)
        self.c_fc2 = nn.Linear(dim, dim)
        self.blocks = nn.ModuleList([_RefDiTBlock(dim=dim, heads=4, ffn_hidden=64, grid=(4, 4)) for _ in range(2)])
        self.final_adaln = _RefAdaLNZero(dim, dim, gate=False)
        self.out_proj = nn.Linear(dim, dim)

    def backbone(self, z: torch.Tensor, t: torch.Tensor, r: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        t_feat = self.t_fc2(F.silu(self.t_fc1(_sinusoidal_embed(t, 32))))
        h_feat = self.h_fc2(F.silu(self.h_fc1(_sinusoidal_embed(t - r, 32))))
        c_feat = self.c_fc2(F.silu(self.c_fc1(c)))
        cond = t_feat + h_feat + c_feat
        h = z
        for blk in self.blocks:
            h = blk(h, cond)
        return self.out_proj(self.final_adaln(h, cond))

    def forward(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        r: torch.Tensor,
        v_z: torch.Tensor,
        v_t: torch.Tensor,
        c: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        # Textbook torch.func.jvp / forward_ad MeanFlow identity with stop-grad on tangent
        u, du_dt = func_jvp(lambda z_in, t_in: self.backbone(z_in, t_in, r, c), (z, t), (v_z.detach(), v_t.detach()))
        du_dt_sg = du_dt.detach()
        dt = (t - r).reshape(-1, 1, 1)
        u_tgt = v_z - dt * du_dt_sg
        return {"u": u, "du_dt": du_dt_sg, "u_tgt": u_tgt}


def _copy_meanflow_weights(ref: _RefMeanFlowDiT, hndl_model: nn.Module) -> None:
    fn_nodes = hndl_model.nodes["n_meanflow_jvp"].fn.nodes
    _copy_linear(ref.t_fc1, fn_nodes["n_t_fc1"])
    _copy_linear(ref.t_fc2, fn_nodes["n_t_fc2"])
    _copy_linear(ref.h_fc1, fn_nodes["n_h_fc1"])
    _copy_linear(ref.h_fc2, fn_nodes["n_h_fc2"])
    _copy_linear(ref.c_fc1, fn_nodes["n_c_fc1"])
    _copy_linear(ref.c_fc2, fn_nodes["n_c_fc2"])
    for idx, blk in enumerate(ref.blocks):
        _copy_dit_block(blk, fn_nodes, idx)
    _copy_linear(ref.final_adaln.modulation, fn_nodes["n_final_adaln"].modulation)
    _copy_linear(ref.out_proj, fn_nodes["n_out_proj"])


@pytest.mark.parametrize("device", DEVICES)
def test_meanflow_tiny_parity_invariants_and_deployment(device):
    source, meta, kwargs = load_recipe("meanflow_tiny")
    plan = resolve(source, **kwargs)
    hndl_model = build(plan, device=device, initialization_seed=19)
    _init_nonzero_adaln(hndl_model, seed=101)

    ref = _RefMeanFlowDiT(dim=32).to(device)
    assert sum(p.numel() for p in ref.parameters()) == meta["parameters"] == 42_944
    assert sum(p.numel() for p in hndl_model.parameters()) == meta["parameters"]
    _copy_meanflow_weights(ref, hndl_model)

    torch.manual_seed(42)
    z0 = torch.randn(2, 16, 32, device=device)
    t0 = torch.tensor([[0.75], [0.40]], device=device)
    r0 = torch.tensor([[0.20], [0.10]], device=device)
    vz0 = torch.randn(2, 16, 32, device=device)
    vt0 = torch.ones_like(t0)
    c0 = torch.randn(2, 32, device=device)

    tol = _tol(device)
    gtol = _grad_tol(device)

    # 1. Exact forward & outer MeanFlow training loss ||u - sg(u_tgt)||^2 backward parity
    h_in = {k: v.clone().requires_grad_(True) for k, v in [("z", z0), ("t", t0), ("r", r0), ("v_z", vz0), ("v_t", vt0), ("c", c0)]}
    r_in = {k: v.clone().requires_grad_(True) for k, v in [("z", z0), ("t", t0), ("r", r0), ("v_z", vz0), ("v_t", vt0), ("c", c0)]}

    h_out = hndl_model(**h_in)
    r_out = ref(**r_in)
    for key in ("u", "du_dt", "u_tgt"):
        torch.testing.assert_close(h_out[key], r_out[key], **tol)
    assert h_out["u"].requires_grad and not h_out["du_dt"].requires_grad

    # MeanFlow training objective: L_MF = E[||u_theta(z, r, t, c) - sg(u_tgt)||^2]
    h_loss = (h_out["u"] - h_out["u_tgt"].detach()).pow(2).mean()
    r_loss = (r_out["u"] - r_out["u_tgt"].detach()).pow(2).mean()
    h_loss.backward()
    r_loss.backward()

    # Exact gradient parity on ALL parameters AND inputs (z, t, r, c), with zero tangent grad!
    assert h_in["v_z"].grad is None and h_in["v_t"].grad is None
    for key in ("z", "t", "r", "c"):
        assert h_in[key].grad is not None and r_in[key].grad is not None
        torch.testing.assert_close(h_in[key].grad, r_in[key].grad, **gtol)

    fn_nodes = hndl_model.nodes["n_meanflow_jvp"].fn.nodes
    _assert_linear_grads(ref.t_fc1, fn_nodes["n_t_fc1"], gtol)
    _assert_linear_grads(ref.t_fc2, fn_nodes["n_t_fc2"], gtol)
    _assert_linear_grads(ref.h_fc1, fn_nodes["n_h_fc1"], gtol)
    _assert_linear_grads(ref.h_fc2, fn_nodes["n_h_fc2"], gtol)
    _assert_linear_grads(ref.c_fc1, fn_nodes["n_c_fc1"], gtol)
    _assert_linear_grads(ref.c_fc2, fn_nodes["n_c_fc2"], gtol)
    for idx, blk in enumerate(ref.blocks):
        _assert_dit_block_grads(blk, fn_nodes, idx, gtol)
    _assert_linear_grads(ref.final_adaln.modulation, fn_nodes["n_final_adaln"].modulation, gtol)
    _assert_linear_grads(ref.out_proj, fn_nodes["n_out_proj"], gtol)

    # 2. MeanFlow mathematical invariants:
    # (a) r == t instantaneous-velocity limit: u_tgt == v_z identically!
    with torch.no_grad():
        o_eq = hndl_model(z=z0, t=t0, r=t0, v_z=vz0, v_t=vt0, c=c0)
        torch.testing.assert_close(o_eq["u_tgt"], vz0, atol=0.0, rtol=0.0)

        # (b) Exact central finite-difference consistency of JVP tangent du_dt
        eps = 1e-3
        o_plus = hndl_model(z=z0 + eps * vz0, t=t0 + eps * vt0, r=r0, v_z=vz0, v_t=vt0, c=c0)
        o_minus = hndl_model(z=z0 - eps * vz0, t=t0 - eps * vt0, r=r0, v_z=vz0, v_t=vt0, c=c0)
        fd_du_dt = (o_plus["u"] - o_minus["u"]) / (2.0 * eps)
        torch.testing.assert_close(h_out["du_dt"].detach(), fd_du_dt, atol=3e-3, rtol=3e-3)

        # (c) Tangent linearity: JVP(u; alpha * (v_z, v_t)) == alpha * du_dt
        alpha = 2.5
        o_scaled = hndl_model(z=z0, t=t0, r=r0, v_z=alpha * vz0, v_t=alpha * vt0, c=c0)
        torch.testing.assert_close(o_scaled["du_dt"], alpha * h_out["du_dt"].detach(), **tol)

        # (d) Improved MeanFlow (iMF, arXiv:2512.02012) v-regression identity:
        # V_theta = u_theta + (t - r) * sg(du/dt) satisfies (V_theta - v_z) == (u_theta - u_tgt)
        v_imf = h_out["u"].detach() + (t0 - r0).reshape(-1, 1, 1) * h_out["du_dt"].detach()
        torch.testing.assert_close(v_imf - vz0, h_out["u"].detach() - h_out["u_tgt"].detach(), **tol)

    # 3. checkpoint=True, prepare(), prepare_for_export(), and standalone codegen parity
    hndl_cp = build(plan, device=device, initialization_seed=19, checkpoint=True)
    hndl_cp.load_state_dict(hndl_model.state_dict())
    cp_in = {k: v.clone().requires_grad_(True) for k, v in [("z", z0), ("t", t0), ("r", r0), ("v_z", vz0), ("v_t", vt0), ("c", c0)]}
    cp_out = hndl_cp(**cp_in)
    (cp_out["u"] - cp_out["u_tgt"].detach()).pow(2).mean().backward()
    torch.testing.assert_close(cp_out["u"], h_out["u"].detach(), **tol)
    torch.testing.assert_close(cp_out["du_dt"], h_out["du_dt"].detach(), **tol)
    torch.testing.assert_close(cp_in["z"].grad, h_in["z"].grad, **gtol)

    hndl_model.eval()
    prepared = hndl_model.prepare(backend="generated")
    em_strip = prepare_for_export(
        hndl_model, {"z": z0, "t": t0, "r": r0, "v_z": vz0, "v_t": vt0, "c": c0}, strip_checks=True
    )
    em_keep = prepare_for_export(
        hndl_model, {"z": z0, "t": t0, "r": r0, "v_z": vz0, "v_t": vt0, "c": c0}, strip_checks=False
    )
    gen = _compile_standalone(plan, hndl_model, device).eval()
    with torch.no_grad():
        ev = hndl_model(z=z0, t=t0, r=r0, v_z=vz0, v_t=vt0, c=c0)
        p_ev = prepared(z=z0, t=t0, r=r0, v_z=vz0, v_t=vt0, c=c0)
        es_ev = em_strip(z0, t0, r0, vz0, vt0, c0)
        ek_ev = em_keep(z0, t0, r0, vz0, vt0, c0)
        g_ev = gen(z0, t0, r0, vz0, vt0, c0)
        for cand in (p_ev, es_ev, ek_ev, g_ev):
            for key in ("u", "du_dt", "u_tgt"):
                torch.testing.assert_close(cand[key], ev[key], **tol)


# ==============================================================================
# 2. sCM / TrigFlow (Lu & Song, ICLR 2025, arXiv:2410.11081)
# ==============================================================================


class _RefTrigFlowDiT(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        self.t_fc1 = nn.Linear(dim, dim)
        self.t_fc2 = nn.Linear(dim, dim)
        self.c_fc1 = nn.Linear(dim, dim)
        self.c_fc2 = nn.Linear(dim, dim)
        self.blocks = nn.ModuleList([_RefDiTBlock(dim=dim, heads=4, ffn_hidden=64, grid=(4, 4)) for _ in range(2)])
        self.final_adaln = _RefAdaLNZero(dim, dim, gate=False)
        self.out_proj = nn.Linear(dim, dim)

    def f_net(self, x_t: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        t_feat = self.t_fc2(F.silu(self.t_fc1(_sinusoidal_embed(t, 32))))
        c_feat = self.c_fc2(F.silu(self.c_fc1(c)))
        cond = t_feat + c_feat
        h = x_t
        for blk in self.blocks:
            h = blk(h, cond)
        return self.out_proj(self.final_adaln(h, cond))

    def consistency_fn(self, x_t: torch.Tensor, t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        f_pred = self.f_net(x_t, t, c)
        sin_t = torch.sin(t).reshape(-1, 1, 1)
        cos_t = torch.cos(t).reshape(-1, 1, 1)
        return cos_t * x_t - sin_t * f_pred

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        dx_dt: torch.Tensor,
        ones_t: torch.Tensor,
        c: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        f_out, df_dt = func_jvp(
            lambda x_in, t_in: self.consistency_fn(x_in, t_in, c),
            (x_t, t),
            (dx_dt.detach(), ones_t.detach()),
        )
        return {"f": f_out, "df_dt": df_dt.detach()}


def _copy_scm_weights(ref: _RefTrigFlowDiT, hndl_model: nn.Module) -> None:
    fn_nodes = hndl_model.nodes["n_scm_jvp"].fn.nodes
    _copy_linear(ref.t_fc1, fn_nodes["n_t_fc1"])
    _copy_linear(ref.t_fc2, fn_nodes["n_t_fc2"])
    _copy_linear(ref.c_fc1, fn_nodes["n_c_fc1"])
    _copy_linear(ref.c_fc2, fn_nodes["n_c_fc2"])
    for idx, blk in enumerate(ref.blocks):
        _copy_dit_block(blk, fn_nodes, idx)
    _copy_linear(ref.final_adaln.modulation, fn_nodes["n_final_adaln"].modulation)
    _copy_linear(ref.out_proj, fn_nodes["n_out_proj"])


@pytest.mark.parametrize("device", DEVICES)
def test_scm_trigflow_tiny_parity_invariants_and_deployment(device):
    source, meta, kwargs = load_recipe("scm_trigflow_tiny")
    plan = resolve(source, **kwargs)
    hndl_model = build(plan, device=device, initialization_seed=23)
    _init_nonzero_adaln(hndl_model, seed=202)

    ref = _RefTrigFlowDiT(dim=32).to(device)
    assert sum(p.numel() for p in ref.parameters()) == meta["parameters"] == 40_832
    assert sum(p.numel() for p in hndl_model.parameters()) == meta["parameters"]
    _copy_scm_weights(ref, hndl_model)

    torch.manual_seed(77)
    x0 = torch.randn(2, 16, 32, device=device)
    noise = torch.randn(2, 16, 32, device=device)
    t0 = torch.tensor([[0.65], [1.05]], device=device)
    # Exact TrigFlow trajectory: x_t = cos(t)*x_0 + sin(t)*z, dx/dt = -sin(t)*x_0 + cos(t)*z
    xt0 = torch.cos(t0).reshape(-1, 1, 1) * x0 + torch.sin(t0).reshape(-1, 1, 1) * noise
    dxdt0 = -torch.sin(t0).reshape(-1, 1, 1) * x0 + torch.cos(t0).reshape(-1, 1, 1) * noise
    ones0 = torch.ones_like(t0)
    c0 = torch.randn(2, 32, device=device)

    tol = _tol(device)
    gtol = _grad_tol(device)

    # 1. Forward & sCM continuous-time tangent-consistency training gradient parity:
    # grad_theta L_sCM = grad_theta <f_theta(x_t, t, c), sg(df_theta/dt)>
    h_in = {k: v.clone().requires_grad_(True) for k, v in [("x_t", xt0), ("t", t0), ("dx_dt", dxdt0), ("ones_t", ones0), ("c", c0)]}
    r_in = {k: v.clone().requires_grad_(True) for k, v in [("x_t", xt0), ("t", t0), ("dx_dt", dxdt0), ("ones_t", ones0), ("c", c0)]}

    h_out = hndl_model(**h_in)
    r_out = ref(**r_in)
    torch.testing.assert_close(h_out["f"], r_out["f"], **tol)
    torch.testing.assert_close(h_out["df_dt"], r_out["df_dt"], **tol)
    assert h_out["f"].requires_grad and not h_out["df_dt"].requires_grad

    h_loss = (h_out["f"] * h_out["df_dt"]).mean()
    r_loss = (r_out["f"] * r_out["df_dt"]).mean()
    h_loss.backward()
    r_loss.backward()

    assert h_in["dx_dt"].grad is None and h_in["ones_t"].grad is None
    for key in ("x_t", "t", "c"):
        assert h_in[key].grad is not None and r_in[key].grad is not None
        torch.testing.assert_close(h_in[key].grad, r_in[key].grad, **gtol)

    fn_nodes = hndl_model.nodes["n_scm_jvp"].fn.nodes
    _assert_linear_grads(ref.t_fc1, fn_nodes["n_t_fc1"], gtol)
    _assert_linear_grads(ref.t_fc2, fn_nodes["n_t_fc2"], gtol)
    _assert_linear_grads(ref.c_fc1, fn_nodes["n_c_fc1"], gtol)
    _assert_linear_grads(ref.c_fc2, fn_nodes["n_c_fc2"], gtol)
    for idx, blk in enumerate(ref.blocks):
        _assert_dit_block_grads(blk, fn_nodes, idx, gtol)
    _assert_linear_grads(ref.final_adaln.modulation, fn_nodes["n_final_adaln"].modulation, gtol)
    _assert_linear_grads(ref.out_proj, fn_nodes["n_out_proj"], gtol)

    # 2. sCM / TrigFlow mathematical invariants:
    with torch.no_grad():
        # (a) Exact boundary condition at t = 0: f_theta(x_0, 0, c) == x_0 identically!
        t_zero = torch.zeros_like(t0)
        o_zero = hndl_model(x_t=x0, t=t_zero, dx_dt=noise, ones_t=ones0, c=c0)
        torch.testing.assert_close(o_zero["f"], x0, atol=1e-6, rtol=1e-6)

        # (b) Exact tangent at t = 0: df_theta/dt|_{t=0} == dx/dt - F_theta(x_0, 0, c)
        f_net_zero = ref.f_net(x0, t_zero, c0)
        torch.testing.assert_close(o_zero["df_dt"], noise - f_net_zero, **tol)

        # (c) Exact central finite-difference consistency along the TrigFlow curve x(t) = cos(t)*x0 + sin(t)*z
        eps = 1e-3
        tp, tm = t0 + eps, t0 - eps
        xt_p = torch.cos(tp).reshape(-1, 1, 1) * x0 + torch.sin(tp).reshape(-1, 1, 1) * noise
        xt_m = torch.cos(tm).reshape(-1, 1, 1) * x0 + torch.sin(tm).reshape(-1, 1, 1) * noise
        o_p = hndl_model(x_t=xt_p, t=tp, dx_dt=dxdt0, ones_t=ones0, c=c0)
        o_m = hndl_model(x_t=xt_m, t=tm, dx_dt=dxdt0, ones_t=ones0, c=c0)
        fd_df_dt = (o_p["f"] - o_m["f"]) / (2.0 * eps)
        torch.testing.assert_close(h_out["df_dt"].detach(), fd_df_dt, atol=3e-3, rtol=3e-3)

        # (d) Exact product-rule identity: df/dt = -sin(t)*x_t + cos(t)*dx/dt - cos(t)*F - sin(t)*dF/dt
        f_val, df_net = func_jvp(lambda xin, tin: ref.f_net(xin, tin, c0), (xt0, t0), (dxdt0, ones0))
        sin_bc, cos_bc = torch.sin(t0).reshape(-1, 1, 1), torch.cos(t0).reshape(-1, 1, 1)
        expected_df_dt = -sin_bc * xt0 + cos_bc * dxdt0 - cos_bc * f_val - sin_bc * df_net
        torch.testing.assert_close(h_out["df_dt"].detach(), expected_df_dt, **tol)

    # 3. checkpoint=True, prepare(), prepare_for_export(), and standalone codegen parity
    hndl_cp = build(plan, device=device, initialization_seed=23, checkpoint=True)
    hndl_cp.load_state_dict(hndl_model.state_dict())
    cp_in = {k: v.clone().requires_grad_(True) for k, v in [("x_t", xt0), ("t", t0), ("dx_dt", dxdt0), ("ones_t", ones0), ("c", c0)]}
    cp_out = hndl_cp(**cp_in)
    (cp_out["f"] * cp_out["df_dt"]).mean().backward()
    torch.testing.assert_close(cp_out["f"], h_out["f"].detach(), **tol)
    torch.testing.assert_close(cp_out["df_dt"], h_out["df_dt"].detach(), **tol)
    torch.testing.assert_close(cp_in["x_t"].grad, h_in["x_t"].grad, **gtol)

    hndl_model.eval()
    prepared = hndl_model.prepare(backend="generated")
    em_strip = prepare_for_export(
        hndl_model, {"x_t": xt0, "t": t0, "dx_dt": dxdt0, "ones_t": ones0, "c": c0}, strip_checks=True
    )
    em_keep = prepare_for_export(
        hndl_model, {"x_t": xt0, "t": t0, "dx_dt": dxdt0, "ones_t": ones0, "c": c0}, strip_checks=False
    )
    gen = _compile_standalone(plan, hndl_model, device).eval()
    with torch.no_grad():
        ev = hndl_model(x_t=xt0, t=t0, dx_dt=dxdt0, ones_t=ones0, c=c0)
        p_ev = prepared(x_t=xt0, t=t0, dx_dt=dxdt0, ones_t=ones0, c=c0)
        es_ev = em_strip(xt0, t0, dxdt0, ones0, c0)
        ek_ev = em_keep(xt0, t0, dxdt0, ones0, c0)
        g_ev = gen(xt0, t0, dxdt0, ones0, c0)
        for cand in (p_ev, es_ev, ek_ev, g_ev):
            torch.testing.assert_close(cand["f"], ev["f"], **tol)
            torch.testing.assert_close(cand["df_dt"], ev["df_dt"], **tol)
