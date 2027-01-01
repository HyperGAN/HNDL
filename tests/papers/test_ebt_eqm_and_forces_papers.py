"""Exact forward, 2nd-order bi-level backward, mathematical-invariant, PreparedNetwork,
prepare_for_export, and standalone-codegen parity tests against independent textbook
PyTorch ``nn.Module`` references for 3 frontier paradigms unlocked by ``input_grad``
(``grad_block@1``):

1. Energy-Based Transformers (EBT — Gladstone et al., 2025, arXiv:2507.02092)
2. Equilibrium Matching Explicit Energy (EqM-E — Wang & Du, 2025, arXiv:2510.02300)
3. Conservative E(3)-Equivariant Molecular Force Fields (EGNN + input_grad)
"""

from __future__ import annotations

from contextlib import nullcontext
import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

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


def _apply_rope_1d(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Textbook 1D axial RoPE matching HNDL's RoPE (half-split rotate_half)."""
    # x: [B, H, T, Dh]
    t = x.shape[2]
    dh = x.shape[3]
    half = dh // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, dh, 2, device=x.device, dtype=torch.float32) / dh))
    pos = torch.arange(t, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().to(x.dtype)[None, None, :, :]
    sin = freqs.sin().to(x.dtype)[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class _RefTransformerBlock(nn.Module):
    """Independent textbook Pre-RMSNorm + RoPE + SwiGLU Transformer block."""

    def __init__(self, dim: int = 32, heads: int = 4, hidden: int = 64):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.RMSNorm(dim, eps=1e-6)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.RMSNorm(dim, eps=1e-6)
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        q = _apply_rope_1d(self.q_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2))
        k = _apply_rope_1d(self.k_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2))
        v = self.v_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.o_proj(attn.transpose(1, 2).reshape(b, t, d))
        h2 = self.norm2(x)
        x = x + self.down(F.silu(self.gate(h2)) * self.up(h2))
        return x


def _copy_tf_block(ref_blk: _RefTransformerBlock, hndl_blk) -> None:
    _copy_rms_norm(ref_blk.norm1, hndl_blk.norm1)
    _copy_rms_norm(ref_blk.norm2, hndl_blk.norm2)
    _copy_linear(ref_blk.q_proj, hndl_blk.attn.q_proj)
    _copy_linear(ref_blk.k_proj, hndl_blk.attn.k_proj)
    _copy_linear(ref_blk.v_proj, hndl_blk.attn.v_proj)
    _copy_linear(ref_blk.o_proj, hndl_blk.attn.o_proj)
    _copy_linear(ref_blk.gate, hndl_blk.ffn.gate)
    _copy_linear(ref_blk.up, hndl_blk.ffn.up)
    _copy_linear(ref_blk.down, hndl_blk.ffn.down)


def _assert_tf_block_grads(ref_blk: _RefTransformerBlock, hndl_blk, tol: dict[str, float]) -> None:
    _assert_rms_grads(ref_blk.norm1, hndl_blk.norm1, tol)
    _assert_rms_grads(ref_blk.norm2, hndl_blk.norm2, tol)
    _assert_linear_grads(ref_blk.q_proj, hndl_blk.attn.q_proj, tol)
    _assert_linear_grads(ref_blk.k_proj, hndl_blk.attn.k_proj, tol)
    _assert_linear_grads(ref_blk.v_proj, hndl_blk.attn.v_proj, tol)
    _assert_linear_grads(ref_blk.o_proj, hndl_blk.attn.o_proj, tol)
    _assert_linear_grads(ref_blk.gate, hndl_blk.ffn.gate, tol)
    _assert_linear_grads(ref_blk.up, hndl_blk.ffn.up, tol)
    _assert_linear_grads(ref_blk.down, hndl_blk.ffn.down, tol)


# ==============================================================================
# 1. Energy-Based Transformer (EBT — Gladstone et al., arXiv:2507.02092)
# ==============================================================================


class ReferenceEBT(nn.Module):
    """Independent textbook PyTorch Energy-Based Transformer (Gladstone et al., 2025)."""

    def __init__(self, dim: int = 32, heads: int = 4, hidden: int = 64, steps: int = 3, step_size: float = 0.1):
        super().__init__()
        self.steps = steps
        self.step_size = step_size
        self.tf0 = _RefTransformerBlock(dim, heads, hidden)
        self.tf1 = _RefTransformerBlock(dim, heads, hidden)
        self.final_norm = nn.RMSNorm(dim, eps=1e-6)
        self.energy_head = nn.Linear(dim, 1, bias=False)

    def energy(self, z_cand: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        h = torch.cat((ctx, z_cand), dim=1)
        h = self.tf0(h)
        h = self.tf1(h)
        h = self.final_norm(h)
        return self.energy_head(h.mean(dim=1))

    def forward(self, x: torch.Tensor, z: torch.Tensor, *, steps: int | None = None) -> torch.Tensor:
        n_steps = self.steps if steps is None else steps
        cg = torch.is_grad_enabled()
        z_cur = z
        for _ in range(n_steps):
            with torch.enable_grad():
                z_req = z_cur if (cg and z_cur.requires_grad) else z_cur.detach().requires_grad_(True)
                ctx_in = x if cg else x.detach()
                with sdpa_kernel(SDPBackend.MATH) if cg else nullcontext():
                    e = self.energy(z_req, ctx_in)
                    g = torch.autograd.grad(e.sum(), z_req, create_graph=cg, retain_graph=cg)[0]
                if not cg:
                    g = g.detach()
            z_cur = z_cur - self.step_size * g
        return z_cur


def _copy_ebt_weights(ref: ReferenceEBT, hndl_model) -> None:
    fn = hndl_model["ebt_loop"].body["energy_grad"].fn
    _copy_tf_block(ref.tf0, fn["tf0"])
    _copy_tf_block(ref.tf1, fn["tf1"])
    _copy_rms_norm(ref.final_norm, fn["final_norm"])
    _copy_linear(ref.energy_head, fn["energy_head"])


class TestEnergyBasedTransformerPaper:
    @pytest.mark.parametrize("device", DEVICES)
    def test_ebt_forward_bilevel_backward_prepare_export_and_standalone_parity(self, device):
        source, meta, kwargs = load_recipe("ebt_tiny")
        plan = resolve(source, **kwargs)
        hm = build(plan, device=device, initialization_seed=17)
        ref = ReferenceEBT().to(device=device)
        assert sum(p.numel() for p in hm.parameters()) == sum(p.numel() for p in ref.parameters()) == meta["parameters"]
        _copy_ebt_weights(ref, hm)

        gen = torch.Generator(device=device).manual_seed(42)
        x_h = torch.randn(2, 8, 32, device=device, generator=gen, requires_grad=True)
        z_h = torch.randn(2, 8, 32, device=device, generator=gen, requires_grad=True)
        x_r = x_h.detach().clone().requires_grad_(True)
        z_r = z_h.detach().clone().requires_grad_(True)

        y_h = hm(x=x_h, z=z_h)["output"]
        y_r = ref(x_r, z_r)
        torch.testing.assert_close(y_h, y_r, **_tol(device))

        # Full 2nd-order bi-level outer BPTT gradient parity through K=3 Transformer energy GD steps!
        target = torch.randn_like(y_h.detach())
        F.mse_loss(y_h, target).backward()
        F.mse_loss(y_r, target).backward()

        gtol = _grad_tol(device)
        torch.testing.assert_close(x_h.grad, x_r.grad, **gtol)
        torch.testing.assert_close(z_h.grad, z_r.grad, **gtol)
        fn = hm["ebt_loop"].body["energy_grad"].fn
        _assert_tf_block_grads(ref.tf0, fn["tf0"], gtol)
        _assert_tf_block_grads(ref.tf1, fn["tf1"], gtol)
        _assert_rms_grads(ref.final_norm, fn["final_norm"], gtol)
        _assert_linear_grads(ref.energy_head, fn["energy_head"], gtol)

        # PreparedNetwork, prepare_for_export, and standalone zero-HNDL codegen parity
        hm.eval()
        ref.eval()
        xd, zd = x_h.detach(), z_h.detach()
        prep = hm.prepare(backend="generated")
        em = prepare_for_export(hm, {"x": xd, "z": zd})
        standalone = _compile_standalone(plan, hm, device)
        standalone.eval()
        with torch.no_grad():
            full = hm(x=xd, z=zd)["output"]
            torch.testing.assert_close(prep(x=xd, z=zd)["output"], full, **_tol(device))
            torch.testing.assert_close(em(xd, zd), full, **_tol(device))
            torch.testing.assert_close(standalone(xd, zd), full, **_tol(device))

        # Standalone also matches 2nd-order outer parameter gradients in training mode!
        standalone.train()
        standalone.zero_grad()
        x_s = xd.clone().requires_grad_(True)
        z_s = zd.clone().requires_grad_(True)
        F.mse_loss(standalone(x_s, z_s), target).backward()
        torch.testing.assert_close(x_s.grad, x_r.grad, **gtol)
        torch.testing.assert_close(z_s.grad, z_r.grad, **gtol)

    @pytest.mark.parametrize("device", DEVICES)
    def test_ebt_energy_descent_and_test_time_compute_scaling(self, device):
        source, _, kwargs = load_recipe("ebt_tiny")
        plan = resolve(source, **kwargs)
        hm = build(plan, device=device, initialization_seed=29).eval()
        ref = ReferenceEBT().to(device=device).eval()
        _copy_ebt_weights(ref, hm)

        gen = torch.Generator(device=device).manual_seed(7)
        x = torch.randn(3, 8, 32, device=device, generator=gen)
        z = torch.randn(3, 8, 32, device=device, generator=gen)

        # Runtime loop_steps test-time compute scaling matches ReferenceEBT across k=1,3,6
        # AND monotonically lowers the compatibility energy E_theta(x, z_k)!
        energies = []
        with torch.no_grad():
            energies.append(ref.energy(z, x).mean().item())
            for k in (1, 3, 6):
                trace: dict = {}
                zk_h = hm(x=x, z=z, loop_steps=k, loop_trace=trace)["output"]
                zk_r = ref(x, z, steps=k)
                assert len(trace["ebt_loop"]) == k
                torch.testing.assert_close(zk_h, zk_r, **_tol(device))
                energies.append(ref.energy(zk_h, x).mean().item())
        assert energies[1] < energies[0]
        assert energies[2] < energies[1]
        assert energies[3] < energies[2]


# ==============================================================================
# 2. Equilibrium Matching Explicit Energy (EqM-E — Wang & Du, arXiv:2510.02300)
# ==============================================================================


class ReferenceEqME(nn.Module):
    """Independent textbook PyTorch EqM-E explicit energy + NAGD adaptive halting."""

    def __init__(
        self,
        dim: int = 32,
        heads: int = 4,
        hidden: int = 64,
        steps: int = 3,
        momentum: float = 0.35,
        step_size: float = 0.1,
        halt_threshold: float = 0.95,
    ):
        super().__init__()
        self.steps = steps
        self.momentum = momentum
        self.step_size = step_size
        self.halt_threshold = halt_threshold
        self.adaln_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaln_mod = nn.Linear(dim, 3 * dim, bias=True)
        self.tf0 = _RefTransformerBlock(dim, heads, hidden)
        self.final_norm = nn.RMSNorm(dim, eps=1e-6)
        self.energy_proj = nn.Linear(dim, dim, bias=False)

    def energy(self, z_in: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.adaln_mod(F.silu(c)).chunk(3, dim=-1)
        h = self.adaln_norm(z_in) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        h = self.tf0(h)
        h = h + z_in * gate.unsqueeze(1)
        h = self.final_norm(h)
        phi = self.energy_proj(h)
        return (z_in * phi).mean(dim=2).mean(dim=1, keepdim=True)

    def forward(self, z: torch.Tensor, cond: torch.Tensor, *, steps: int | None = None) -> torch.Tensor:
        n_steps = self.steps if steps is None else steps
        cg = torch.is_grad_enabled()
        z_cur = z
        v_cur = torch.zeros_like(z)
        use_early = not self.training
        rem = None
        accum_z = None
        cum_halt = None
        halted = None

        for step_idx in range(n_steps):
            z_look = z_cur + self.momentum * v_cur
            with torch.enable_grad():
                z_req = z_look if (cg and z_look.requires_grad) else z_look.detach().requires_grad_(True)
                c_in = cond if cg else cond.detach()
                with sdpa_kernel(SDPBackend.MATH) if cg else nullcontext():
                    e = self.energy(z_req, c_in)
                    g = torch.autograd.grad(e.sum(), z_req, create_graph=cg, retain_graph=cg)[0]
                if not cg:
                    g = g.detach()
            v_next = self.momentum * v_cur - self.step_size * g
            z_next = z_cur + v_next
            g_sq = (g * g).mean(dim=2).mean(dim=1, keepdim=True)
            h_prob = torch.sigmoid(-5.0 * g_sq).clamp(0.0, 1.0)

            if use_early:
                if rem is None:
                    rem = torch.ones_like(h_prob)
                    cum_halt = torch.zeros_like(h_prob)
                    halted = torch.zeros(h_prob.shape, dtype=torch.bool, device=h_prob.device)
                already = halted
                mask = already.unsqueeze(-1)
                z_cur = torch.where(mask, z_cur, z_next)
                v_cur = torch.where(mask, v_cur, v_next)
                p_t = rem * h_prob
                cum_halt = cum_halt + p_t
                rem = rem - p_t
                halted = already | (cum_halt >= self.halt_threshold)
                if bool(halted.all().item()):
                    break
            else:
                if rem is None:
                    rem = torch.ones_like(h_prob)
                if step_idx < n_steps - 1:
                    p_t = rem * h_prob
                    rem = rem - p_t
                else:
                    p_t = rem
                w = p_t.unsqueeze(-1)
                accum_z = w * z_next if accum_z is None else accum_z + w * z_next
                z_cur = z_next
                v_cur = v_next

        return z_cur if use_early else accum_z


def _copy_eqm_weights(ref: ReferenceEqME, hndl_model) -> None:
    fn = hndl_model["eqm_loop"].body["energy_grad"].fn
    _copy_linear(ref.adaln_mod, fn["adaln"].modulation)
    _copy_tf_block(ref.tf0, fn["tf0"])
    _copy_rms_norm(ref.final_norm, fn["final_norm"])
    _copy_linear(ref.energy_proj, fn["energy_proj"])


def _perturb_zero_inits(model: nn.Module, seed: int = 123) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "modulation" in name or p.abs().max().item() == 0.0:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32).to(device=p.device, dtype=p.dtype) * 0.2)


class TestEquilibriumMatchingEnergyPaper:
    @pytest.mark.parametrize("device", DEVICES)
    def test_eqm_train_eval_bilevel_grads_prepare_export_and_standalone_parity(self, device):
        source, meta, kwargs = load_recipe("eqm_energy_tiny")
        plan = resolve(source, **kwargs)
        hm = build(plan, device=device, initialization_seed=23)
        _perturb_zero_inits(hm)
        ref = ReferenceEqME().to(device=device)
        assert sum(p.numel() for p in hm.parameters()) == sum(p.numel() for p in ref.parameters()) == meta["parameters"]
        _copy_eqm_weights(ref, hm)

        gen = torch.Generator(device=device).manual_seed(51)
        z_h = torch.randn(2, 8, 32, device=device, generator=gen, requires_grad=True)
        c_h = torch.randn(2, 32, device=device, generator=gen, requires_grad=True)
        z_r = z_h.detach().clone().requires_grad_(True)
        c_r = c_h.detach().clone().requires_grad_(True)

        # Training mode (differentiable ponder NAGD + 2nd-order bi-level outer BPTT!)
        hm.train()
        ref.train()
        y_h = hm(z=z_h, cond=c_h)["output"]
        y_r = ref(z_r, c_r)
        torch.testing.assert_close(y_h, y_r, **_tol(device))

        target = torch.randn_like(y_h.detach())
        F.mse_loss(y_h, target).backward()
        F.mse_loss(y_r, target).backward()

        gtol = _grad_tol(device)
        torch.testing.assert_close(z_h.grad, z_r.grad, **gtol)
        torch.testing.assert_close(c_h.grad, c_r.grad, **gtol)
        fn = hm["eqm_loop"].body["energy_grad"].fn
        _assert_linear_grads(ref.adaln_mod, fn["adaln"].modulation, gtol)
        _assert_tf_block_grads(ref.tf0, fn["tf0"], gtol)
        _assert_rms_grads(ref.final_norm, fn["final_norm"], gtol)
        _assert_linear_grads(ref.energy_proj, fn["energy_proj"], gtol)

        # Eval mode (early_exit NAGD) + PreparedNetwork + prepare_for_export + standalone codegen
        hm.eval()
        ref.eval()
        zd, cd = z_h.detach(), c_h.detach()
        prep = hm.prepare(backend="generated")
        em = prepare_for_export(hm, {"z": zd, "cond": cd})
        standalone = _compile_standalone(plan, hm, device)
        standalone.eval()
        with torch.no_grad():
            full = hm(z=zd, cond=cd)["output"]
            torch.testing.assert_close(full, ref(zd, cd), **_tol(device))
            torch.testing.assert_close(prep(z=zd, cond=cd)["output"], full, **_tol(device))
            torch.testing.assert_close(em(zd, cd), full, **_tol(device))
            torch.testing.assert_close(standalone(zd, cd), full, **_tol(device))

    def test_eqm_energy_gradient_consistency_hessian_symmetry_and_early_exit(self):
        source, _, kwargs = load_recipe("eqm_energy_tiny")
        plan = resolve(source, **kwargs)
        hm = build(plan, device="cpu", initialization_seed=37).double().eval()
        _perturb_zero_inits(hm)

        grad_block = hm["eqm_loop"].body["energy_grad"]
        torch.manual_seed(11)
        z = torch.randn(1, 8, 32, dtype=torch.float64)
        c = torch.randn(1, 32, dtype=torch.float64)

        # 1. Exact energy-gradient consistency vs central finite differences
        with torch.no_grad():
            e0, g0 = grad_block(z, c)
        eps = 1e-6
        direction = torch.randn_like(z)
        with torch.no_grad():
            ep, _ = grad_block(z + eps * direction, c)
            em, _ = grad_block(z - eps * direction, c)
        fd_directional = ((ep - em) / (2 * eps)).item()
        analytic_directional = (g0 * direction).sum().item()
        assert math.isclose(analytic_directional, fd_directional, rel_tol=1e-7, abs_tol=1e-8)

        # 2. Curl-free conservative field check: Hessian of explicit energy is strictly symmetric
        #    (v1^T H v2 == v2^T H v1)!
        v1 = torch.randn_like(z)
        v2 = torch.randn_like(z)
        z_var = z.clone().requires_grad_(True)
        with sdpa_kernel(SDPBackend.MATH):
            _, g_var = grad_block(z_var, c)
            hv1 = torch.autograd.grad((g_var * v1).sum(), z_var, retain_graph=True)[0]
            hv2 = torch.autograd.grad((g_var * v2).sum(), z_var)[0]
        torch.testing.assert_close((hv1 * v2).sum(), (hv2 * v1).sum(), atol=1e-10, rtol=1e-10)

        # 3. Adaptive early_exit halts before loop_steps=10 when gradient norm is tiny
        hm_f32 = build(plan, device="cpu", initialization_seed=37).eval()
        with torch.no_grad():
            hm_f32["eqm_loop"].body["energy_grad"].fn["energy_proj"].weight.mul_(1e-4)
        trace: dict = {}
        with torch.no_grad():
            hm_f32(z=torch.randn(2, 8, 32), cond=torch.randn(2, 32), loop_steps=10, loop_trace=trace)
        assert len(trace["eqm_loop"]) < 10


# ==============================================================================
# 3. Conservative E(3)-Equivariant Force Field (EGNN + input_grad)
# ==============================================================================


class _RefInvEGNNLayer(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        self.edge_fc1 = nn.Linear(2 * dim + 1, dim, bias=True)
        self.edge_fc2 = nn.Linear(dim, dim, bias=True)
        self.node_fc1 = nn.Linear(2 * dim, dim, bias=True)
        self.node_fc2 = nn.Linear(dim, dim, bias=True)

    def forward(self, h: torch.Tensor, d2: torch.Tensor) -> torch.Tensor:
        b, n, d = h.shape
        hi = h.unsqueeze(2).expand(b, n, n, d)
        hj = h.unsqueeze(1).expand(b, n, n, d)
        edge_in = torch.cat((hi, hj, d2), dim=-1)
        m = F.silu(self.edge_fc1(edge_in))
        m = F.silu(self.edge_fc2(m))
        m_agg = m.sum(dim=2)
        h_delta = self.node_fc2(F.silu(self.node_fc1(torch.cat((h, m_agg), dim=-1))))
        return h + h_delta


class ReferenceEGNNForceField(nn.Module):
    """Independent textbook E(3)-invariant EGNN energy with conservative forces F = -grad_x E."""

    def __init__(self, dim: int = 32):
        super().__init__()
        self.layer0 = _RefInvEGNNLayer(dim)
        self.layer1 = _RefInvEGNNLayer(dim)
        self.readout_fc1 = nn.Linear(dim, dim, bias=True)
        self.readout_fc2 = nn.Linear(dim, 1, bias=True)

    def potential_energy(self, h: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        dx = coords.unsqueeze(2) - coords.unsqueeze(1)
        d2 = (dx * dx).sum(dim=-1, keepdim=True)
        h1 = self.layer0(h, d2)
        h2 = self.layer1(h1, d2)
        node_e = self.readout_fc2(F.silu(self.readout_fc1(h2)))
        return node_e.sum(dim=1)

    def forward(self, h: torch.Tensor, coords: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cg = torch.is_grad_enabled()
        with torch.enable_grad():
            x_req = coords if (cg and coords.requires_grad) else coords.detach().requires_grad_(True)
            h_in = h if cg else h.detach()
            energy = self.potential_energy(h_in, x_req)
            neg_force = torch.autograd.grad(energy.sum(), x_req, create_graph=cg, retain_graph=cg)[0]
            if not cg:
                energy = energy.detach()
                neg_force = neg_force.detach()
        return energy, -neg_force


def _copy_egnn_force_weights(ref: ReferenceEGNNForceField, hndl_model) -> None:
    fn = hndl_model["conservative_force"].fn
    for idx, ref_layer in enumerate((ref.layer0, ref.layer1)):
        pfx = f"layer{idx}_"
        _copy_linear(ref_layer.edge_fc1, fn[f"{pfx}edge_fc1_proj"])
        _copy_linear(ref_layer.edge_fc2, fn[f"{pfx}edge_fc2_proj"])
        _copy_linear(ref_layer.node_fc1, fn[f"{pfx}node_fc1"])
        _copy_linear(ref_layer.node_fc2, fn[f"{pfx}node_fc2"])
    _copy_linear(ref.readout_fc1, fn["readout_fc1"])
    _copy_linear(ref.readout_fc2, fn["readout_fc2"])


def _assert_egnn_force_grads(ref: ReferenceEGNNForceField, hndl_model, tol: dict[str, float]) -> None:
    fn = hndl_model["conservative_force"].fn
    for idx, ref_layer in enumerate((ref.layer0, ref.layer1)):
        pfx = f"layer{idx}_"
        _assert_linear_grads(ref_layer.edge_fc1, fn[f"{pfx}edge_fc1_proj"], tol)
        _assert_linear_grads(ref_layer.edge_fc2, fn[f"{pfx}edge_fc2_proj"], tol)
        _assert_linear_grads(ref_layer.node_fc1, fn[f"{pfx}node_fc1"], tol)
        _assert_linear_grads(ref_layer.node_fc2, fn[f"{pfx}node_fc2"], tol)
    _assert_linear_grads(ref.readout_fc1, fn["readout_fc1"], tol)
    _assert_linear_grads(ref.readout_fc2, fn["readout_fc2"], tol)


def _random_so3(dtype: torch.dtype, device: str, seed: int = 101) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    a = torch.randn(3, 3, device=device, dtype=dtype, generator=gen)
    q, r = torch.linalg.qr(a)
    d = torch.sign(torch.diag(r))
    d = torch.where(d == 0, torch.ones_like(d), d)
    q = q * d.unsqueeze(0)
    if torch.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


class TestConservativeEGNNForceFieldPaper:
    @pytest.mark.parametrize("device", DEVICES)
    def test_egnn_force_matching_forward_2nd_order_backward_prepare_export_and_standalone(self, device):
        source, meta, kwargs = load_recipe("egnn_force_tiny")
        plan = resolve(source, **kwargs)
        hm = build(plan, device=device, initialization_seed=19)
        ref = ReferenceEGNNForceField().to(device=device)
        assert sum(p.numel() for p in hm.parameters()) == sum(p.numel() for p in ref.parameters()) == meta["parameters"]
        _copy_egnn_force_weights(ref, hm)

        gen = torch.Generator(device=device).manual_seed(77)
        h_h = torch.randn(2, 12, 32, device=device, generator=gen, requires_grad=True)
        x_h = torch.randn(2, 12, 3, device=device, generator=gen, requires_grad=True)
        h_r = h_h.detach().clone().requires_grad_(True)
        x_r = x_h.detach().clone().requires_grad_(True)

        out_h = hm(h=h_h, coords=x_h)
        e_r, f_r = ref(h_r, x_r)
        torch.testing.assert_close(out_h["energy"], e_r, **_tol(device))
        torch.testing.assert_close(out_h["force"], f_r, **_tol(device))

        # Joint energy + 2nd-order force-matching outer BPTT gradient parity!
        e_target = torch.randn_like(e_r.detach())
        f_target = torch.randn_like(f_r.detach())
        loss_h = F.mse_loss(out_h["energy"], e_target) + 2.5 * F.mse_loss(out_h["force"], f_target)
        loss_r = F.mse_loss(e_r, e_target) + 2.5 * F.mse_loss(f_r, f_target)
        loss_h.backward()
        loss_r.backward()

        gtol = _grad_tol(device)
        torch.testing.assert_close(h_h.grad, h_r.grad, **gtol)
        torch.testing.assert_close(x_h.grad, x_r.grad, **gtol)
        _assert_egnn_force_grads(ref, hm, gtol)

        # PreparedNetwork, prepare_for_export, and standalone codegen parity (eval + 2nd-order train!)
        hm.eval()
        hd, xd = h_h.detach(), x_h.detach()
        prep = hm.prepare(backend="generated")
        em = prepare_for_export(hm, {"h": hd, "coords": xd})
        standalone = _compile_standalone(plan, hm, device)
        standalone.eval()
        with torch.no_grad():
            full = hm(h=hd, coords=xd)
            p_out = prep(h=hd, coords=xd)
            e_out = em(hd, xd)
            s_out = standalone(hd, xd)
            for k in ("energy", "force"):
                torch.testing.assert_close(p_out[k], full[k], **_tol(device))
                torch.testing.assert_close(e_out[k], full[k], **_tol(device))
                torch.testing.assert_close(s_out[k], full[k], **_tol(device))

        # Standalone 2nd-order force-matching backward matches reference!
        standalone.train()
        standalone.zero_grad()
        h_s = hd.clone().requires_grad_(True)
        x_s = xd.clone().requires_grad_(True)
        s_tr = standalone(h_s, x_s)
        (F.mse_loss(s_tr["energy"], e_target) + 2.5 * F.mse_loss(s_tr["force"], f_target)).backward()
        torch.testing.assert_close(h_s.grad, h_r.grad, **gtol)
        torch.testing.assert_close(x_s.grad, x_r.grad, **gtol)

    @pytest.mark.parametrize("device", DEVICES)
    def test_egnn_exact_so3_translation_equivariance_newtons_third_law_and_conservation(self, device):
        source, _, kwargs = load_recipe("egnn_force_tiny")
        plan = resolve(source, **kwargs)
        hm = build(plan, device=device, initialization_seed=55).double().eval()

        gen = torch.Generator(device=device).manual_seed(88)
        h = torch.randn(3, 12, 32, device=device, dtype=torch.float64, generator=gen)
        coords = torch.randn(3, 12, 3, device=device, dtype=torch.float64, generator=gen)
        rot = _random_so3(torch.float64, device, seed=101)
        shift = torch.randn(3, 1, 3, device=device, dtype=torch.float64, generator=gen) * 5.0
        coords_rot_shift = torch.matmul(coords, rot) + shift

        with torch.no_grad():
            base = hm(h=h, coords=coords)
            transformed = hm(h=h, coords=coords_rot_shift)

            # 1. Exact E(3) energy invariance: E(h, x R + t) == E(h, x)
            torch.testing.assert_close(transformed["energy"], base["energy"], atol=1e-11, rtol=1e-11)

            # 2. Exact SO(3) + translation force equivariance: F(h, x R + t) == F(h, x) R
            torch.testing.assert_close(
                transformed["force"],
                torch.matmul(base["force"], rot),
                atol=1e-11,
                rtol=1e-11,
            )

            # 3. Exact Newton's 3rd Law (conservation of linear momentum): sum_i F_i == 0
            net_force = base["force"].sum(dim=1)
            torch.testing.assert_close(net_force, torch.zeros_like(net_force), atol=1e-11, rtol=1e-11)

            # 4. Exact conservation of angular momentum (zero net torque): sum_i (x_i x F_i) == 0
            net_torque = torch.linalg.cross(coords, base["force"], dim=-1).sum(dim=1)
            torch.testing.assert_close(net_torque, torch.zeros_like(net_torque), atol=1e-11, rtol=1e-11)

            # 5. Exact conservative path integral: E(x_b) - E(x_a) == -integral_0^1 F(x(s)) . (x_b - x_a) ds
            coords_b = coords + 0.25 * torch.randn(3, 12, 3, device=device, dtype=torch.float64, generator=gen)
            delta = coords_b - coords
            n_quad = 32  # composite Simpson's rule (exact for smooth potentials)
            s_vals = torch.linspace(0.0, 1.0, n_quad + 1, device=device, dtype=torch.float64)
            weights = torch.full((n_quad + 1,), 2.0, device=device, dtype=torch.float64)
            weights[0] = weights[-1] = 1.0
            weights[1:-1:2] = 4.0
            weights = weights / (3.0 * n_quad)
            work = torch.zeros(3, 1, device=device, dtype=torch.float64)
            for s, w in zip(s_vals, weights):
                f_s = hm(h=h, coords=coords + s * delta)["force"]
                work = work + w * (f_s * delta).sum(dim=(1, 2), keepdim=False).unsqueeze(-1)
            delta_e = hm(h=h, coords=coords_b)["energy"] - base["energy"]
            torch.testing.assert_close(-work, delta_e, atol=1e-9, rtol=1e-9)
