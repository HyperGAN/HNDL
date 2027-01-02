"""Exact forward, backward, PreparedNetwork, prepare_for_export, standalone-export,
and mathematical-invariant parity tests against independent textbook PyTorch
``nn.Module`` references for 4 pairwise & scientific frontier papers:

1. AlphaFold 3 / Boltz-2 Pairformer (Abramson et al., Nature 2024; Passaro et al., bioRxiv 2025)
2. TabPFN v2 (Hollmann et al., Nature 2025) — with explicit zero test-row leakage Jacobian & permutation equivariance
3. Transolver / Transolver++ (Wu et al., ICML 2024; Luo et al., ICML 2025) — Physics-Attention soft slice/deslice
4. EGNN (Satorras et al., ICML 2021, arXiv:2102.09844) — with exact SO(3)+translation equivariance & conservative-force check
"""

import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hndl import resolve
from hndl.export import prepare_for_export
from hndl.torch import build
from tests._network_examples import load as load_recipe

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _tol(device):
    return {"atol": 2e-5, "rtol": 1e-4} if device == "cuda:0" else {"atol": 1e-5, "rtol": 1e-4}


def _compile_standalone(plan, reference_model, device):
    src = plan.to_python_source()
    assert "import hndl" not in src
    ns = {}
    exec(src, ns)
    gen = ns["Model"]().to(device=device).eval()
    gen.load_state_dict(reference_model.state_dict())
    return gen


def _assert_prepared_export_and_standalone(plan, hndl_model, inputs, device):
    tol = _tol(device)
    hndl_model.eval()
    prepared = hndl_model.prepare()
    standalone = _compile_standalone(plan, hndl_model, device)
    args = inputs if isinstance(inputs, tuple) else (inputs,)
    exported = prepare_for_export(hndl_model, args)
    with torch.no_grad():
        full = hndl_model(*args)
        p_out = prepared(*args)
        e_out = exported(*args)
        s_out = standalone(*args)
        if isinstance(full, dict):
            for k in full:
                torch.testing.assert_close(p_out[k], full[k], **tol)
                torch.testing.assert_close(e_out[k], full[k], **tol)
                torch.testing.assert_close(s_out[k], full[k], **tol)
        else:
            torch.testing.assert_close(p_out, full, **tol)
            torch.testing.assert_close(e_out, full, **tol)
            torch.testing.assert_close(s_out, full, **tol)


def _copy_linear(dst: nn.Linear, src: nn.Linear) -> None:
    with torch.no_grad():
        dst.weight.copy_(src.weight)
        if dst.bias is not None:
            dst.bias.copy_(src.bias)


def _copy_ln(dst: nn.LayerNorm, src: nn.LayerNorm) -> None:
    with torch.no_grad():
        dst.weight.copy_(src.weight)
        dst.bias.copy_(src.bias)


def _assert_linear_grads(dst: nn.Linear, src: nn.Linear, tol: dict) -> None:
    torch.testing.assert_close(src.weight.grad, dst.weight.grad, **tol)
    if dst.bias is not None:
        torch.testing.assert_close(src.bias.grad, dst.bias.grad, **tol)


def _assert_ln_grads(dst: nn.LayerNorm, src: nn.LayerNorm, tol: dict) -> None:
    torch.testing.assert_close(src.weight.grad, dst.weight.grad, **tol)
    torch.testing.assert_close(src.bias.grad, dst.bias.grad, **tol)


# ---------------------------------------------------------------------------
# 1. AlphaFold 3 / Boltz-2 Pairformer + Outer Product Mean
# ---------------------------------------------------------------------------


class _RefSwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class _RefTriMul(nn.Module):
    """Textbook AF3 Alg. 11 (outgoing) & Alg. 12 (incoming) Triangle Multiplicative Update."""

    def __init__(self, c_z: int, c_h: int, outgoing: bool):
        super().__init__()
        self.outgoing = outgoing
        self.in_norm = nn.LayerNorm(c_z)
        self.a_gate = nn.Linear(c_z, c_h, bias=False)
        self.a_proj = nn.Linear(c_z, c_h, bias=False)
        self.b_gate = nn.Linear(c_z, c_h, bias=False)
        self.b_proj = nn.Linear(c_z, c_h, bias=False)
        self.mid_norm = nn.LayerNorm(c_h)
        self.out_proj = nn.Linear(c_h, c_z, bias=False)
        self.out_gate = nn.Linear(c_z, c_z, bias=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zn = self.in_norm(z)
        a = torch.sigmoid(self.a_gate(zn)) * self.a_proj(zn)
        b = torch.sigmoid(self.b_gate(zn)) * self.b_proj(zn)
        eq = "bikc,bjkc->bijc" if self.outgoing else "bkic,bkjc->bijc"
        m = torch.einsum(eq, a, b)
        out = torch.sigmoid(self.out_gate(zn)) * self.out_proj(self.mid_norm(m))
        return z + out


class _RefTriAttn(nn.Module):
    """Textbook AF3 Alg. 13 (starting) & Alg. 14 (ending) Triangle Self-Attention."""

    def __init__(self, c_z: int, heads: int, starting: bool):
        super().__init__()
        self.heads = heads
        self.head_dim = c_z // heads
        self.starting = starting
        self.norm = nn.LayerNorm(c_z)
        self.bias_proj = nn.Linear(c_z, heads, bias=False)
        self.q_proj = nn.Linear(c_z, c_z, bias=False)
        self.k_proj = nn.Linear(c_z, c_z, bias=False)
        self.v_proj = nn.Linear(c_z, c_z, bias=False)
        self.g_proj = nn.Linear(c_z, c_z, bias=True)
        self.o_proj = nn.Linear(c_z, c_z, bias=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: [B, N, N, C_z]
        b, n, _, c = z.shape
        zn = self.norm(z)
        if self.starting:
            # Row-wise attention: for fixed i, attend over j -> k with bias b_jk
            seq = zn  # [B, N_i, N_j, C]
            bias = self.bias_proj(zn).permute(0, 3, 1, 2)  # [B, H, N_j, N_k]
        else:
            # Col-wise attention: for fixed j, attend over i -> k with bias b_ki
            seq = zn.transpose(1, 2)  # [B, N_j, N_i, C]
            bias = self.bias_proj(zn).permute(0, 3, 2, 1)  # [B, H, N_i, N_k] (b_ki)

        q = self.q_proj(seq).view(b, n, n, self.heads, self.head_dim).permute(0, 1, 3, 2, 4)
        k = self.k_proj(seq).view(b, n, n, self.heads, self.head_dim).permute(0, 1, 3, 2, 4)
        v = self.v_proj(seq).view(b, n, n, self.heads, self.head_dim).permute(0, 1, 3, 2, 4)
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        logits = logits + bias[:, None, :, :, :]
        attn = torch.matmul(logits.softmax(dim=-1), v).permute(0, 1, 3, 2, 4).reshape(b, n, n, c)
        gated = torch.sigmoid(self.g_proj(seq)) * attn
        out = self.o_proj(gated)
        if not self.starting:
            out = out.transpose(1, 2)
        return z + out


class ReferencePairformer(nn.Module):
    """Independent textbook AlphaFold 3 / Boltz-2 Pairformer + Outer Product Mean."""

    def __init__(self, c_s: int = 32, c_z: int = 16, c_h: int = 16, c_opm: int = 8, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.s_head_dim = c_s // heads
        # Outer Product Mean
        self.opm_norm = nn.LayerNorm(c_z)
        self.opm_left = nn.Linear(c_z, c_opm, bias=True)
        self.opm_right = nn.Linear(c_z, c_opm, bias=True)
        self.opm_out = nn.Linear(c_opm * c_opm, c_z, bias=True)
        # Pair updates
        self.tri_out = _RefTriMul(c_z, c_h, outgoing=True)
        self.tri_in = _RefTriMul(c_z, c_h, outgoing=False)
        self.tri_start = _RefTriAttn(c_z, heads, starting=True)
        self.tri_end = _RefTriAttn(c_z, heads, starting=False)
        self.pair_ffn_norm = nn.LayerNorm(c_z)
        self.pair_ffn = _RefSwiGLU(c_z, 32)
        # Single Attention with Pair Bias + Transition
        self.sa_s_norm = nn.LayerNorm(c_s)
        self.sa_z_norm = nn.LayerNorm(c_z)
        self.sa_pair_bias = nn.Linear(c_z, heads, bias=False)
        self.sa_q = nn.Linear(c_s, c_s, bias=True)
        self.sa_k = nn.Linear(c_s, c_s, bias=False)
        self.sa_v = nn.Linear(c_s, c_s, bias=False)
        self.sa_g = nn.Linear(c_s, c_s, bias=True)
        self.sa_o = nn.Linear(c_s, c_s, bias=False)
        self.single_ffn_norm = nn.LayerNorm(c_s)
        self.single_ffn = _RefSwiGLU(c_s, 64)

    def forward(self, s: torch.Tensor, z: torch.Tensor, m: torch.Tensor):
        # 1. Outer Product Mean
        mn = self.opm_norm(m)
        a = self.opm_left(mn)
        b = self.opm_right(mn)
        op = torch.einsum("bsic,bsjd->bijcd", a, b) / m.shape[1]
        z = z + self.opm_out(op.reshape(m.shape[0], m.shape[2], m.shape[2], -1))

        # 2. Pair stack
        z = self.tri_out(z)
        z = self.tri_in(z)
        z = self.tri_start(z)
        z = self.tri_end(z)
        z_out = z + self.pair_ffn(self.pair_ffn_norm(z))

        # 3. Single Attention with Pair Bias
        sn = self.sa_s_norm(s)
        zn = self.sa_z_norm(z_out)
        bsz, n, c_s = s.shape
        pb = self.sa_pair_bias(zn).permute(0, 3, 1, 2)
        q = self.sa_q(sn).view(bsz, n, self.heads, self.s_head_dim).transpose(1, 2)
        k = self.sa_k(sn).view(bsz, n, self.heads, self.s_head_dim).transpose(1, 2)
        v = self.sa_v(sn).view(bsz, n, self.heads, self.s_head_dim).transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.s_head_dim) + pb
        attn = torch.matmul(logits.softmax(dim=-1), v).transpose(1, 2).reshape(bsz, n, c_s)
        s = s + self.sa_o(torch.sigmoid(self.sa_g(sn)) * attn)
        s_out = s + self.single_ffn(self.single_ffn_norm(s))
        return s_out, z_out


def _pairformer_param_pairs(ref: ReferencePairformer, hm):
    lin_pairs = [
        (ref.opm_left, hm["opm_left_proj"]),
        (ref.opm_right, hm["opm_right_proj"]),
        (ref.opm_out, hm["opm_out_proj"]),
        (ref.pair_ffn.gate, hm["pair_ffn_ffn"].gate),
        (ref.pair_ffn.up, hm["pair_ffn_ffn"].up),
        (ref.pair_ffn.down, hm["pair_ffn_ffn"].down),
        (ref.sa_pair_bias, hm["single_attn_pair_bias_proj"]),
        (ref.sa_q, hm["single_attn_q_proj"]),
        (ref.sa_k, hm["single_attn_k_proj"]),
        (ref.sa_v, hm["single_attn_v_proj"]),
        (ref.sa_g, hm["single_attn_g_proj"]),
        (ref.sa_o, hm["single_attn_o_proj"]),
        (ref.single_ffn.gate, hm["single_ffn_ffn"].gate),
        (ref.single_ffn.up, hm["single_ffn_ffn"].up),
        (ref.single_ffn.down, hm["single_ffn_ffn"].down),
    ]
    ln_pairs = [
        (ref.opm_norm, hm["opm_norm"]),
        (ref.pair_ffn_norm, hm["pair_ffn_norm"]),
        (ref.sa_s_norm, hm["single_attn_s_norm"]),
        (ref.sa_z_norm, hm["single_attn_z_norm"]),
        (ref.single_ffn_norm, hm["single_ffn_norm"]),
    ]
    for prefix, block in (("tri_out", ref.tri_out), ("tri_in", ref.tri_in)):
        ln_pairs.extend([
            (block.in_norm, hm[f"{prefix}_in_norm"]),
            (block.mid_norm, hm[f"{prefix}_mid_norm"]),
        ])
        lin_pairs.extend([
            (block.a_gate, hm[f"{prefix}_a_gate_proj"]),
            (block.a_proj, hm[f"{prefix}_a_proj_proj"]),
            (block.b_gate, hm[f"{prefix}_b_gate_proj"]),
            (block.b_proj, hm[f"{prefix}_b_proj_proj"]),
            (block.out_proj, hm[f"{prefix}_out_proj_proj"]),
            (block.out_gate, hm[f"{prefix}_out_gate_proj"]),
        ])
    for prefix, block in (("tri_start", ref.tri_start), ("tri_end", ref.tri_end)):
        ln_pairs.append((block.norm, hm[f"{prefix}_norm"]))
        lin_pairs.extend([
            (block.bias_proj, hm[f"{prefix}_bias_proj_proj"]),
            (block.q_proj, hm[f"{prefix}_q_proj"]),
            (block.k_proj, hm[f"{prefix}_k_proj"]),
            (block.v_proj, hm[f"{prefix}_v_proj"]),
            (block.g_proj, hm[f"{prefix}_g_proj"]),
            (block.o_proj, hm[f"{prefix}_o_proj"]),
        ])
    return lin_pairs, ln_pairs


@pytest.mark.parametrize("device", DEVICES)
def test_paper_pairformer_alphafold3_boltz2_parity(device):
    tol = _tol(device)
    source, _, kwargs = load_recipe("pairformer_tiny")
    plan = resolve(source, **kwargs)
    hm = build(plan, device=device, initialization_seed=401)
    ref = ReferencePairformer().to(device)

    lin_pairs, ln_pairs = _pairformer_param_pairs(ref, hm)
    for dst, src in lin_pairs:
        _copy_linear(dst, src)
    for dst, src in ln_pairs:
        _copy_ln(dst, src)

    assert sum(p.numel() for p in ref.parameters()) == sum(p.numel() for p in hm.parameters())

    torch.manual_seed(402)
    s0 = torch.randn(2, 8, 32, device=device)
    z0 = torch.randn(2, 8, 8, 16, device=device)
    m0 = torch.randn(2, 4, 8, 16, device=device)
    sh, zh, mh = s0.clone().requires_grad_(), z0.clone().requires_grad_(), m0.clone().requires_grad_()
    sr, zr, mr = s0.clone().requires_grad_(), z0.clone().requires_grad_(), m0.clone().requires_grad_()
    ws, wz = torch.randn_like(s0), torch.randn_like(z0)

    out_h = hm(s=sh, z=zh, m=mh)
    sr_out, zr_out = ref(sr, zr, mr)
    torch.testing.assert_close(out_h["s_out"], sr_out, **tol)
    torch.testing.assert_close(out_h["z_out"], zr_out, **tol)

    ((out_h["s_out"] * ws).sum() + (out_h["z_out"] * wz).sum()).backward()
    ((sr_out * ws).sum() + (zr_out * wz).sum()).backward()
    torch.testing.assert_close(sh.grad, sr.grad, **tol)
    torch.testing.assert_close(zh.grad, zr.grad, **tol)
    torch.testing.assert_close(mh.grad, mr.grad, **tol)
    for dst, src in lin_pairs:
        _assert_linear_grads(dst, src, tol)
    for dst, src in ln_pairs:
        _assert_ln_grads(dst, src, tol)

    # Multi-sample batch isolation check (verifies repeat(dim=0, interleave=True) alignment)
    hm.eval()
    with torch.no_grad():
        base = hm(s=s0, z=z0, m=m0)
        z_pert = z0.clone()
        z_pert[1] += 5.0
        pert = hm(s=s0, z=z_pert, m=m0)
        torch.testing.assert_close(pert["z_out"][0], base["z_out"][0], atol=0.0, rtol=0.0)
        torch.testing.assert_close(pert["s_out"][0], base["s_out"][0], atol=0.0, rtol=0.0)

    _assert_prepared_export_and_standalone(plan, hm, (s0, z0, m0), device)


# ---------------------------------------------------------------------------
# 2. TabPFN v2 (Hollmann et al., Nature 2025)
# ---------------------------------------------------------------------------


class _RefTabPFNLayer(nn.Module):
    """Textbook TabPFN v2 alternating feature/sample attention with explicit train-only mask."""

    def __init__(self, r_tr: int = 12, dim: int = 32, heads: int = 4, ffn: int = 64):
        super().__init__()
        self.r_tr = r_tr
        self.heads = heads
        self.head_dim = dim // heads
        self.feat_norm = nn.LayerNorm(dim)
        self.feat_q = nn.Linear(dim, dim, bias=False)
        self.feat_k = nn.Linear(dim, dim, bias=False)
        self.feat_v = nn.Linear(dim, dim, bias=False)
        self.feat_o = nn.Linear(dim, dim, bias=False)

        self.samp_norm = nn.LayerNorm(dim)
        self.samp_q = nn.Linear(dim, dim, bias=False)
        self.samp_k = nn.Linear(dim, dim, bias=False)
        self.samp_v = nn.Linear(dim, dim, bias=False)
        self.samp_o = nn.Linear(dim, dim, bias=False)

        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp_fc1 = nn.Linear(dim, ffn, bias=True)
        self.mlp_fc2 = nn.Linear(ffn, dim, bias=True)

    def _mha(self, x, q_proj, k_proj, v_proj, o_proj, mask=None):
        bsz, seq_len, dim = x.shape
        q = q_proj(x).view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)
        k = k_proj(x).view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)
        v = v_proj(x).view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores + mask
        out = torch.matmul(scores.softmax(dim=-1), v).transpose(1, 2).reshape(bsz, seq_len, dim)
        return o_proj(out)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, r, c, d = h.shape
        # 1. Feature-wise attention across C per row
        hf = self.feat_norm(h).reshape(b * r, c, d)
        h = h + self._mha(hf, self.feat_q, self.feat_k, self.feat_v, self.feat_o).reshape(b, r, c, d)

        # 2. Sample-wise attention across R per col with explicit train-only mask (cols >= r_tr masked to -inf)
        hs = self.samp_norm(h).transpose(1, 2).reshape(b * c, r, d)
        train_mask = torch.zeros((1, 1, r, r), device=h.device, dtype=h.dtype)
        train_mask[:, :, :, self.r_tr :] = float("-inf")
        sa = self._mha(hs, self.samp_q, self.samp_k, self.samp_v, self.samp_o, mask=train_mask)
        h = h + sa.reshape(b, c, r, d).transpose(1, 2)

        # 3. Per-cell MLP
        hm = self.mlp_norm(h)
        h = h + self.mlp_fc2(F.gelu(self.mlp_fc1(hm)))
        return h


class ReferenceTabPFNv2(nn.Module):
    def __init__(self, r_tr: int = 12, dim: int = 32, heads: int = 4, ffn: int = 64, layers: int = 2):
        super().__init__()
        self.layers = nn.ModuleList([_RefTabPFNLayer(r_tr, dim, heads, ffn) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h)
        return self.head(self.final_norm(h))


@pytest.mark.parametrize("device", DEVICES)
def test_paper_tabpfn_v2_parity_leakage_and_equivariance(device):
    tol = _tol(device)
    source, _, kwargs = load_recipe("tabpfn_v2_tiny")
    plan = resolve(source, **kwargs)
    hm = build(plan, device=device, initialization_seed=501)
    ref = ReferenceTabPFNv2(r_tr=12, dim=32, heads=4, ffn=64, layers=2).to(device)

    lin_pairs = [(ref.head, hm["head_proj"])]
    ln_pairs = [(ref.final_norm, hm["final_norm"])]
    for idx, layer in enumerate(ref.layers):
        p = f"layer_{idx}"
        ln_pairs.extend([
            (layer.feat_norm, hm[f"{p}_feat_norm"]),
            (layer.samp_norm, hm[f"{p}_samp_norm"]),
            (layer.mlp_norm, hm[f"{p}_mlp_norm"]),
        ])
        lin_pairs.extend([
            (layer.feat_q, hm[f"{p}_feat_q"]),
            (layer.feat_k, hm[f"{p}_feat_k"]),
            (layer.feat_v, hm[f"{p}_feat_v"]),
            (layer.feat_o, hm[f"{p}_feat_o"]),
            (layer.samp_q, hm[f"{p}_samp_q"]),
            (layer.samp_k, hm[f"{p}_samp_k"]),
            (layer.samp_v, hm[f"{p}_samp_v"]),
            (layer.samp_o, hm[f"{p}_samp_o"]),
            (layer.mlp_fc1, hm[f"{p}_mlp_fc1"]),
            (layer.mlp_fc2, hm[f"{p}_mlp_fc2"]),
        ])
    for dst, src in lin_pairs:
        _copy_linear(dst, src)
    for dst, src in ln_pairs:
        _copy_ln(dst, src)

    assert sum(p.numel() for p in ref.parameters()) == sum(p.numel() for p in hm.parameters())

    torch.manual_seed(502)
    x0 = torch.randn(2, 16, 6, 32, device=device)
    xh = x0.clone().requires_grad_()
    xr = x0.clone().requires_grad_()
    w = torch.randn_like(x0)

    yh = hm(x=xh)["output"]
    yr = ref(xr)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).sum().backward()
    (yr * w).sum().backward()
    torch.testing.assert_close(xh.grad, xr.grad, **tol)
    for dst, src in lin_pairs:
        _assert_linear_grads(dst, src, tol)
    for dst, src in ln_pairs:
        _assert_ln_grads(dst, src, tol)

    # --- Explicit zero test-row leakage Jacobian test ---
    hm.eval()
    r_tr, r_te = 12, 4
    # 1. Perturbation test: changing test rows cannot affect train rows or other test rows
    with torch.no_grad():
        y_base = hm(x=x0)["output"]
        x_pert_all_test = x0.clone()
        x_pert_all_test[:, r_tr:] += 7.5
        y_pert_all = hm(x=x_pert_all_test)["output"]
        assert (y_pert_all[:, :r_tr] - y_base[:, :r_tr]).abs().max().item() == 0.0

        x_pert_one = x0.clone()
        x_pert_one[:, r_tr + 1] -= 9.0
        y_pert_one = hm(x=x_pert_one)["output"]
        assert (y_pert_one[:, :r_tr] - y_base[:, :r_tr]).abs().max().item() == 0.0
        for other_te in (0, 2, 3):
            assert (y_pert_one[:, r_tr + other_te] - y_base[:, r_tr + other_te]).abs().max().item() == 0.0

    # 2. Exact autograd Jacobian check: d(out_train)/d(x_test) == 0 and d(out_test_k)/d(x_test_j) == 0 for j != k
    xj = x0.clone().requires_grad_()
    yj = hm(x=xj)["output"]
    grad_tr = torch.autograd.grad(yj[:, :r_tr].sum(), xj, retain_graph=True)[0]
    assert grad_tr[:, r_tr:].abs().max().item() == 0.0
    assert grad_tr[:, :r_tr].abs().max().item() > 1e-4

    for k in range(r_te):
        grad_tk = torch.autograd.grad(yj[:, r_tr + k].sum(), xj, retain_graph=(k < r_te - 1))[0]
        for j in range(r_te):
            if j != k:
                assert grad_tk[:, r_tr + j].abs().max().item() == 0.0
        assert grad_tk[:, r_tr + k].abs().max().item() > 1e-4
        assert grad_tk[:, :r_tr].abs().max().item() > 1e-4

    # --- Row (train & test) + Column permutation equivariance test ---
    with torch.no_grad():
        perm_tr = torch.randperm(r_tr, device=device)
        perm_te = r_tr + torch.randperm(r_te, device=device)
        perm_rows = torch.cat((perm_tr, perm_te), dim=0)
        perm_cols = torch.randperm(6, device=device)

        x_perm = x0[:, perm_rows][:, :, perm_cols]
        y_from_perm = hm(x=x_perm)["output"]
        y_perm_expected = y_base[:, perm_rows][:, :, perm_cols]
        torch.testing.assert_close(y_from_perm, y_perm_expected, atol=1e-5, rtol=1e-5)

    _assert_prepared_export_and_standalone(plan, hm, x0, device)


# ---------------------------------------------------------------------------
# 3. Transolver / Transolver++ (Wu et al., ICML 2024; Luo et al., ICML 2025)
# ---------------------------------------------------------------------------


class _RefTransolverBlock(nn.Module):
    """Textbook Transolver++ Physics-Attention block with Ada-Temp soft slice/deslice."""

    def __init__(self, c: int = 32, heads: int = 4, slices: int = 8, ffn: int = 64):
        super().__init__()
        self.heads = heads
        self.dh = c // heads
        self.slices = slices
        self.attn_norm = nn.LayerNorm(c)
        self.fx_proj = nn.Linear(c, c, bias=False)
        self.slice_proj = nn.Linear(c, heads * slices, bias=True)
        self.temp_proj = nn.Linear(c, heads, bias=True)
        self.slice_q = nn.Linear(c, c, bias=False)
        self.slice_k = nn.Linear(c, c, bias=False)
        self.slice_v = nn.Linear(c, c, bias=False)
        self.out_proj = nn.Linear(c, c, bias=True)
        self.ffn_norm = nn.LayerNorm(c)
        self.ffn_fc1 = nn.Linear(c, ffn, bias=True)
        self.ffn_fc2 = nn.Linear(ffn, c, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        h = self.attn_norm(x)
        fx = self.fx_proj(h).view(b, n, self.heads, self.dh).permute(0, 2, 1, 3)  # [B, H, N, d]
        logits = self.slice_proj(h).view(b, n, self.heads, self.slices).permute(0, 2, 1, 3)  # [B, H, N, M]
        tau = (F.softplus(self.temp_proj(h)) + 0.5).view(b, n, self.heads, 1).permute(0, 2, 1, 3)  # [B, H, N, 1]
        w = (logits / (tau + 1e-5)).softmax(dim=-1)  # [B, H, N, M]

        # Soft slice aggregation
        s_num = torch.einsum("bhnm,bhnd->bhmd", w, fx)
        s_den = w.sum(dim=2, keepdim=True).transpose(2, 3)  # [B, H, M, 1]
        s = s_num / (s_den + 1e-5)

        # Multi-head SDPA over M slices
        s_tok = s.permute(0, 2, 1, 3).reshape(b, self.slices, c)
        q = self.slice_q(s_tok).view(b, self.slices, self.heads, self.dh).transpose(1, 2)
        k = self.slice_k(s_tok).view(b, self.slices, self.heads, self.dh).transpose(1, 2)
        v = self.slice_v(s_tok).view(b, self.slices, self.heads, self.dh).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.dh)
        s_out = torch.matmul(scores.softmax(dim=-1), v)  # [B, H, M, d]

        # Soft deslice back to N mesh points
        desliced = torch.einsum("bhnm,bhmd->bhnd", w, s_out).permute(0, 2, 1, 3).reshape(b, n, c)
        x = x + self.out_proj(desliced)
        x = x + self.ffn_fc2(F.gelu(self.ffn_fc1(self.ffn_norm(x))))
        return x


class ReferenceTransolver(nn.Module):
    def __init__(self, c: int = 32, heads: int = 4, slices: int = 8, ffn: int = 64, layers: int = 2):
        super().__init__()
        self.blocks = nn.ModuleList([_RefTransolverBlock(c, heads, slices, ffn) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(c)
        self.head = nn.Linear(c, c, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.final_norm(h))


@pytest.mark.parametrize("device", DEVICES)
def test_paper_transolver_physics_attention_parity(device):
    tol = _tol(device)
    source, _, kwargs = load_recipe("transolver_tiny")
    plan = resolve(source, **kwargs)
    hm = build(plan, device=device, initialization_seed=601)
    ref = ReferenceTransolver(c=32, heads=4, slices=8, ffn=64, layers=2).to(device)

    lin_pairs = [(ref.head, hm["head"])]
    ln_pairs = [(ref.final_norm, hm["final_norm"])]
    for idx, blk in enumerate(ref.blocks):
        p = f"block_{idx}"
        ln_pairs.extend([
            (blk.attn_norm, hm[f"{p}_attn_norm"]),
            (blk.ffn_norm, hm[f"{p}_ffn_norm"]),
        ])
        lin_pairs.extend([
            (blk.fx_proj, hm[f"{p}_fx_proj"]),
            (blk.slice_proj, hm[f"{p}_slice_proj"]),
            (blk.temp_proj, hm[f"{p}_temp_proj"]),
            (blk.slice_q, hm[f"{p}_slice_q"]),
            (blk.slice_k, hm[f"{p}_slice_k"]),
            (blk.slice_v, hm[f"{p}_slice_v"]),
            (blk.out_proj, hm[f"{p}_out_proj"]),
            (blk.ffn_fc1, hm[f"{p}_ffn"].up),
            (blk.ffn_fc2, hm[f"{p}_ffn"].down),
        ])
    for dst, src in lin_pairs:
        _copy_linear(dst, src)
    for dst, src in ln_pairs:
        _copy_ln(dst, src)

    assert sum(p.numel() for p in ref.parameters()) == sum(p.numel() for p in hm.parameters())

    torch.manual_seed(602)
    x0 = torch.randn(2, 64, 32, device=device)
    xh = x0.clone().requires_grad_()
    xr = x0.clone().requires_grad_()
    w = torch.randn_like(x0)

    yh = hm(x=xh)["output"]
    yr = ref(xr)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).sum().backward()
    (yr * w).sum().backward()
    torch.testing.assert_close(xh.grad, xr.grad, **tol)
    for dst, src in lin_pairs:
        _assert_linear_grads(dst, src, tol)
    for dst, src in ln_pairs:
        _assert_ln_grads(dst, src, tol)

    # Unstructured mesh-point permutation equivariance
    hm.eval()
    with torch.no_grad():
        perm = torch.randperm(64, device=device)
        y_base = hm(x=x0)["output"]
        y_perm = hm(x=x0[:, perm])["output"]
        torch.testing.assert_close(y_perm, y_base[:, perm], atol=1e-5, rtol=1e-5)

    _assert_prepared_export_and_standalone(plan, hm, x0, device)


# ---------------------------------------------------------------------------
# 4. EGNN — E(n)-Equivariant Graph Neural Network (Satorras et al., ICML 2021)
# ---------------------------------------------------------------------------


class _RefEGNNLayer(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        self.edge_fc1 = nn.Linear(2 * dim + 1, dim, bias=True)
        self.edge_fc2 = nn.Linear(dim, dim, bias=True)
        self.coord_fc1 = nn.Linear(dim, dim, bias=True)
        self.coord_fc2 = nn.Linear(dim, 1, bias=False)
        self.node_fc1 = nn.Linear(2 * dim, dim, bias=True)
        self.node_fc2 = nn.Linear(dim, dim, bias=True)

    def forward(self, h: torch.Tensor, x: torch.Tensor):
        b, n, d = h.shape
        dx = x[:, :, None, :] - x[:, None, :, :]  # [B, N, N, 3]
        d2 = (dx * dx).sum(dim=-1, keepdim=True)  # [B, N, N, 1]
        hi = h[:, :, None, :].expand(b, n, n, d)
        hj = h[:, None, :, :].expand(b, n, n, d)
        m = F.silu(self.edge_fc2(F.silu(self.edge_fc1(torch.cat((hi, hj, d2), dim=-1)))))
        cw = self.coord_fc2(F.silu(self.coord_fc1(m)))
        x_next = x + (dx * cw).mean(dim=2)
        m_agg = m.sum(dim=2)
        h_next = h + self.node_fc2(F.silu(self.node_fc1(torch.cat((h, m_agg), dim=-1))))
        return h_next, x_next


class ReferenceEGNN(nn.Module):
    def __init__(self, dim: int = 32, layers: int = 2):
        super().__init__()
        self.layers = nn.ModuleList([_RefEGNNLayer(dim) for _ in range(layers)])

    def forward(self, h: torch.Tensor, x: torch.Tensor):
        for layer in self.layers:
            h, x = layer(h, x)
        return h, x


def _random_so3_matrix(device: str, seed: int = 777) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.randn(3, 3, generator=g)
    q, r = torch.linalg.qr(a)
    d = torch.sign(torch.diag(r))
    d[d == 0] = 1.0
    q = q * d.unsqueeze(0)
    if torch.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    assert abs(torch.linalg.det(q).item() - 1.0) < 1e-5
    return q.to(device=device)


@pytest.mark.parametrize("device", DEVICES)
def test_paper_egnn_parity_equivariance_and_conservative_forces(device):
    tol = _tol(device)
    source, _, kwargs = load_recipe("egnn_tiny")
    plan = resolve(source, **kwargs)
    hm = build(plan, device=device, initialization_seed=701)
    ref = ReferenceEGNN(dim=32, layers=2).to(device)

    lin_pairs = []
    for idx, layer in enumerate(ref.layers):
        p = f"layer{idx}"
        lin_pairs.extend([
            (layer.edge_fc1, hm[f"{p}_edge_fc1_proj"]),
            (layer.edge_fc2, hm[f"{p}_edge_fc2_proj"]),
            (layer.coord_fc1, hm[f"{p}_coord_fc1_proj"]),
            (layer.coord_fc2, hm[f"{p}_coord_fc2_proj"]),
            (layer.node_fc1, hm[f"{p}_node_fc1"]),
            (layer.node_fc2, hm[f"{p}_node_fc2"]),
        ])
    for dst, src in lin_pairs:
        _copy_linear(dst, src)

    assert sum(p.numel() for p in ref.parameters()) == sum(p.numel() for p in hm.parameters())

    torch.manual_seed(702)
    h0 = torch.randn(2, 12, 32, device=device)
    x0 = torch.randn(2, 12, 3, device=device)
    hh, xh = h0.clone().requires_grad_(), x0.clone().requires_grad_()
    hr, xr = h0.clone().requires_grad_(), x0.clone().requires_grad_()
    wh, wx = torch.randn_like(h0), torch.randn_like(x0)

    out_h = hm(h=hh, x=xh)
    hr_out, xr_out = ref(hr, xr)
    torch.testing.assert_close(out_h["h_out"], hr_out, **tol)
    torch.testing.assert_close(out_h["x_out"], xr_out, **tol)

    ((out_h["h_out"] * wh).sum() + (out_h["x_out"] * wx).sum()).backward()
    ((hr_out * wh).sum() + (xr_out * wx).sum()).backward()
    torch.testing.assert_close(hh.grad, hr.grad, **tol)
    torch.testing.assert_close(xh.grad, xr.grad, **tol)
    for dst, src in lin_pairs:
        _assert_linear_grads(dst, src, tol)

    # --- Exact SO(3) rotation + translation equivariance (atol=1e-5) ---
    hm.eval()
    rot = _random_so3_matrix(device, seed=777)
    trans = torch.tensor([1.7, -2.3, 0.9], device=device)
    with torch.no_grad():
        base = hm(h=h0, x=x0)
        x_se3 = x0 @ rot.T + trans
        se3 = hm(h=h0, x=x_se3)
        torch.testing.assert_close(se3["h_out"], base["h_out"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(se3["x_out"], base["x_out"] @ rot.T + trans, atol=1e-5, rtol=1e-5)

        # Reflection (O(3), det = -1) & node permutation equivariance
        refl = torch.diag(torch.tensor([-1.0, 1.0, 1.0], device=device))
        ref_out = hm(h=h0, x=x0 @ refl.T)
        torch.testing.assert_close(ref_out["h_out"], base["h_out"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(ref_out["x_out"], base["x_out"] @ refl.T, atol=1e-5, rtol=1e-5)

        perm = torch.randperm(12, device=device)
        p_out = hm(h=h0[:, perm], x=x0[:, perm])
        torch.testing.assert_close(p_out["h_out"], base["h_out"][:, perm], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(p_out["x_out"], base["x_out"][:, perm], atol=1e-5, rtol=1e-5)

    # --- Conservative force autograd.grad check: F = -dE/dx ---
    hm.zero_grad(set_to_none=True)
    ref.zero_grad(set_to_none=True)
    xf_h = x0.clone().requires_grad_()
    xf_r = x0.clone().requires_grad_()

    e_h = hm(h=h0, x=xf_h)["h_out"].sum()
    e_r = ref(h0, xf_r)[0].sum()
    f_h = -torch.autograd.grad(e_h, xf_h, create_graph=True)[0]
    f_r = -torch.autograd.grad(e_r, xf_r, create_graph=True)[0]
    assert f_h.isfinite().all() and f_h.abs().max().item() > 1e-4
    torch.testing.assert_close(f_h, f_r, atol=1e-5, rtol=1e-4)

    # Newton's 3rd Law (sum_i F_i == 0 from translation invariance of E)
    torch.testing.assert_close(f_h.sum(dim=1), torch.zeros(2, 3, device=device), atol=1e-5, rtol=1e-5)

    # SO(3) force equivariance: F(x @ R^T + t) == F(x) @ R^T
    xf_rot = (x0 @ rot.T + trans).detach().requires_grad_()
    e_rot = hm(h=h0, x=xf_rot)["h_out"].sum()
    f_rot = -torch.autograd.grad(e_rot, xf_rot)[0]
    torch.testing.assert_close(f_rot, f_h.detach() @ rot.T, atol=1e-5, rtol=1e-4)

    # Second-order force-matching backward through create_graph=True
    f_h.square().mean().backward()
    f_r.square().mean().backward()
    for dst, src in lin_pairs:
        if src.weight.grad is not None or dst.weight.grad is not None:
            torch.testing.assert_close(src.weight.grad, dst.weight.grad, atol=2e-5, rtol=1e-4)

    _assert_prepared_export_and_standalone(plan, hm, (h0, x0), device)
