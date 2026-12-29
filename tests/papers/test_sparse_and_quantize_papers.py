"""Exact forward, backward (input + all parameter gradients), PreparedNetwork,
prepare_for_export, and standalone-codegen parity tests against standalone plain
PyTorch reference implementations for 5 SOTA papers unlocked by Wave 3B:

1. DeepSeek Native Sparse Attention / NSA (Yuan et al., arXiv:2502.11089, ACL '25 Best Paper)
2. Moonshot MoBA (Lu et al., arXiv:2502.13189)
3. VAR (Tian et al., arXiv:2404.02905, NeurIPS '24 Best Paper) &
   ByteDance Infinity (Han et al., arXiv:2412.04431, CVPR '25 Oral) (+ RVQ)
4. MIT Radial Attention (Li et al., arXiv:2506.19852, NeurIPS '25)
"""

import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hndl import prepare_for_export, resolve
from hndl.torch import build
from tests._network_examples import load as load_recipe

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _tol(device):
    return {"atol": 1e-5, "rtol": 1e-4}


def _compile_standalone(plan, reference_model, device):
    ns = {}
    exec(plan.to_python_source(), ns)
    gen = ns["Model"]().to(device=device).eval()
    gen.load_state_dict(reference_model.state_dict())
    return gen


def _assert_prepared_export_and_standalone(plan, hndl_model, x, device):
    tol = _tol(device)
    hndl_model.eval()
    prepared = hndl_model.prepare()
    exported = prepare_for_export(hndl_model, example_inputs=x)
    standalone = _compile_standalone(plan, hndl_model, device)
    with torch.no_grad():
        full = hndl_model(x)
        torch.testing.assert_close(prepared(x), full, **tol)
        torch.testing.assert_close(exported(x), full, **tol)
        torch.testing.assert_close(standalone(x), full, **tol)


class _RefRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


class _RefSwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


def _dense_sdpa(qh, kh, vh, *, mask=None):
    if kh.shape[1] != qh.shape[1]:
        rep = qh.shape[1] // kh.shape[1]
        kh = kh.repeat_interleave(rep, dim=1)
        vh = vh.repeat_interleave(rep, dim=1)
    scores = (qh @ kh.transpose(-2, -1)) / math.sqrt(qh.shape[-1])
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    return scores.softmax(dim=-1) @ vh


def _topk_causal_mask_from_scores(group_scores, seq_len, block_size, top_k):
    """Plain PyTorch reference causal top-k block mask [B, H_kv, T, T]."""
    b, h_kv, t, n_blk = group_scores.shape
    device = group_scores.device
    allowed = torch.zeros((b, h_kv, t, t), device=device, dtype=torch.bool)
    k_past = min(top_k, n_blk - 1)
    for ti in range(t):
        bi = ti // block_size
        # Current block intra-block causal: [bi*block_size .. ti]
        allowed[:, :, ti, bi * block_size : ti + 1] = True
        if bi > 0 and k_past > 0:
            k_eff = min(k_past, bi)
            top_idx = torch.topk(group_scores[:, :, ti, :bi], k=k_eff, dim=-1).indices  # [B, H_kv, k_eff]
            for bi_idx in range(b):
                for hi in range(h_kv):
                    for blk in top_idx[bi_idx, hi].tolist():
                        allowed[bi_idx, hi, ti, blk * block_size : (blk + 1) * block_size] = True
    return allowed


# ---------------------------------------------------------------------------
# 1. DeepSeek Native Sparse Attention / NSA (arXiv:2502.11089, ACL '25 Best)
# ---------------------------------------------------------------------------


class ReferenceNSABlock(nn.Module):
    """Plain PyTorch 3-branch NSA block matching examples/networks/nsa_tiny.hndl."""

    def __init__(self, d=64, heads=4, kv_heads=2, blk=4, top_k=2, win=8, ffn=192):
        super().__init__()
        self.d = d
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = d // heads
        self.kv_dim = kv_heads * self.head_dim
        self.blk = blk
        self.top_k = top_k
        self.win = win

        self.attn_norm = _RefRMSNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(d, self.kv_dim, bias=False)
        self.k_cmp = nn.Conv1d(self.kv_dim, self.kv_dim, kernel_size=blk, stride=blk, bias=False)
        self.v_cmp = nn.Conv1d(self.kv_dim, self.kv_dim, kernel_size=blk, stride=blk, bias=False)
        self.gate_proj = nn.Linear(d, 3, bias=True)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.ffn_norm = _RefRMSNorm(d)
        self.ffn = _RefSwiGLU(d, ffn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        g = self.heads // self.kv_heads
        h = self.attn_norm(x)
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)

        # Branch 1: compressed coarse KV
        k_cmp = self.k_cmp(k.transpose(1, 2)).transpose(1, 2)  # [B, N_blk, KV_DIM]
        v_cmp = self.v_cmp(v.transpose(1, 2)).transpose(1, 2)
        n_blk = k_cmp.shape[1]

        qh = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        kh = k.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        vh = v.view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        kh_cmp = k_cmp.view(b, n_blk, self.kv_heads, self.head_dim).transpose(1, 2)
        vh_cmp = v_cmp.view(b, n_blk, self.kv_heads, self.head_dim).transpose(1, 2)

        y_cmp = _dense_sdpa(qh, kh_cmp, vh_cmp).transpose(1, 2).reshape(b, t, self.d)

        # GQA-averaged compressed probabilities p_slc [B, H_kv, T, N_blk]
        q_grp = q.view(b, t, self.kv_heads, g, self.head_dim).mean(dim=3).transpose(1, 2)
        p_slc = ((q_grp @ kh_cmp.transpose(-2, -1)) / math.sqrt(self.head_dim)).softmax(dim=-1)

        # Branch 2: fine causal top-k block selection
        slc_mask = _topk_causal_mask_from_scores(p_slc.detach(), t, self.blk, self.top_k).repeat_interleave(g, dim=1)
        y_slc = _dense_sdpa(qh, kh, vh, mask=slc_mask).transpose(1, 2).reshape(b, t, self.d)

        # Branch 3: local causal sliding window
        idx = torch.arange(t, device=x.device)
        diff = idx[:, None] - idx[None, :]
        swa_mask = ((diff >= 0) & (diff < self.win)).view(1, 1, t, t)
        y_swa = _dense_sdpa(qh, kh, vh, mask=swa_mask).transpose(1, 2).reshape(b, t, self.d)

        gates = torch.sigmoid(self.gate_proj(h))
        g_cmp, g_slc, g_swa = gates.chunk(3, dim=-1)
        y_fused = y_cmp * g_cmp + y_slc * g_slc + y_swa * g_swa

        x = x + self.o_proj(y_fused)
        return x + self.ffn(self.ffn_norm(x))


class ReferenceNSATransformer(nn.Module):
    def __init__(self, vocab=256, d=64, layers=2):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([ReferenceNSABlock(d=d) for _ in range(layers)])
        self.final_norm = _RefRMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(ids)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_norm(x))


@pytest.mark.parametrize("device", DEVICES)
def test_paper_deepseek_nsa_recipe_fwd_bwd_and_export_parity(device):
    tol = _tol(device)
    source, _, kwargs = load_recipe("nsa_tiny")
    plan = resolve(source, **kwargs)
    hndl_model = build(plan, device=device, initialization_seed=101)
    ref = ReferenceNSATransformer().to(device)

    with torch.no_grad():
        ref.tok_emb.weight.copy_(hndl_model["tok_emb"].weight)
        ref.final_norm.weight.copy_(hndl_model["final_norm"].weight)
        ref.lm_head.weight.copy_(hndl_model["lm_head"].weight)
        for i, blk in enumerate(ref.blocks):
            pfx = f"block_{i}_"
            blk.attn_norm.weight.copy_(hndl_model[pfx + "attn_norm"].weight)
            blk.q_proj.weight.copy_(hndl_model[pfx + "q_proj"].weight)
            blk.k_proj.weight.copy_(hndl_model[pfx + "k_proj"].weight)
            blk.v_proj.weight.copy_(hndl_model[pfx + "v_proj"].weight)
            blk.k_cmp.weight.copy_(hndl_model[pfx + "k_cmp"].weight)
            blk.v_cmp.weight.copy_(hndl_model[pfx + "v_cmp"].weight)
            blk.gate_proj.weight.copy_(hndl_model[pfx + "gate_proj"].weight)
            blk.gate_proj.bias.copy_(hndl_model[pfx + "gate_proj"].bias)
            blk.o_proj.weight.copy_(hndl_model[pfx + "o_proj"].weight)
            blk.ffn_norm.weight.copy_(hndl_model[pfx + "ffn_norm"].weight)
            blk.ffn.gate.weight.copy_(hndl_model[pfx + "ffn"].gate.weight)
            blk.ffn.up.weight.copy_(hndl_model[pfx + "ffn"].up.weight)
            blk.ffn.down.weight.copy_(hndl_model[pfx + "ffn"].down.weight)

    torch.manual_seed(102)
    ids = torch.randint(0, 256, (2, 32), device=device, dtype=torch.int64)
    w = torch.randn(2, 32, 256, device=device)

    yh = hndl_model(ids)
    yr = ref(ids)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).sum().backward()
    (yr * w).sum().backward()

    # Verify every single parameter gradient across the entire 3-branch NSA transformer
    torch.testing.assert_close(hndl_model["tok_emb"].weight.grad, ref.tok_emb.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["final_norm"].weight.grad, ref.final_norm.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["lm_head"].weight.grad, ref.lm_head.weight.grad, **tol)
    for i, blk in enumerate(ref.blocks):
        pfx = f"block_{i}_"
        for name, ref_p in (
            ("attn_norm", blk.attn_norm.weight),
            ("q_proj", blk.q_proj.weight),
            ("k_proj", blk.k_proj.weight),
            ("v_proj", blk.v_proj.weight),
            ("k_cmp", blk.k_cmp.weight),
            ("v_cmp", blk.v_cmp.weight),
            ("o_proj", blk.o_proj.weight),
            ("ffn_norm", blk.ffn_norm.weight),
        ):
            torch.testing.assert_close(hndl_model[pfx + name].weight.grad, ref_p.grad, **tol)
        torch.testing.assert_close(hndl_model[pfx + "gate_proj"].weight.grad, blk.gate_proj.weight.grad, **tol)
        torch.testing.assert_close(hndl_model[pfx + "gate_proj"].bias.grad, blk.gate_proj.bias.grad, **tol)
        torch.testing.assert_close(hndl_model[pfx + "ffn"].gate.weight.grad, blk.ffn.gate.weight.grad, **tol)
        torch.testing.assert_close(hndl_model[pfx + "ffn"].up.weight.grad, blk.ffn.up.weight.grad, **tol)
        torch.testing.assert_close(hndl_model[pfx + "ffn"].down.weight.grad, blk.ffn.down.weight.grad, **tol)

    _assert_prepared_export_and_standalone(plan, hndl_model, ids, device)


# ---------------------------------------------------------------------------
# 2. Moonshot MoBA (arXiv:2502.13189)
# ---------------------------------------------------------------------------


class ReferenceMoBABlock(nn.Module):
    """Plain PyTorch Moonshot MoBA block with mean-pooled key centroids and GQA routing."""

    def __init__(self, d=32, heads=4, kv_heads=2, block_size=4, top_k=2, ffn=96):
        super().__init__()
        self.d = d
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = d // heads
        self.block_size = block_size
        self.top_k = top_k

        self.norm1 = _RefRMSNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.norm2 = _RefRMSNorm(d)
        self.ffn = _RefSwiGLU(d, ffn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        g = self.heads // self.kv_heads
        h = self.norm1(x)
        qh = self.q_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        kh = self.k_proj(h).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        vh = self.v_proj(h).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)

        # Exact MoBA key block centroids (normalizing trailing partial block by its valid token count)
        n_blk = (t + self.block_size - 1) // self.block_size
        centroids = []
        for blk_idx in range(n_blk):
            s = blk_idx * self.block_size
            e = min(t, s + self.block_size)
            centroids.append(kh[:, :, s:e, :].mean(dim=-2))
        k_cent = torch.stack(centroids, dim=-2)  # [B, H_kv, N_blk, D_h]

        q_group = qh.view(b, self.kv_heads, g, t, self.head_dim).mean(dim=2)
        group_scores = (q_group @ k_cent.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = _topk_causal_mask_from_scores(group_scores.detach(), t, self.block_size, self.top_k).repeat_interleave(
            g, dim=1
        )
        attn_out = _dense_sdpa(qh, kh, vh, mask=mask).transpose(1, 2).reshape(b, t, self.d)
        x = x + self.o_proj(attn_out)
        return x + self.ffn(self.norm2(x))


@pytest.mark.parametrize("device", DEVICES)
def test_paper_moonshot_moba_fwd_bwd_causality_and_export_parity(device):
    tol = _tol(device)
    b, t, d, heads, kv_heads, blk, top_k, ffn = 2, 13, 32, 4, 2, 4, 2, 96
    src = f"""
    h = rms_norm(x, name="norm1")
    q = linear(h, {d}, bias=False, name="q_proj")
    k = linear(h, {kv_heads * (d // heads)}, bias=False, name="k_proj")
    v = linear(h, {kv_heads * (d // heads)}, bias=False, name="v_proj")
    a = block_sparse_attention(q, k, v, {heads}, kv_heads={kv_heads}, pattern="topk",
                               block_size={blk}, top_k={top_k}, causal=True, name="moba")
    x = add(x, linear(a, {d}, bias=False, name="o_proj"))
    add(x, swiglu(rms_norm(x, name="norm2"), {ffn}, bias=False, name="ffn"))
    """
    plan = resolve(src, input_shape=("B", t, d), output_shape=("B", t, d))
    hndl_model = build(plan, device=device, initialization_seed=201)
    ref = ReferenceMoBABlock(d=d, heads=heads, kv_heads=kv_heads, block_size=blk, top_k=top_k, ffn=ffn).to(device)

    with torch.no_grad():
        for name in ("norm1", "q_proj", "k_proj", "v_proj", "o_proj", "norm2"):
            getattr(ref, name).weight.copy_(hndl_model[name].weight)
        ref.ffn.gate.weight.copy_(hndl_model["ffn"].gate.weight)
        ref.ffn.up.weight.copy_(hndl_model["ffn"].up.weight)
        ref.ffn.down.weight.copy_(hndl_model["ffn"].down.weight)

    torch.manual_seed(202)
    x_base = torch.randn(b, t, d, device=device)
    xh = x_base.clone().requires_grad_()
    xr = x_base.clone().requires_grad_()
    w = torch.randn(b, t, d, device=device)

    yh = hndl_model(xh)
    yr = ref(xr)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).sum().backward()
    (yr * w).sum().backward()
    torch.testing.assert_close(xh.grad, xr.grad, **tol)
    for name in ("norm1", "q_proj", "k_proj", "v_proj", "o_proj", "norm2"):
        torch.testing.assert_close(hndl_model[name].weight.grad, getattr(ref, name).weight.grad, **tol)
    torch.testing.assert_close(hndl_model["ffn"].gate.weight.grad, ref.ffn.gate.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["ffn"].up.weight.grad, ref.ffn.up.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["ffn"].down.weight.grad, ref.ffn.down.weight.grad, **tol)

    # Strict causality check on non-divisible sequence
    with torch.no_grad():
        x_pert = x_base.clone()
        x_pert[:, 6:] = torch.randn_like(x_pert[:, 6:]) * 5.0
        assert torch.equal(hndl_model.eval()(x_pert)[:, :6], hndl_model.eval()(x_base)[:, :6])

    _assert_prepared_export_and_standalone(plan, hndl_model, x_base, device)


# ---------------------------------------------------------------------------
# 3. VAR (arXiv:2404.02905) & ByteDance Infinity (arXiv:2412.04431) (+ RVQ)
# ---------------------------------------------------------------------------


class ReferenceVARBlock(nn.Module):
    def __init__(self, d=64, heads=4, ffn=192, block_sizes=(1, 4, 9, 16)):
        super().__init__()
        self.d = d
        self.heads = heads
        self.head_dim = d // heads
        self.block_sizes = block_sizes
        self.attn_norm = _RefRMSNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.ffn_norm = _RefRMSNorm(d)
        self.ffn = _RefSwiGLU(d, ffn)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, t, _ = h.shape
        u = self.attn_norm(h)
        qh = self.q_proj(u).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        kh = self.k_proj(u).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        vh = self.v_proj(u).view(b, t, self.heads, self.head_dim).transpose(1, 2)

        bids = torch.repeat_interleave(
            torch.arange(len(self.block_sizes), device=h.device),
            torch.tensor(self.block_sizes, device=h.device, dtype=torch.int64),
        )
        mask = (bids[None, :] <= bids[:, None]).view(1, 1, t, t)
        attn = _dense_sdpa(qh, kh, vh, mask=mask).transpose(1, 2).reshape(b, t, self.d)
        h = h + self.o_proj(attn)
        return h + self.ffn(self.ffn_norm(h))


class ReferenceVARInfinity(nn.Module):
    """Plain PyTorch VAR + Infinity bitwise BSQ/IVC model matching var_infinity_tiny.hndl."""

    def __init__(self, t=30, bits=16, d=64, heads=4, ffn=192, layers=2, block_sizes=(1, 4, 9, 16)):
        super().__init__()
        self.t = t
        self.bits = bits
        self.in_proj = nn.Linear(bits, d, bias=True)
        self.scale_pos = nn.Parameter(torch.zeros(1, t, d))
        self.blocks = nn.ModuleList([ReferenceVARBlock(d=d, heads=heads, ffn=ffn, block_sizes=block_sizes) for _ in range(layers)])
        self.final_norm = _RefRMSNorm(d)
        self.ivc_head = nn.Linear(d, 2 * bits, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Exact Binary Spherical Quantization (Infinity)
        u = x / (torch.linalg.vector_norm(x, ord=2, dim=-1, keepdim=True) + 1e-6)
        q = torch.where(u >= 0, 1.0, -1.0) / math.sqrt(self.bits)
        q_st = u + (q - u).detach()

        h = self.in_proj(q_st) + self.scale_pos
        for blk in self.blocks:
            h = blk(h)
        logits = self.ivc_head(self.final_norm(h))
        return logits.reshape(x.shape[0], self.t, self.bits, 2)


@pytest.mark.parametrize("device", DEVICES)
def test_paper_var_infinity_recipe_fwd_bwd_and_export_parity(device):
    tol = _tol(device)
    source, _, kwargs = load_recipe("var_infinity_tiny")
    plan = resolve(source, **kwargs)
    hndl_model = build(plan, device=device, initialization_seed=301)
    ref = ReferenceVARInfinity().to(device)

    with torch.no_grad():
        ref.in_proj.weight.copy_(hndl_model["in_proj"].weight)
        ref.in_proj.bias.copy_(hndl_model["in_proj"].bias)
        ref.scale_pos.copy_(hndl_model["scale_pos"].weight.unsqueeze(0))
        ref.final_norm.weight.copy_(hndl_model["final_norm"].weight)
        ref.ivc_head.weight.copy_(hndl_model["ivc_head"].weight)
        ref.ivc_head.bias.copy_(hndl_model["ivc_head"].bias)
        for i, blk in enumerate(ref.blocks):
            pfx = f"block_{i}_"
            for name in ("attn_norm", "q_proj", "k_proj", "v_proj", "o_proj", "ffn_norm"):
                getattr(blk, name).weight.copy_(hndl_model[pfx + name].weight)
            blk.ffn.gate.weight.copy_(hndl_model[pfx + "ffn"].gate.weight)
            blk.ffn.up.weight.copy_(hndl_model[pfx + "ffn"].up.weight)
            blk.ffn.down.weight.copy_(hndl_model[pfx + "ffn"].down.weight)

    torch.manual_seed(302)
    x_base = torch.randn(2, 30, 16, device=device)
    xh = x_base.clone().requires_grad_()
    xr = x_base.clone().requires_grad_()
    w = torch.randn(2, 30, 16, 2, device=device)

    yh = hndl_model(xh)
    yr = ref(xr)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).sum().backward()
    (yr * w).sum().backward()
    torch.testing.assert_close(xh.grad, xr.grad, **tol)
    torch.testing.assert_close(hndl_model["in_proj"].weight.grad, ref.in_proj.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["in_proj"].bias.grad, ref.in_proj.bias.grad, **tol)
    torch.testing.assert_close(hndl_model["scale_pos"].weight.grad, ref.scale_pos.grad.squeeze(0), **tol)
    torch.testing.assert_close(hndl_model["final_norm"].weight.grad, ref.final_norm.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["ivc_head"].weight.grad, ref.ivc_head.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["ivc_head"].bias.grad, ref.ivc_head.bias.grad, **tol)
    for i, blk in enumerate(ref.blocks):
        pfx = f"block_{i}_"
        for name in ("attn_norm", "q_proj", "k_proj", "v_proj", "o_proj", "ffn_norm"):
            torch.testing.assert_close(hndl_model[pfx + name].weight.grad, getattr(blk, name).weight.grad, **tol)
        torch.testing.assert_close(hndl_model[pfx + "ffn"].gate.weight.grad, blk.ffn.gate.weight.grad, **tol)
        torch.testing.assert_close(hndl_model[pfx + "ffn"].up.weight.grad, blk.ffn.up.weight.grad, **tol)
        torch.testing.assert_close(hndl_model[pfx + "ffn"].down.weight.grad, blk.ffn.down.weight.grad, **tol)

    _assert_prepared_export_and_standalone(plan, hndl_model, x_base, device)


@pytest.mark.parametrize("device", DEVICES)
def test_paper_var_mimi_residual_vq_parity(device):
    """Multi-stage Residual VQ (VAR / Mimi Split-RVQ) forward, STE input grad, and index parity."""
    tol = _tol(device)
    src = """
    h = linear(x, 16, name="enc")
    q, ids = quantize(h, "vq", num_codes=24, stages=3, return_indices=True, name="rvq")
    out = linear(q, 16, name="dec")
    """
    plan = resolve(src, input_shape=("B", 8, 16), output_shape={"out": ("B", 8, 16), "ids": ("B", 8, 3)})
    hndl_model = build(plan, device=device, initialization_seed=311)

    enc_ref = nn.Linear(16, 16).to(device)
    dec_ref = nn.Linear(16, 16).to(device)
    codebooks = hndl_model["rvq"].codebooks.detach().clone()
    with torch.no_grad():
        enc_ref.weight.copy_(hndl_model["enc"].weight)
        enc_ref.bias.copy_(hndl_model["enc"].bias)
        dec_ref.weight.copy_(hndl_model["dec"].weight)
        dec_ref.bias.copy_(hndl_model["dec"].bias)

    torch.manual_seed(312)
    x_base = torch.randn(2, 8, 16, device=device)
    xh = x_base.clone().requires_grad_()
    xr = x_base.clone().requires_grad_()

    res_h = hndl_model(x=xh)
    hr = enc_ref(xr)
    residual = hr.detach()
    q_acc = torch.zeros_like(hr)
    ref_ids = []
    for s in range(3):
        cb = codebooks[s]
        d2 = torch.cdist(residual.reshape(-1, 16), cb)
        idx = d2.argmin(dim=-1).reshape(2, 8)
        e_s = cb[idx]
        q_acc = q_acc + e_s
        residual = residual - e_s
        ref_ids.append(idx)
    q_st = hr + (q_acc - hr).detach()
    yr = dec_ref(q_st)
    ref_ids_t = torch.stack(ref_ids, dim=-1)

    assert torch.equal(res_h["ids"], ref_ids_t)
    torch.testing.assert_close(res_h["out"], yr, **tol)

    w = torch.randn_like(yr)
    (res_h["out"] * w).sum().backward()
    (yr * w).sum().backward()
    torch.testing.assert_close(xh.grad, xr.grad, **tol)
    torch.testing.assert_close(hndl_model["enc"].weight.grad, enc_ref.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["enc"].bias.grad, enc_ref.bias.grad, **tol)
    torch.testing.assert_close(hndl_model["dec"].weight.grad, dec_ref.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["dec"].bias.grad, dec_ref.bias.grad, **tol)


# ---------------------------------------------------------------------------
# 4. MIT Radial Attention (arXiv:2506.19852, NeurIPS '25)
# ---------------------------------------------------------------------------


def _reference_radial_mask(frames, height, width, sink_frames, causal, device):
    """Independent loop-based plain PyTorch MIT Radial Attention mask builder."""
    total = frames * height * width
    spatial = height * width
    max_b = int(math.floor(math.log2(max(frames - 1, 1))))
    spans = [(height, width)]
    h_cur, w_cur = height, width
    for _ in range(max_b):
        if h_cur >= w_cur:
            h_cur = max(1, (h_cur + 1) // 2)
        else:
            w_cur = max(1, (w_cur + 1) // 2)
        spans.append((h_cur, w_cur))

    allowed = torch.zeros((total, total), device=device, dtype=torch.bool)
    for fi in range(frames):
        for fj in range(frames):
            if causal and fj > fi:
                continue
            i0, i1 = fi * spatial, (fi + 1) * spatial
            j0, j1 = fj * spatial, (fj + 1) * spatial
            if fi == fj or fj < sink_frames:
                allowed[i0:i1, j0:j1] = True
            else:
                band = int(math.floor(math.log2(abs(fi - fj))))
                hs, ws = spans[band]
                for si in range(spatial):
                    ri, ci = divmod(si, width)
                    for sj in range(spatial):
                        rj, cj = divmod(sj, width)
                        if (ri // hs == rj // hs) and (ci // ws == cj // ws):
                            allowed[i0 + si, j0 + sj] = True
    if causal:
        allowed &= torch.tril(torch.ones((total, total), device=device, dtype=torch.bool))
    return allowed


class ReferenceRadialVideoDiTBlock(nn.Module):
    """Plain PyTorch 3D Video DiT block using MIT Radial Attention (arXiv:2506.19852)."""

    def __init__(self, d=32, heads=4, kv_heads=2, grid=(6, 4, 4), sink_frames=1, ffn=96):
        super().__init__()
        self.d = d
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = d // heads
        self.grid = grid
        self.sink_frames = sink_frames

        self.norm1 = _RefRMSNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.norm2 = _RefRMSNorm(d)
        self.ffn = _RefSwiGLU(d, ffn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        h = self.norm1(x)
        qh = self.q_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        kh = self.k_proj(h).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        vh = self.v_proj(h).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        mask = _reference_radial_mask(*self.grid, self.sink_frames, False, x.device).view(1, 1, t, t)
        attn = _dense_sdpa(qh, kh, vh, mask=mask).transpose(1, 2).reshape(b, t, self.d)
        x = x + self.o_proj(attn)
        return x + self.ffn(self.norm2(x))


@pytest.mark.parametrize("device", DEVICES)
def test_paper_mit_radial_attention_video_dit_fwd_bwd_and_export_parity(device):
    tol = _tol(device)
    grid = (6, 4, 4)
    b, t, d, heads, kv_heads, ffn = 2, 6 * 4 * 4, 32, 4, 2, 96
    src = f"""
    h = rms_norm(x, name="norm1")
    q = linear(h, {d}, bias=False, name="q_proj")
    k = linear(h, {kv_heads * (d // heads)}, bias=False, name="k_proj")
    v = linear(h, {kv_heads * (d // heads)}, bias=False, name="v_proj")
    a = block_sparse_attention(q, k, v, {heads}, kv_heads={kv_heads}, pattern="radial",
                               grid_shape={grid}, sink_frames=1, causal=False, name="radial")
    x = add(x, linear(a, {d}, bias=False, name="o_proj"))
    add(x, swiglu(rms_norm(x, name="norm2"), {ffn}, bias=False, name="ffn"))
    """
    plan = resolve(src, input_shape=("B", t, d), output_shape=("B", t, d))
    # Verify O(n log n) sparsity reduction in static profiler vs dense attention
    dense_sdpa_flops = 1 * heads * (t * t) * (4 * (d // heads) + 3)
    assert plan.profile()["radial"].forward_flops < dense_sdpa_flops

    hndl_model = build(plan, device=device, initialization_seed=401)
    ref = ReferenceRadialVideoDiTBlock(d=d, heads=heads, kv_heads=kv_heads, grid=grid, sink_frames=1, ffn=ffn).to(device)

    with torch.no_grad():
        for name in ("norm1", "q_proj", "k_proj", "v_proj", "o_proj", "norm2"):
            getattr(ref, name).weight.copy_(hndl_model[name].weight)
        ref.ffn.gate.weight.copy_(hndl_model["ffn"].gate.weight)
        ref.ffn.up.weight.copy_(hndl_model["ffn"].up.weight)
        ref.ffn.down.weight.copy_(hndl_model["ffn"].down.weight)

    torch.manual_seed(402)
    x_base = torch.randn(b, t, d, device=device)
    xh = x_base.clone().requires_grad_()
    xr = x_base.clone().requires_grad_()
    w = torch.randn(b, t, d, device=device)

    yh = hndl_model(xh)
    yr = ref(xr)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).sum().backward()
    (yr * w).sum().backward()
    torch.testing.assert_close(xh.grad, xr.grad, **tol)
    for name in ("norm1", "q_proj", "k_proj", "v_proj", "o_proj", "norm2"):
        torch.testing.assert_close(hndl_model[name].weight.grad, getattr(ref, name).weight.grad, **tol)
    torch.testing.assert_close(hndl_model["ffn"].gate.weight.grad, ref.ffn.gate.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["ffn"].up.weight.grad, ref.ffn.up.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["ffn"].down.weight.grad, ref.ffn.down.weight.grad, **tol)

    _assert_prepared_export_and_standalone(plan, hndl_model, x_base, device)
