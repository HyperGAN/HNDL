"""Exact forward, backward (input + all parameter gradients), streaming,
PreparedNetwork, prepare_for_export, and standalone-codegen parity tests
against independent textbook PyTorch reference implementations for all 6 SOTA
papers unlocked by Track 2E:

1. BitNet b1.58 2B4T (Ma et al., arXiv:2504.12285, Microsoft Research)
2. OpenAI gpt-oss (OpenAI, arXiv:2508.10925)
3. Llama 4 iRoPE + Pre-Weighted MoE (Meta AI, meta-llama/Llama-4-Scout)
4. Block Diffusion LM / BD3-LM (Arriola et al., arXiv:2503.09573, ICLR '25 Oral)
5. Generalized Neighborhood Attention / GNA / NATTEN (Hassani et al., arXiv:2504.16922)
6. DeepSeek-V3.2 DSA + Hadamard Lightning Indexer (DeepSeek-AI, arXiv:2512.02556)
"""

import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hndl import prepare_for_export, resolve
from hndl.torch import InferenceCache, build
from tests._network_examples import load as load_recipe

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _tol(device):
    if device == "cuda:0":
        return {"atol": 2e-4, "rtol": 2e-4}
    return {"atol": 1e-5, "rtol": 1e-4}


def _compile_standalone(plan, reference_model, device):
    ns = {}
    exec(plan.to_python_source(), ns)
    gen = ns["Model"]().to(device=device).eval()
    gen.load_state_dict(reference_model.state_dict())
    return gen


def _assert_prepared_export_and_standalone(plan, hndl_model, inputs, device):
    tol = _tol(device)
    hndl_model.eval()
    prepared = hndl_model.prepare()
    exported = prepare_for_export(hndl_model, example_inputs=inputs)
    standalone = _compile_standalone(plan, hndl_model, device)
    with torch.no_grad():
        if isinstance(inputs, dict):
            full = hndl_model(**inputs)
            p_out = prepared(**inputs)
            e_out = exported(**inputs)
            s_out = standalone(**inputs)
        else:
            full = hndl_model(inputs)
            p_out = prepared(inputs)
            e_out = exported(inputs)
            s_out = standalone(inputs)
        if isinstance(full, dict):
            if not isinstance(p_out, dict) and len(full) == 1:
                p_out = {next(iter(full)): p_out}
            if not isinstance(e_out, dict) and len(full) == 1:
                e_out = {next(iter(full)): e_out}
            if not isinstance(s_out, dict) and len(full) == 1:
                s_out = {next(iter(full)): s_out}
            for k in full:
                torch.testing.assert_close(p_out[k], full[k], **tol)
                torch.testing.assert_close(e_out[k], full[k], **tol)
                torch.testing.assert_close(s_out[k], full[k], **tol)
        else:
            torch.testing.assert_close(p_out, full, **tol)
            torch.testing.assert_close(e_out, full, **tol)
            torch.testing.assert_close(s_out, full, **tol)
    return exported


def _ref_rms_norm(x, weight=None, eps=1e-6):
    return F.rms_norm(x, (x.shape[-1],), weight, eps)


def _ref_rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _ref_rope_1d(x, heads, theta=10000.0):
    """Apply standard 1D rotate-half RoPE to [B, T, H*D_h] or [B, H, T, D_h]."""
    if x.ndim == 3:
        b, t, d = x.shape
        hd = d // heads
        xh = x.view(b, t, heads, hd).transpose(1, 2)
    else:
        b, heads, t, hd = x.shape
        xh = x
    exp = torch.arange(0, hd, 2, device=x.device, dtype=torch.float32) / hd
    inv_freq = float(theta) ** (-exp)
    angles = torch.arange(t, device=x.device, dtype=torch.float32)[:, None] * inv_freq[None, :]
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(x.dtype)[None, None, :, :]
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(x.dtype)[None, None, :, :]
    rot = xh * cos + _ref_rotate_half(xh) * sin
    if x.ndim == 3:
        return rot.transpose(1, 2).reshape(b, t, heads * hd)
    return rot


def _ref_rope_nd(x, heads, grid_shape, theta=10000.0):
    """Apply N-D axial rotate-half RoPE to [B, T, H*D_h]."""
    b, t, d = x.shape
    hd = d // heads
    n_axes = len(grid_shape)
    d_axis = hd // n_axes
    exp = torch.arange(0, d_axis, 2, device=x.device, dtype=torch.float32) / d_axis
    inv_freq = float(theta) ** (-exp)
    axes = [torch.arange(g, device=x.device, dtype=torch.float32) for g in grid_shape]
    mesh = torch.meshgrid(*axes, indexing="ij")
    coords = torch.stack([m.reshape(-1) for m in mesh], dim=-1)  # [T, n_axes]
    angles = (coords.unsqueeze(-1) * inv_freq.view(1, 1, -1)).reshape(t, hd // 2)
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(x.dtype)[None, None, :, :]
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(x.dtype)[None, None, :, :]
    xh = x.view(b, t, heads, hd).transpose(1, 2)
    rot = xh * cos + _ref_rotate_half(xh) * sin
    return rot.transpose(1, 2).reshape(b, t, d)


def _ref_sylvester_hadamard(x):
    d = x.shape[-1]
    h = torch.ones((1, 1), device=x.device, dtype=torch.float32)
    while h.shape[0] < d:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    h = (h / math.sqrt(d)).to(x.dtype)
    return F.linear(x, h)


class _RefRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return _ref_rms_norm(x, self.weight, self.eps)


class _RefSwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


# ===========================================================================
# 1. BitNet b1.58 2B4T (arXiv:2504.12285)
# ===========================================================================


class _RefBitLinear(nn.Module):
    """Textbook BitNet b1.58 BitLinear: per-token INT8 absmax + absmean ternary STE."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x):
        # Per-token symmetric INT8 absmax activation STE
        x_scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0
        x_q = torch.round(torch.clamp(x / x_scale, -127.0, 127.0)) * x_scale
        x_ste = x + (x_q - x).detach()
        # Absmean ternary weight STE
        w_scale = self.weight.abs().mean().clamp(min=1e-5)
        w_q = torch.round(self.weight / w_scale).clamp(-1.0, 1.0) * w_scale
        w_ste = self.weight + (w_q - self.weight).detach()
        return F.linear(x_ste, w_ste)


class _RefBitNetBlock(nn.Module):
    def __init__(self, d=64, heads=4, kv_heads=2, ffn=160):
        super().__init__()
        self.d, self.heads, self.kv_heads = d, heads, kv_heads
        self.hd = d // heads
        kv_dim = kv_heads * self.hd
        self.attn_norm = _RefRMSNorm(d)
        self.q_proj = _RefBitLinear(d, d)
        self.k_proj = _RefBitLinear(d, kv_dim)
        self.v_proj = _RefBitLinear(d, kv_dim)
        self.attn_sub_norm = _RefRMSNorm(d)
        self.o_proj = _RefBitLinear(d, d)
        self.ffn_norm = _RefRMSNorm(d)
        self.gate_proj = _RefBitLinear(d, ffn)
        self.up_proj = _RefBitLinear(d, ffn)
        self.ffn_sub_norm = _RefRMSNorm(ffn)
        self.down_proj = _RefBitLinear(ffn, d)

    def forward(self, x):
        b, t, _ = x.shape
        h = self.attn_norm(x)
        q = _ref_rope_1d(self.q_proj(h), self.heads).view(b, t, self.heads, self.hd).transpose(1, 2)
        k = _ref_rope_1d(self.k_proj(h), self.kv_heads).view(b, t, self.kv_heads, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.kv_heads, self.hd).transpose(1, 2)
        k = k.repeat_interleave(self.heads // self.kv_heads, dim=1)
        v = v.repeat_interleave(self.heads // self.kv_heads, dim=1)
        mask = torch.ones((t, t), device=x.device, dtype=torch.bool).triu(1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)
        a = (scores.masked_fill(mask, float("-inf")).softmax(dim=-1) @ v).transpose(1, 2).reshape(b, t, self.d)
        x = x + self.o_proj(self.attn_sub_norm(a))

        h2 = self.ffn_norm(x)
        g = F.relu(self.gate_proj(h2))
        m = self.ffn_sub_norm((g * g) * self.up_proj(h2))
        return x + self.down_proj(m)


class _RefBitNetLLM(nn.Module):
    def __init__(self, vocab=128, d=64, layers=2):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([_RefBitNetBlock(d=d) for _ in range(layers)])
        self.final_norm = _RefRMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids):
        x = self.tok_emb(ids)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.final_norm(x))


@pytest.mark.parametrize("device", DEVICES)
def test_paper_bitnet_b158_fwd_bwd_streaming_and_folded_export_parity(device):
    tol = _tol(device)
    source, _, kwargs = load_recipe("bitnet_b158_tiny")
    plan = resolve(source, **kwargs)
    hm = build(plan, device=device, initialization_seed=201)
    ref = _RefBitNetLLM().to(device)

    with torch.no_grad():
        ref.tok_emb.weight.copy_(hm["tok_emb"].weight)
        ref.final_norm.weight.copy_(hm["final_norm"].weight)
        ref.lm_head.weight.copy_(hm["lm_head"].weight)
        for i, blk in enumerate(ref.blocks):
            p = f"block_{i}_"
            blk.attn_norm.weight.copy_(hm[p + "attn_norm"].weight)
            blk.attn_sub_norm.weight.copy_(hm[p + "attn_sub_norm"].weight)
            blk.ffn_norm.weight.copy_(hm[p + "ffn_norm"].weight)
            blk.ffn_sub_norm.weight.copy_(hm[p + "ffn_sub_norm"].weight)
            for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                getattr(blk, proj_name).weight.copy_(hm[f"{p}{proj_name}_proj"].weight)

    torch.manual_seed(202)
    ids = torch.randint(0, 128, (2, 16), device=device, dtype=torch.int64)
    w = torch.randn(2, 16, 128, device=device)

    yh = hm(ids)
    yr = ref(ids)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).sum().backward()
    (yr * w).sum().backward()

    torch.testing.assert_close(hm["tok_emb"].weight.grad, ref.tok_emb.weight.grad, **tol)
    torch.testing.assert_close(hm["final_norm"].weight.grad, ref.final_norm.weight.grad, **tol)
    torch.testing.assert_close(hm["lm_head"].weight.grad, ref.lm_head.weight.grad, **tol)
    for i, blk in enumerate(ref.blocks):
        p = f"block_{i}_"
        for norm_name in ("attn_norm", "attn_sub_norm", "ffn_norm", "ffn_sub_norm"):
            torch.testing.assert_close(hm[p + norm_name].weight.grad, getattr(blk, norm_name).weight.grad, **tol)
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            torch.testing.assert_close(
                hm[f"{p}{proj_name}_proj"].weight.grad, getattr(blk, proj_name).weight.grad, **tol
            )

    # Folded export folds BitLinear weights into plain ternary nn.Linear modules
    exported = _assert_prepared_export_and_standalone(plan, hm, ids, device)
    folded_q = exported["block_0_q_proj_proj"]
    assert type(folded_q) is nn.Linear
    w_scale = hm["block_0_q_proj_proj"].weight.detach().abs().mean().clamp(min=1e-5)
    levels = folded_q.weight / w_scale
    torch.testing.assert_close(levels, torch.round(levels).clamp(-1.0, 1.0), atol=1e-5, rtol=1e-5)

    # Streaming parity
    hm.eval()
    cache = InferenceCache(max_seq_len=32)
    with torch.no_grad():
        full = hm(ids)
        chunks = [hm(ids[:, :6], cache=cache)]
        for t in range(6, 16):
            chunks.append(hm(ids[:, t : t + 1], cache=cache))
        torch.testing.assert_close(torch.cat(chunks, dim=1), full, **tol)


# ===========================================================================
# 2. OpenAI gpt-oss (arXiv:2508.10925)
# ===========================================================================


class _RefGptOssExpert(nn.Module):
    def __init__(self, d=64, ffn=64):
        super().__init__()
        self.gu_proj = nn.Linear(d, 2 * ffn, bias=True)
        self.down_proj = nn.Linear(ffn, d, bias=True)

    def forward(self, h):
        g0, u0 = self.gu_proj(h).chunk(2, dim=-1)
        g = torch.minimum(g0, torch.tensor(7.0, device=h.device, dtype=h.dtype))
        u = torch.clamp(u0, -7.0, 7.0)
        return self.down_proj((u + 1.0) * g * torch.sigmoid(1.702 * g))


class _RefGptOssLayer(nn.Module):
    def __init__(self, d=64, heads=4, kv_heads=2, window_size=0, experts=4, top_k=2, ffn=64):
        super().__init__()
        self.d, self.heads, self.kv_heads = d, heads, kv_heads
        self.hd = d // heads
        self.window_size = window_size
        self.top_k = top_k
        kv_dim = kv_heads * self.hd
        self.attn_norm = _RefRMSNorm(d)
        self.q_proj = nn.Linear(d, d, bias=True)
        self.k_proj = nn.Linear(d, kv_dim, bias=True)
        self.v_proj = nn.Linear(d, kv_dim, bias=True)
        self.sinks = nn.Parameter(torch.zeros(heads))
        self.o_proj = nn.Linear(d, d, bias=True)
        self.ffn_norm = _RefRMSNorm(d)
        self.router = nn.Linear(d, experts, bias=True)
        self.experts = nn.ModuleList([_RefGptOssExpert(d, ffn) for _ in range(experts)])

    def forward(self, x):
        b, t, _ = x.shape
        h = self.attn_norm(x)
        q = _ref_rope_1d(self.q_proj(h), self.heads).view(b, t, self.heads, self.hd).transpose(1, 2)
        k = _ref_rope_1d(self.k_proj(h), self.kv_heads).view(b, t, self.kv_heads, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.kv_heads, self.hd).transpose(1, 2)
        k = k.repeat_interleave(self.heads // self.kv_heads, dim=1)
        v = v.repeat_interleave(self.heads // self.kv_heads, dim=1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)
        idx = torch.arange(t, device=x.device)
        diff = idx[:, None] - idx[None, :]
        blocked = (diff < 0) | (diff >= self.window_size) if self.window_size > 0 else (diff < 0)
        scores = scores.masked_fill(blocked, float("-inf"))
        sink_col = self.sinks.view(1, self.heads, 1, 1).expand(b, self.heads, t, 1)
        probs = torch.cat((scores, sink_col), dim=-1).softmax(dim=-1)[..., :-1]
        a = (probs @ v).transpose(1, 2).reshape(b, t, self.d)
        x = x + self.o_proj(a)

        h2 = self.ffn_norm(x).reshape(b * t, self.d)
        vals, e_idx = torch.topk(self.router(h2), self.top_k, dim=-1)
        wts = torch.softmax(vals, dim=-1)
        out = torch.zeros_like(h2)
        for e_id, exp in enumerate(self.experts):
            rows, slots = torch.where(e_idx == e_id)
            if rows.numel() > 0:
                out = out.index_add(0, rows, exp(h2[rows]) * wts[rows, slots].unsqueeze(-1))
        return x + out.reshape(b, t, self.d)


class _RefGptOss(nn.Module):
    def __init__(self, vocab=128, d=64):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([
            _RefGptOssLayer(d=d, window_size=4),
            _RefGptOssLayer(d=d, window_size=0),
            _RefGptOssLayer(d=d, window_size=4),
            _RefGptOssLayer(d=d, window_size=0),
        ])
        self.final_norm = _RefRMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids):
        x = self.tok_emb(ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.final_norm(x))


@pytest.mark.parametrize("device", DEVICES)
def test_paper_gpt_oss_fwd_bwd_streaming_and_export_parity(device):
    tol = _tol(device)
    source, _, kwargs = load_recipe("gpt_oss_tiny")
    plan = resolve(source, **kwargs)
    hm = build(plan, device=device, initialization_seed=301)
    ref = _RefGptOss().to(device)

    with torch.no_grad():
        ref.tok_emb.weight.copy_(hm["tok_emb"].weight)
        ref.final_norm.weight.copy_(hm["final_norm"].weight)
        ref.lm_head.weight.copy_(hm["lm_head"].weight)
        for i, layer in enumerate(ref.layers):
            p = f"layer{i}_"
            # Set non-zero sink logits to exercise per-head sink absorption strongly
            sinks_val = torch.linspace(-0.8 + 0.2 * i, 1.2 + 0.2 * i, 4, device=device)
            hm[p + "attn"].sinks.copy_(sinks_val)
            layer.sinks.copy_(sinks_val)
            layer.attn_norm.weight.copy_(hm[p + "attn_norm"].weight)
            layer.ffn_norm.weight.copy_(hm[p + "ffn_norm"].weight)
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
                getattr(layer, nm).weight.copy_(hm[p + nm].weight)
                getattr(layer, nm).bias.copy_(hm[p + nm].bias)
            hm_moe = hm[p + "moe"]
            layer.router.weight.copy_(hm_moe.router.weight)
            layer.router.bias.copy_(hm_moe.router.bias)
            for e_idx, exp in enumerate(layer.experts):
                hm_exp = hm_moe.experts[e_idx]
                exp.gu_proj.weight.copy_(hm_exp["gu_proj"].weight)
                exp.gu_proj.bias.copy_(hm_exp["gu_proj"].bias)
                exp.down_proj.weight.copy_(hm_exp["down_proj"].weight)
                exp.down_proj.bias.copy_(hm_exp["down_proj"].bias)

    torch.manual_seed(302)
    ids = torch.randint(0, 128, (2, 16), device=device, dtype=torch.int64)
    w = torch.randn(2, 16, 128, device=device)

    yh = hm(ids)
    yr = ref(ids)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).sum().backward()
    (yr * w).sum().backward()

    torch.testing.assert_close(hm["tok_emb"].weight.grad, ref.tok_emb.weight.grad, **tol)
    torch.testing.assert_close(hm["final_norm"].weight.grad, ref.final_norm.weight.grad, **tol)
    torch.testing.assert_close(hm["lm_head"].weight.grad, ref.lm_head.weight.grad, **tol)
    checked_grads = 3
    for i, layer in enumerate(ref.layers):
        p = f"layer{i}_"
        assert hm[p + "attn"].sinks.grad.abs().sum() > 0
        torch.testing.assert_close(hm[p + "attn"].sinks.grad, layer.sinks.grad, **tol)
        torch.testing.assert_close(hm[p + "attn_norm"].weight.grad, layer.attn_norm.weight.grad, **tol)
        torch.testing.assert_close(hm[p + "ffn_norm"].weight.grad, layer.ffn_norm.weight.grad, **tol)
        torch.testing.assert_close(hm[p + "moe"].router.weight.grad, layer.router.weight.grad, **tol)
        torch.testing.assert_close(hm[p + "moe"].router.bias.grad, layer.router.bias.grad, **tol)
        checked_grads += 5
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            torch.testing.assert_close(hm[p + nm].weight.grad, getattr(layer, nm).weight.grad, **tol)
            torch.testing.assert_close(hm[p + nm].bias.grad, getattr(layer, nm).bias.grad, **tol)
            checked_grads += 2
        hm_moe = hm[p + "moe"]
        for e_idx, exp in enumerate(layer.experts):
            hm_exp = hm_moe.experts[e_idx]
            torch.testing.assert_close(hm_exp["gu_proj"].weight.grad, exp.gu_proj.weight.grad, **tol)
            torch.testing.assert_close(hm_exp["gu_proj"].bias.grad, exp.gu_proj.bias.grad, **tol)
            torch.testing.assert_close(hm_exp["down_proj"].weight.grad, exp.down_proj.weight.grad, **tol)
            torch.testing.assert_close(hm_exp["down_proj"].bias.grad, exp.down_proj.bias.grad, **tol)
            checked_grads += 4
    assert checked_grads == len(list(hm.parameters())) == len(list(ref.parameters()))

    _assert_prepared_export_and_standalone(plan, hm, ids, device)

    # Exact InferenceCache streaming parity across alternating window_size=4 & full attention + sinks + MoE
    hm.eval()
    cache = InferenceCache(max_seq_len=32)
    with torch.no_grad():
        full = hm(ids)
        parts = [hm(ids[:, :5], cache=cache)]
        for t in range(5, 16):
            parts.append(hm(ids[:, t : t + 1], cache=cache))
        torch.testing.assert_close(torch.cat(parts, dim=1), full, **tol)


# ===========================================================================
# 3. Llama 4 iRoPE + Pre-Weighted MoE (meta-llama/Llama-4-Scout)
# ===========================================================================


class _RefLlama4MoE(nn.Module):
    def __init__(self, d=64, ffn=64, experts=4, top_k=2):
        super().__init__()
        self.top_k = top_k
        self.ffn_norm = _RefRMSNorm(d)
        self.shared_expert = _RefSwiGLU(d, ffn)
        self.router = nn.Linear(d, experts, bias=False)
        self.experts = nn.ModuleList([_RefSwiGLU(d, ffn) for _ in range(experts)])

    def forward(self, x):
        b, t, d = x.shape
        n = self.ffn_norm(x)
        shared = self.shared_expert(n)
        flat = n.reshape(b * t, d)
        vals, idx = torch.topk(self.router(flat), self.top_k, dim=-1)
        sc = torch.sigmoid(vals)
        wts = sc / sc.sum(dim=-1, keepdim=True).clamp(min=1e-4)
        out = torch.zeros_like(flat)
        for e_id, exp in enumerate(self.experts):
            rows, slots = torch.where(idx == e_id)
            if rows.numel() > 0:
                # Llama 4 pre-FFN router weighting: E_e(w_e * x)
                out = out.index_add(0, rows, exp(flat[rows] * wts[rows, slots].unsqueeze(-1)))
        return x + shared + out.reshape(b, t, d)


class _RefLlama4Layer(nn.Module):
    def __init__(self, d=64, heads=4, kv_heads=2, chunk_size=4, use_rope=True, ffn=64):
        super().__init__()
        self.d, self.heads, self.kv_heads = d, heads, kv_heads
        self.hd = d // heads
        self.chunk_size = chunk_size
        self.use_rope = use_rope
        kv_dim = kv_heads * self.hd
        self.attn_norm = _RefRMSNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, kv_dim, bias=False)
        self.v_proj = nn.Linear(d, kv_dim, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.moe = _RefLlama4MoE(d=d, ffn=ffn)

    def forward(self, x):
        b, t, _ = x.shape
        h = self.attn_norm(x)
        q = self.q_proj(h)
        k = self.k_proj(h)
        v = self.v_proj(h)
        if self.use_rope:
            q = _ref_rope_1d(q, self.heads).view(b, t, self.heads, self.hd)
            k = _ref_rope_1d(k, self.kv_heads).view(b, t, self.kv_heads, self.hd)
            # Post-RoPE per-head unweighted RMS QK-Norm
            q = _ref_rms_norm(q).transpose(1, 2)
            k = _ref_rms_norm(k).transpose(1, 2)
        else:
            q = q.view(b, t, self.heads, self.hd).transpose(1, 2)
            k = k.view(b, t, self.kv_heads, self.hd).transpose(1, 2)
        v = v.view(b, t, self.kv_heads, self.hd).transpose(1, 2)
        k = k.repeat_interleave(self.heads // self.kv_heads, dim=1)
        v = v.repeat_interleave(self.heads // self.kv_heads, dim=1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)
        idx = torch.arange(t, device=x.device)
        if self.chunk_size > 0:
            blocked = ((idx[:, None] // self.chunk_size) != (idx[None, :] // self.chunk_size)) | (idx[None, :] > idx[:, None])
        else:
            blocked = idx[None, :] > idx[:, None]
        a = (scores.masked_fill(blocked, float("-inf")).softmax(dim=-1) @ v).transpose(1, 2).reshape(b, t, self.d)
        x = x + self.o_proj(a)
        return self.moe(x)


class _RefLlama4IRoPE(nn.Module):
    def __init__(self, vocab=128, d=64):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([
            _RefLlama4Layer(d=d, chunk_size=4, use_rope=True),
            _RefLlama4Layer(d=d, chunk_size=4, use_rope=True),
            _RefLlama4Layer(d=d, chunk_size=4, use_rope=True),
            _RefLlama4Layer(d=d, chunk_size=0, use_rope=False),
        ])
        self.final_norm = _RefRMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids):
        x = self.tok_emb(ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.final_norm(x))


@pytest.mark.parametrize("device", DEVICES)
def test_paper_llama4_irope_fwd_bwd_chunk_streaming_and_export_parity(device):
    tol = _tol(device)
    source, _, kwargs = load_recipe("llama4_irope_tiny")
    plan = resolve(source, **kwargs)
    hm = build(plan, device=device, initialization_seed=401)
    ref = _RefLlama4IRoPE().to(device)

    with torch.no_grad():
        ref.tok_emb.weight.copy_(hm["tok_emb"].weight)
        ref.final_norm.weight.copy_(hm["final_norm"].weight)
        ref.lm_head.weight.copy_(hm["lm_head"].weight)
        for i, layer in enumerate(ref.layers):
            p = f"layer{i}_"
            layer.attn_norm.weight.copy_(hm[p + "attn_norm"].weight)
            if i < 3:
                for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    getattr(layer, nm).weight.copy_(hm[p + nm].weight)
            else:
                hm_attn = hm[p + "attn"]
                for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    getattr(layer, nm).weight.copy_(getattr(hm_attn, nm).weight)
            layer.moe.ffn_norm.weight.copy_(hm[p + "ffn_norm"].weight)
            for nm in ("gate", "up", "down"):
                getattr(layer.moe.shared_expert, nm).weight.copy_(getattr(hm[p + "shared_expert"], nm).weight)
            hm_routed = hm[p + "routed_experts"]
            layer.moe.router.weight.copy_(hm_routed.router.weight)
            for e_idx, exp in enumerate(layer.moe.experts):
                for nm in ("gate", "up", "down"):
                    getattr(exp, nm).weight.copy_(getattr(hm_routed.experts[e_idx], nm).weight)

    torch.manual_seed(402)
    ids = torch.randint(0, 128, (2, 16), device=device, dtype=torch.int64)
    w = torch.randn(2, 16, 128, device=device)

    yh = hm(ids)
    yr = ref(ids)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).sum().backward()
    (yr * w).sum().backward()

    torch.testing.assert_close(hm["tok_emb"].weight.grad, ref.tok_emb.weight.grad, **tol)
    torch.testing.assert_close(hm["final_norm"].weight.grad, ref.final_norm.weight.grad, **tol)
    torch.testing.assert_close(hm["lm_head"].weight.grad, ref.lm_head.weight.grad, **tol)
    checked_grads = 3
    for i, layer in enumerate(ref.layers):
        p = f"layer{i}_"
        torch.testing.assert_close(hm[p + "attn_norm"].weight.grad, layer.attn_norm.weight.grad, **tol)
        torch.testing.assert_close(hm[p + "ffn_norm"].weight.grad, layer.moe.ffn_norm.weight.grad, **tol)
        checked_grads += 2
        if i < 3:
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
                torch.testing.assert_close(hm[p + nm].weight.grad, getattr(layer, nm).weight.grad, **tol)
                checked_grads += 1
        else:
            hm_attn = hm[p + "attn"]
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
                torch.testing.assert_close(getattr(hm_attn, nm).weight.grad, getattr(layer, nm).weight.grad, **tol)
                checked_grads += 1
        hm_routed = hm[p + "routed_experts"]
        assert hm_routed.router.weight.grad.abs().sum() > 0
        torch.testing.assert_close(hm_routed.router.weight.grad, layer.moe.router.weight.grad, **tol)
        checked_grads += 1
        for nm in ("gate", "up", "down"):
            torch.testing.assert_close(
                getattr(hm[p + "shared_expert"], nm).weight.grad,
                getattr(layer.moe.shared_expert, nm).weight.grad,
                **tol,
            )
            checked_grads += 1
        for e_idx, exp in enumerate(layer.moe.experts):
            for nm in ("gate", "up", "down"):
                torch.testing.assert_close(
                    getattr(hm_routed.experts[e_idx], nm).weight.grad,
                    getattr(exp, nm).weight.grad,
                    **tol,
                )
                checked_grads += 1
    assert checked_grads == len(list(hm.parameters())) == len(list(ref.parameters()))

    _assert_prepared_export_and_standalone(plan, hm, ids, device)

    # Exact chunk-reset InferenceCache streaming across chunk boundaries (4, 8, 12)
    hm.eval()
    cache = InferenceCache(max_seq_len=32)
    with torch.no_grad():
        full = hm(ids)
        parts = [hm(ids[:, :5], cache=cache), hm(ids[:, 5:9], cache=cache)]
        for t in range(9, 16):
            parts.append(hm(ids[:, t : t + 1], cache=cache))
        torch.testing.assert_close(torch.cat(parts, dim=1), full, **tol)
        # Local chunk layers allocate O(chunk_size=4) KV cache, while global NoPE allocates O(max_seq_len=32)
        local_kv = 2 * 2 * 2 * 4 * 16 * 4   # B=2, H_kv=2, chunk=4, hd=16, fp32
        global_kv = 2 * 2 * 2 * 32 * 16 * 4  # B=2, H_kv=2, max_seq_len=32, hd=16, fp32
        assert cache.allocated_bytes == 3 * local_kv + global_kv


# ===========================================================================
# 4. BD3-LM Block Diffusion (arXiv:2503.09573) + Zero-Leakage Jacobian Test
# ===========================================================================


class _RefAdaLNZero(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.modulation = nn.Linear(d, 3 * d, bias=True)

    def forward(self, x, cond):
        shift, scale, gate = self.modulation(F.silu(cond)).chunk(3, dim=-1)
        normed = F.layer_norm(x, (x.shape[-1],), eps=self.eps)
        return normed * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1), gate.unsqueeze(1)


class _RefBD3LMBlock(nn.Module):
    def __init__(self, d=32, heads=4, ffn=96, t_half=8, blk=4):
        super().__init__()
        self.d, self.heads, self.hd = d, heads, d // heads
        self.t_half, self.blk = t_half, blk
        self.attn_adaln = _RefAdaLNZero(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.ffn_adaln = _RefAdaLNZero(d)
        self.ffn = _RefSwiGLU(d, ffn)

    def forward(self, h, cond):
        b, two_t, _ = h.shape
        t = self.t_half
        h_a, g_a = self.attn_adaln(h, cond)
        q = self.q_proj(h_a)
        k = self.k_proj(h_a)
        v = self.v_proj(h_a)
        q = torch.cat((_ref_rope_1d(q[:, :t], self.heads), _ref_rope_1d(q[:, t:], self.heads)), dim=1)
        k = torch.cat((_ref_rope_1d(k[:, :t], self.heads), _ref_rope_1d(k[:, t:], self.heads)), dim=1)
        qh = q.view(b, two_t, self.heads, self.hd).transpose(1, 2)
        kh = k.view(b, two_t, self.heads, self.hd).transpose(1, 2)
        vh = v.view(b, two_t, self.heads, self.hd).transpose(1, 2)
        # Explicit BD3-LM M_BD | M_OBC | M_BC staircase mask
        idx = torch.arange(two_t, device=h.device)
        qn = idx < t
        blk_id = (idx % t) // self.blk
        allowed = (
            (qn[:, None] & qn[None, :] & (blk_id[:, None] == blk_id[None, :]))
            | (qn[:, None] & (~qn[None, :]) & (blk_id[None, :] < blk_id[:, None]))
            | ((~qn[:, None]) & (~qn[None, :]) & (blk_id[None, :] <= blk_id[:, None]))
        )
        scores = (qh @ kh.transpose(-2, -1)) / math.sqrt(self.hd)
        a = (scores.masked_fill(~allowed, float("-inf")).softmax(dim=-1) @ vh).transpose(1, 2).reshape(b, two_t, self.d)
        h = h + self.o_proj(a) * g_a
        h_f, g_f = self.ffn_adaln(h, cond)
        return h + self.ffn(h_f) * g_f


class _RefBD3LM(nn.Module):
    def __init__(self, d=32, layers=2):
        super().__init__()
        self.d = d
        self.sigma_proj = nn.Linear(d, d, bias=True)
        self.blocks = nn.ModuleList([_RefBD3LMBlock(d=d) for _ in range(layers)])
        self.final_norm = _RefRMSNorm(d)
        self.out_proj = nn.Linear(d, d, bias=False)

    def _sinusoidal(self, sigma):
        d_per = self.d // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(d_per, device=sigma.device, dtype=torch.float32) / (d_per - 1))
        args = sigma.float() * freqs[None, :]
        return torch.cat((args.sin(), args.cos()), dim=-1).to(sigma.dtype)

    def forward(self, x_noisy, x_clean, sigma):
        cond = F.silu(self.sigma_proj(self._sinusoidal(sigma)))
        h = torch.cat((x_noisy, x_clean), dim=1)
        for blk in self.blocks:
            h = blk(h, cond)
        return self.out_proj(self.final_norm(h))


@pytest.mark.parametrize("device", DEVICES)
def test_paper_bd3lm_fwd_bwd_zero_leakage_jacobian_and_export_parity(device):
    tol = _tol(device)
    source, _, kwargs = load_recipe("bd3lm_tiny")
    plan = resolve(source, **kwargs)
    hm = build(plan, device=device, initialization_seed=501)
    ref = _RefBD3LM().to(device)

    with torch.no_grad():
        # Activate AdaLN-Zero gates with non-zero weights so attention flows through all blocks
        torch.manual_seed(502)
        for i in range(2):
            for aname in (f"block_{i}_attn_adaln", f"block_{i}_ffn_adaln"):
                hm[aname].modulation.weight.normal_(0.0, 0.2)
                hm[aname].modulation.bias.normal_(0.0, 0.2)
        ref.sigma_proj.weight.copy_(hm["sigma_proj"].weight)
        ref.sigma_proj.bias.copy_(hm["sigma_proj"].bias)
        ref.final_norm.weight.copy_(hm["final_norm"].weight)
        ref.out_proj.weight.copy_(hm["out_proj"].weight)
        for i, blk in enumerate(ref.blocks):
            p = f"block_{i}_"
            blk.attn_adaln.modulation.weight.copy_(hm[p + "attn_adaln"].modulation.weight)
            blk.attn_adaln.modulation.bias.copy_(hm[p + "attn_adaln"].modulation.bias)
            blk.ffn_adaln.modulation.weight.copy_(hm[p + "ffn_adaln"].modulation.weight)
            blk.ffn_adaln.modulation.bias.copy_(hm[p + "ffn_adaln"].modulation.bias)
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
                getattr(blk, nm).weight.copy_(hm[p + nm].weight)
            for nm in ("gate", "up", "down"):
                getattr(blk.ffn, nm).weight.copy_(getattr(hm[p + "ffn"], nm).weight)

    torch.manual_seed(503)
    x_noisy = torch.randn(2, 8, 32, device=device, requires_grad=True)
    x_clean = torch.randn(2, 8, 32, device=device, requires_grad=True)
    sigma = torch.rand(2, 1, device=device, requires_grad=True)
    xn_r, xc_r, s_r = (t_.detach().clone().requires_grad_() for t_ in (x_noisy, x_clean, sigma))
    w = torch.randn(2, 16, 32, device=device)

    yh = hm(x_noisy=x_noisy, x_clean=x_clean, sigma=sigma)["output"]
    yr = ref(xn_r, xc_r, s_r)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).sum().backward()
    (yr * w).sum().backward()
    torch.testing.assert_close(x_noisy.grad, xn_r.grad, **tol)
    torch.testing.assert_close(x_clean.grad, xc_r.grad, **tol)
    torch.testing.assert_close(sigma.grad, s_r.grad, **tol)
    torch.testing.assert_close(hm["sigma_proj"].weight.grad, ref.sigma_proj.weight.grad, **tol)
    torch.testing.assert_close(hm["sigma_proj"].bias.grad, ref.sigma_proj.bias.grad, **tol)
    torch.testing.assert_close(hm["final_norm"].weight.grad, ref.final_norm.weight.grad, **tol)
    torch.testing.assert_close(hm["out_proj"].weight.grad, ref.out_proj.weight.grad, **tol)
    checked_grads = 4
    for i, blk in enumerate(ref.blocks):
        p = f"block_{i}_"
        for anm in ("attn_adaln", "ffn_adaln"):
            torch.testing.assert_close(hm[p + anm].modulation.weight.grad, getattr(blk, anm).modulation.weight.grad, **tol)
            torch.testing.assert_close(hm[p + anm].modulation.bias.grad, getattr(blk, anm).modulation.bias.grad, **tol)
            checked_grads += 2
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            torch.testing.assert_close(hm[p + nm].weight.grad, getattr(blk, nm).weight.grad, **tol)
            checked_grads += 1
        for nm in ("gate", "up", "down"):
            torch.testing.assert_close(getattr(hm[p + "ffn"], nm).weight.grad, getattr(blk.ffn, nm).weight.grad, **tol)
            checked_grads += 1
    assert checked_grads == len(list(hm.parameters())) == len(list(ref.parameters()))

    # EXPLICIT ZERO-LEAKAGE JACOBIAN TEST: d(out_noisy, b) / d(x_clean, >= b) == 0
    # and d(out_clean) / d(x_noisy) == 0
    hm.eval()
    for blk_idx, (q_sl, forbidden_clean_sl, allowed_clean_sl) in enumerate([
        (slice(0, 4), slice(0, 8), None),       # noisy block 0 cannot see ANY clean block (0 or 1)
        (slice(4, 8), slice(4, 8), slice(0, 4)),  # noisy block 1 cannot see clean block 1, CAN see clean block 0
    ]):
        xn_j = x_noisy.detach().clone().requires_grad_(True)
        xc_j = x_clean.detach().clone().requires_grad_(True)
        out_j = hm(x_noisy=xn_j, x_clean=xc_j, sigma=sigma.detach())["output"]
        loss_b = (out_j[:, q_sl] * w[:, q_sl]).sum()
        g_clean = torch.autograd.grad(loss_b, xc_j)[0]
        assert torch.equal(g_clean[:, forbidden_clean_sl], torch.zeros_like(g_clean[:, forbidden_clean_sl])), (
            f"BD3-LM leakage detected for noisy block {blk_idx}!"
        )
        if allowed_clean_sl is not None:
            assert g_clean[:, allowed_clean_sl].abs().sum() > 0

    # Clean half must never depend on noisy half
    xn_j = x_noisy.detach().clone().requires_grad_(True)
    out_c = hm(x_noisy=xn_j, x_clean=x_clean.detach(), sigma=sigma.detach())["output"]
    g_noisy_from_clean = torch.autograd.grad((out_c[:, 8:] * w[:, 8:]).sum(), xn_j)[0]
    assert torch.equal(g_noisy_from_clean, torch.zeros_like(g_noisy_from_clean))

    _assert_prepared_export_and_standalone(
        plan, hm, {"x_noisy": x_noisy.detach(), "x_clean": x_clean.detach(), "sigma": sigma.detach()}, device
    )


# ===========================================================================
# 5. GNA / NATTEN 2D & 3D (arXiv:2504.16922)
# ===========================================================================


def _ref_gna_mask(grid_shape, win, stride, dilation, device):
    """Independent textbook N-D GNA neighborhood boolean mask."""
    total = math.prod(grid_shape)
    ndim = len(grid_shape)
    coords = []
    for idx in range(total):
        c = []
        rem = idx
        for axis in range(ndim):
            p = math.prod(grid_shape[axis + 1 :]) if axis + 1 < ndim else 1
            c.append(rem // p)
            rem %= p
        coords.append(c)
    allowed = torch.zeros((total, total), dtype=torch.bool)
    for i in range(total):
        ranges = []
        for a in range(ndim):
            g, w, s, d = grid_shape[a], win[a], stride[a], dilation[a]
            ia = coords[i][a]
            rem = ia % d
            sub = ia // d
            sub_len = (g - 1 - rem) // d + 1
            start = min(max((sub // s) * s + (s // 2) - (w // 2), 0), sub_len - w)
            ranges.append({(start + k) * d + rem for k in range(w)})
        for j in range(total):
            if all(coords[j][a] in ranges[a] for a in range(ndim)):
                allowed[i, j] = True
    return allowed.to(device)


class _RefGNABlock(nn.Module):
    def __init__(self, grid_shape, win, stride, dilation, d=48, heads=2, ffn=64):
        super().__init__()
        self.grid_shape, self.win, self.stride, self.dilation = grid_shape, win, stride, dilation
        self.d, self.heads, self.hd = d, heads, d // heads
        self.attn_norm = _RefRMSNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.ffn_norm = _RefRMSNorm(d)
        self.ffn = _RefSwiGLU(d, ffn)

    def forward(self, x):
        b, t, _ = x.shape
        h = self.attn_norm(x)
        q = _ref_rope_nd(self.q_proj(h), self.heads, self.grid_shape).view(b, t, self.heads, self.hd).transpose(1, 2)
        k = _ref_rope_nd(self.k_proj(h), self.heads, self.grid_shape).view(b, t, self.heads, self.hd).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.heads, self.hd).transpose(1, 2)
        mask = _ref_gna_mask(self.grid_shape, self.win, self.stride, self.dilation, x.device)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)
        a = (scores.masked_fill(~mask, float("-inf")).softmax(dim=-1) @ v).transpose(1, 2).reshape(b, t, self.d)
        x = x + self.o_proj(a)
        return x + self.ffn(self.ffn_norm(x))


class _RefGNANattenModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.img_strided = _RefGNABlock((8, 8), (3, 3), (2, 2), (1, 1))
        self.img_dilated = _RefGNABlock((8, 8), (3, 3), (1, 1), (2, 2))
        self.img_final_norm = _RefRMSNorm(48)
        self.vid_strided = _RefGNABlock((3, 4, 4), (2, 3, 3), (1, 2, 2), (1, 1, 1))
        self.vid_blocked = _RefGNABlock((3, 4, 4), (3, 2, 2), (3, 2, 2), (1, 1, 1))
        self.vid_final_norm = _RefRMSNorm(48)

    def forward(self, img, vid):
        img_out = self.img_final_norm(self.img_dilated(self.img_strided(img)))
        vid_out = self.vid_final_norm(self.vid_blocked(self.vid_strided(vid)))
        return {"img_out": img_out, "vid_out": vid_out}


@pytest.mark.parametrize("device", DEVICES)
def test_paper_gna_natten_2d_3d_fwd_bwd_flex_and_export_parity(device):
    tol = _tol(device)
    source, _, kwargs = load_recipe("gna_natten_tiny")
    plan = resolve(source, **kwargs)
    hm = build(plan, device=device, initialization_seed=601)
    ref = _RefGNANattenModel().to(device)

    with torch.no_grad():
        ref.img_final_norm.weight.copy_(hm["img_final_norm"].weight)
        ref.vid_final_norm.weight.copy_(hm["vid_final_norm"].weight)
        for name in ("img_strided", "img_dilated", "vid_strided", "vid_blocked"):
            blk = getattr(ref, name)
            p = f"{name}_"
            blk.attn_norm.weight.copy_(hm[p + "attn_norm"].weight)
            blk.ffn_norm.weight.copy_(hm[p + "ffn_norm"].weight)
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
                getattr(blk, nm).weight.copy_(hm[p + nm].weight)
            for nm in ("gate", "up", "down"):
                getattr(blk.ffn, nm).weight.copy_(getattr(hm[p + "ffn"], nm).weight)

    torch.manual_seed(602)
    img = torch.randn(2, 64, 48, device=device, requires_grad=True)
    vid = torch.randn(2, 48, 48, device=device, requires_grad=True)
    img_r, vid_r = img.detach().clone().requires_grad_(), vid.detach().clone().requires_grad_()
    w_img = torch.randn_like(img)
    w_vid = torch.randn_like(vid)

    yh = hm(img=img, vid=vid)
    yr = ref(img_r, vid_r)
    torch.testing.assert_close(yh["img_out"], yr["img_out"], **tol)
    torch.testing.assert_close(yh["vid_out"], yr["vid_out"], **tol)

    ((yh["img_out"] * w_img).sum() + (yh["vid_out"] * w_vid).sum()).backward()
    ((yr["img_out"] * w_img).sum() + (yr["vid_out"] * w_vid).sum()).backward()
    torch.testing.assert_close(img.grad, img_r.grad, **tol)
    torch.testing.assert_close(vid.grad, vid_r.grad, **tol)
    torch.testing.assert_close(hm["img_final_norm"].weight.grad, ref.img_final_norm.weight.grad, **tol)
    torch.testing.assert_close(hm["vid_final_norm"].weight.grad, ref.vid_final_norm.weight.grad, **tol)
    checked_grads = 2
    for name in ("img_strided", "img_dilated", "vid_strided", "vid_blocked"):
        blk = getattr(ref, name)
        p = f"{name}_"
        torch.testing.assert_close(hm[p + "attn_norm"].weight.grad, blk.attn_norm.weight.grad, **tol)
        torch.testing.assert_close(hm[p + "ffn_norm"].weight.grad, blk.ffn_norm.weight.grad, **tol)
        checked_grads += 2
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            torch.testing.assert_close(hm[p + nm].weight.grad, getattr(blk, nm).weight.grad, **tol)
            checked_grads += 1
        for nm in ("gate", "up", "down"):
            torch.testing.assert_close(getattr(hm[p + "ffn"], nm).weight.grad, getattr(blk.ffn, nm).weight.grad, **tol)
            checked_grads += 1
    assert checked_grads == len(list(hm.parameters())) == len(list(ref.parameters()))

    _assert_prepared_export_and_standalone(plan, hm, {"img": img.detach(), "vid": vid.detach()}, device)

    if device == "cuda:0":
        hm.eval()
        flex_prep = hm.prepare(attention_backend="flex")
        with torch.no_grad():
            eager = hm(img=img.detach(), vid=vid.detach())
            flex_out = flex_prep(img=img.detach(), vid=vid.detach())
            torch.testing.assert_close(flex_out["img_out"], eager["img_out"], atol=3e-4, rtol=3e-4)
            torch.testing.assert_close(flex_out["vid_out"], eager["vid_out"], atol=3e-4, rtol=3e-4)
            for name in ("img_strided", "img_dilated", "vid_strided", "vid_blocked"):
                assert hm[f"{name}_gna_attn"]._hndl_attention_backend == "flex"


# ===========================================================================
# 6. DeepSeek-V3.2 DSA + Hadamard Lightning Indexer (arXiv:2512.02556)
# ===========================================================================


class _RefDSABlock(nn.Module):
    def __init__(self, d=64, heads=4, r_q=24, r_kv=16, d_nope=12, d_rope=8, d_v=16, h_i=4, d_i=16, d_i_rope=8, top_k=4, ffn=160):
        super().__init__()
        self.d, self.heads = d, heads
        self.d_nope, self.d_rope, self.d_qk, self.d_v = d_nope, d_rope, d_nope + d_rope, d_v
        self.h_i, self.d_i, self.d_i_rope, self.top_k = h_i, d_i, d_i_rope, top_k
        self.attn_norm = _RefRMSNorm(d)
        self.q_a_proj = nn.Linear(d, r_q, bias=False)
        self.q_a_norm = _RefRMSNorm(r_q)
        self.q_b_nope = nn.Linear(r_q, heads * d_nope, bias=False)
        self.q_b_rope = nn.Linear(r_q, heads * d_rope, bias=False)
        self.kv_a_proj = nn.Linear(d, r_kv, bias=False)
        self.kv_a_norm = _RefRMSNorm(r_kv)
        self.k_b_nope = nn.Linear(r_kv, heads * d_nope, bias=False)
        self.k_rope_proj = nn.Linear(d, d_rope, bias=False)
        self.v_b_proj = nn.Linear(r_kv, heads * d_v, bias=False)
        self.idx_q_proj = nn.Linear(r_q, h_i * d_i, bias=False)
        self.idx_k_proj = nn.Linear(d, d_i, bias=False)
        self.idx_k_norm = nn.LayerNorm(d_i)
        self.idx_w_proj = nn.Linear(d, h_i, bias=False)
        self.o_proj = nn.Linear(heads * d_v, d, bias=False)
        self.ffn_norm = _RefRMSNorm(d)
        self.ffn = _RefSwiGLU(d, ffn)

    def forward(self, x):
        b, t, _ = x.shape
        h = self.attn_norm(x)
        c_q = self.q_a_norm(self.q_a_proj(h))
        q_nope = self.q_b_nope(c_q).view(b, t, self.heads, self.d_nope)
        q_rope = _ref_rope_1d(self.q_b_rope(c_q), self.heads).view(b, t, self.heads, self.d_rope)
        qh = torch.cat((q_nope, q_rope), dim=-1).transpose(1, 2)  # [B, H, T, 20]

        c_kv = self.kv_a_norm(self.kv_a_proj(h))
        k_nope = self.k_b_nope(c_kv).view(b, t, self.heads, self.d_nope)
        k_rope = _ref_rope_1d(self.k_rope_proj(h), 1).view(b, t, 1, self.d_rope).expand(b, t, self.heads, self.d_rope)
        kh = torch.cat((k_nope, k_rope), dim=-1).transpose(1, 2)  # [B, H, T, 20]
        vh = self.v_b_proj(c_kv).view(b, t, self.heads, self.d_v).transpose(1, 2)  # [B, H, T, 16]

        # Hadamard-rotated Lightning Indexer
        q_i_raw = self.idx_q_proj(c_q).view(b, t, self.h_i, self.d_i).transpose(1, 2)  # [B, H_I, T, 16]
        q_i = _ref_sylvester_hadamard(
            torch.cat((_ref_rope_1d(q_i_raw[..., :self.d_i_rope], self.h_i), q_i_raw[..., self.d_i_rope:]), dim=-1)
        )
        k_i_ln = self.idx_k_norm(self.idx_k_proj(h))
        k_i = _ref_sylvester_hadamard(
            torch.cat((_ref_rope_1d(k_i_ln[..., :self.d_i_rope], 1), k_i_ln[..., self.d_i_rope:]), dim=-1)
        )
        dots = F.relu(q_i @ k_i.unsqueeze(1).transpose(-2, -1))  # [B, H_I, T, T]
        w_i = (self.idx_w_proj(h) * (1.0 / math.sqrt(self.h_i * self.d_i))).transpose(1, 2).unsqueeze(-1)
        idx_scores = (dots * w_i).sum(dim=1, keepdim=True)  # [B, 1, T, T]

        # Token-level causal top-k mask over strict past + self token (block_size=1)
        t_idx = torch.arange(t, device=x.device)
        future_or_self = t_idx[None, :] >= t_idx[:, None]
        past_scores = idx_scores.detach().masked_fill(future_or_self[None, None, :, :], float("-inf"))
        top_vals, top_idx = torch.topk(past_scores, k=min(self.top_k, t - 1), dim=-1)
        past_valid = (top_idx < t_idx[None, None, :, None]) & (~torch.isneginf(top_vals))
        allowed = torch.zeros((b, 1, t, t), device=x.device, dtype=torch.bool)
        allowed.scatter_(-1, top_idx, past_valid)
        allowed |= torch.eye(t, device=x.device, dtype=torch.bool)[None, None, :, :]

        scores = (qh @ kh.transpose(-2, -1)) / math.sqrt(self.d_qk)
        a = (scores.masked_fill(~allowed, float("-inf")).softmax(dim=-1) @ vh).transpose(1, 2).reshape(b, t, self.heads * self.d_v)
        x = x + self.o_proj(a)
        return x + self.ffn(self.ffn_norm(x)), idx_scores


class _RefDeepSeekV32DSA(nn.Module):
    def __init__(self, vocab=128, d=64):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d)
        self.layer0 = _RefDSABlock(d=d)
        self.layer1 = _RefDSABlock(d=d)
        self.final_norm = _RefRMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, ids):
        x = self.tok_emb(ids)
        x, s0 = self.layer0(x)
        x, s1 = self.layer1(x)
        return {"logits": self.lm_head(self.final_norm(x)), "indexer_scores": torch.cat((s0, s1), dim=1)}


@pytest.mark.parametrize("device", DEVICES)
def test_paper_deepseek_v32_dsa_fwd_bwd_and_export_parity(device):
    tol = _tol(device)
    source, _, kwargs = load_recipe("deepseek_v32_dsa_tiny")
    plan = resolve(source, **kwargs)
    hm = build(plan, device=device, initialization_seed=701)
    ref = _RefDeepSeekV32DSA().to(device)

    with torch.no_grad():
        ref.tok_emb.weight.copy_(hm["tok_emb"].weight)
        ref.final_norm.weight.copy_(hm["final_norm"].weight)
        ref.lm_head.weight.copy_(hm["lm_head"].weight)
        for i in range(2):
            blk = getattr(ref, f"layer{i}")
            p = f"layer{i}_"
            for nm in (
                "attn_norm", "q_a_proj", "q_a_norm", "q_b_nope", "q_b_rope",
                "kv_a_proj", "kv_a_norm", "k_b_nope", "k_rope_proj", "v_b_proj",
                "idx_q_proj", "idx_k_proj", "idx_w_proj", "o_proj", "ffn_norm",
            ):
                getattr(blk, nm).weight.copy_(hm[p + nm].weight)
            blk.idx_k_norm.weight.copy_(hm[p + "idx_k_norm"].weight)
            blk.idx_k_norm.bias.copy_(hm[p + "idx_k_norm"].bias)
            for nm in ("gate", "up", "down"):
                getattr(blk.ffn, nm).weight.copy_(getattr(hm[p + "ffn"], nm).weight)

    torch.manual_seed(702)
    ids = torch.randint(0, 128, (2, 16), device=device, dtype=torch.int64)
    w_log = torch.randn(2, 16, 128, device=device)
    w_idx = torch.randn(2, 2, 16, 16, device=device)

    yh = hm(ids)
    yr = ref(ids)
    torch.testing.assert_close(yh["logits"], yr["logits"], **tol)
    torch.testing.assert_close(yh["indexer_scores"], yr["indexer_scores"], **tol)

    ((yh["logits"] * w_log).sum() + (yh["indexer_scores"] * w_idx).sum()).backward()
    ((yr["logits"] * w_log).sum() + (yr["indexer_scores"] * w_idx).sum()).backward()

    torch.testing.assert_close(hm["tok_emb"].weight.grad, ref.tok_emb.weight.grad, **tol)
    torch.testing.assert_close(hm["final_norm"].weight.grad, ref.final_norm.weight.grad, **tol)
    torch.testing.assert_close(hm["lm_head"].weight.grad, ref.lm_head.weight.grad, **tol)
    checked_grads = 3
    for i in range(2):
        blk = getattr(ref, f"layer{i}")
        p = f"layer{i}_"
        for nm in (
            "attn_norm", "q_a_proj", "q_a_norm", "q_b_nope", "q_b_rope",
            "kv_a_proj", "kv_a_norm", "k_b_nope", "k_rope_proj", "v_b_proj",
            "idx_q_proj", "idx_k_proj", "idx_w_proj", "o_proj", "ffn_norm",
        ):
            torch.testing.assert_close(hm[p + nm].weight.grad, getattr(blk, nm).weight.grad, **tol)
            checked_grads += 1
        torch.testing.assert_close(hm[p + "idx_k_norm"].weight.grad, blk.idx_k_norm.weight.grad, **tol)
        torch.testing.assert_close(hm[p + "idx_k_norm"].bias.grad, blk.idx_k_norm.bias.grad, **tol)
        checked_grads += 2
        for nm in ("gate", "up", "down"):
            torch.testing.assert_close(getattr(hm[p + "ffn"], nm).weight.grad, getattr(blk.ffn, nm).weight.grad, **tol)
            checked_grads += 1
    assert checked_grads == len(list(hm.parameters())) == len(list(ref.parameters()))

    _assert_prepared_export_and_standalone(plan, hm, ids, device)
