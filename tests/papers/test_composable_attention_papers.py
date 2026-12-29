"""Exact forward, backward, InferenceCache, PreparedNetwork, and standalone-export
parity tests against reference PyTorch implementations for 4 recent papers:

- Gated Attention (Qiu et al., arXiv:2505.06708, NeurIPS 2025 Best Paper, G1)
- Forgetting Transformer / FoX (Lin et al., arXiv:2503.02130, ICLR 2025)
- Differential Transformer (Ye et al., arXiv:2410.05258, ICLR 2025)
- Value Residual Learning / ResFormer (Zhou et al., arXiv:2410.17897, ACL 2025)
"""

import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hndl import resolve
from hndl.torch import InferenceCache, build
from tests._network_examples import load as load_recipe

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _tol(device):
    return {"atol": 1e-5, "rtol": 1e-4} if device == "cuda:0" else {"atol": 1e-6, "rtol": 1e-5}


def _compile_standalone(plan, reference_model, device):
    ns = {}
    exec(plan.to_python_source(), ns)
    gen = ns["Model"]().to(device=device).eval()
    gen.load_state_dict(reference_model.state_dict())
    return gen


def _assert_streaming_prepared_and_standalone(plan, hndl_model, x, device, *, is_tokens=False):
    tol = _tol(device)
    hndl_model.eval()
    prepared = hndl_model.prepare()
    standalone = _compile_standalone(plan, hndl_model, device)
    with torch.no_grad():
        full = hndl_model(x)
        torch.testing.assert_close(prepared(x), full, **tol)
        torch.testing.assert_close(standalone(x), full, **tol)

        # Prefill + token-by-token InferenceCache parity (both eager and prepared).
        for runner in (hndl_model, prepared):
            cache = InferenceCache(max_seq_len=x.shape[1] + 4)
            prefill_len = max(1, x.shape[1] // 2)
            parts = [x[:, :prefill_len], *(x[:, i : i + 1] for i in range(prefill_len, x.shape[1]))]
            streamed = torch.cat([runner(p, cache=cache) for p in parts], dim=1)
            torch.testing.assert_close(streamed, full, atol=2e-4, rtol=2e-4)


# ---------------------------------------------------------------------------
# 1. Gated Attention (arXiv:2505.06708, G1 post-SDPA / pre-o_proj sigmoid gate)
# ---------------------------------------------------------------------------


class ReferenceGatedAttention(nn.Module):
    """Exact G1 Gated Attention from Qiu et al. (arXiv:2505.06708)."""

    def __init__(self, d_model: int, heads: int, kv_heads: int, mode: str):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = d_model // heads
        self.mode = mode
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, kv_heads * self.head_dim, bias=False)
        gate_dim = heads if mode == "head" else d_model
        self.gate_proj = nn.Linear(d_model, gate_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal = torch.ones((t, t), device=x.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(causal, float("-inf"))
        y = (scores.softmax(dim=-1) @ v).transpose(1, 2)  # [B, T, H, d_h]
        g = torch.sigmoid(self.gate_proj(x))
        if self.mode == "head":
            y = (y * g.unsqueeze(-1)).reshape(b, t, d)
        else:
            y = y.reshape(b, t, d) * g
        return self.o_proj(y)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["head", "elementwise"])
def test_paper_gated_attention_builtin_parity(device, mode):
    b, t, d, heads, kv_heads = 2, 8, 32, 4, 2
    tol = _tol(device)
    plan = resolve(
        f'attention({heads}, kv_heads={kv_heads}, causal=True, bias=False, output_gate="{mode}", name="attn")',
        input_shape=("B", t, d),
        output_shape=("B", t, d),
    )
    hndl_model = build(plan, device=device, initialization_seed=101)
    ref = ReferenceGatedAttention(d, heads, kv_heads, mode).to(device)
    with torch.no_grad():
        for name in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"):
            getattr(ref, name).weight.copy_(getattr(hndl_model["attn"], name).weight)

    torch.manual_seed(102)
    x_base = torch.randn(b, t, d, device=device)
    xh = x_base.clone().requires_grad_()
    xr = x_base.clone().requires_grad_()
    w = torch.randn(b, t, d, device=device)

    yh = hndl_model(x=xh)["output"]
    yr = ref(xr)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).sum().backward()
    (yr * w).sum().backward()
    torch.testing.assert_close(xh.grad, xr.grad, **tol)
    for name in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"):
        torch.testing.assert_close(
            getattr(hndl_model["attn"], name).weight.grad,
            getattr(ref, name).weight.grad,
            **tol,
        )

    _assert_streaming_prepared_and_standalone(plan, hndl_model, x_base, device)


@pytest.mark.parametrize("device", DEVICES)
def test_paper_gated_attention_composed_sdpa_parity(device):
    b, t, d, heads, kv_heads = 2, 8, 32, 4, 2
    tol = _tol(device)
    src = f"""
    q = linear(x, {d}, bias=False, name="q_proj")
    k = linear(x, {kv_heads * (d // heads)}, bias=False, name="k_proj")
    v = linear(x, {kv_heads * (d // heads)}, bias=False, name="v_proj")
    y = sdpa(q, k, v, {heads}, kv_heads={kv_heads}, causal=True, name="sdpa")
    g = sigmoid(linear(x, {d}, bias=False, name="gate_proj"))
    linear(mul(y, g), {d}, bias=False, name="o_proj")
    """
    plan = resolve(src, input_shape=("B", t, d), output_shape=("B", t, d))
    hndl_model = build(plan, device=device, initialization_seed=103)
    ref = ReferenceGatedAttention(d, heads, kv_heads, "elementwise").to(device)
    with torch.no_grad():
        for name in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"):
            getattr(ref, name).weight.copy_(hndl_model[name].weight)

    torch.manual_seed(104)
    x_base = torch.randn(b, t, d, device=device)
    xh = x_base.clone().requires_grad_()
    xr = x_base.clone().requires_grad_()
    w = torch.randn(b, t, d, device=device)

    yh = hndl_model(x=xh)["output"]
    yr = ref(xr)
    torch.testing.assert_close(yh, yr, **tol)
    (yh * w).sum().backward()
    (yr * w).sum().backward()
    torch.testing.assert_close(xh.grad, xr.grad, **tol)
    for name in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"):
        torch.testing.assert_close(hndl_model[name].weight.grad, getattr(ref, name).weight.grad, **tol)

    _assert_streaming_prepared_and_standalone(plan, hndl_model, x_base, device)


# ---------------------------------------------------------------------------
# 2. Forgetting Transformer / FoX (arXiv:2503.02130, ICLR 2025)
# ---------------------------------------------------------------------------


class ReferenceFoXAttention(nn.Module):
    """Exact Forgetting Transformer (FoX) attention: f_t = sigmoid(W_f x_t + b_f),
    c_t = sum_{tau<=t} log f_tau, D_{i,j} = c_i - c_j (i >= j), -inf (i < j)."""

    def __init__(self, d_model: int, heads: int, kv_heads: int):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = d_model // heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, kv_heads * self.head_dim, bias=False)
        self.f_proj = nn.Linear(d_model, heads, bias=True)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        log_f = F.logsigmoid(self.f_proj(x))  # [B, T, H]
        c = torch.cumsum(log_f, dim=1).transpose(1, 2)  # [B, H, T]
        decay = c.unsqueeze(-1) - c.unsqueeze(-2)  # [B, H, T, T]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim) + decay
        causal = torch.ones((t, t), device=x.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(causal, float("-inf"))
        y = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(b, t, d)
        return self.o_proj(y)


@pytest.mark.parametrize("device", DEVICES)
def test_paper_forgetting_transformer_fox_parity(device):
    b, t, d, heads, kv_heads = 2, 8, 32, 4, 2
    tol = _tol(device)
    src = f"""
    q = linear(x, {d}, bias=False, name="q_proj")
    k = linear(x, {kv_heads * (d // heads)}, bias=False, name="k_proj")
    v = linear(x, {kv_heads * (d // heads)}, bias=False, name="v_proj")
    f = linear(x, {heads}, bias=True, name="f_proj")
    log_f = scale(softplus(scale(f, -1.0)), -1.0)
    y = sdpa(q, k, v, {heads}, kv_heads={kv_heads}, log_decay=log_f, causal=True, name="fox")
    linear(y, {d}, bias=False, name="o_proj")
    """
    plan = resolve(src, input_shape=("B", t, d), output_shape=("B", t, d))
    hndl_model = build(plan, device=device, initialization_seed=201)
    ref = ReferenceFoXAttention(d, heads, kv_heads).to(device)
    with torch.no_grad():
        for name in ("q_proj", "k_proj", "v_proj", "f_proj", "o_proj"):
            getattr(ref, name).weight.copy_(hndl_model[name].weight)
        ref.f_proj.bias.copy_(hndl_model["f_proj"].bias)

    torch.manual_seed(202)
    x_base = torch.randn(b, t, d, device=device)
    xh = x_base.clone().requires_grad_()
    xr = x_base.clone().requires_grad_()
    w = torch.randn(b, t, d, device=device)

    yh = hndl_model(x=xh)["output"]
    yr = ref(xr)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).sum().backward()
    (yr * w).sum().backward()
    torch.testing.assert_close(xh.grad, xr.grad, **tol)
    for name in ("q_proj", "k_proj", "v_proj", "f_proj", "o_proj"):
        torch.testing.assert_close(hndl_model[name].weight.grad, getattr(ref, name).weight.grad, **tol)
    torch.testing.assert_close(hndl_model["f_proj"].bias.grad, ref.f_proj.bias.grad, **tol)

    _assert_streaming_prepared_and_standalone(plan, hndl_model, x_base, device)


# ---------------------------------------------------------------------------
# 3. Differential Transformer (arXiv:2410.05258, ICLR 2025)
# ---------------------------------------------------------------------------


def _apply_rope_ref(x: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    # x: [B, H, T, dh]
    t, dh = x.shape[-2], x.shape[-1]
    exp = torch.arange(0, dh, 2, device=x.device, dtype=torch.float32) / dh
    freqs = theta ** (-exp)
    angles = torch.arange(t, device=x.device, dtype=torch.float32)[:, None] * freqs[None, :]
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(x.dtype)[None, None, :, :]
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(x.dtype)[None, None, :, :]
    half = dh // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rot * sin


class ReferenceDiffAttention(nn.Module):
    """Exact Differential Attention from Ye et al. (arXiv:2410.05258):
    half-width paired (Q1, K1) and (Q2, K2) over full-width V, differential
    subtraction with learnable lambda, shared per-head RMSNorm (SubLN), and
    (1 - lambda_init) rescaling before W_O."""

    def __init__(self, d_model: int, heads: int, lam_init: float = 0.8):
        super().__init__()
        self.heads = heads
        self.head_dim = d_model // (2 * heads)
        self.v_head_dim = d_model // heads
        self.lam_init = lam_init
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.lam = nn.Parameter(torch.tensor([lam_init]))
        self.subln = nn.RMSNorm(self.v_head_dim, eps=1e-6)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q1, q2 = self.q_proj(x).split(d // 2, dim=-1)
        k1, k2 = self.k_proj(x).split(d // 2, dim=-1)
        q1 = _apply_rope_ref(q1.view(b, t, self.heads, self.head_dim).transpose(1, 2))
        q2 = _apply_rope_ref(q2.view(b, t, self.heads, self.head_dim).transpose(1, 2))
        k1 = _apply_rope_ref(k1.view(b, t, self.heads, self.head_dim).transpose(1, 2))
        k2 = _apply_rope_ref(k2.view(b, t, self.heads, self.head_dim).transpose(1, 2))
        v = self.v_proj(x).view(b, t, self.heads, self.v_head_dim).transpose(1, 2)

        causal = torch.ones((t, t), device=x.device, dtype=torch.bool).triu(1)
        s1 = (q1 @ k1.transpose(-2, -1)) / math.sqrt(self.head_dim)
        s2 = (q2 @ k2.transpose(-2, -1)) / math.sqrt(self.head_dim)
        a1 = s1.masked_fill(causal, float("-inf")).softmax(dim=-1) @ v
        a2 = s2.masked_fill(causal, float("-inf")).softmax(dim=-1) @ v
        diff = (a1 - self.lam * a2).transpose(1, 2)  # [B, T, H, 2*d_h]
        normed = self.subln(diff) * (1.0 - self.lam_init)
        return self.o_proj(normed.reshape(b, t, d))


@pytest.mark.parametrize("device", DEVICES)
def test_paper_differential_transformer_parity(device):
    b, t, d, heads, lam_init = 2, 8, 32, 2, 0.8
    tol = _tol(device)
    src = f"""
    q_raw = linear(x, {d}, bias=False, name="q_proj")
    k_raw = linear(x, {d}, bias=False, name="k_proj")
    v = linear(x, {d}, bias=False, name="v_proj")
    q1, q2 = split(q_raw, {d // 2}, dim=2)
    k1, k2 = split(k_raw, {d // 2}, dim=2)
    q1 = rope(q1, heads={heads})
    q2 = rope(q2, heads={heads})
    k1 = rope(k1, heads={heads})
    k2 = rope(k2, heads={heads})
    a1 = sdpa(q1, k1, v, {heads}, causal=True, name="sdpa1")
    a2 = sdpa(q2, k2, v, {heads}, causal=True, name="sdpa2")
    diff = sub(a1, learned_scale(a2, init_value={lam_init}, name="lam"))
    h0, h1 = chunk(diff, {heads}, dim=2)
    n0 = rms_norm(h0, name="subln0")
    n1 = rms_norm(h1, tie="subln0")
    normed = scale(concat(n0, n1, axis=2), {1.0 - lam_init})
    linear(normed, {d}, bias=False, name="o_proj")
    """
    plan = resolve(src, input_shape=("B", t, d), output_shape=("B", t, d))
    hndl_model = build(plan, device=device, initialization_seed=301)
    ref = ReferenceDiffAttention(d, heads, lam_init=lam_init).to(device)
    with torch.no_grad():
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            getattr(ref, name).weight.copy_(hndl_model[name].weight)
        ref.lam.copy_(hndl_model["lam"].gamma)
        ref.subln.weight.copy_(hndl_model["subln0"].weight)

    torch.manual_seed(302)
    x_base = torch.randn(b, t, d, device=device)
    xh = x_base.clone().requires_grad_()
    xr = x_base.clone().requires_grad_()
    w = torch.randn(b, t, d, device=device)

    yh = hndl_model(x=xh)["output"]
    yr = ref(xr)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).sum().backward()
    (yr * w).sum().backward()
    torch.testing.assert_close(xh.grad, xr.grad, **tol)
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        torch.testing.assert_close(hndl_model[name].weight.grad, getattr(ref, name).weight.grad, **tol)
    torch.testing.assert_close(hndl_model["lam"].gamma.grad, ref.lam.grad, **tol)
    torch.testing.assert_close(hndl_model["subln0"].weight.grad, ref.subln.weight.grad, **tol)

    _assert_streaming_prepared_and_standalone(plan, hndl_model, x_base, device)


# ---------------------------------------------------------------------------
# 4. Value Residual Learning / ResFormer (arXiv:2410.17897, ACL 2025)
# ---------------------------------------------------------------------------


class ReferenceResFormer2Layer(nn.Module):
    """Exact 2-layer ResFormer (Zhou et al., arXiv:2410.17897): layer 0 records V0,
    layer 1 blends V1' = lam_cur * V1 + lam_v0 * V0 before causal SDPA."""

    def __init__(self, d_model: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = d_model // heads
        self.q0 = nn.Linear(d_model, d_model, bias=False)
        self.k0 = nn.Linear(d_model, d_model, bias=False)
        self.v0 = nn.Linear(d_model, d_model, bias=False)
        self.o0 = nn.Linear(d_model, d_model, bias=False)

        self.q1 = nn.Linear(d_model, d_model, bias=False)
        self.k1 = nn.Linear(d_model, d_model, bias=False)
        self.v1 = nn.Linear(d_model, d_model, bias=False)
        self.lam_cur = nn.Parameter(torch.tensor([0.5]))
        self.lam_v0 = nn.Parameter(torch.tensor([0.5]))
        self.o1 = nn.Linear(d_model, d_model, bias=False)

    def _causal_sdpa(self, q, k, v):
        b, t, d = q.shape
        qh = q.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        kh = k.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        vh = v.view(b, t, self.heads, self.head_dim).transpose(1, 2)
        scores = (qh @ kh.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal = torch.ones((t, t), device=q.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(causal, float("-inf"))
        return (scores.softmax(dim=-1) @ vh).transpose(1, 2).reshape(b, t, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v_first = self.v0(x)
        h1 = x + self.o0(self._causal_sdpa(self.q0(x), self.k0(x), v_first))
        v_mix = self.lam_cur * self.v1(h1) + self.lam_v0 * v_first
        return h1 + self.o1(self._causal_sdpa(self.q1(h1), self.k1(h1), v_mix))


@pytest.mark.parametrize("device", DEVICES)
def test_paper_value_residual_resformer_parity(device):
    b, t, d, heads = 2, 8, 32, 4
    tol = _tol(device)
    src = f"""
    q0 = linear(x, {d}, bias=False, name="q0")
    k0 = linear(x, {d}, bias=False, name="k0")
    v0 = linear(x, {d}, bias=False, name="v0")
    h1 = add(x, linear(sdpa(q0, k0, v0, {heads}, causal=True), {d}, bias=False, name="o0"))

    q1 = linear(h1, {d}, bias=False, name="q1")
    k1 = linear(h1, {d}, bias=False, name="k1")
    v1 = linear(h1, {d}, bias=False, name="v1")
    v_mix = add(learned_scale(v1, init_value=0.5, name="lam_cur"), learned_scale(v0, init_value=0.5, name="lam_v0"))
    add(h1, linear(sdpa(q1, k1, v_mix, {heads}, causal=True), {d}, bias=False, name="o1"))
    """
    plan = resolve(src, input_shape=("B", t, d), output_shape=("B", t, d))
    hndl_model = build(plan, device=device, initialization_seed=401)
    ref = ReferenceResFormer2Layer(d, heads).to(device)
    with torch.no_grad():
        for name in ("q0", "k0", "v0", "o0", "q1", "k1", "v1", "o1"):
            getattr(ref, name).weight.copy_(hndl_model[name].weight)
        ref.lam_cur.copy_(hndl_model["lam_cur"].gamma)
        ref.lam_v0.copy_(hndl_model["lam_v0"].gamma)

    torch.manual_seed(402)
    x_base = torch.randn(b, t, d, device=device)
    xh = x_base.clone().requires_grad_()
    xr = x_base.clone().requires_grad_()
    w = torch.randn(b, t, d, device=device)

    yh = hndl_model(x=xh)["output"]
    yr = ref(xr)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).sum().backward()
    (yr * w).sum().backward()
    torch.testing.assert_close(xh.grad, xr.grad, **tol)
    for name in ("q0", "k0", "v0", "o0", "q1", "k1", "v1", "o1"):
        torch.testing.assert_close(hndl_model[name].weight.grad, getattr(ref, name).weight.grad, **tol)
    torch.testing.assert_close(hndl_model["lam_cur"].gamma.grad, ref.lam_cur.grad, **tol)
    torch.testing.assert_close(hndl_model["lam_v0"].gamma.grad, ref.lam_v0.grad, **tol)

    _assert_streaming_prepared_and_standalone(plan, hndl_model, x_base, device)


# ---------------------------------------------------------------------------
# 5. End-to-end streaming + prepared + standalone parity on shipped recipes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("recipe_name", ["fox_gated_tiny", "diff_resformer_tiny"])
def test_shipped_recipes_streaming_prepared_and_standalone_parity(device, recipe_name):
    source, _, kwargs = load_recipe(recipe_name)
    # Keep sequence length tiny for fast prefill + token-by-token verification.
    plan = resolve(
        source,
        input_shape=("B", 8),
        output_shape=("B", 8, 256),
        input_dtype=kwargs["input_dtype"],
    )
    model = build(plan, device=device, initialization_seed=17).eval()
    torch.manual_seed(18)
    ids = torch.randint(0, 256, (2, 8), device=device, dtype=torch.int64)
    _assert_streaming_prepared_and_standalone(plan, model, ids, device, is_tokens=True)
