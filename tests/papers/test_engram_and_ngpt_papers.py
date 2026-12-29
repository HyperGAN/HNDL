"""Reference-PyTorch paper parity tests for Wave 2A breakthroughs:

1. DeepSeek Engram (arXiv:2601.07372): Conditional Memory via Scalable Lookup
2. NVIDIA nGPT (arXiv:2410.01131, ICLR 2025): Normalized Transformer on the Hypersphere

Each paper is verified against a clean, standalone PyTorch reference module
with identical copied weights for:
- Forward output numerical parity (CPU & CUDA)
- Backward parameter gradient AND input gradient parity (CPU & CUDA)
- Paper-specific invariants (Engram causality & canonicalization collisions;
  nGPT unit hypersphere ||h||_2 = 1, ||W||_2 = 1, zero LayerNorm/RMSNorm)
- Incremental InferenceCache streaming parity (including ngram_hash sliding
  window, causal depthwise conv1d, and attention KV cache + profile bytes)
- Prepared execution (`model.prepare()`), static export preparation
  (`model.prepare_for_export()`), and standalone PyTorch export
  (`plan.to_python_source()`) parity.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hndl import resolve
from hndl.operators.rope import compute_rope_tables
from hndl.testing import available_devices
from hndl.torch import InferenceCache, build

DEVICES = available_devices()
NETWORKS_DIR = Path(__file__).resolve().parents[2] / "examples" / "networks"


# ---------------------------------------------------------------------------
# Shared standalone PyTorch attention + SwiGLU helpers
# ---------------------------------------------------------------------------


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


class _RefCausalRoPEAttention(nn.Module):
    """Exact standalone PyTorch reference for bias-free causal RoPE attention."""

    def __init__(self, dim: int, heads: int, *, qk_l2_norm: bool = False):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.qk_l2_norm = qk_l2_norm
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        if self.qk_l2_norm:
            q = F.normalize(q, p=2.0, dim=-1, eps=1e-6)
            k = F.normalize(k, p=2.0, dim=-1, eps=1e-6)
        cos, sin = compute_rope_tables(t, self.head_dim, x.device, x.dtype)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, t, d))


class _RefSwiGLU(nn.Module):
    """Exact standalone PyTorch reference for bias-free SwiGLU."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


def _copy_attn(ref: _RefCausalRoPEAttention, hndl_attn: nn.Module, prefix: str) -> list[tuple[nn.Parameter, nn.Parameter, str]]:
    pairs = []
    for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        rp = getattr(ref, name).weight
        hp = getattr(hndl_attn, name).weight
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, f"{prefix}.{name}.weight"))
    return pairs


def _copy_swiglu(ref: _RefSwiGLU, hndl_ffn: nn.Module, prefix: str) -> list[tuple[nn.Parameter, nn.Parameter, str]]:
    pairs = []
    for name in ("gate", "up", "down"):
        rp = getattr(ref, name).weight
        hp = getattr(hndl_ffn, name).weight
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, f"{prefix}.{name}.weight"))
    return pairs


# ---------------------------------------------------------------------------
# 1. DeepSeek Engram (arXiv:2601.07372)
# ---------------------------------------------------------------------------


def _ref_ngram_xor_hash(
    ids: torch.Tensor,
    primes: torch.Tensor,
    buckets: int,
    pad_id: int = 0,
) -> tuple[torch.Tensor, ...]:
    """Standalone causal suffix N-gram multiplicative-XOR prime hash."""
    b, t = ids.shape
    heads, n = primes.shape
    pad = torch.full((b, n - 1), pad_id, device=ids.device, dtype=torch.int64)
    padded = torch.cat((pad, ids), dim=1)
    p = primes.to(device=ids.device)
    outs = []
    for h in range(heads):
        acc = padded[:, n - 1 : n - 1 + t] * p[h, 0]
        for k in range(1, n):
            tok = padded[:, n - 1 - k : n - 1 - k + t]
            acc = torch.bitwise_xor(acc, tok * p[h, k])
        outs.append(torch.remainder(acc, buckets))
    return tuple(outs)


class _RefEngramMemory(nn.Module):
    """Exact paper equations for DeepSeek Engram conditional memory (2601.07372)."""

    def __init__(
        self,
        dim: int,
        buckets_2g: int,
        buckets_3g: int,
        d_head: int,
        primes_2g: torch.Tensor,
        primes_3g: torch.Tensor,
        conv_kernel: int = 4,
    ):
        super().__init__()
        self.dim = dim
        self.buckets_2g = buckets_2g
        self.buckets_3g = buckets_3g
        self.conv_kernel = conv_kernel
        self.register_buffer("primes_2g", primes_2g.clone(), persistent=False)
        self.register_buffer("primes_3g", primes_3g.clone(), persistent=False)

        self.emb_2g_0 = nn.Embedding(buckets_2g, d_head)
        self.emb_2g_1 = nn.Embedding(buckets_2g, d_head)
        self.emb_3g_0 = nn.Embedding(buckets_3g, d_head)
        self.emb_3g_1 = nn.Embedding(buckets_3g, d_head)

        mem_dim = 4 * d_head
        self.w_k = nn.Linear(mem_dim, dim, bias=False)
        self.w_v = nn.Linear(mem_dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(dim, eps=1e-6)
        self.conv_norm = nn.RMSNorm(dim, eps=1e-6)
        self.conv = nn.Conv1d(dim, dim, kernel_size=conv_kernel, groups=dim, bias=False)

    def forward(self, h: torch.Tensor, canon_ids: torch.Tensor) -> torch.Tensor:
        h2_0, h2_1 = _ref_ngram_xor_hash(canon_ids, self.primes_2g, self.buckets_2g)
        h3_0, h3_1 = _ref_ngram_xor_hash(canon_ids, self.primes_3g, self.buckets_3g)
        e = torch.cat(
            [self.emb_2g_0(h2_0), self.emb_2g_1(h2_1), self.emb_3g_0(h3_0), self.emb_3g_1(h3_1)],
            dim=-1,
        )
        k = self.w_k(e)
        v = self.w_v(e)
        # Eq. (4)-(5): alpha_t = sigmoid(RMSNorm(h_t)^T RMSNorm(k_t) / sqrt(d))
        dot = (self.q_norm(h) * self.k_norm(k)).sum(dim=-1, keepdim=True)
        alpha = torch.sigmoid(dot / math.sqrt(self.dim))
        v_gated = v * alpha

        # Eq. (6): Y = SiLU(CausalDepthwiseConv1D(RMSNorm(v_gated))) + v_gated
        v_n = self.conv_norm(v_gated).transpose(1, 2)
        v_pad = F.pad(v_n, (self.conv_kernel - 1, 0))
        v_conv = F.silu(self.conv(v_pad).transpose(1, 2))
        return h + v_conv + v_gated


class _RefEngramTransformer(nn.Module):
    """Exact standalone PyTorch reference matching examples/networks/engram_tiny.hndl."""

    def __init__(
        self,
        vocab: int,
        canon_vocab: int,
        dim: int,
        heads: int,
        ffn_hidden: int,
        buckets_2g: int,
        buckets_3g: int,
        primes_2g: torch.Tensor,
        primes_3g: torch.Tensor,
    ):
        super().__init__()
        self.register_buffer("remap_table", torch.arange(vocab, dtype=torch.int64) % canon_vocab)
        self.tok_emb = nn.Embedding(vocab, dim)
        self.l0_attn_norm = nn.RMSNorm(dim, eps=1e-6)
        self.l0_attn = _RefCausalRoPEAttention(dim, heads)
        self.l0_ffn_norm = nn.RMSNorm(dim, eps=1e-6)
        self.l0_ffn = _RefSwiGLU(dim, ffn_hidden)

        self.engram = _RefEngramMemory(dim, buckets_2g, buckets_3g, dim // 4, primes_2g, primes_3g)

        self.l1_attn_norm = nn.RMSNorm(dim, eps=1e-6)
        self.l1_attn = _RefCausalRoPEAttention(dim, heads)
        self.l1_ffn_norm = nn.RMSNorm(dim, eps=1e-6)
        self.l1_ffn = _RefSwiGLU(dim, ffn_hidden)
        self.final_norm = nn.RMSNorm(dim, eps=1e-6)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        canon = self.remap_table[ids]
        h = self.tok_emb(ids)
        h = h + self.l0_attn(self.l0_attn_norm(h))
        h = h + self.l0_ffn(self.l0_ffn_norm(h))
        h = self.engram(h, canon)
        h = h + self.l1_attn(self.l1_attn_norm(h))
        h = h + self.l1_ffn(self.l1_ffn_norm(h))
        return self.lm_head(self.final_norm(h))


def _copy_engram_memory_weights(
    ref: _RefEngramMemory, hndl_model: nn.Module, prefix: str = "engram_"
) -> list[tuple[nn.Parameter, nn.Parameter, str]]:
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]] = []

    def bind(rp: nn.Parameter, hp: nn.Parameter, label: str) -> None:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, label))

    bind(ref.emb_2g_0.weight, hndl_model[f"{prefix}emb_2g_0"].weight, "engram.emb_2g_0")
    bind(ref.emb_2g_1.weight, hndl_model[f"{prefix}emb_2g_1"].weight, "engram.emb_2g_1")
    bind(ref.emb_3g_0.weight, hndl_model[f"{prefix}emb_3g_0"].weight, "engram.emb_3g_0")
    bind(ref.emb_3g_1.weight, hndl_model[f"{prefix}emb_3g_1"].weight, "engram.emb_3g_1")
    bind(ref.w_k.weight, hndl_model[f"{prefix}engram_k"].weight, "engram.w_k")
    bind(ref.w_v.weight, hndl_model[f"{prefix}engram_v"].weight, "engram.w_v")
    bind(ref.q_norm.weight, hndl_model[f"{prefix}engram_q_norm"].weight, "engram.q_norm")
    bind(ref.k_norm.weight, hndl_model[f"{prefix}engram_k_norm"].weight, "engram.k_norm")
    bind(ref.conv_norm.weight, hndl_model[f"{prefix}engram_conv_norm"].weight, "engram.conv_norm")
    bind(ref.conv.weight, hndl_model[f"{prefix}engram_conv"].weight, "engram.conv")
    return pairs


@pytest.mark.parametrize("device", DEVICES)
def test_deepseek_engram_recipe_parity_streaming_and_export(device):
    """Exact forward, backward (all params), causality, streaming, prepare, export parity for engram_tiny.hndl."""
    source = (NETWORKS_DIR / "engram_tiny.hndl").read_text(encoding="utf-8")
    t = 12
    plan = resolve(source, input_shape=("B", t), output_shape=("B", t, 256), input_dtype="int64")
    hndl_model = build(plan, device=device, initialization_seed=23)

    # Install a non-trivial canonicalization map P: 256 -> 192 (mapping pairs like 5 & 7 to same canonical ID).
    custom_map = [(i * 13 + 7) % 192 for i in range(256)]
    custom_map[5] = 42
    custom_map[7] = 42
    with hndl_model.allow_state_mutation():
        hndl_model["vocab_remap"].set_table(custom_map)

    ref = _RefEngramTransformer(
        vocab=256,
        canon_vocab=192,
        dim=64,
        heads=4,
        ffn_hidden=192,
        buckets_2g=131,
        buckets_3g=137,
        primes_2g=hndl_model["engram_hash_2g"].primes,
        primes_3g=hndl_model["engram_hash_3g"].primes,
    ).to(device)
    with torch.no_grad():
        ref.remap_table.copy_(hndl_model["vocab_remap"].table)

    pairs: list[tuple[nn.Parameter, nn.Parameter, str]] = []

    def bind(rp: nn.Parameter, hp: nn.Parameter, label: str) -> None:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, label))

    bind(ref.tok_emb.weight, hndl_model["tok_emb"].weight, "tok_emb")
    bind(ref.l0_attn_norm.weight, hndl_model["layer0_attn_norm"].weight, "l0.attn_norm")
    pairs.extend(_copy_attn(ref.l0_attn, hndl_model["layer0_attn"], "l0.attn"))
    bind(ref.l0_ffn_norm.weight, hndl_model["layer0_ffn_norm"].weight, "l0.ffn_norm")
    pairs.extend(_copy_swiglu(ref.l0_ffn, hndl_model["layer0_ffn"], "l0.ffn"))
    pairs.extend(_copy_engram_memory_weights(ref.engram, hndl_model, prefix="engram_"))
    bind(ref.l1_attn_norm.weight, hndl_model["layer1_attn_norm"].weight, "l1.attn_norm")
    pairs.extend(_copy_attn(ref.l1_attn, hndl_model["layer1_attn"], "l1.attn"))
    bind(ref.l1_ffn_norm.weight, hndl_model["layer1_ffn_norm"].weight, "l1.ffn_norm")
    pairs.extend(_copy_swiglu(ref.l1_ffn, hndl_model["layer1_ffn"], "l1.ffn"))
    bind(ref.final_norm.weight, hndl_model["final_norm"].weight, "final_norm")
    bind(ref.lm_head.weight, hndl_model["lm_head"].weight, "lm_head")
    assert len(pairs) == len(list(ref.parameters())) == len(list(hndl_model.parameters()))

    ids = torch.randint(0, 256, (2, t), device=device, dtype=torch.int64)
    y_hndl = hndl_model(ids)
    y_ref = ref(ids)
    torch.testing.assert_close(y_hndl, y_ref, rtol=1e-4, atol=1e-4)

    grad_out = torch.randn_like(y_hndl)
    y_hndl.backward(grad_out)
    y_ref.backward(grad_out)
    for rp, hp, label in pairs:
        assert rp.grad is not None and hp.grad is not None, f"missing grad at {label}"
        torch.testing.assert_close(
            hp.grad, rp.grad, rtol=2e-4, atol=2e-4,
            msg=lambda m, lbl=label: f"Engram param grad mismatch at {lbl}:\n{m}",
        )

    # Strict causality + canonicalization collision check
    hndl_model.eval()
    with torch.no_grad():
        base = hndl_model(ids)
        perturbed = ids.clone()
        perturbed[:, 6:] = (perturbed[:, 6:] + 19) % 256
        torch.testing.assert_close(hndl_model(perturbed)[:, :6], base[:, :6], atol=1e-6, rtol=1e-6)

        # Tokens 5 and 7 map to canonical ID 42, so Engram hashes must be bit-identical.
        seq_a = torch.tensor([[10, 5, 20, 5]], dtype=torch.int64, device=device)
        seq_b = torch.tensor([[10, 7, 20, 7]], dtype=torch.int64, device=device)
        c_a = hndl_model["vocab_remap"](seq_a)
        c_b = hndl_model["vocab_remap"](seq_b)
        assert torch.equal(c_a, c_b)
        for h_a, h_b in zip(hndl_model["engram_hash_2g"](c_a), hndl_model["engram_hash_2g"](c_b)):
            assert torch.equal(h_a, h_b)

        # InferenceCache prefill-vs-step-by-step and multi-chunk parity (ngram_hash + conv1d + attention)
        for parts in ((1,) * t, (4, 1, 3, 2, 2)):
            cache = InferenceCache(max_seq_len=t)
            streamed = torch.cat([hndl_model(chunk, cache=cache) for chunk in ids.split(parts, dim=1)], dim=1)
            torch.testing.assert_close(streamed, base, rtol=2e-4, atol=2e-4)
            prof = plan.profile(batch_size=2, cache_capacity=t)
            assert prof.kv_cache_bytes == cache.allocated_bytes

        # model.prepare(), prepare_for_export(), and standalone plan.to_python_source()
        fast = hndl_model.prepare()
        torch.testing.assert_close(fast(ids), base, rtol=1e-4, atol=1e-4)

        exported = hndl_model.prepare_for_export(ids)
        torch.testing.assert_close(exported(ids), base, rtol=1e-4, atol=1e-4)

        ns = {}
        exec(plan.to_python_source(), ns)
        standalone = ns["Model"]().to(device).eval()
        standalone.load_state_dict(hndl_model.state_dict())
        torch.testing.assert_close(standalone(ids), base, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_deepseek_engram_continuous_hidden_input_gradient_parity(device):
    """Verify exact input hidden-state gradient (dL/dh) + all parameter gradients for the Engram block."""
    source = """
canon = int_remap(ids, 64, 48, name="remap")
h2_0, h2_1 = ngram_hash(canon, 2, 53, heads=2, mode="xor", name="hash_2g")
h3_0, h3_1 = ngram_hash(canon, 3, 59, heads=2, mode="xor", name="hash_3g")
e = concat(
    embedding(h2_0, 53, 8, name="emb_2g_0"),
    embedding(h2_1, 53, 8, name="emb_2g_1"),
    embedding(h3_0, 59, 8, name="emb_3g_0"),
    embedding(h3_1, 59, 8, name="emb_3g_1"),
    axis=2,
)
k = linear(e, 32, bias=False, name="engram_k")
v = linear(e, 32, bias=False, name="engram_v")
h_n = rms_norm(h, name="engram_q_norm")
k_n = rms_norm(k, name="engram_k_norm")
alpha = sigmoid(scale(sum(mul(h_n, k_n), dim=2, keepdim=True), 0.17677669529663687))
v_gated = broadcast_mul(v, alpha)
v_conv = silu(conv1d(rms_norm(v_gated, name="engram_conv_norm"), 32, kernel_size=4, groups=32, causal=True, channels_last=True, bias=False, name="engram_conv"))
add(h, add(v_conv, v_gated))
"""
    b, t, d = 2, 8, 32
    plan = resolve(
        source,
        input_shape={"h": ("B", t, d), "ids": ("B", t)},
        input_dtype={"h": "float32", "ids": "int64"},
        output_shape=("B", t, d),
    )
    model = build(plan, device=device, initialization_seed=31)
    ref = _RefEngramMemory(
        dim=d,
        buckets_2g=53,
        buckets_3g=59,
        d_head=8,
        primes_2g=model["hash_2g"].primes,
        primes_3g=model["hash_3g"].primes,
    ).to(device)
    pairs = _copy_engram_memory_weights(ref, model, prefix="")

    h_hndl = torch.randn(b, t, d, device=device, requires_grad=True)
    h_ref = h_hndl.detach().clone().requires_grad_()
    ids = torch.randint(0, 64, (b, t), device=device, dtype=torch.int64)
    canon = model["remap"](ids)

    y_hndl = model(h=h_hndl, ids=ids)["output"]
    y_ref = ref(h_ref, canon)
    torch.testing.assert_close(y_hndl, y_ref, rtol=1e-5, atol=1e-5)

    g = torch.randn_like(y_hndl)
    y_hndl.backward(g)
    y_ref.backward(g)
    torch.testing.assert_close(h_hndl.grad, h_ref.grad, rtol=1e-4, atol=1e-4)
    for rp, hp, label in pairs:
        torch.testing.assert_close(hp.grad, rp.grad, rtol=1e-4, atol=1e-4,
                                   msg=lambda m, lbl=label: f"grad mismatch at {lbl}:\n{m}")


# ---------------------------------------------------------------------------
# 2. NVIDIA nGPT (arXiv:2410.01131, ICLR 2025)
# ---------------------------------------------------------------------------


def _unit_l2(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return F.normalize(x, p=2.0, dim=dim, eps=eps)


class _RefNGPTBlock(nn.Module):
    """Exact standalone PyTorch reference for one NVIDIA nGPT block (2410.01131)."""

    def __init__(self, dim: int, heads: int, ffn_hidden: int):
        super().__init__()
        self.dim = dim
        self.attn = _RefCausalRoPEAttention(dim, heads, qk_l2_norm=True)
        self.alpha_a = nn.Parameter(torch.full((1, 1, dim), 0.05))
        self.mlp_u = nn.Linear(dim, ffn_hidden, bias=False)
        self.mlp_v = nn.Linear(dim, ffn_hidden, bias=False)
        self.mlp_o = nn.Linear(ffn_hidden, dim, bias=False)
        self.s_u = nn.Parameter(torch.ones(1, 1, ffn_hidden))
        self.s_v = nn.Parameter(torch.ones(1, 1, ffn_hidden))
        self.alpha_m = nn.Parameter(torch.full((1, 1, dim), 0.05))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h_a = _unit_l2(self.attn(h), dim=-1)
        h = _unit_l2(h + self.alpha_a * (h_a - h), dim=-1)

        wu = F.normalize(self.mlp_u.weight, p=2.0, dim=1, eps=1e-12)
        wv = F.normalize(self.mlp_v.weight, p=2.0, dim=1, eps=1e-12)
        wo = F.normalize(self.mlp_o.weight, p=2.0, dim=0, eps=1e-12)
        u = F.linear(h, wu) * self.s_u
        v = F.linear(h, wv) * self.s_v * math.sqrt(self.dim)
        h_m = _unit_l2(F.linear(u * F.silu(v), wo), dim=-1)
        return _unit_l2(h + self.alpha_m * (h_m - h), dim=-1)


class _RefNGPTModel(nn.Module):
    """Exact standalone PyTorch reference matching examples/networks/ngpt_tiny.hndl."""

    def __init__(self, vocab: int, dim: int, heads: int, ffn_hidden: int, layers: int):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList([_RefNGPTBlock(dim, heads, ffn_hidden) for _ in range(layers)])
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        self.s_z = nn.Parameter(torch.ones(1, 1, vocab))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        w_emb = F.normalize(self.tok_emb.weight, p=2.0, dim=-1, eps=1e-12)
        h = F.embedding(ids, w_emb)
        for blk in self.blocks:
            h = blk(h)
        w_lm = F.normalize(self.lm_head.weight, p=2.0, dim=1, eps=1e-12)
        return F.linear(h, w_lm) * self.s_z


def _copy_ngpt_block_weights(
    ref_blk: _RefNGPTBlock, hndl_model: nn.Module, scope: str, suffix: str = ""
) -> list[tuple[nn.Parameter, nn.Parameter, str]]:
    pairs = _copy_attn(ref_blk.attn, hndl_model[f"{scope}_attn{suffix}"], f"{scope}.attn")

    def bind(rp: nn.Parameter, hp: nn.Parameter, label: str) -> None:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, label))

    bind(ref_blk.alpha_a, hndl_model[f"{scope}_alpha_a{suffix}"].gamma, f"{scope}.alpha_a")
    bind(ref_blk.mlp_u.weight, hndl_model[f"{scope}_mlp_u{suffix}"].weight, f"{scope}.mlp_u")
    bind(ref_blk.s_u, hndl_model[f"{scope}_s_u{suffix}"].gamma, f"{scope}.s_u")
    bind(ref_blk.mlp_v.weight, hndl_model[f"{scope}_mlp_v{suffix}"].weight, f"{scope}.mlp_v")
    bind(ref_blk.s_v, hndl_model[f"{scope}_s_v{suffix}"].gamma, f"{scope}.s_v")
    bind(ref_blk.mlp_o.weight, hndl_model[f"{scope}_mlp_o{suffix}"].weight, f"{scope}.mlp_o")
    bind(ref_blk.alpha_m, hndl_model[f"{scope}_alpha_m{suffix}"].gamma, f"{scope}.alpha_m")
    return pairs


@pytest.mark.parametrize("device", DEVICES)
def test_nvidia_ngpt_recipe_parity_hypersphere_streaming_and_export(device):
    """Exact forward, backward, unit-hypersphere invariants, streaming, prepare, export parity for ngpt_tiny.hndl."""
    source = (NETWORKS_DIR / "ngpt_tiny.hndl").read_text(encoding="utf-8")
    t = 12
    plan = resolve(source, input_shape=("B", t), output_shape=("B", t, 256), input_dtype="int64")
    hndl_model = build(plan, device=device, initialization_seed=37)

    # Architectural invariant: zero LayerNorm or RMSNorm modules anywhere in nGPT.
    for mod in hndl_model.modules():
        assert not isinstance(mod, (nn.LayerNorm, nn.RMSNorm))

    ref = _RefNGPTModel(vocab=256, dim=64, heads=4, ffn_hidden=192, layers=4).to(device)
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]] = []

    def bind(rp: nn.Parameter, hp: nn.Parameter, label: str) -> None:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, label))

    bind(ref.tok_emb.weight, hndl_model["tok_emb"].weight, "tok_emb")
    for idx in range(4):
        pairs.extend(_copy_ngpt_block_weights(ref.blocks[idx], hndl_model, f"ngpt_block_{idx}", suffix=str(idx)))
    bind(ref.lm_head.weight, hndl_model["lm_head"].weight, "lm_head")
    bind(ref.s_z, hndl_model["s_z"].gamma, "s_z")
    assert len(pairs) == len(list(ref.parameters())) == len(list(hndl_model.parameters()))

    # Assert effective weight unit-norm invariants (||W_row||_2 = 1 for l2/l2_in, ||W_col||_2 = 1 for l2_out).
    torch.testing.assert_close(
        hndl_model["tok_emb"].effective_weight().norm(p=2, dim=-1),
        torch.ones(256, device=device),
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(
        hndl_model["lm_head"].effective_weight().norm(p=2, dim=1),
        torch.ones(256, device=device),
        atol=1e-5,
        rtol=1e-5,
    )
    for idx in range(4):
        scope = f"ngpt_block_{idx}"
        for name in ("mlp_u", "mlp_v"):
            torch.testing.assert_close(
                hndl_model[f"{scope}_{name}{idx}"].effective_weight().norm(p=2, dim=1),
                torch.ones(192, device=device),
                atol=1e-5,
                rtol=1e-5,
            )
        torch.testing.assert_close(
            hndl_model[f"{scope}_mlp_o{idx}"].effective_weight().norm(p=2, dim=0),
            torch.ones(192, device=device),
            atol=1e-5,
            rtol=1e-5,
        )

    # Capture every hidden state on the unit hypersphere via forward hooks.
    captured_h: list[torch.Tensor] = []
    handles = [hndl_model["tok_emb"].register_forward_hook(lambda _m, _i, out: captured_h.append(out.detach()))]
    for node in plan.nodes:
        if node.op == "l2_norm@1":
            handles.append(hndl_model[node.id].register_forward_hook(lambda _m, _i, out: captured_h.append(out.detach())))

    try:
        ids = torch.randint(0, 256, (2, t), device=device, dtype=torch.int64)
        y_hndl = hndl_model(ids)
        y_ref = ref(ids)
        torch.testing.assert_close(y_hndl, y_ref, rtol=1e-4, atol=1e-4)

        # Every captured hidden state (1 embedding + 4 * 4 l2_norm nodes = 17) lies on S^{63}.
        assert len(captured_h) == 17
        ones_bt = torch.ones(2, t, device=device)
        for h_tensor in captured_h:
            torch.testing.assert_close(h_tensor.norm(p=2, dim=-1), ones_bt, atol=1e-5, rtol=1e-5)

        grad_out = torch.randn_like(y_hndl)
        y_hndl.backward(grad_out)
        y_ref.backward(grad_out)
        for rp, hp, label in pairs:
            assert rp.grad is not None and hp.grad is not None, f"missing grad at {label}"
            torch.testing.assert_close(
                hp.grad, rp.grad, rtol=3e-4, atol=3e-4,
                msg=lambda m, lbl=label: f"nGPT param grad mismatch at {lbl}:\n{m}",
            )
    finally:
        for h in handles:
            h.remove()

    # Streaming (InferenceCache) + prepare + prepare_for_export(fold_weights=True) + standalone export parity
    hndl_model.eval()
    ids_eval = torch.randint(0, 256, (2, t), device=device, dtype=torch.int64)
    with torch.no_grad():
        expected = hndl_model(ids_eval)

        for parts in ((1,) * t, (3, 1, 4, 4)):
            cache = InferenceCache(max_seq_len=t)
            streamed = torch.cat([hndl_model(chunk, cache=cache) for chunk in ids_eval.split(parts, dim=1)], dim=1)
            torch.testing.assert_close(streamed, expected, rtol=2e-4, atol=2e-4)

        fast = hndl_model.prepare()
        torch.testing.assert_close(fast(ids_eval), expected, rtol=1e-4, atol=1e-4)

        exported = hndl_model.prepare_for_export(ids_eval, fold_weights=True)
        assert type(exported["tok_emb"]) is nn.Embedding
        assert type(exported["lm_head"]) is nn.Linear
        torch.testing.assert_close(exported(ids_eval), expected, rtol=1e-4, atol=1e-4)

        ns = {}
        exec(plan.to_python_source(), ns)
        standalone = ns["Model"]().to(device).eval()
        standalone.load_state_dict(hndl_model.state_dict())
        torch.testing.assert_close(standalone(ids_eval), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_nvidia_ngpt_continuous_input_gradient_parity(device):
    """Verify exact continuous input gradient (dL/dx) and all parameter gradients through 2 nGPT blocks."""
    source = """
def ngpt_block(h):
    h_a = l2_norm(attention(h, 4, causal=True, rope=True, qk_norm="l2_norm", bias=False, name="attn"))
    h = l2_norm(add(h, learned_scale(sub(h_a, h), per_channel=True, init_value=0.05, name="alpha_a")))
    u = learned_scale(linear(h, 96, bias=False, weight_norm="l2_in", name="mlp_u"), per_channel=True, init_value=1.0, name="s_u")
    v = scale(learned_scale(linear(h, 96, bias=False, weight_norm="l2_in", name="mlp_v"), per_channel=True, init_value=1.0, name="s_v"), 5.656854249492381)
    h_m = l2_norm(linear(mul(u, silu(v)), 32, bias=False, weight_norm="l2_out", name="mlp_o"))
    return l2_norm(add(h, learned_scale(sub(h_m, h), per_channel=True, init_value=0.05, name="alpha_m")))

h = l2_norm(x)
h = ngpt_block(h, name="b0")
h = ngpt_block(h, name="b1")
learned_scale(linear(h, 32, bias=False, weight_norm="l2_in", name="head"), per_channel=True, init_value=1.0, name="s_z")
"""
    b, t, d = 2, 8, 32
    plan = resolve(source, input_shape=("B", t, d), output_shape=("B", t, d))
    model = build(plan, device=device, initialization_seed=41)

    b0 = _RefNGPTBlock(d, 4, 96).to(device)
    b1 = _RefNGPTBlock(d, 4, 96).to(device)
    head = nn.Linear(d, d, bias=False).to(device)
    s_z = nn.Parameter(torch.ones(1, 1, d, device=device))

    pairs = _copy_ngpt_block_weights(b0, model, "b0") + _copy_ngpt_block_weights(b1, model, "b1")
    with torch.no_grad():
        head.weight.copy_(model["head"].weight)
        s_z.copy_(model["s_z"].gamma)
    pairs.extend([(head.weight, model["head"].weight, "head"), (s_z, model["s_z"].gamma, "s_z")])

    x_hndl = torch.randn(b, t, d, device=device, requires_grad=True)
    x_ref = x_hndl.detach().clone().requires_grad_()

    y_hndl = model(x_hndl)
    h_ref = b1(b0(_unit_l2(x_ref)))
    y_ref = F.linear(h_ref, F.normalize(head.weight, p=2.0, dim=1, eps=1e-12)) * s_z
    torch.testing.assert_close(y_hndl, y_ref, rtol=1e-4, atol=1e-4)

    g = torch.randn_like(y_hndl)
    y_hndl.backward(g)
    y_ref.backward(g)
    torch.testing.assert_close(x_hndl.grad, x_ref.grad, rtol=2e-4, atol=2e-4)
    for rp, hp, label in pairs:
        torch.testing.assert_close(hp.grad, rp.grad, rtol=2e-4, atol=2e-4,
                                   msg=lambda m, lbl=label: f"nGPT grad mismatch at {lbl}:\n{m}")
