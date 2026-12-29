"""Reference-PyTorch paper parity tests for Wave 3C-2A breakthroughs:

1. Mixture-of-Recursions / MoR (arXiv:2507.10524, Bae et al., NeurIPS 2025):
   Prelude -> Shared Recursive Core (loop + expert-choice static-capacity token_select
   preserving causal order + shared RoPE+SwiGLU transformer_block + token_scatter) -> Coda.
2. Mixture-of-Depths / MoD (arXiv:2404.02258, Raposo et al., 2024):
   Alternating dense and expert-choice capacity-routed Transformer layers (both
   residual add and replace modes, sigmoid and softmax router gating).
3. DeepMind PEER (arXiv:2407.04153, He, 2024):
   Causal RoPE Transformer replacing dense FFNs with O(sqrt(N)) 2D product-key
   singleton rank-1 expert memory (verified against an independent brute-force
   unfactored N-key Cartesian PyTorch reference!).

Each paper is verified against a clean, standalone PyTorch reference module with
identical copied weights for:
- Exact forward output numerical parity (CPU & CUDA)
- Exact backward parameter gradient AND continuous input gradient parity (CPU & CUDA)
- Paper-specific mathematical & architectural invariants:
  * MoR: runtime loop_steps test-time scaling parity (steps=1, 3, 5), strict
    causal order preservation across active subsets, lower FLOPs than uniform loop
  * MoD: exact capacity-routed residual add & replace gradients into router, base, block
  * PEER: brute-force full-N Cartesian equivalence, active_parameters << total_parameters,
    exact InferenceCache streaming parity with cache.allocated_bytes == profile.kv_cache_bytes
- Prepared execution (`model.prepare()`), static export preparation
  (`model.prepare_for_export()`), and standalone PyTorch export (`plan.to_python_source()`).
"""

from __future__ import annotations

import math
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
# Shared Standalone PyTorch Building Blocks (zero HNDL operator imports)
# ---------------------------------------------------------------------------


def _ref_apply_rope_1d(x: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    """Standard 1D NeoX-style rotary embedding on [B, H, T, D_h]."""
    _, _, seq_len, head_dim = x.shape
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = torch.cos(freqs).to(x.dtype)[None, None, :, :]
    sin = torch.sin(freqs).to(x.dtype)[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class _RefCausalRoPEAttention(nn.Module):
    def __init__(self, dim: int, heads: int, bias: bool = False):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim, bias=bias)
        self.k_proj = nn.Linear(dim, dim, bias=bias)
        self.v_proj = nn.Linear(dim, dim, bias=bias)
        self.o_proj = nn.Linear(dim, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        q = _ref_apply_rope_1d(q)
        k = _ref_apply_rope_1d(k)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.ones((t, t), device=x.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attended = scores.softmax(dim=-1) @ v
        return self.o_proj(attended.transpose(1, 2).reshape(b, t, self.dim))


class _RefSwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int, bias: bool = False):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=bias)
        self.up = nn.Linear(dim, hidden, bias=bias)
        self.down = nn.Linear(hidden, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class _RefTransformerBlock(nn.Module):
    """Pre-RMSNorm causal RoPE + SwiGLU Transformer block."""

    def __init__(self, dim: int, heads: int, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.norm1 = nn.RMSNorm(dim, eps=eps)
        self.attn = _RefCausalRoPEAttention(dim, heads, bias=False)
        self.norm2 = nn.RMSNorm(dim, eps=eps)
        self.ffn = _RefSwiGLU(dim, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.attn(self.norm1(x))
        return h + self.ffn(self.norm2(h))


def _copy_transformer_block(
    ref: _RefTransformerBlock, hndl_blk: nn.Module, prefix: str
) -> list[tuple[nn.Parameter, nn.Parameter, str]]:
    pairs = []

    def bind(rp: nn.Parameter, hp: nn.Parameter, label: str) -> None:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, label))

    bind(ref.norm1.weight, hndl_blk.norm1.weight, f"{prefix}.norm1")
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        bind(getattr(ref.attn, proj).weight, getattr(hndl_blk.attn, proj).weight, f"{prefix}.attn.{proj}")
    bind(ref.norm2.weight, hndl_blk.norm2.weight, f"{prefix}.norm2")
    for proj in ("gate", "up", "down"):
        bind(getattr(ref.ffn, proj).weight, getattr(hndl_blk.ffn, proj).weight, f"{prefix}.ffn.{proj}")
    return pairs


# ---------------------------------------------------------------------------
# 1. Mixture-of-Recursions / MoR (arXiv:2507.10524) Standalone Reference
# ---------------------------------------------------------------------------


class _RefMoRLM(nn.Module):
    """Exact standalone PyTorch reference for examples/networks/mor_tiny.hndl."""

    def __init__(
        self,
        vocab: int = 256,
        dim: int = 64,
        heads: int = 4,
        hidden: int = 192,
        capacity_k: int = 8,
        steps: int = 3,
    ):
        super().__init__()
        self.capacity_k = capacity_k
        self.steps = steps
        self.tok_emb = nn.Embedding(vocab, dim)
        self.prelude = _RefTransformerBlock(dim, heads, hidden)
        self.core_router = nn.Linear(dim, 1, bias=False)
        self.core_block = _RefTransformerBlock(dim, heads, hidden)
        self.coda = _RefTransformerBlock(dim, heads, hidden)
        self.final_norm = nn.RMSNorm(dim, eps=1e-6)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids: torch.Tensor, steps: int | None = None) -> torch.Tensor:
        h = self.prelude(self.tok_emb(ids))
        n_steps = self.steps if steps is None else steps
        b, _, d = h.shape
        rows = torch.arange(b, device=h.device).unsqueeze(1)
        for _ in range(n_steps):
            logits = self.core_router(h).squeeze(-1)  # [B, T]
            top_idx = torch.topk(logits, self.capacity_k, dim=1).indices
            idx = torch.sort(top_idx, dim=1).values  # strictly ascending causal order
            weights = torch.sigmoid(logits[rows, idx]).unsqueeze(-1)  # [B, k, 1]
            active = h[rows, idx]  # [B, k, D]
            y = self.core_block(active)
            delta = (y - active) * weights
            h = h.scatter_add(1, idx.unsqueeze(-1).expand(-1, -1, d), delta)
        h = self.coda(h)
        return self.lm_head(self.final_norm(h))


@pytest.mark.parametrize("device", DEVICES)
def test_mor_paper_recipe_forward_backward_scaling_and_export_parity(device):
    """Exact forward, backward (all params), runtime loop_steps, FLOP savings, and export parity for mor_tiny.hndl."""
    source = (NETWORKS_DIR / "mor_tiny.hndl").read_text(encoding="utf-8")
    plan = resolve(source, input_shape=("B", 16), output_shape=("B", 16, 256), input_dtype="int64")
    hndl_model = build(plan, device=device, initialization_seed=41)

    ref = _RefMoRLM(vocab=256, dim=64, heads=4, hidden=192, capacity_k=8, steps=3).to(device)
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]] = []

    def bind(rp: nn.Parameter, hp: nn.Parameter, label: str) -> None:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, label))

    bind(ref.tok_emb.weight, hndl_model["tok_emb"].weight, "tok_emb")
    pairs.extend(_copy_transformer_block(ref.prelude, hndl_model["prelude"], "prelude"))
    core_body = hndl_model["mor_core"].body
    bind(ref.core_router.weight, core_body["router"].weight, "mor_core.router")
    pairs.extend(_copy_transformer_block(ref.core_block, core_body["block"], "mor_core.block"))
    pairs.extend(_copy_transformer_block(ref.coda, hndl_model["coda"], "coda"))
    bind(ref.final_norm.weight, hndl_model["final_norm"].weight, "final_norm")
    bind(ref.lm_head.weight, hndl_model["lm_head"].weight, "lm_head")
    assert len(pairs) == len(list(ref.parameters())) == len(list(hndl_model.parameters()))

    ids = torch.randint(0, 256, (2, 16), device=device, dtype=torch.int64)
    y_hndl = hndl_model(ids)
    y_ref = ref(ids)
    torch.testing.assert_close(y_hndl, y_ref, atol=1e-4, rtol=1e-4)

    grad_out = torch.randn_like(y_hndl)
    y_hndl.backward(grad_out)
    y_ref.backward(grad_out)
    for rp, hp, label in pairs:
        assert hp.grad is not None and rp.grad is not None
        torch.testing.assert_close(hp.grad, rp.grad, atol=2e-4, rtol=2e-4, msg=f"MoR grad mismatch on {label}")

    # Test-time compute scaling via runtime loop_steps=1, 3, 5
    hndl_model.eval()
    ref.eval()
    with torch.no_grad():
        for step_count in (1, 3, 5):
            y_s_hndl = hndl_model(ids, loop_steps={"mor_core": step_count})
            y_s_ref = ref(ids, steps=step_count)
            torch.testing.assert_close(y_s_hndl, y_s_ref, atol=1e-4, rtol=1e-4)

        # Prepared, prepare_for_export, and standalone PyTorch export parity
        y_eval = hndl_model(ids)
        torch.testing.assert_close(hndl_model.prepare()(ids), y_eval, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(hndl_model.prepare_for_export()(ids), y_eval, atol=1e-4, rtol=1e-4)

        ns = {}
        exec(plan.to_python_source("StandaloneMoR"), ns)
        standalone = ns["StandaloneMoR"]().to(device).eval()
        standalone.load_state_dict(hndl_model.state_dict())
        torch.testing.assert_close(standalone(ids), y_eval, atol=1e-4, rtol=1e-4)

    # Verify MoR saves FLOPs vs equivalent uniform-depth looped Transformer on all 16 tokens
    uniform_source = (
        "def step(h):\n"
        "    return transformer_block(h, 4, hidden=192, ffn_kind=\"swiglu\", norm=\"rms_norm\", causal=True, rope=True, bias=False, name=\"block\")\n"
        "tok_emb = embedding(256, 64, name=\"tok_emb\")\n"
        "h0 = transformer_block(tok_emb, 4, hidden=192, ffn_kind=\"swiglu\", norm=\"rms_norm\", causal=True, rope=True, bias=False, name=\"prelude\")\n"
        "h = loop(step, h0, steps=3, name=\"core\")\n"
        "h = transformer_block(h, 4, hidden=192, ffn_kind=\"swiglu\", norm=\"rms_norm\", causal=True, rope=True, bias=False, name=\"coda\")\n"
        "rms_norm(h, name=\"final_norm\")\n"
        "linear(bias=False, name=\"lm_head\")"
    )
    uniform_plan = resolve(uniform_source, input_shape=("B", 16), output_shape=("B", 16, 256), input_dtype="int64")
    assert plan.profile().forward_flops < uniform_plan.profile().forward_flops


# ---------------------------------------------------------------------------
# 2. Mixture-of-Depths / MoD (arXiv:2404.02258) Standalone Reference
# ---------------------------------------------------------------------------


class _RefMoDTransformer(nn.Module):
    """Standalone PyTorch reference for Mixture-of-Depths (arXiv:2404.02258):
    Layer 0: MoD expert-choice sigmoid residual-add (50% capacity)
    Layer 1: Dense full-sequence Transformer block
    Layer 2: MoD expert-choice softmax replace (50% capacity)
    """

    def __init__(self, dim: int = 32, heads: int = 4, hidden: int = 64, capacity_k: int = 6):
        super().__init__()
        self.capacity_k = capacity_k
        self.router0 = nn.Linear(dim, 1, bias=False)
        self.mod_blk0 = _RefTransformerBlock(dim, heads, hidden)
        self.dense_blk1 = _RefTransformerBlock(dim, heads, hidden)
        self.router2 = nn.Linear(dim, 1, bias=False)
        self.mod_blk2 = _RefTransformerBlock(dim, heads, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, d = x.shape
        rows = torch.arange(b, device=x.device).unsqueeze(1)

        # Layer 0: MoD Eq. (1) residual-add with sigmoid weights
        s0 = self.router0(x).squeeze(-1)
        idx0 = torch.sort(torch.topk(s0, self.capacity_k, dim=1).indices, dim=1).values
        w0 = torch.sigmoid(s0[rows, idx0]).unsqueeze(-1)
        y0 = self.mod_blk0(x[rows, idx0])
        h = x.scatter_add(1, idx0.unsqueeze(-1).expand(-1, -1, d), y0 * w0)

        # Layer 1: Standard full-sequence Transformer block
        h = self.dense_blk1(h)

        # Layer 2: MoD replace mode with softmax sequence weights
        s2 = self.router2(h).squeeze(-1)
        idx2 = torch.sort(torch.topk(s2, self.capacity_k, dim=1).indices, dim=1).values
        w2 = torch.softmax(s2, dim=1)[rows, idx2].unsqueeze(-1)
        y2 = self.mod_blk2(h[rows, idx2])
        return h.scatter(1, idx2.unsqueeze(-1).expand(-1, -1, d), y2 * w2)


@pytest.mark.parametrize("device", DEVICES)
def test_mod_paper_forward_backward_input_and_export_parity(device):
    """Exact forward + input & all-parameter backward parity for Mixture-of-Depths (arXiv:2404.02258)."""
    source = (
        "s0 = linear(x, 1, bias=False, name=\"router0\")\n"
        "p0, i0, w0 = token_select(x, s0, 6, preserve_order=True, gate=\"sigmoid\", name=\"sel0\")\n"
        "y0 = transformer_block(p0, 4, hidden=64, ffn_kind=\"swiglu\", norm=\"rms_norm\", causal=True, rope=True, bias=False, name=\"mod_blk0\")\n"
        "h = token_scatter(x, y0, i0, weights=w0, mode=\"add\", name=\"scat0\")\n"
        "h = transformer_block(h, 4, hidden=64, ffn_kind=\"swiglu\", norm=\"rms_norm\", causal=True, rope=True, bias=False, name=\"dense_blk1\")\n"
        "s2 = linear(h, 1, bias=False, name=\"router2\")\n"
        "p2, i2, w2 = token_select(h, s2, 6, preserve_order=True, gate=\"softmax\", name=\"sel2\")\n"
        "y2 = transformer_block(p2, 4, hidden=64, ffn_kind=\"swiglu\", norm=\"rms_norm\", causal=True, rope=True, bias=False, name=\"mod_blk2\")\n"
        "token_scatter(h, y2, i2, weights=w2, mode=\"replace\", name=\"scat2\")"
    )
    plan = resolve(source, input_shape=("B", 12, 32), output_shape=("B", 12, 32))
    hndl_model = build(plan, device=device, initialization_seed=53)

    ref = _RefMoDTransformer(dim=32, heads=4, hidden=64, capacity_k=6).to(device)
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]] = []

    def bind(rp: nn.Parameter, hp: nn.Parameter, label: str) -> None:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, label))

    bind(ref.router0.weight, hndl_model["router0"].weight, "router0")
    pairs.extend(_copy_transformer_block(ref.mod_blk0, hndl_model["mod_blk0"], "mod_blk0"))
    pairs.extend(_copy_transformer_block(ref.dense_blk1, hndl_model["dense_blk1"], "dense_blk1"))
    bind(ref.router2.weight, hndl_model["router2"].weight, "router2")
    pairs.extend(_copy_transformer_block(ref.mod_blk2, hndl_model["mod_blk2"], "mod_blk2"))
    assert len(pairs) == len(list(ref.parameters())) == len(list(hndl_model.parameters()))

    x_hndl = torch.randn(2, 12, 32, device=device, requires_grad=True)
    x_ref = x_hndl.detach().clone().requires_grad_()

    y_hndl = hndl_model(x_hndl)
    y_ref = ref(x_ref)
    torch.testing.assert_close(y_hndl, y_ref, atol=1e-4, rtol=1e-4)

    grad_out = torch.randn_like(y_hndl)
    y_hndl.backward(grad_out)
    y_ref.backward(grad_out)

    torch.testing.assert_close(x_hndl.grad, x_ref.grad, atol=2e-4, rtol=2e-4)
    for rp, hp, label in pairs:
        assert hp.grad is not None and rp.grad is not None
        torch.testing.assert_close(hp.grad, rp.grad, atol=2e-4, rtol=2e-4, msg=f"MoD grad mismatch on {label}")

    hndl_model.eval()
    with torch.no_grad():
        x_eval = x_hndl.detach()
        y_eval = hndl_model(x_eval)
        torch.testing.assert_close(hndl_model.prepare()(x_eval), y_eval, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(hndl_model.prepare_for_export()(x_eval), y_eval, atol=1e-4, rtol=1e-4)
        ns = {}
        exec(plan.to_python_source("StandaloneMoD"), ns)
        standalone = ns["StandaloneMoD"]().to(device).eval()
        standalone.load_state_dict(hndl_model.state_dict())
        torch.testing.assert_close(standalone(x_eval), y_eval, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 3. DeepMind PEER (arXiv:2407.04153) Standalone Brute-Force Reference
# ---------------------------------------------------------------------------


class _RefBruteForcePEERLayer(nn.Module):
    """Standalone PyTorch reference for DeepMind PEER (arXiv:2407.04153) using
    unfactored full N = subkeys**2 Cartesian product keys (no 2D top-k shortcut!)."""

    def __init__(self, dim: int = 64, subkeys: int = 32, heads: int = 4, top_k: int = 8, key_dim: int = 32):
        super().__init__()
        self.dim = dim
        self.subkeys = subkeys
        self.num_experts = subkeys * subkeys
        self.heads = heads
        self.top_k = top_k
        self.key_dim = key_dim
        self.half_key_dim = key_dim // 2

        self.query_proj = nn.Linear(dim, heads * key_dim, bias=False)
        self.q_norm = nn.LayerNorm(key_dim, eps=1e-6)
        self.keys_a = nn.Parameter(torch.zeros(heads, subkeys, self.half_key_dim))
        self.keys_b = nn.Parameter(torch.zeros(heads, subkeys, self.half_key_dim))
        self.u_weights = nn.Parameter(torch.zeros(self.num_experts, dim))
        self.v_weights = nn.Parameter(torch.zeros(self.num_experts, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        flat_x = x.reshape(-1, d)
        q = self.q_norm(self.query_proj(flat_x).view(-1, self.heads, self.key_dim))
        full_a = self.keys_a[:, :, None, :].expand(self.heads, self.subkeys, self.subkeys, self.half_key_dim)
        full_b = self.keys_b[:, None, :, :].expand(self.heads, self.subkeys, self.subkeys, self.half_key_dim)
        full_keys = torch.cat((full_a, full_b), dim=-1).reshape(self.heads, self.num_experts, self.key_dim)
        scores = torch.einsum("nhd,hed->nhe", q, full_keys)
        top_scores, idx = torch.topk(scores, self.top_k, dim=-1, largest=True, sorted=True)
        weights = torch.softmax(top_scores, dim=-1)
        u = self.u_weights[idx]
        v = self.v_weights[idx]
        act = F.gelu((u * flat_x[:, None, None, :]).sum(dim=-1))
        out = ((weights * act).unsqueeze(-1) * v).sum(dim=(1, 2))
        return out.reshape(b, t, d)


class _RefPEERLM(nn.Module):
    """Exact standalone PyTorch reference matching examples/networks/peer_tiny.hndl."""

    def __init__(self, vocab: int = 256, dim: int = 64, layers: int = 2):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.attn_norms = nn.ModuleList([nn.RMSNorm(dim, eps=1e-6) for _ in range(layers)])
        self.attns = nn.ModuleList([_RefCausalRoPEAttention(dim, heads=4, bias=False) for _ in range(layers)])
        self.peer_norms = nn.ModuleList([nn.RMSNorm(dim, eps=1e-6) for _ in range(layers)])
        self.peers = nn.ModuleList(
            [_RefBruteForcePEERLayer(dim=dim, subkeys=32, heads=4, top_k=8, key_dim=32) for _ in range(layers)]
        )
        self.final_norm = nn.RMSNorm(dim, eps=1e-6)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(ids)
        for an, attn, pn, peer in zip(self.attn_norms, self.attns, self.peer_norms, self.peers):
            h = h + attn(an(h))
            h = h + peer(pn(h))
        return self.lm_head(self.final_norm(h))


@pytest.mark.parametrize("device", DEVICES)
def test_peer_paper_recipe_forward_backward_streaming_and_export_parity(device):
    """Exact forward, backward (all params), continuous input grad, streaming, and export parity for peer_tiny.hndl."""
    source = (NETWORKS_DIR / "peer_tiny.hndl").read_text(encoding="utf-8")
    plan = resolve(source, input_shape=("B", 16), output_shape=("B", 16, 256), input_dtype="int64")
    prof = plan.profile(batch_size=2, cache_capacity=16)
    assert prof.total_parameters == 352_704
    assert prof.active_parameters == 98_752
    assert prof.active_parameters < prof.total_parameters

    hndl_model = build(plan, device=device, initialization_seed=61)
    ref = _RefPEERLM(vocab=256, dim=64, layers=2).to(device)
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]] = []

    def bind(rp: nn.Parameter, hp: nn.Parameter, label: str) -> None:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, label))

    bind(ref.tok_emb.weight, hndl_model["tok_emb"].weight, "tok_emb")
    for idx in range(2):
        scope = f"peer_block_{idx}"
        bind(ref.attn_norms[idx].weight, hndl_model[f"{scope}_attn_norm{idx}"].weight, f"l{idx}.attn_norm")
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            bind(
                getattr(ref.attns[idx], proj).weight,
                getattr(hndl_model[f"{scope}_attn{idx}"], proj).weight,
                f"l{idx}.attn.{proj}",
            )
        bind(ref.peer_norms[idx].weight, hndl_model[f"{scope}_peer_norm{idx}"].weight, f"l{idx}.peer_norm")
        hp_mod = hndl_model[f"{scope}_peer{idx}"]
        rp_mod = ref.peers[idx]
        for pname in ("query_proj.weight", "q_norm.weight", "q_norm.bias", "keys_a", "keys_b", "u_weights", "v_weights"):
            bind(rp_mod.get_parameter(pname), hp_mod.get_parameter(pname), f"l{idx}.peer.{pname}")
    bind(ref.final_norm.weight, hndl_model["final_norm"].weight, "final_norm")
    bind(ref.lm_head.weight, hndl_model["lm_head"].weight, "lm_head")
    assert len(pairs) == len(list(ref.parameters())) == len(list(hndl_model.parameters()))

    ids = torch.randint(0, 256, (2, 16), device=device, dtype=torch.int64)
    y_hndl = hndl_model(ids)
    y_ref = ref(ids)
    torch.testing.assert_close(y_hndl, y_ref, atol=1e-4, rtol=1e-4)

    grad_out = torch.randn_like(y_hndl)
    y_hndl.backward(grad_out)
    y_ref.backward(grad_out)
    for rp, hp, label in pairs:
        assert hp.grad is not None and rp.grad is not None
        torch.testing.assert_close(hp.grad, rp.grad, atol=2e-4, rtol=2e-4, msg=f"PEER grad mismatch on {label}")

    # Also check continuous input x.grad parity on a single PEER layer vs brute-force reference
    x_hndl = torch.randn(2, 8, 64, device=device, requires_grad=True)
    x_ref = x_hndl.detach().clone().requires_grad_()
    hndl_model.zero_grad()
    ref.zero_grad()
    o_hndl = hndl_model["peer_block_0_peer0"](x_hndl)
    o_ref = ref.peers[0](x_ref)
    g = torch.randn_like(o_hndl)
    o_hndl.backward(g)
    o_ref.backward(g)
    torch.testing.assert_close(x_hndl.grad, x_ref.grad, atol=1e-4, rtol=1e-4)

    # Incremental InferenceCache streaming + prepare + prepare_for_export + standalone codegen parity
    hndl_model.eval()
    with torch.no_grad():
        y_eval = hndl_model(ids)
        cache = InferenceCache(max_seq_len=16)
        parts = [hndl_model(ids[:, :6], cache=cache), hndl_model(ids[:, 6:12], cache=cache)]
        for step in range(12, 16):
            parts.append(hndl_model(ids[:, step : step + 1], cache=cache))
        y_stream = torch.cat(parts, dim=1)
        torch.testing.assert_close(y_stream, y_eval, atol=1e-4, rtol=1e-4)
        assert cache.allocated_bytes == prof.kv_cache_bytes

        torch.testing.assert_close(hndl_model.prepare()(ids), y_eval, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(hndl_model.prepare_for_export()(ids), y_eval, atol=1e-4, rtol=1e-4)

        ns = {}
        exec(plan.to_python_source("StandalonePEERLM"), ns)
        standalone = ns["StandalonePEERLM"]().to(device).eval()
        standalone.load_state_dict(hndl_model.state_dict())
        torch.testing.assert_close(standalone(ids), y_eval, atol=1e-4, rtol=1e-4)
