"""Independent textbook PyTorch parity tests for 3 2025–2026 Modern LLM & Hybrid
Sequence architectures composed purely from existing HNDL 0.20.0 operators:

1. Tensor Product Attention (TPA / T6) — Zhang et al., arXiv:2501.06425 (NeurIPS 2025 Spotlight)
2. Liquid AI LFM2 — Liquid AI, arXiv:2511.23404 (HF LiquidAI/LFM2-2.6B, modeling_lfm2.py)
3. Differential Transformer V2 — Ye, Dong, Sun & Wei, Microsoft Research Jan 2026
   (huggingface.co/blog/microsoft/diff-attn-v2)

Every reference implementation uses ONLY plain PyTorch (`torch` / `torch.nn` /
`torch.nn.functional`) — NEVER importing any HNDL operator — with exact weights
copied from the built HNDL model to verify:
- Forward output numerical parity (atol=1e-5 fp32) on CPU + CUDA
- Backward gradient parity for continuous inputs AND every trainable parameter on CPU + CUDA
- Incremental InferenceCache streaming parity (token-by-token AND multi-chunk prefill+decode)
  for both eager and prepared models, plus exact profiler KV/conv cache byte accounting
- Paper-specific architectural invariants (TPA RoPE-factorization commutativity & rank bound;
  LFM2 ShortConv strict causality, finite receptive field k=3, double-gating; Diff V2
  token-specific head-wise lambda cancellation, GQA limit, zero SubLN, exact zero-leakage)
- `model.prepare()`, `model.prepare_for_export()`, and standalone zero-HNDL PyTorch codegen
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
from hndl.testing import available_devices
from hndl.torch import InferenceCache, build

DEVICES = available_devices()
NETWORKS_DIR = Path(__file__).resolve().parents[2] / "examples" / "networks"


# ---------------------------------------------------------------------------
# Pure-PyTorch shared textbook primitives (ZERO imports from hndl.operators)
# ---------------------------------------------------------------------------


def _apply_rope_ref(x: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    """Standard rotate-half 1D RoPE on [B, H, T, dh] using only plain PyTorch."""
    t, dh = x.shape[-2], x.shape[-1]
    exp = torch.arange(0, dh, 2, device=x.device, dtype=torch.float32) / dh
    freqs = theta ** (-exp)
    angles = torch.arange(t, device=x.device, dtype=torch.float32)[:, None] * freqs[None, :]
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(x.dtype)[None, None, :, :]
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(x.dtype)[None, None, :, :]
    half = dh // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rot * sin


def _causal_sdpa_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Explicit causal scaled dot-product attention with GQA repeat_interleave.

    q: [B, H_q, T, d_h], k: [B, H_kv, T, d_h], v: [B, H_kv, T, d_v]
    -> [B, H_q, T, d_v]
    """
    t = q.shape[-2]
    d_h = q.shape[-1]
    if k.shape[1] != q.shape[1]:
        rep = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_h)
    causal = torch.ones((t, t), device=q.device, dtype=torch.bool).triu(1)
    scores = scores.masked_fill(causal, float("-inf"))
    return scores.softmax(dim=-1) @ v


class _RefSwiGLU(nn.Module):
    """Textbook bias-free SwiGLU feed-forward network."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


def _bind_param(
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]],
    ref_param: nn.Parameter,
    hndl_param: nn.Parameter,
    label: str,
) -> None:
    with torch.no_grad():
        ref_param.copy_(hndl_param)
    pairs.append((ref_param, hndl_param, label))


def _copy_swiglu(
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]],
    ref_ffn: _RefSwiGLU,
    hndl_ffn: nn.Module,
    prefix: str,
) -> None:
    for name in ("gate", "up", "down"):
        _bind_param(pairs, getattr(ref_ffn, name).weight, getattr(hndl_ffn, name).weight, f"{prefix}.{name}.weight")


def _assert_all_grads_close(
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]],
    *,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    arch: str,
) -> None:
    for rp, hp, label in pairs:
        assert rp.grad is not None and hp.grad is not None, f"{arch}: missing gradient at {label}"
        torch.testing.assert_close(
            hp.grad,
            rp.grad,
            atol=atol,
            rtol=rtol,
            msg=lambda m, lbl=label: f"{arch} parameter gradient mismatch at {lbl}:\n{m}",
        )


def _assert_execution_modes_parity(
    plan,
    hndl_model: nn.Module,
    ids: torch.Tensor,
    device: str,
    *,
    chunk_schedules: tuple[tuple[int, ...], ...],
) -> None:
    """Verify InferenceCache streaming (eager & prepared), profiler cache bytes,
    model.prepare(), model.prepare_for_export(), and standalone codegen parity."""
    hndl_model.eval()
    prepared = hndl_model.prepare()
    exported = hndl_model.prepare_for_export(ids)

    ns: dict = {}
    exec(plan.to_python_source(), ns)
    standalone = ns["Model"]().to(device).eval()
    standalone.load_state_dict(hndl_model.state_dict())

    batch, seq_len = ids.shape
    with torch.no_grad():
        full = hndl_model(ids)
        torch.testing.assert_close(prepared(ids), full, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(exported(ids), full, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(standalone(ids), full, atol=1e-5, rtol=1e-4)

        for parts in chunk_schedules:
            assert sum(parts) == seq_len
            for runner in (hndl_model, prepared):
                cache = InferenceCache(max_seq_len=seq_len)
                streamed = torch.cat([runner(chunk, cache=cache) for chunk in ids.split(parts, dim=1)], dim=1)
                torch.testing.assert_close(streamed, full, atol=1e-5, rtol=1e-4)
                prof = plan.profile(batch_size=batch, cache_capacity=seq_len)
                assert prof.kv_cache_bytes == cache.allocated_bytes


# ===========================================================================
# 1. Tensor Product Attention (TPA / T6) — arXiv:2501.06425 (NeurIPS 2025)
# ===========================================================================


class _RefTPABlock(nn.Module):
    """Exact textbook PyTorch TPA / T6 Transformer block (arXiv:2501.06425).

    Q_t = (1 / R_Q) * A_Q(h_t) @ RoPE_t(B_Q(h_t))
    K_t = (1 / R_K) * A_K(h_t) @ RoPE_t(B_K(h_t))
    V_t = (1 / R_V) * A_V(h_t) @ B_V(h_t)
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        head_dim: int,
        r_q: int,
        r_k: int,
        r_v: int,
        ffn_hidden: int,
    ):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = head_dim
        self.r_q = r_q
        self.r_k = r_k
        self.r_v = r_v

        self.attn_norm = nn.RMSNorm(dim, eps=1e-6)
        self.w_aq = nn.Linear(dim, heads * r_q, bias=False)
        self.w_bq = nn.Linear(dim, r_q * head_dim, bias=False)
        self.w_ak = nn.Linear(dim, heads * r_k, bias=False)
        self.w_bk = nn.Linear(dim, r_k * head_dim, bias=False)
        self.w_av = nn.Linear(dim, heads * r_v, bias=False)
        self.w_bv = nn.Linear(dim, r_v * head_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, dim, bias=False)
        self.ffn_norm = nn.RMSNorm(dim, eps=1e-6)
        self.ffn = _RefSwiGLU(dim, ffn_hidden)

    def factorize_qkv(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, _ = h.shape
        # A_*: [B, T, H, R], B_*: [B, T, R, d_h] (RoPE applied to B_Q and B_K across T)
        a_q = self.w_aq(h).view(b, t, self.heads, self.r_q)
        b_q = _apply_rope_ref(self.w_bq(h).view(b, t, self.r_q, self.head_dim).transpose(1, 2)).transpose(1, 2)
        q = torch.matmul(a_q, b_q) / float(self.r_q)  # [B, T, H, d_h]

        a_k = self.w_ak(h).view(b, t, self.heads, self.r_k)
        b_k = _apply_rope_ref(self.w_bk(h).view(b, t, self.r_k, self.head_dim).transpose(1, 2)).transpose(1, 2)
        k = torch.matmul(a_k, b_k) / float(self.r_k)  # [B, T, H, d_h]

        a_v = self.w_av(h).view(b, t, self.heads, self.r_v)
        b_v = self.w_bv(h).view(b, t, self.r_v, self.head_dim)
        v = torch.matmul(a_v, b_v) / float(self.r_v)  # [B, T, H, d_h]
        return q, k, v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        h = self.attn_norm(x)
        q, k, v = self.factorize_qkv(h)
        y = _causal_sdpa_ref(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        y = y.transpose(1, 2).reshape(b, t, self.heads * self.head_dim)
        x = x + self.o_proj(y)
        return x + self.ffn(self.ffn_norm(x))


class _RefTPAModel(nn.Module):
    """Exact textbook PyTorch reference matching examples/networks/tpa_tiny.hndl."""

    def __init__(
        self,
        vocab: int = 256,
        dim: int = 128,
        heads: int = 4,
        head_dim: int = 32,
        r_q: int = 4,
        r_k: int = 2,
        r_v: int = 2,
        ffn_hidden: int = 384,
        layers: int = 4,
    ):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList(
            [_RefTPABlock(dim, heads, head_dim, r_q, r_k, r_v, ffn_hidden) for _ in range(layers)]
        )
        self.final_norm = nn.RMSNorm(dim, eps=1e-6)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(ids)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.final_norm(x))


def _copy_tpa_block_weights(
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]],
    ref_blk: _RefTPABlock,
    hndl_model: nn.Module,
    prefix: str,
) -> None:
    for name in ("attn_norm", "w_aq", "w_bq", "w_ak", "w_bk", "w_av", "w_bv", "o_proj", "ffn_norm"):
        _bind_param(
            pairs,
            getattr(ref_blk, name).weight,
            hndl_model[f"{prefix}{name}"].weight,
            f"{prefix}{name}.weight",
        )
    _copy_swiglu(pairs, ref_blk.ffn, hndl_model[f"{prefix}ffn"], f"{prefix}ffn")


@pytest.mark.parametrize("device", DEVICES)
def test_tpa_recipe_forward_backward_streaming_and_export(device: str) -> None:
    """Full shipped tpa_tiny.hndl parity (CPU+CUDA): fwd, all-param bwd, streaming, prepare, export, standalone."""
    source = (NETWORKS_DIR / "tpa_tiny.hndl").read_text(encoding="utf-8")
    seq_len = 10
    plan = resolve(source, input_shape=("B", seq_len), output_shape=("B", seq_len, 256), input_dtype="int64")
    hndl_model = build(plan, device=device, initialization_seed=101)

    ref = _RefTPAModel().to(device)
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]] = []
    _bind_param(pairs, ref.tok_emb.weight, hndl_model["tok_emb"].weight, "tok_emb.weight")
    for idx in range(4):
        _copy_tpa_block_weights(pairs, ref.blocks[idx], hndl_model, f"block_{idx}_")
    _bind_param(pairs, ref.final_norm.weight, hndl_model["final_norm"].weight, "final_norm.weight")
    _bind_param(pairs, ref.lm_head.weight, hndl_model["lm_head"].weight, "lm_head.weight")
    assert len(pairs) == len(list(ref.parameters())) == len(list(hndl_model.parameters()))

    torch.manual_seed(102)
    ids = torch.randint(0, 256, (2, seq_len), device=device, dtype=torch.int64)
    y_hndl = hndl_model(ids)
    y_ref = ref(ids)
    torch.testing.assert_close(y_hndl, y_ref, atol=1e-5, rtol=1e-4)

    grad_out = torch.randn_like(y_hndl)
    y_hndl.backward(grad_out)
    y_ref.backward(grad_out)
    _assert_all_grads_close(pairs, atol=1e-5, rtol=1e-4, arch="TPA")

    # Strict causality on discrete tokens: perturbing tokens >= 5 cannot affect outputs < 5.
    hndl_model.eval()
    with torch.no_grad():
        base = hndl_model(ids)
        perturbed = ids.clone()
        perturbed[:, 5:] = (perturbed[:, 5:] + 37) % 256
        torch.testing.assert_close(hndl_model(perturbed)[:, :5], base[:, :5], atol=1e-6, rtol=1e-6)

    _assert_execution_modes_parity(
        plan,
        hndl_model,
        ids,
        device,
        chunk_schedules=((1,) * seq_len, (4, 1, 2, 3)),
    )


@pytest.mark.parametrize("device", DEVICES)
def test_tpa_continuous_input_grad_and_invariants(device: str) -> None:
    """Verify exact continuous input gradient dL/dx, all-param grads, RoPE-factorization
    commutativity, low-rank KV bound, and exact zero-leakage Jacobian for TPA."""
    source = """
    D = 64
    HEADS = 4
    HEAD_DIM = 16
    R_Q = 4
    R_K = 2
    R_V = 2
    FFN = 192

    h = rms_norm(x, name="attn_norm")
    aq0, aq1, aq2, aq3 = chunk(linear(h, HEADS * R_Q, bias=False, name="w_aq"), HEADS, dim=2)
    a_q = stack(aq0, aq1, aq2, aq3, axis=-2)
    bq_rot = rope(linear(h, R_Q * HEAD_DIM, bias=False, name="w_bq"), heads=R_Q, name="rope_bq")
    bq0, bq1, bq2, bq3 = chunk(bq_rot, R_Q, dim=2)
    b_q = stack(bq0, bq1, bq2, bq3, axis=-2)
    q_4d = scale(matmul(a_q, b_q), 1.0 / R_Q)
    qh0, qh1, qh2, qh3 = chunk(q_4d, HEADS, dim=2)
    q = concat(sum(qh0, dim=2), sum(qh1, dim=2), sum(qh2, dim=2), sum(qh3, dim=2), axis=2)

    ak0, ak1, ak2, ak3 = chunk(linear(h, HEADS * R_K, bias=False, name="w_ak"), HEADS, dim=2)
    a_k = stack(ak0, ak1, ak2, ak3, axis=-2)
    bk_rot = rope(linear(h, R_K * HEAD_DIM, bias=False, name="w_bk"), heads=R_K, name="rope_bk")
    bk0, bk1 = chunk(bk_rot, R_K, dim=2)
    b_k = stack(bk0, bk1, axis=-2)
    k_4d = scale(matmul(a_k, b_k), 1.0 / R_K)
    kh0, kh1, kh2, kh3 = chunk(k_4d, HEADS, dim=2)
    k = concat(sum(kh0, dim=2), sum(kh1, dim=2), sum(kh2, dim=2), sum(kh3, dim=2), axis=2)

    av0, av1, av2, av3 = chunk(linear(h, HEADS * R_V, bias=False, name="w_av"), HEADS, dim=2)
    a_v = stack(av0, av1, av2, av3, axis=-2)
    bv0, bv1 = chunk(linear(h, R_V * HEAD_DIM, bias=False, name="w_bv"), R_V, dim=2)
    b_v = stack(bv0, bv1, axis=-2)
    v_4d = scale(matmul(a_v, b_v), 1.0 / R_V)
    vh0, vh1, vh2, vh3 = chunk(v_4d, HEADS, dim=2)
    v = concat(sum(vh0, dim=2), sum(vh1, dim=2), sum(vh2, dim=2), sum(vh3, dim=2), axis=2)

    y = sdpa(q, k, v, HEADS, causal=True, name="attn")
    x1 = add(x, linear(y, D, bias=False, name="o_proj"))
    add(x1, swiglu(rms_norm(x1, name="ffn_norm"), FFN, bias=False, name="ffn"))
    """
    b, t, d = 2, 8, 64
    plan = resolve(source, input_shape=("B", t, d), output_shape=("B", t, d))
    hndl_model = build(plan, device=device, initialization_seed=109)
    ref = _RefTPABlock(dim=d, heads=4, head_dim=16, r_q=4, r_k=2, r_v=2, ffn_hidden=192).to(device)
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]] = []
    _copy_tpa_block_weights(pairs, ref, hndl_model, prefix="")
    assert len(pairs) == len(list(ref.parameters())) == len(list(hndl_model.parameters()))

    torch.manual_seed(110)
    x_base = torch.randn(b, t, d, device=device)
    x_hndl = x_base.clone().requires_grad_()
    x_ref = x_base.clone().requires_grad_()
    grad_out = torch.randn(b, t, d, device=device)

    y_hndl = hndl_model(x_hndl)
    y_ref = ref(x_ref)
    torch.testing.assert_close(y_hndl, y_ref, atol=1e-5, rtol=1e-4)

    y_hndl.backward(grad_out)
    y_ref.backward(grad_out)
    torch.testing.assert_close(x_hndl.grad, x_ref.grad, atol=1e-5, rtol=1e-4)
    _assert_all_grads_close(pairs, atol=1e-5, rtol=1e-4, arch="TPA block")

    # Invariant 1: TPA outer-product sum == matmul(A, RoPE(B))/R == RoPE(matmul(A, B)/R)
    with torch.no_grad():
        h = ref.attn_norm(x_base)
        q_fact, k_fact, v_fact = ref.factorize_qkv(h)

        # Explicit outer-product sum over rank r = 0..R_K-1
        a_k = ref.w_ak(h).view(b, t, 4, 2)
        b_k_raw = ref.w_bk(h).view(b, t, 2, 16)
        b_k_rot = _apply_rope_ref(b_k_raw.transpose(1, 2)).transpose(1, 2)
        k_outer = sum(a_k[..., r].unsqueeze(-1) * b_k_rot[:, :, r, :].unsqueeze(2) for r in range(2)) / 2.0
        torch.testing.assert_close(k_fact, k_outer, atol=1e-6, rtol=1e-5)

        # Post-contraction RoPE equivalence: RoPE(A_K @ B_K / R_K) == A_K @ RoPE(B_K) / R_K
        k_pre_rope = torch.matmul(a_k, b_k_raw) / 2.0
        k_post_rope = _apply_rope_ref(k_pre_rope.transpose(1, 2)).transpose(1, 2)
        torch.testing.assert_close(k_fact, k_post_rope, atol=1e-6, rtol=1e-5)

        # Invariant 2: Strict low-rank structure of K_t, V_t in R^{H x d_h} (rank <= R_K = R_V = 2 < H = 4)
        s_k = torch.linalg.svdvals(k_fact.reshape(-1, 4, 16))
        s_v = torch.linalg.svdvals(v_fact.reshape(-1, 4, 16))
        assert s_k[:, 2:].abs().max().item() < 1e-5
        assert s_v[:, 2:].abs().max().item() < 1e-5
        assert s_k[:, :2].abs().min().item() > 1e-4

    # Invariant 3: Exact zero future leakage via Jacobian (d y_{<k} / d x_{>=k} == 0)
    x_jac = x_base.clone().requires_grad_()
    y_jac = hndl_model(x_jac)
    y_jac[:, :4, :].sum().backward()
    assert x_jac.grad[:, 4:, :].abs().max().item() == 0.0


# ===========================================================================
# 2. Liquid AI LFM2 — arXiv:2511.23404 (modeling_lfm2.py)
# ===========================================================================


class _RefLfm2ShortConv(nn.Module):
    """Exact textbook PyTorch Lfm2ShortConv (transformers/models/lfm2/modeling_lfm2.py):
    [B, C, X_tilde] = chunk(in_proj(h), 3) -> out_proj(C * causal_dw_conv1d(B * X_tilde, k=3))
    """

    def __init__(self, dim: int, kernel_size: int = 3):
        super().__init__()
        self.kernel_size = kernel_size
        self.in_proj = nn.Linear(dim, 3 * dim, bias=False)
        self.conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, groups=dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b_gate, c_gate, x_tilde = self.in_proj(h).chunk(3, dim=-1)
        bx = (b_gate * x_tilde).transpose(1, 2)  # [B, D, T]
        bx_pad = F.pad(bx, (self.kernel_size - 1, 0))
        conv_out = self.conv(bx_pad).transpose(1, 2)  # [B, T, D]
        return self.out_proj(c_gate * conv_out)


class _RefLfm2Attention(nn.Module):
    """Exact textbook PyTorch Lfm2Attention: GQA with per-head QK-RMSNorm + RoPE."""

    def __init__(self, dim: int, heads: int, kv_heads: int):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(heads * self.head_dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, t, d = h.shape
        q = self.q_norm(self.q_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(self.k_proj(h).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2))
        v = self.v_proj(h).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope_ref(q)
        k = _apply_rope_ref(k)
        y = _causal_sdpa_ref(q, k, v).transpose(1, 2).reshape(b, t, d)
        return self.o_proj(y)


class _RefLfm2DecoderLayer(nn.Module):
    """Exact textbook PyTorch Lfm2DecoderLayer (ShortConv or GQA + SwiGLU)."""

    def __init__(
        self,
        dim: int,
        ffn_hidden: int,
        *,
        is_attention: bool,
        heads: int = 4,
        kv_heads: int = 2,
        conv_k: int = 3,
    ):
        super().__init__()
        self.is_attention = is_attention
        self.operator_norm = nn.RMSNorm(dim, eps=1e-6)
        if is_attention:
            self.self_attn = _RefLfm2Attention(dim, heads, kv_heads)
        else:
            self.conv = _RefLfm2ShortConv(dim, kernel_size=conv_k)
        self.ffn_norm = nn.RMSNorm(dim, eps=1e-6)
        self.ffn = _RefSwiGLU(dim, ffn_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.operator_norm(x)
        x = x + (self.self_attn(h) if self.is_attention else self.conv(h))
        return x + self.ffn(self.ffn_norm(x))


class _RefLfm2Model(nn.Module):
    """Exact textbook PyTorch reference matching examples/networks/lfm2_tiny.hndl."""

    def __init__(
        self,
        vocab: int = 256,
        dim: int = 128,
        heads: int = 4,
        kv_heads: int = 2,
        ffn_hidden: int = 384,
        conv_k: int = 3,
        layer_types: tuple[str, ...] = ("conv", "conv", "full_attention", "conv"),
    ):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList(
            [
                _RefLfm2DecoderLayer(
                    dim,
                    ffn_hidden,
                    is_attention=(kind == "full_attention"),
                    heads=heads,
                    kv_heads=kv_heads,
                    conv_k=conv_k,
                )
                for kind in layer_types
            ]
        )
        self.final_norm = nn.RMSNorm(dim, eps=1e-6)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.final_norm(x))


def _copy_lfm2_layer_weights(
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]],
    ref_layer: _RefLfm2DecoderLayer,
    hndl_model: nn.Module,
    prefix: str,
) -> None:
    _bind_param(
        pairs,
        ref_layer.operator_norm.weight,
        hndl_model[f"{prefix}operator_norm"].weight,
        f"{prefix}operator_norm.weight",
    )
    if ref_layer.is_attention:
        hndl_attn = hndl_model[f"{prefix}self_attn"]
        for name in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
            _bind_param(
                pairs,
                getattr(ref_layer.self_attn, name).weight,
                getattr(hndl_attn, name).weight,
                f"{prefix}self_attn.{name}.weight",
            )
    else:
        for name in ("in_proj", "conv", "out_proj"):
            _bind_param(
                pairs,
                getattr(ref_layer.conv, name).weight,
                hndl_model[f"{prefix}{name}"].weight,
                f"{prefix}{name}.weight",
            )
    _bind_param(pairs, ref_layer.ffn_norm.weight, hndl_model[f"{prefix}ffn_norm"].weight, f"{prefix}ffn_norm.weight")
    _copy_swiglu(pairs, ref_layer.ffn, hndl_model[f"{prefix}ffn"], f"{prefix}ffn")


@pytest.mark.parametrize("device", DEVICES)
def test_lfm2_recipe_forward_backward_streaming_and_export(device: str) -> None:
    """Full shipped lfm2_tiny.hndl parity (CPU+CUDA): fwd, all-param bwd, mixed conv+KV
    InferenceCache streaming, prepare, prepare_for_export, and standalone codegen."""
    source = (NETWORKS_DIR / "lfm2_tiny.hndl").read_text(encoding="utf-8")
    seq_len = 12
    plan = resolve(source, input_shape=("B", seq_len), output_shape=("B", seq_len, 256), input_dtype="int64")
    hndl_model = build(plan, device=device, initialization_seed=201)

    # Structural invariant: exact 3:1 hybrid interleaving (3 ShortConv + 1 GQA w/ QK-RMSNorm).
    conv_nodes = [n for n in plan.nodes if n.op == "conv1d@1"]
    attn_nodes = [n for n in plan.nodes if n.op == "attention@1"]
    assert len(conv_nodes) == 3 and len(attn_nodes) == 1
    assert hndl_model["layer2_self_attn"].qk_norm == "rms_norm"
    assert hndl_model["layer2_self_attn"].kv_heads == 2

    ref = _RefLfm2Model().to(device)
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]] = []
    _bind_param(pairs, ref.tok_emb.weight, hndl_model["tok_emb"].weight, "tok_emb.weight")
    for idx in range(4):
        _copy_lfm2_layer_weights(pairs, ref.layers[idx], hndl_model, f"layer{idx}_")
    _bind_param(pairs, ref.final_norm.weight, hndl_model["final_norm"].weight, "final_norm.weight")
    _bind_param(pairs, ref.lm_head.weight, hndl_model["lm_head"].weight, "lm_head.weight")
    assert len(pairs) == len(list(ref.parameters())) == len(list(hndl_model.parameters()))

    torch.manual_seed(202)
    ids = torch.randint(0, 256, (2, seq_len), device=device, dtype=torch.int64)
    y_hndl = hndl_model(ids)
    y_ref = ref(ids)
    torch.testing.assert_close(y_hndl, y_ref, atol=1e-5, rtol=1e-4)

    grad_out = torch.randn_like(y_hndl)
    y_hndl.backward(grad_out)
    y_ref.backward(grad_out)
    _assert_all_grads_close(pairs, atol=1e-5, rtol=1e-4, arch="LFM2")

    # Strict causality across full 4-layer hybrid stack.
    hndl_model.eval()
    with torch.no_grad():
        base = hndl_model(ids)
        perturbed = ids.clone()
        perturbed[:, 6:] = (perturbed[:, 6:] + 41) % 256
        torch.testing.assert_close(hndl_model(perturbed)[:, :6], base[:, :6], atol=1e-6, rtol=1e-6)

    # Mixed InferenceCache streaming: 3 rolling causal conv1d states + 1 GQA KV cache.
    _assert_execution_modes_parity(
        plan,
        hndl_model,
        ids,
        device,
        chunk_schedules=((1,) * seq_len, (5, 1, 1, 3, 2)),
    )


@pytest.mark.parametrize("device", DEVICES)
def test_lfm2_continuous_input_grad_and_shortconv_invariants(device: str) -> None:
    """Verify exact continuous input gradient dL/dx through ShortConv + GQA stack,
    strict ShortConv causality, exact finite receptive field k=3, and double-gate annihilation."""
    conv_only_src = """
    D = 64
    h = rms_norm(x, name="operator_norm")
    b_gate, c_gate, x_tilde = chunk(linear(h, 3 * D, bias=False, name="in_proj"), 3, dim=2)
    conv_out = conv1d(
        mul(b_gate, x_tilde), D, kernel_size=3, groups=D,
        causal=True, channels_last=True, bias=False, name="conv",
    )
    add(x, linear(mul(c_gate, conv_out), D, bias=False, name="out_proj"))
    """
    hybrid_src = """
    D = 64
    FFN = 192
    def conv_blk(x):
        h = rms_norm(x, name="operator_norm")
        b_gate, c_gate, x_tilde = chunk(linear(h, 3 * D, bias=False, name="in_proj"), 3, dim=2)
        conv_out = conv1d(
            mul(b_gate, x_tilde), D, kernel_size=3, groups=D,
            causal=True, channels_last=True, bias=False, name="conv",
        )
        x = add(x, linear(mul(c_gate, conv_out), D, bias=False, name="out_proj"))
        return add(x, swiglu(rms_norm(x, name="ffn_norm"), FFN, bias=False, name="ffn"))

    def attn_blk(x):
        h = rms_norm(x, name="operator_norm")
        x = add(x, attention(h, 4, kv_heads=2, causal=True, rope=True, qk_norm="rms_norm", bias=False, name="self_attn"))
        return add(x, swiglu(rms_norm(x, name="ffn_norm"), FFN, bias=False, name="ffn"))

    x = conv_blk(x, name="l0")
    attn_blk(x, name="l1")
    """
    b, t, d = 2, 10, 64
    hybrid_plan = resolve(hybrid_src, input_shape=("B", t, d), output_shape=("B", t, d))
    hndl_hybrid = build(hybrid_plan, device=device, initialization_seed=209)
    ref_l0 = _RefLfm2DecoderLayer(d, 192, is_attention=False).to(device)
    ref_l1 = _RefLfm2DecoderLayer(d, 192, is_attention=True, heads=4, kv_heads=2).to(device)
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]] = []
    _copy_lfm2_layer_weights(pairs, ref_l0, hndl_hybrid, "l0_")
    _copy_lfm2_layer_weights(pairs, ref_l1, hndl_hybrid, "l1_")
    assert len(pairs) == len(list(hndl_hybrid.parameters()))

    torch.manual_seed(210)
    x_base = torch.randn(b, t, d, device=device)
    x_hndl = x_base.clone().requires_grad_()
    x_ref = x_base.clone().requires_grad_()
    grad_out = torch.randn(b, t, d, device=device)

    y_hndl = hndl_hybrid(x_hndl)
    y_ref = ref_l1(ref_l0(x_ref))
    torch.testing.assert_close(y_hndl, y_ref, atol=1e-5, rtol=1e-4)

    y_hndl.backward(grad_out)
    y_ref.backward(grad_out)
    torch.testing.assert_close(x_hndl.grad, x_ref.grad, atol=1e-5, rtol=1e-4)
    _assert_all_grads_close(pairs, atol=1e-5, rtol=1e-4, arch="LFM2 hybrid")

    # ShortConv invariants: strict causality AND exact finite receptive field k=3.
    conv_plan = resolve(conv_only_src, input_shape=("B", t, d), output_shape=("B", t, d))
    sc_model = build(conv_plan, device=device, initialization_seed=211).eval()
    with torch.no_grad():
        base_sc = sc_model(x_base)
        # Perturbing ONLY position t0=3 affects ONLY positions {3, 4, 5} (kernel_size=3).
        pert = x_base.clone()
        pert[:, 3, :] += 5.0
        out_pert = sc_model(pert)
        # Strict causality: positions < 3 are untouched (exact 0 diff).
        assert (out_pert[:, :3, :] - base_sc[:, :3, :]).abs().max().item() == 0.0
        # Finite receptive field: positions >= 3 + 3 = 6 are untouched (exact 0 diff).
        assert (out_pert[:, 6:, :] - base_sc[:, 6:, :]).abs().max().item() == 0.0
        # Inside receptive field {3, 4, 5}: output strictly changes.
        assert (out_pert[:, 3:6, :] - base_sc[:, 3:6, :]).abs().max().item() > 1e-3

    # Exact Jacobian zero-leakage check on ShortConv: d y_{<4} / d x_{>=4} == 0.
    x_jac = x_base.clone().requires_grad_()
    sc_model(x_jac)[:, :4, :].sum().backward()
    assert x_jac.grad[:, 4:, :].abs().max().item() == 0.0

    # Double-gating annihilation: zeroing the B-gate slice of in_proj turns ShortConv into identity residual.
    with torch.no_grad():
        sc_model["in_proj"].weight[:d].zero_()
        torch.testing.assert_close(sc_model(x_base), x_base, atol=1e-6, rtol=1e-6)


# ===========================================================================
# 3. Differential Transformer V2 — Microsoft Research (Jan 2026)
# ===========================================================================


class _RefDiffV2Block(nn.Module):
    """Exact textbook PyTorch Differential Transformer V2 block
    (Microsoft Research, Jan 2026, huggingface.co/blog/microsoft/diff-attn-v2):
    - 2*H GQA query heads sharing H_kv KV heads via single fused SDPA
    - Adjacent pairs (attn[:, 0::2], attn[:, 1::2]) share the same KV head
    - Token-specific head-wise lambda(h) = sigmoid(W_lambda h) in (0, 1)^H
    - Output: O_1 - lambda * O_2 -> o_proj (NO per-head RMSNorm, NO (1 - lambda_init))
    """

    def __init__(self, dim: int, heads: int, kv_heads: int, ffn_hidden: int):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.q_heads = 2 * heads
        self.kv_heads = kv_heads
        self.head_dim = dim // heads

        self.attn_norm = nn.RMSNorm(dim, eps=1e-6)
        self.q_proj = nn.Linear(dim, self.q_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.lam_proj = nn.Linear(dim, heads, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.ffn_norm = nn.RMSNorm(dim, eps=1e-6)
        self.ffn = _RefSwiGLU(dim, ffn_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.attn_norm(x)
        q = _apply_rope_ref(self.q_proj(h).view(b, t, self.q_heads, self.head_dim).transpose(1, 2))
        k = _apply_rope_ref(self.k_proj(h).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2))
        v = self.v_proj(h).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)

        attn = _causal_sdpa_ref(q, k, v).transpose(1, 2)  # [B, T, 2*H, d_h]
        attn1, attn2 = attn[:, :, 0::2, :], attn[:, :, 1::2, :]  # each [B, T, H, d_h]
        lam = torch.sigmoid(self.lam_proj(h)).unsqueeze(-1)  # [B, T, H, 1]
        diff = (attn1 - lam * attn2).reshape(b, t, d)
        x = x + self.o_proj(diff)
        return x + self.ffn(self.ffn_norm(x))


class _RefDiffV2Model(nn.Module):
    """Exact textbook PyTorch reference matching examples/networks/diff_v2_tiny.hndl."""

    def __init__(
        self,
        vocab: int = 256,
        dim: int = 128,
        heads: int = 4,
        kv_heads: int = 2,
        ffn_hidden: int = 384,
        layers: int = 4,
    ):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList([_RefDiffV2Block(dim, heads, kv_heads, ffn_hidden) for _ in range(layers)])
        self.final_norm = nn.RMSNorm(dim, eps=1e-6)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(ids)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.final_norm(x))


def _copy_diff_v2_block_weights(
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]],
    ref_blk: _RefDiffV2Block,
    hndl_model: nn.Module,
    prefix: str,
) -> None:
    for name in ("attn_norm", "q_proj", "k_proj", "v_proj", "lam_proj", "o_proj", "ffn_norm"):
        _bind_param(
            pairs,
            getattr(ref_blk, name).weight,
            hndl_model[f"{prefix}{name}"].weight,
            f"{prefix}{name}.weight",
        )
    _copy_swiglu(pairs, ref_blk.ffn, hndl_model[f"{prefix}ffn"], f"{prefix}ffn")


@pytest.mark.parametrize("device", DEVICES)
def test_diff_v2_recipe_forward_backward_streaming_and_export(device: str) -> None:
    """Full shipped diff_v2_tiny.hndl parity (CPU+CUDA): fwd, all-param bwd, streaming,
    single-SDPA KV cache, zero V1 SubLN, prepare, prepare_for_export, standalone codegen."""
    source = (NETWORKS_DIR / "diff_v2_tiny.hndl").read_text(encoding="utf-8")
    seq_len = 10
    plan = resolve(source, input_shape=("B", seq_len), output_shape=("B", seq_len, 256), input_dtype="int64")
    hndl_model = build(plan, device=device, initialization_seed=301)

    # Structural invariants distinguishing Diff V2 from Diff V1:
    # - Exactly 1 fused SDPA per layer (4 total) with 2*H=8 Q heads sharing H_kv=2 KV heads
    # - Zero post-SDPA SubLN per-head RMSNorms (only 2 pre-norms/layer + 1 final_norm = 9)
    # - Zero learned_scale nodes (no static scalar lambda or (1 - lambda_init) rescaling)
    sdpa_nodes = [n for n in plan.nodes if n.op == "sdpa@1"]
    rms_nodes = [n for n in plan.nodes if n.op == "rms_norm@1"]
    assert len(sdpa_nodes) == 4
    assert all(hndl_model[n.id].heads == 8 and hndl_model[n.id].kv_heads == 2 for n in sdpa_nodes)
    assert len(rms_nodes) == 9
    assert not any(n.op == "learned_scale@1" for n in plan.nodes)

    ref = _RefDiffV2Model().to(device)
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]] = []
    _bind_param(pairs, ref.tok_emb.weight, hndl_model["tok_emb"].weight, "tok_emb.weight")
    for idx in range(4):
        _copy_diff_v2_block_weights(pairs, ref.blocks[idx], hndl_model, f"block_{idx}_")
    _bind_param(pairs, ref.final_norm.weight, hndl_model["final_norm"].weight, "final_norm.weight")
    _bind_param(pairs, ref.lm_head.weight, hndl_model["lm_head"].weight, "lm_head.weight")
    assert len(pairs) == len(list(ref.parameters())) == len(list(hndl_model.parameters()))

    torch.manual_seed(302)
    ids = torch.randint(0, 256, (2, seq_len), device=device, dtype=torch.int64)
    y_hndl = hndl_model(ids)
    y_ref = ref(ids)
    torch.testing.assert_close(y_hndl, y_ref, atol=1e-5, rtol=1e-4)

    grad_out = torch.randn_like(y_hndl)
    y_hndl.backward(grad_out)
    y_ref.backward(grad_out)
    _assert_all_grads_close(pairs, atol=1e-5, rtol=1e-4, arch="Diff V2")

    # Strict causality on discrete tokens.
    hndl_model.eval()
    with torch.no_grad():
        base = hndl_model(ids)
        perturbed = ids.clone()
        perturbed[:, 5:] = (perturbed[:, 5:] + 53) % 256
        torch.testing.assert_close(hndl_model(perturbed)[:, :5], base[:, :5], atol=1e-6, rtol=1e-6)

    # Verify KV cache matches vanilla 2-KV-head GQA byte-for-byte (4 * 2 * B * 2 * T * 32 * 4).
    expected_kv_bytes = 4 * 2 * 2 * 2 * seq_len * 32 * 4
    assert plan.profile(batch_size=2, cache_capacity=seq_len).kv_cache_bytes == expected_kv_bytes

    _assert_execution_modes_parity(
        plan,
        hndl_model,
        ids,
        device,
        chunk_schedules=((1,) * seq_len, (4, 1, 2, 3)),
    )


@pytest.mark.parametrize("device", DEVICES)
def test_diff_v2_continuous_input_grad_lambda_cancellation_and_zero_leakage(device: str) -> None:
    """Verify exact continuous input gradient dL/dx, token-dependent head-wise lambda
    cancellation (O_1 - lambda * O_2 -> 0 when Q_1 == Q_2 and lambda -> 1), GQA limit
    (lambda -> 0), token specificity, and exact zero-leakage Jacobian."""
    block_src = """
    D = 64
    HEADS = 4
    Q_HEADS = 2 * HEADS
    KV_HEADS = 2
    HEAD_DIM = D // HEADS
    Q_DIM = Q_HEADS * HEAD_DIM
    KV_DIM = KV_HEADS * HEAD_DIM
    FFN = 192

    h = rms_norm(x, name="attn_norm")
    q = rope(linear(h, Q_DIM, bias=False, name="q_proj"), heads=Q_HEADS, name="rope_q")
    k = rope(linear(h, KV_DIM, bias=False, name="k_proj"), heads=KV_HEADS, name="rope_k")
    v = linear(h, KV_DIM, bias=False, name="v_proj")
    attn = sdpa(q, k, v, Q_HEADS, kv_heads=KV_HEADS, causal=True, name="attn")

    lam = sigmoid(linear(h, HEADS, bias=False, name="lam_proj"))
    l0, l1, l2, l3 = chunk(lam, HEADS, dim=2)
    a0_1, a0_2, a1_1, a1_2, a2_1, a2_2, a3_1, a3_2 = chunk(attn, Q_HEADS, dim=2)
    d0 = sub(a0_1, broadcast_mul(l0, a0_2))
    d1 = sub(a1_1, broadcast_mul(l1, a1_2))
    d2 = sub(a2_1, broadcast_mul(l2, a2_2))
    d3 = sub(a3_1, broadcast_mul(l3, a3_2))
    o = linear(concat(d0, d1, d2, d3, axis=2), D, bias=False, name="o_proj")

    x1 = add(x, o)
    add(x1, swiglu(rms_norm(x1, name="ffn_norm"), FFN, bias=False, name="ffn"))
    """
    b, t, d = 2, 8, 64
    plan = resolve(block_src, input_shape=("B", t, d), output_shape=("B", t, d))
    hndl_model = build(plan, device=device, initialization_seed=309)
    ref = _RefDiffV2Block(dim=d, heads=4, kv_heads=2, ffn_hidden=192).to(device)
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]] = []
    _copy_diff_v2_block_weights(pairs, ref, hndl_model, prefix="")
    assert len(pairs) == len(list(ref.parameters())) == len(list(hndl_model.parameters()))

    torch.manual_seed(310)
    x_base = torch.randn(b, t, d, device=device)
    x_hndl = x_base.clone().requires_grad_()
    x_ref = x_base.clone().requires_grad_()
    grad_out = torch.randn(b, t, d, device=device)

    y_hndl = hndl_model(x_hndl)
    y_ref = ref(x_ref)
    torch.testing.assert_close(y_hndl, y_ref, atol=1e-5, rtol=1e-4)

    y_hndl.backward(grad_out)
    y_ref.backward(grad_out)
    torch.testing.assert_close(x_hndl.grad, x_ref.grad, atol=1e-5, rtol=1e-4)
    _assert_all_grads_close(pairs, atol=1e-5, rtol=1e-4, arch="Diff V2 block")

    # Exact zero-leakage causal Jacobian: d y_{<4} / d x_{>=4} == 0.
    x_jac = x_base.clone().requires_grad_()
    hndl_model(x_jac)[:, :4, :].sum().backward()
    assert x_jac.grad[:, 4:, :].abs().max().item() == 0.0

    # Token-dependent head-wise lambda invariants on standalone Diff V2 attention sublayer.
    attn_only_src = """
    D = 64
    HEADS = 4
    Q_HEADS = 2 * HEADS
    KV_HEADS = 2
    HEAD_DIM = D // HEADS
    Q_DIM = Q_HEADS * HEAD_DIM
    KV_DIM = KV_HEADS * HEAD_DIM

    q = rope(linear(x, Q_DIM, bias=False, name="q_proj"), heads=Q_HEADS)
    k = rope(linear(x, KV_DIM, bias=False, name="k_proj"), heads=KV_HEADS)
    v = linear(x, KV_DIM, bias=False, name="v_proj")
    attn = sdpa(q, k, v, Q_HEADS, kv_heads=KV_HEADS, causal=True, name="attn")

    lam = sigmoid(linear(x, HEADS, bias=False, name="lam_proj"))
    l0, l1, l2, l3 = chunk(lam, HEADS, dim=2)
    a0_1, a0_2, a1_1, a1_2, a2_1, a2_2, a3_1, a3_2 = chunk(attn, Q_HEADS, dim=2)
    d0 = sub(a0_1, broadcast_mul(l0, a0_2))
    d1 = sub(a1_1, broadcast_mul(l1, a1_2))
    d2 = sub(a2_1, broadcast_mul(l2, a2_2))
    d3 = sub(a3_1, broadcast_mul(l3, a3_2))
    linear(concat(d0, d1, d2, d3, axis=2), D, bias=False, name="o_proj")
    """
    attn_plan = resolve(attn_only_src, input_shape=("B", t, d), output_shape=("B", t, d))
    attn_model = build(attn_plan, device=device, initialization_seed=311).eval()

    with torch.no_grad():
        # Token specificity: distinct tokens yield distinct per-head lambdas in (0, 1).
        lam_vals = torch.sigmoid(attn_model["lam_proj"](x_base))
        assert (lam_vals > 0.0).all() and (lam_vals < 1.0).all()
        assert (lam_vals[:, 0, :] - lam_vals[:, 1, :]).abs().max().item() > 1e-3

        # Duplicate each pair's query projection (W_{Q, 2i+1} = W_{Q, 2i}) so O_{i,1} == O_{i,2}
        # identically (proving adjacent query pairs share the exact same GQA KV head!).
        w_q = attn_model["q_proj"].weight.view(8, 16, d)
        w_q[1::2].copy_(w_q[0::2])

        # With positive probe vector x_pos where W_lambda @ x_pos >> 0, sigmoid(lam) -> 1 => O_1 - 1*O_2 == 0.
        x_probe = torch.ones(1, t, d, device=device)
        attn_model["lam_proj"].weight.fill_(1.0)  # W_lambda @ x_probe = +64 => sigmoid(64) = 1.0
        out_cancel = attn_model(x_probe)
        torch.testing.assert_close(out_cancel, torch.zeros_like(out_cancel), atol=1e-6, rtol=1e-6)

        # With W_lambda @ x_probe << 0, sigmoid(lam) -> 0 => reduces identically to standard GQA on even Q heads.
        attn_model["lam_proj"].weight.fill_(-1.0)  # sigmoid(-64) = 0.0
        out_gqa_limit = attn_model(x_probe)
        q_even = _apply_rope_ref(
            F.linear(x_probe, w_q[0::2].reshape(d, d)).view(1, t, 4, 16).transpose(1, 2)
        )
        k_ref = _apply_rope_ref(attn_model["k_proj"](x_probe).view(1, t, 2, 16).transpose(1, 2))
        v_ref = attn_model["v_proj"](x_probe).view(1, t, 2, 16).transpose(1, 2)
        y_gqa = _causal_sdpa_ref(q_even, k_ref, v_ref).transpose(1, 2).reshape(1, t, d)
        expected_gqa = attn_model["o_proj"](y_gqa)
        torch.testing.assert_close(out_gqa_limit, expected_gqa, atol=1e-5, rtol=1e-4)
