"""Canonical training performance & parity benchmark suite.

Opt-in ``@pytest.mark.benchmark`` suite comparing full **training steps**
(forward + backward + exact output & gradient parity on untrained random weights!)
across 5 execution paths:
  1. ``hndl_eager``      — baseline HNDL ``GraphModule`` (``reference`` kernels)
  2. ``hndl_compile``    — prepared HNDL (``auto`` kernels + ``prepare`` + ``torch.compile``)
  3. ``hndl_stacked``    — unified stacked HNDL (``model.prepare(optimize=True, backend="compile", compile_mode="reduce-overhead", kernels="auto", verify="epoch")``)
  4. ``pytorch_eager``   — weight-matched handwritten PyTorch ``nn.Module`` (eager)
  5. ``pytorch_compile`` — weight-matched handwritten PyTorch ``nn.Module`` (``torch.compile``)

Canonical workloads (all bfloat16 on CUDA):
  1. 12-Layer LLaMA (``B=4, T=256, D=768, GQA 12:4, RoPE, SwiGLU 2048, bf16``)
  2. Scaled Mamba-3 (``B=4, T=256, D=512, 4L, d_state=32, heads=8, mimo_rank=2, bf16``)
  3. Scaled Qwen3-Next Hybrid (``B=4, T=256, D=512, 3x GDN + 1x Gated GQA partial RoPE + MoE E=8 k=2, bf16``)
  4. Scaled DiT (``B=4, T=256 [32x32 p=2], D=768, 6L, AdaLN-Zero + QK-Norm Attention + SwiGLU, bf16``)
  5. Scaled DeepSeek MoE (``B=4, T=256, D=512, 4L, E=16, top_k=2, SwiGLU + shared SwiGLU, bf16``)

Outputs both a readable table and structured JSON lines prefixed with
``HNDL_TRAIN_PERF `` reporting latency (us), peak VRAM (MiB), max output diff,
and max gradient diff.
"""

from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hndl import resolve
from hndl.kernels import configure_kernels
from hndl.torch import build
from tests.benchmark._timing import measure

pytestmark = pytest.mark.benchmark

_RESULTS_ACCUMULATOR: list[dict[str, Any]] = []


# ---------------------------------------------------------------------------
# Shared handwritten PyTorch building blocks (weight-matched to HNDL ops)
# ---------------------------------------------------------------------------

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _rope_tables(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype, theta: float = 10000.0):
    exp = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim
    inv_freq = float(theta) ** (-exp)
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)
    cos = torch.cos(angles).to(dtype)
    sin = torch.sin(angles).to(dtype)
    cos = torch.cat((cos, cos), dim=-1)[None, None, :, :]
    sin = torch.cat((sin, sin), dim=-1)[None, None, :, :]
    return cos, sin


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, zero_centered: bool = False):
        super().__init__()
        self.eps = eps
        self.zero_centered = zero_centered
        self.weight = nn.Parameter(torch.zeros(dim) if zero_centered else torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = (1.0 + self.weight) if self.zero_centered else self.weight
        return F.rms_norm(x, (x.shape[-1],), w, self.eps)


class _SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int, bias: bool = False):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=bias)
        self.up = nn.Linear(dim, hidden, bias=bias)
        self.down = nn.Linear(hidden, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class _GQAAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        kv_heads: int | None = None,
        *,
        causal: bool = True,
        rope: bool = True,
        qk_norm: bool = False,
        bias: bool = False,
    ):
        super().__init__()
        self.heads = heads
        self.kv_heads = heads if kv_heads is None else kv_heads
        self.head_dim = dim // heads
        self.causal = causal
        self.rope = rope
        self.qk_norm = qk_norm
        self.q_proj = nn.Linear(dim, heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(dim, self.kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(dim, self.kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(heads * self.head_dim, dim, bias=bias)
        if qk_norm:
            self.q_norm = _RMSNorm(self.head_dim, eps=1e-6)
            self.k_norm = _RMSNorm(self.head_dim, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if self.rope:
            cos, sin = _rope_tables(t, self.head_dim, x.device, q.dtype)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=self.causal, enable_gqa=(self.kv_heads != self.heads)
        )
        return self.o_proj(out.transpose(1, 2).reshape(b, t, self.heads * self.head_dim))


class _SparseSwiGLUMoE(nn.Module):
    """Idiomatic PyTorch 2.15 grouped-GEMM SwiGLU MoE (0 graph breaks under compile)."""

    def __init__(self, dim: int, hidden: int, experts: int, top_k: int = 2, scoring: str = "softmax"):
        super().__init__()
        self.dim = dim
        self.hidden = hidden
        self.num_experts = experts
        self.top_k = top_k
        self.scoring = scoring
        self.router = nn.Linear(dim, experts, bias=False)
        self.experts = nn.ModuleList([_SwiGLU(dim, hidden, bias=False) for _ in range(experts)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        flat = x.reshape(-1, d)
        logits = self.router(flat)
        top_vals, indices = torch.topk(logits, self.top_k, dim=-1)
        if self.scoring == "sigmoid":
            scores = torch.sigmoid(top_vals)
            weights = scores / scores.sum(dim=-1, keepdim=True).clamp(min=1e-4)
        else:
            weights = torch.softmax(top_vals, dim=-1)

        expert_ids, order = torch.sort(indices.reshape(-1))
        token_ids = torch.div(order, self.top_k, rounding_mode="floor")
        routed_x = flat[token_ids]
        route_w = weights.reshape(-1, 1)[order].to(routed_x.dtype)

        gate_w = torch.stack([e.gate.weight for e in self.experts])
        up_w = torch.stack([e.up.weight for e in self.experts])
        down_w = torch.stack([e.down.weight for e in self.experts])

        if hasattr(torch, "_grouped_mm") and flat.device.type == "cuda" and flat.dtype == torch.bfloat16:
            exp_range = torch.arange(self.num_experts, device=expert_ids.device)
            offsets = torch.searchsorted(expert_ids, exp_range, right=True, out_int32=True)
            gate = torch._grouped_mm(routed_x, gate_w.transpose(1, 2), offsets)
            up = torch._grouped_mm(routed_x, up_w.transpose(1, 2), offsets)
            hidden = F.silu(gate) * up
            expert_out = torch._grouped_mm(hidden, down_w.transpose(1, 2), offsets) * route_w
            out = flat.new_zeros(flat.shape)
            out.index_add_(0, token_ids, expert_out)
            return out.reshape(b, t, d)

        # Fallback path for non-bf16 / CPU
        out = flat.new_zeros(flat.shape)
        for e_idx, expert in enumerate(self.experts):
            mask = indices == e_idx
            tok, k_slot = torch.where(mask)
            if tok.numel() == 0:
                continue
            y = expert(flat[tok]) * weights[tok, k_slot].unsqueeze(-1).to(flat.dtype)
            out.index_add_(0, tok, y)
        return out.reshape(b, t, d)


# ---------------------------------------------------------------------------
# Workload 1: 12-Layer LLaMA (B=4, T=256, D=768, bf16)
# ---------------------------------------------------------------------------

class _HandwrittenLLaMA(nn.Module):
    def __init__(self, vocab: int, dim: int, layers: int, heads: int, kv_heads: int, swiglu: int):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "attn_norm": _RMSNorm(dim),
                "attn": _GQAAttention(dim, heads, kv_heads, causal=True, rope=True, bias=False),
                "ffn_norm": _RMSNorm(dim),
                "ffn": _SwiGLU(dim, swiglu, bias=False),
            })
            for _ in range(layers)
        ])
        self.final_norm = _RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(x)
        for blk in self.layers:
            h = h + blk["attn"](blk["attn_norm"](h))
            h = h + blk["ffn"](blk["ffn_norm"](h))
        return self.lm_head(self.final_norm(h))


def _build_llama_12l(device: torch.device):
    b, t, d, vocab, layers, heads, kv_heads, ffn = 4, 256, 768, 1024, 12, 12, 4, 2048
    source = f"""
    h = embedding({vocab}, {d}, name="tok_emb")
    for _ in range({layers}):
        a = attention(rms_norm(h, name="attn_norm"), {heads}, kv_heads={kv_heads}, causal=True, rope=True, bias=False, name="attn")
        h = add(h, a, name="attn_res")
        f = swiglu(rms_norm(h, name="ffn_norm"), {ffn}, bias=False, name="ffn")
        h = add(h, f, name="ffn_res")
    rms_norm(h, name="final_norm")
    linear({vocab}, bias=False, name="lm_head")
    """
    plan = resolve(
        source,
        input_shape=("B", t),
        input_dtype="int64",
        output_shape=("B", t, vocab),
        dtype="bfloat16",
    )
    hndl_model = build(plan, device=device, initialization_seed=11)
    pt_model = _HandwrittenLLaMA(vocab, d, layers, heads, kv_heads, ffn).to(device=device, dtype=torch.bfloat16)

    param_pairs: list[tuple[str, nn.Parameter, nn.Parameter]] = []
    with torch.no_grad():
        def _bind(label: str, src: nn.Module, dst: nn.Module):
            for (n1, p1), (n2, p2) in zip(src.named_parameters(), dst.named_parameters()):
                assert n1 == n2 and p1.shape == p2.shape, f"mismatch {label}: {n1} vs {n2}"
                p2.copy_(p1)
                param_pairs.append((f"{label}.{n1}", p1, p2))

        _bind("tok_emb", hndl_model.nodes["n_tok_emb"], pt_model.tok_emb)
        for i in range(layers):
            _bind(f"L{i}.attn_norm", hndl_model.nodes[f"n_attn_norm{i}"], pt_model.layers[i]["attn_norm"])
            _bind(f"L{i}.attn", hndl_model.nodes[f"n_attn{i}"], pt_model.layers[i]["attn"])
            _bind(f"L{i}.ffn_norm", hndl_model.nodes[f"n_ffn_norm{i}"], pt_model.layers[i]["ffn_norm"])
            _bind(f"L{i}.ffn", hndl_model.nodes[f"n_ffn{i}"], pt_model.layers[i]["ffn"])
        _bind("final_norm", hndl_model.nodes["n_final_norm"], pt_model.final_norm)
        _bind("lm_head", hndl_model.nodes["n_lm_head"], pt_model.lm_head)

    gen = torch.Generator(device=device).manual_seed(101)
    tokens = torch.randint(0, vocab, (b, t), device=device, generator=gen, dtype=torch.int64)
    return {
        "name": "llama_12l",
        "config": {"B": b, "T": t, "D": d, "layers": layers, "heads": heads, "kv_heads": kv_heads, "ffn": ffn, "dtype": "bfloat16"},
        "hndl": hndl_model,
        "pytorch": pt_model,
        "inputs": (tokens,),
        "param_pairs": param_pairs,
        "eager_out_tol": 1e-2,
        "eager_grad_tol": 1e-2,
        "compile_out_tol": 6.5e-2,
        "compile_mean_out_tol": 1e-2,
        "compile_grad_tol": 6.5e-2,
    }


# ---------------------------------------------------------------------------
# Workload 2: Scaled Mamba-3 (B=4, T=256, D=512, bf16)
# ---------------------------------------------------------------------------

def _apply_rotary_2x2(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    b, t, h, d_state, r = x.shape
    pairs = x.view(b, t, h, d_state // 2, 2, r)
    e, o = pairs[..., 0, :], pairs[..., 1, :]
    c, s = cos.unsqueeze(-1), sin.unsqueeze(-1)
    return torch.stack((e * c + o * s, -e * s + o * c), dim=-2).reshape(b, t, h, d_state, r)


class _HandwrittenMamba3Layer(nn.Module):
    def __init__(self, d_model: int, d_state: int, expand: int, heads: int, mimo_rank: int, chunk_size: int):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.heads = heads
        self.mimo_rank = mimo_rank
        self.chunk_size = chunk_size
        self.inner_dim = expand * d_model
        self.head_dim = self.inner_dim // heads
        x_dim = self.inner_dim * mimo_rank
        bc_dim = heads * d_state * mimo_rank
        theta_dim = heads * (d_state // 2)
        self.in_proj = nn.Linear(d_model, self.inner_dim + x_dim + 2 * bc_dim + 2 * heads + theta_dim, bias=False)
        self.A_log = nn.Parameter(torch.empty(heads))
        self.dt_bias = nn.Parameter(torch.zeros(heads))
        self.lambda_bias = nn.Parameter(torch.zeros(heads))
        self.theta_bias = nn.Parameter(torch.zeros(heads, d_state // 2))
        self.D = nn.Parameter(torch.ones(heads))
        self.mimo_out = nn.Parameter(torch.full((heads, self.head_dim, mimo_rank), 1.0 / mimo_rank))
        self.norm = nn.RMSNorm(self.inner_dim, eps=1e-5)
        self.out_proj = nn.Linear(self.inner_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        h, p, n, r, c_sz = self.heads, self.head_dim, self.d_state, self.mimo_rank, self.chunk_size
        inner = self.inner_dim
        x_dim = inner * r
        bc_dim = h * n * r
        proj = self.in_proj(x)
        off = 0
        z = proj[..., off : off + inner]
        off += inner
        x_h = proj[..., off : off + x_dim].view(b, t, h, p, r).float()
        off += x_dim
        b_h = proj[..., off : off + bc_dim].view(b, t, h, n, r).float()
        off += bc_dim
        c_h = proj[..., off : off + bc_dim].view(b, t, h, n, r).float()
        off += bc_dim
        dt_raw = proj[..., off : off + h].float()
        off += h
        lam_raw = proj[..., off : off + h].float()
        off += h
        theta_raw = proj[..., off : off + h * (n // 2)].view(b, t, h, n // 2).float()

        dt = F.softplus(dt_raw + self.dt_bias.float())
        log_a = dt * (-torch.exp(self.A_log.float()))
        lam = torch.sigmoid(lam_raw + self.lambda_bias.float())
        b_prev_scale = (1.0 - lam) * dt
        gamma = lam * dt

        dphi = dt.unsqueeze(-1) * (theta_raw + self.theta_bias.float())
        phi = torch.cumsum(dphi, dim=1)
        cos_phi, sin_phi = torch.cos(phi), torch.sin(phi)
        b_rot = _apply_rotary_2x2(b_h, cos_phi, sin_phi)
        c_rot = _apply_rotary_2x2(c_h, cos_phi, sin_phi)

        b_prev_next = torch.cat((b_prev_scale[:, 1:], torch.zeros(b, 1, h, device=x.device, dtype=torch.float32)), dim=1)
        w_off = gamma + b_prev_next

        n_full = t // c_sz
        cr = c_sz * r
        x_c = x_h.view(b, n_full, c_sz, h, p, r)
        b_c = b_rot.view(b, n_full, c_sz, h, n, r).permute(0, 3, 1, 2, 4, 5)
        c_c = c_rot.view(b, n_full, c_sz, h, n, r).permute(0, 3, 1, 2, 4, 5)
        x_flat = x_c.permute(0, 3, 1, 2, 5, 4).reshape(b, h, n_full, cr, p)
        b_flat = b_c.permute(0, 1, 2, 3, 5, 4).reshape(b, h, n_full, cr, n)
        c_flat = c_c.permute(0, 1, 2, 3, 5, 4).reshape(b, h, n_full, cr, n)

        log_a_c = log_a.view(b, n_full, c_sz, h).permute(0, 3, 1, 2)
        gamma_c = gamma.view(b, n_full, c_sz, h).permute(0, 3, 1, 2)
        w_off_c = w_off.view(b, n_full, c_sz, h).permute(0, 3, 1, 2)
        cs_log_a = torch.cumsum(log_a_c, dim=-1)
        decay = torch.exp(cs_log_a)

        strict_mask = torch.tril(torch.ones(c_sz, c_sz, device=x.device, dtype=torch.bool), diagonal=-1)
        eye_mask = torch.eye(c_sz, device=x.device, dtype=torch.bool)
        log_diff = (cs_log_a.unsqueeze(-1) - cs_log_a.unsqueeze(-2)).clamp(max=0.0)
        m_trap = torch.exp(log_diff) * strict_mask * w_off_c.unsqueeze(-2) + gamma_c.unsqueeze(-2) * eye_mask
        gram = torch.matmul(c_flat, b_flat.transpose(-1, -2)).view(b, h, n_full, c_sz, r, c_sz, r)
        y_intra = torch.matmul((gram * m_trap.unsqueeze(-2).unsqueeze(-1)).reshape(b, h, n_full, cr, cr), x_flat)

        last_log_a = cs_log_a[..., -1:]
        lam_j = torch.exp((last_log_a - cs_log_a).clamp(max=0.0)) * w_off_c
        b_state = (b_c * lam_j.unsqueeze(-1).unsqueeze(-1)).permute(0, 1, 2, 3, 5, 4).reshape(b, h, n_full, cr, n)
        s_chunks = torch.matmul(x_flat.transpose(-1, -2), b_state)
        chunk_decay = last_log_a.squeeze(-1)

        c_scaled = (c_c * decay.unsqueeze(-1).unsqueeze(-1)).permute(0, 1, 2, 3, 5, 4).reshape(b, h, n_full, cr, n)
        h_zero = torch.zeros(b, h, 1, p, n, device=x.device, dtype=torch.float32)
        states_in = torch.cat((h_zero, s_chunks), dim=2)
        zeros = torch.zeros(b, h, 1, device=x.device, dtype=torch.float32)
        cum_d = torch.cumsum(torch.cat((zeros, chunk_decay), dim=-1), dim=-1)
        w_inter = torch.exp((cum_d.unsqueeze(-1) - cum_d.unsqueeze(-2)).clamp(max=0.0)) * torch.tril(
            torch.ones(n_full + 1, n_full + 1, device=x.device, dtype=torch.bool)
        )
        h_all = torch.matmul(w_inter, states_in.reshape(b, h, n_full + 1, p * n)).view(b, h, n_full + 1, p, n)
        y_inter = torch.matmul(c_scaled, h_all[:, :, :-1].transpose(-1, -2))

        y_r = (y_intra + y_inter).view(b, h, n_full, c_sz, r, p).permute(0, 2, 3, 1, 5, 4)
        y_r = y_r + x_c * self.D.float()[None, None, None, :, None, None]
        y = (y_r * self.mimo_out.float()[None, None, None]).sum(dim=-1).reshape(b, t, inner).to(x.dtype)
        return self.out_proj(self.norm(y) * F.silu(z))


class _HandwrittenMamba3Model(nn.Module):
    def __init__(self, vocab: int, d_model: int, layers: int, d_state: int, expand: int, heads: int,
                 mimo_rank: int, chunk_size: int, ffn: int):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "ssm_norm": _RMSNorm(d_model),
                "ssm": _HandwrittenMamba3Layer(d_model, d_state, expand, heads, mimo_rank, chunk_size),
                "ffn_norm": _RMSNorm(d_model),
                "ffn": _SwiGLU(d_model, ffn, bias=False),
            })
            for _ in range(layers)
        ])
        self.final_norm = _RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(x)
        for blk in self.layers:
            h = h + blk["ssm"](blk["ssm_norm"](h))
            h = h + blk["ffn"](blk["ffn_norm"](h))
        return self.lm_head(self.final_norm(h))


def _build_mamba3_scaled(device: torch.device):
    b, t, d, vocab, layers = 4, 256, 512, 1024, 4
    d_state, expand, heads, mimo_rank, chunk_size, ffn = 32, 2, 8, 2, 32, 1344
    source = f"""
    h = embedding({vocab}, {d}, name="tok_emb")
    for _ in range({layers}):
        h = add(h, mamba3(rms_norm(h, name="ssm_norm"), d_state={d_state}, expand={expand}, heads={heads}, mimo_rank={mimo_rank}, rotary_state=True, chunk_size={chunk_size}, name="ssm"))
        h = add(h, swiglu(rms_norm(h, name="ffn_norm"), {ffn}, bias=False, name="ffn"))
    rms_norm(h, name="final_norm")
    linear({vocab}, bias=False, name="lm_head")
    """
    plan = resolve(
        source,
        input_shape=("B", t),
        input_dtype="int64",
        output_shape=("B", t, vocab),
        dtype="bfloat16",
    )
    hndl_model = build(plan, device=device, initialization_seed=12)
    pt_model = _HandwrittenMamba3Model(
        vocab, d, layers, d_state, expand, heads, mimo_rank, chunk_size, ffn
    ).to(device=device, dtype=torch.bfloat16)

    param_pairs: list[tuple[str, nn.Parameter, nn.Parameter]] = []
    with torch.no_grad():
        def _bind(label: str, src: nn.Module, dst: nn.Module):
            src_map = dict(src.named_parameters())
            dst_map = dict(dst.named_parameters())
            assert set(src_map) == set(dst_map), f"{label}: {set(src_map) ^ set(dst_map)}"
            for pname in src_map:
                dst_map[pname].copy_(src_map[pname])
                param_pairs.append((f"{label}.{pname}", src_map[pname], dst_map[pname]))

        _bind("tok_emb", hndl_model.nodes["n_tok_emb"], pt_model.tok_emb)
        for i in range(layers):
            _bind(f"L{i}.ssm_norm", hndl_model.nodes[f"n_ssm_norm{i}"], pt_model.layers[i]["ssm_norm"])
            _bind(f"L{i}.ssm", hndl_model.nodes[f"n_ssm{i}"], pt_model.layers[i]["ssm"])
            _bind(f"L{i}.ffn_norm", hndl_model.nodes[f"n_ffn_norm{i}"], pt_model.layers[i]["ffn_norm"])
            _bind(f"L{i}.ffn", hndl_model.nodes[f"n_ffn{i}"], pt_model.layers[i]["ffn"])
        _bind("final_norm", hndl_model.nodes["n_final_norm"], pt_model.final_norm)
        _bind("lm_head", hndl_model.nodes["n_lm_head"], pt_model.lm_head)

    gen = torch.Generator(device=device).manual_seed(102)
    tokens = torch.randint(0, vocab, (b, t), device=device, generator=gen, dtype=torch.int64)
    return {
        "name": "mamba3_scaled",
        "config": {"B": b, "T": t, "D": d, "layers": layers, "d_state": d_state, "heads": heads, "mimo_rank": mimo_rank, "dtype": "bfloat16"},
        "hndl": hndl_model,
        "pytorch": pt_model,
        "inputs": (tokens,),
        "param_pairs": param_pairs,
        "eager_out_tol": 1e-2,
        "eager_grad_tol": 1e-2,
        "compile_out_tol": 6.5e-2,
        "compile_mean_out_tol": 1e-2,
        "compile_grad_tol": 8e-2,
    }


# ---------------------------------------------------------------------------
# Workload 3: Scaled Qwen3-Next Hybrid (GDN + MoE + partial RoPE)
# ---------------------------------------------------------------------------

class _HandwrittenGDN(nn.Module):
    def __init__(self, dim: int, heads: int, v_heads: int, head_dim: int, conv_size: int = 4, chunk_size: int = 32):
        super().__init__()
        self.heads = heads
        self.v_heads = v_heads
        self.head_dim = head_dim
        self.conv_size = conv_size
        self.chunk_size = chunk_size
        self.eps = 1e-6
        qk_dim = heads * head_dim
        v_dim = v_heads * head_dim
        gate_rank = max(head_dim, max(1, dim // 16))
        self.q_proj = nn.Linear(dim, qk_dim, bias=False)
        self.k_proj = nn.Linear(dim, qk_dim, bias=False)
        self.v_proj = nn.Linear(dim, v_dim, bias=False)
        self.conv_q = nn.Conv1d(qk_dim, qk_dim, kernel_size=conv_size, groups=qk_dim, bias=True)
        self.conv_k = nn.Conv1d(qk_dim, qk_dim, kernel_size=conv_size, groups=qk_dim, bias=True)
        self.conv_v = nn.Conv1d(v_dim, v_dim, kernel_size=conv_size, groups=v_dim, bias=True)
        self.b_proj = nn.Linear(dim, v_heads, bias=False)
        self.alpha_proj = nn.Linear(dim, v_heads, bias=False)
        self.A_log = nn.Parameter(torch.empty(v_heads))
        self.dt_bias = nn.Parameter(torch.ones(v_heads))
        self.gate_down = nn.Linear(dim, gate_rank, bias=False)
        self.gate_up = nn.Linear(gate_rank, v_dim, bias=False)
        self.rms_norm_weight = nn.Parameter(torch.ones(v_heads, head_dim))
        self.o_proj = nn.Linear(v_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        pad = (self.conv_size - 1, 0)
        q = F.silu(self.conv_q(F.pad(self.q_proj(x).transpose(1, 2), pad)).transpose(1, 2))
        k = F.silu(self.conv_k(F.pad(self.k_proj(x).transpose(1, 2), pad)).transpose(1, 2))
        v = F.silu(self.conv_v(F.pad(self.v_proj(x).transpose(1, 2), pad)).transpose(1, 2))

        q = F.normalize(q.view(b, t, self.heads, self.head_dim).permute(0, 2, 1, 3), p=2.0, dim=-1, eps=self.eps)
        k = F.normalize(k.view(b, t, self.heads, self.head_dim).permute(0, 2, 1, 3), p=2.0, dim=-1, eps=self.eps)
        v = v.view(b, t, self.v_heads, self.head_dim).permute(0, 2, 1, 3)
        rep = self.v_heads // self.heads
        if rep > 1:
            q = q.repeat_interleave(rep, dim=1)
            k = k.repeat_interleave(rep, dim=1)

        beta = torch.sigmoid(self.b_proj(x)).permute(0, 2, 1).float()
        a_logits = self.alpha_proj(x).permute(0, 2, 1).unsqueeze(-1).float() + self.dt_bias.float().view(1, self.v_heads, 1, 1)
        log_alpha = -torch.exp(self.A_log.float()).view(1, self.v_heads, 1, 1) * F.softplus(a_logits)
        g = F.silu(self.gate_up(F.silu(self.gate_down(x)))).view(b, t, self.v_heads, self.head_dim).float()

        qf, kf, vf = q.float(), k.float(), v.float()
        c_sz = self.chunk_size
        n_full = t // c_sz
        q_c = qf.view(b, self.v_heads, n_full, c_sz, self.head_dim)
        k_c = kf.view(b, self.v_heads, n_full, c_sz, self.head_dim)
        v_c = vf.view(b, self.v_heads, n_full, c_sz, self.head_dim)
        b_c = beta.view(b, self.v_heads, n_full, c_sz)
        la_c = log_alpha.view(b, self.v_heads, n_full, c_sz, 1)

        cum = torch.cumsum(la_c, dim=3)
        lam_init = torch.exp(cum)
        diff = (cum - cum.transpose(-2, -1)).clamp(max=0.0)
        decay = torch.exp(diff) * b_c.unsqueeze(-2)
        A = torch.tril(torch.matmul(k_c, k_c.transpose(-2, -1)) * decay, diagonal=-1)
        B_mat = torch.tril(torch.matmul(q_c, k_c.transpose(-2, -1)) * decay, diagonal=0)
        vk_solve = torch.linalg.solve_triangular(
            A, torch.cat((v_c, lam_init * k_c), dim=-1), upper=False, unitriangular=True
        )
        e_intra, k_solve = vk_solve.chunk(2, dim=-1)
        lam_end = torch.exp(cum[:, :, :, -1])
        lam_to_end = torch.exp((cum[:, :, :, -1:] - cum).clamp(max=0.0))
        W = b_c.unsqueeze(-1) * (lam_to_end * k_c)
        q_dec = q_c * lam_init

        S = torch.zeros(b, self.v_heads, self.head_dim, self.head_dim, device=x.device, dtype=torch.float32)
        e_list, s_list = [], []
        for idx in range(n_full):
            s_list.append(S)
            e_c = e_intra[:, :, idx] - torch.matmul(k_solve[:, :, idx], S)
            e_list.append(e_c)
            S = lam_end[:, :, idx].unsqueeze(-1) * S + torch.matmul(W[:, :, idx].transpose(-2, -1), e_c)
        out = (torch.matmul(B_mat, torch.stack(e_list, dim=2)) + torch.matmul(q_dec, torch.stack(s_list, dim=2))).reshape(
            b, self.v_heads, t, self.head_dim
        )
        out = out.permute(0, 2, 1, 3)
        out = F.rms_norm(out, (self.head_dim,), eps=self.eps) * self.rms_norm_weight.float()
        out = (out * g).to(x.dtype).reshape(b, t, self.v_heads * self.head_dim)
        return self.o_proj(out)


class _HandwrittenQwen3Next(nn.Module):
    def __init__(self, vocab: int, dim: int):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.gdn_blocks = nn.ModuleList([
            nn.ModuleDict({
                "gdn_norm": _RMSNorm(dim, zero_centered=True),
                "gdn": _HandwrittenGDN(dim, heads=4, v_heads=8, head_dim=64, conv_size=4, chunk_size=32),
                "moe_norm": _RMSNorm(dim, zero_centered=True),
                "moe": _SparseSwiGLUMoE(dim, hidden=dim, experts=8, top_k=2, scoring="softmax"),
                "shared_gate": nn.Linear(dim, 1, bias=False),
                "shared": _SwiGLU(dim, dim, bias=False),
            })
            for _ in range(3)
        ])
        self.attn_norm = _RMSNorm(dim, zero_centered=True)
        self.attn_q = nn.Linear(dim, dim, bias=False)
        self.attn_k = nn.Linear(dim, 128, bias=False)
        self.attn_v = nn.Linear(dim, 128, bias=False)
        self.attn_gate = nn.Linear(dim, dim, bias=False)
        self.attn_o = nn.Linear(dim, dim, bias=False)
        self.attn_moe_norm = _RMSNorm(dim, zero_centered=True)
        self.attn_moe = _SparseSwiGLUMoE(dim, hidden=dim, experts=8, top_k=2, scoring="softmax")
        self.attn_shared_gate = nn.Linear(dim, 1, bias=False)
        self.attn_shared = _SwiGLU(dim, dim, bias=False)
        self.final_norm = _RMSNorm(dim, zero_centered=True)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t = x.shape
        h = self.tok_emb(x)
        for blk in self.gdn_blocks:
            h = h + blk["gdn"](blk["gdn_norm"](h))
            m_in = blk["moe_norm"](h)
            routed = blk["moe"](m_in)
            shared = blk["shared"](m_in) * torch.sigmoid(blk["shared_gate"](m_in))
            h = h + (routed + shared)

        a_in = self.attn_norm(h)
        q = self.attn_q(a_in).view(b, t, 8, 64).transpose(1, 2)
        k = self.attn_k(a_in).view(b, t, 2, 64).transpose(1, 2)
        v = self.attn_v(a_in).view(b, t, 2, 64).transpose(1, 2)
        # 25% partial RoPE (first 16 dims of 64)
        cos, sin = _rope_tables(t, 16, h.device, q.dtype)
        q = torch.cat((q[..., :16] * cos + _rotate_half(q[..., :16]) * sin, q[..., 16:]), dim=-1)
        k = torch.cat((k[..., :16] * cos + _rotate_half(k[..., :16]) * sin, k[..., 16:]), dim=-1)
        a_core = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        a_core = a_core.transpose(1, 2).reshape(b, t, 512)
        h = h + self.attn_o(a_core * torch.sigmoid(self.attn_gate(a_in)))

        am_in = self.attn_moe_norm(h)
        h = h + (self.attn_moe(am_in) + self.attn_shared(am_in) * torch.sigmoid(self.attn_shared_gate(am_in)))
        return self.lm_head(self.final_norm(h))


def _build_qwen3_next_scaled(device: torch.device):
    b, t, d, vocab = 4, 256, 512, 1024
    source = f"""
    h = embedding(x, {vocab}, {d}, name="tok_emb")
    for _ in range(3):
        gdn_in = rms_norm(h, zero_centered=True, name="gdn_norm")
        gdn_out = gated_delta_attention(
            gdn_in, 4, v_heads=8, head_dim=64, decay_kind="head",
            output_gate_act="silu", dt_bias=True, conv_size=4, chunk_size=32, bias=False, name="gdn"
        )
        h = add(h, gdn_out, name="gdn_res")
        moe_in = rms_norm(h, zero_centered=True, name="gdn_moe_norm")
        routed = moe(moe_in, experts=8, top_k=2, hidden={d}, expert_kind="swiglu", bias=False, name="gdn_moe")
        sgate = sigmoid(linear(moe_in, 1, bias=False, name="gdn_sgate_proj"))
        shared = broadcast_mul(swiglu(moe_in, {d}, bias=False, name="gdn_shared"), sgate)
        h = add(h, add(routed, shared))

    attn_in = rms_norm(h, zero_centered=True, name="attn_norm")
    q_raw = linear(attn_in, {d}, bias=False, name="attn_q")
    k_raw = linear(attn_in, 128, bias=False, name="attn_k")
    v_raw = linear(attn_in, 128, bias=False, name="attn_v")
    a_gate = sigmoid(linear(attn_in, {d}, bias=False, name="attn_gate"))
    q_rot = rope(q_raw, heads=8, partial_rotary_factor=0.25, name="q_rope")
    k_rot = rope(k_raw, heads=2, partial_rotary_factor=0.25, name="k_rope")
    a_core = sdpa(q_rot, k_rot, v_raw, 8, kv_heads=2, causal=True, name="attn_sdpa")
    h = add(h, linear(mul(a_core, a_gate), {d}, bias=False, name="attn_o"))

    am_in = rms_norm(h, zero_centered=True, name="attn_moe_norm")
    a_routed = moe(am_in, experts=8, top_k=2, hidden={d}, expert_kind="swiglu", bias=False, name="attn_moe")
    a_sgate = sigmoid(linear(am_in, 1, bias=False, name="attn_sgate_proj"))
    a_shared = broadcast_mul(swiglu(am_in, {d}, bias=False, name="attn_shared"), a_sgate)
    h = add(h, add(a_routed, a_shared))

    rms_norm(h, zero_centered=True, name="final_norm")
    linear({vocab}, bias=False, name="lm_head")
    """
    plan = resolve(
        source,
        input_shape=("B", t),
        input_dtype="int64",
        output_shape=("B", t, vocab),
        dtype="bfloat16",
    )
    hndl_model = build(plan, device=device, initialization_seed=13)
    pt_model = _HandwrittenQwen3Next(vocab, d).to(device=device, dtype=torch.bfloat16)

    param_pairs: list[tuple[str, nn.Parameter, nn.Parameter]] = []
    with torch.no_grad():
        def _bind(label: str, src: nn.Module, dst: nn.Module):
            src_map = dict(src.named_parameters())
            dst_map = dict(dst.named_parameters())
            assert set(src_map) == set(dst_map), f"{label}: {set(src_map) ^ set(dst_map)}"
            for pname in src_map:
                dst_map[pname].copy_(src_map[pname])
                param_pairs.append((f"{label}.{pname}", src_map[pname], dst_map[pname]))

        _bind("tok_emb", hndl_model.nodes["n_tok_emb"], pt_model.tok_emb)
        for i in range(3):
            blk = pt_model.gdn_blocks[i]
            _bind(f"G{i}.norm", hndl_model.nodes[f"n_gdn_norm{i}"], blk["gdn_norm"])
            _bind(f"G{i}.gdn", hndl_model.nodes[f"n_gdn{i}"], blk["gdn"])
            _bind(f"G{i}.moe_norm", hndl_model.nodes[f"n_gdn_moe_norm{i}"], blk["moe_norm"])
            _bind(f"G{i}.moe", hndl_model.nodes[f"n_gdn_moe{i}"], blk["moe"])
            _bind(f"G{i}.sgate", hndl_model.nodes[f"n_gdn_sgate_proj{i}"], blk["shared_gate"])
            _bind(f"G{i}.shared", hndl_model.nodes[f"n_gdn_shared{i}"], blk["shared"])
        _bind("attn_norm", hndl_model.nodes["n_attn_norm"], pt_model.attn_norm)
        _bind("attn_q", hndl_model.nodes["n_attn_q"], pt_model.attn_q)
        _bind("attn_k", hndl_model.nodes["n_attn_k"], pt_model.attn_k)
        _bind("attn_v", hndl_model.nodes["n_attn_v"], pt_model.attn_v)
        _bind("attn_gate", hndl_model.nodes["n_attn_gate"], pt_model.attn_gate)
        _bind("attn_o", hndl_model.nodes["n_attn_o"], pt_model.attn_o)
        _bind("attn_moe_norm", hndl_model.nodes["n_attn_moe_norm"], pt_model.attn_moe_norm)
        _bind("attn_moe", hndl_model.nodes["n_attn_moe"], pt_model.attn_moe)
        _bind("attn_sgate", hndl_model.nodes["n_attn_sgate_proj"], pt_model.attn_shared_gate)
        _bind("attn_shared", hndl_model.nodes["n_attn_shared"], pt_model.attn_shared)
        _bind("final_norm", hndl_model.nodes["n_final_norm"], pt_model.final_norm)
        _bind("lm_head", hndl_model.nodes["n_lm_head"], pt_model.lm_head)

    gen = torch.Generator(device=device).manual_seed(103)
    tokens = torch.randint(0, vocab, (b, t), device=device, generator=gen, dtype=torch.int64)
    return {
        "name": "qwen3_next_scaled",
        "config": {"B": b, "T": t, "D": d, "gdn_layers": 3, "attn_layers": 1, "experts": 8, "top_k": 2, "dtype": "bfloat16"},
        "hndl": hndl_model,
        "pytorch": pt_model,
        "inputs": (tokens,),
        "param_pairs": param_pairs,
        "eager_out_tol": 1e-2,
        "eager_grad_tol": 1e-2,
        "compile_out_tol": 0.35,
        "compile_mean_out_tol": 1e-2,
        "compile_grad_tol": 8e-2,
    }


# ---------------------------------------------------------------------------
# Workload 4: Scaled DiT (AdaLN-Zero + QK-Norm Attention + SwiGLU)
# ---------------------------------------------------------------------------

class _AdaLNZero(nn.Module):
    def __init__(self, dim: int, cond_dim: int, gate: bool = True, eps: float = 1e-6):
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
            return (1.0 + scale.unsqueeze(1)) * normed + shift.unsqueeze(1), gate.unsqueeze(1).expand_as(x)
        shift, scale = params.chunk(2, dim=-1)
        return (1.0 + scale.unsqueeze(1)) * normed + shift.unsqueeze(1)


class _HandwrittenDiT(nn.Module):
    def __init__(self, dim: int, cond_dim: int, layers: int, heads: int, ffn: int, patch: int = 2, grid: int = 16):
        super().__init__()
        self.grid = grid
        self.dim = dim
        self.patch_stem = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.pos_emb = nn.Parameter(torch.empty(grid * grid, dim))
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "attn_adaln": _AdaLNZero(dim, cond_dim, gate=True),
                "attn": _GQAAttention(dim, heads, heads, causal=False, rope=False, qk_norm=True, bias=True),
                "ffn_adaln": _AdaLNZero(dim, cond_dim, gate=True),
                "ffn": _SwiGLU(dim, ffn, bias=False),
            })
            for _ in range(layers)
        ])
        self.final_adaln = _AdaLNZero(dim, cond_dim, gate=False)
        self.unpatchify = nn.Conv2d(dim, 3 * patch * patch, kernel_size=1)
        self.pixel_shuffle = nn.PixelShuffle(patch)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.patch_stem(x).flatten(2).transpose(1, 2) + self.pos_emb
        for blk in self.blocks:
            n_a, g_a = blk["attn_adaln"](h, cond)
            h = h + blk["attn"](n_a) * g_a
            n_f, g_f = blk["ffn_adaln"](h, cond)
            h = h + blk["ffn"](n_f) * g_f
        h = self.final_adaln(h, cond)
        h = h.transpose(1, 2).reshape(x.shape[0], self.dim, self.grid, self.grid)
        return self.pixel_shuffle(self.unpatchify(h))


def _build_dit_scaled(device: torch.device):
    b, d, cond_dim, layers, heads, ffn, patch, img = 4, 768, 256, 6, 12, 2048, 2, 32
    grid = img // patch  # 16 -> T = 256 tokens
    source = f"""
    h = patch_embed(x, {d}, {patch}, name="patch_stem")
    h = pos_embed(h, {grid * grid}, name="pos_emb")
    for _ in range({layers}):
        na, ga = adaln_zero(h, cond, name="attn_adaln")
        a = attention(na, {heads}, qk_norm="rms_norm", name="attn")
        h = add(h, broadcast_mul(a, ga))
        nf, gf = adaln_zero(h, cond, name="ffn_adaln")
        f = swiglu(nf, {ffn}, bias=False, name="ffn")
        h = add(h, broadcast_mul(f, gf))
    no = adaln_zero(h, cond, gate=False, name="final_adaln")
    transpose(no, 1, 2)
    reshape({d}, {grid}, {grid})
    conv({3 * patch * patch}, kernel_size=1, name="unpatchify")
    pixel_shuffle({patch})
    """
    plan = resolve(
        source,
        input_shape={"x": ("B", 3, img, img), "cond": ("B", cond_dim)},
        output_shape=("B", 3, img, img),
        dtype="bfloat16",
    )
    hndl_model = build(plan, device=device, initialization_seed=14)
    # Use small non-zero random init on AdaLN modulation weights so gradients flow through all paths!
    gen_w = torch.Generator(device=device).manual_seed(204)
    with torch.no_grad():
        for name, param in hndl_model.named_parameters():
            if "modulation" in name:
                param.copy_(torch.randn(param.shape, device=device, dtype=param.dtype, generator=gen_w) * 0.05)

    pt_model = _HandwrittenDiT(d, cond_dim, layers, heads, ffn, patch=patch, grid=grid).to(
        device=device, dtype=torch.bfloat16
    )

    param_pairs: list[tuple[str, nn.Parameter, nn.Parameter]] = []
    with torch.no_grad():
        def _bind(label: str, src: nn.Module, dst: nn.Module):
            src_map = dict(src.named_parameters())
            dst_map = dict(dst.named_parameters())
            assert set(src_map) == set(dst_map), f"{label}: {set(src_map) ^ set(dst_map)}"
            for pname in src_map:
                dst_map[pname].copy_(src_map[pname])
                param_pairs.append((f"{label}.{pname}", src_map[pname], dst_map[pname]))

        _bind("patch_stem", hndl_model.nodes["n_patch_stem"].proj, pt_model.patch_stem)
        pt_model.pos_emb.copy_(hndl_model.nodes["n_pos_emb"].weight)
        param_pairs.append(("pos_emb", hndl_model.nodes["n_pos_emb"].weight, pt_model.pos_emb))
        for i in range(layers):
            blk = pt_model.blocks[i]
            _bind(f"B{i}.attn_adaln", hndl_model.nodes[f"n_attn_adaln{i}"], blk["attn_adaln"])
            _bind(f"B{i}.attn", hndl_model.nodes[f"n_attn{i}"], blk["attn"])
            _bind(f"B{i}.ffn_adaln", hndl_model.nodes[f"n_ffn_adaln{i}"], blk["ffn_adaln"])
            _bind(f"B{i}.ffn", hndl_model.nodes[f"n_ffn{i}"], blk["ffn"])
        _bind("final_adaln", hndl_model.nodes["n_final_adaln"], pt_model.final_adaln)
        _bind("unpatchify", hndl_model.nodes["n_unpatchify"], pt_model.unpatchify)

    gen = torch.Generator(device=device).manual_seed(104)
    img_in = torch.randn(b, 3, img, img, device=device, dtype=torch.bfloat16, generator=gen)
    cond_in = torch.randn(b, cond_dim, device=device, dtype=torch.bfloat16, generator=gen)
    return {
        "name": "dit_scaled",
        "config": {"B": b, "T": grid * grid, "D": d, "layers": layers, "heads": heads, "ffn": ffn, "dtype": "bfloat16"},
        "hndl": hndl_model,
        "pytorch": pt_model,
        "inputs": (img_in, cond_in),
        "param_pairs": param_pairs,
        "eager_out_tol": 1e-2,
        "eager_grad_tol": 1e-2,
        "compile_out_tol": 6.5e-2,
        "compile_mean_out_tol": 1e-2,
        "compile_grad_tol": 6e-2,
    }


# ---------------------------------------------------------------------------
# Workload 5: Scaled DeepSeek MoE (E=16, top_k=2, SwiGLU)
# ---------------------------------------------------------------------------

class _HandwrittenDeepSeekMoE(nn.Module):
    def __init__(self, vocab: int, dim: int, layers: int, heads: int, kv_heads: int, experts: int, top_k: int, ffn: int):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "attn_norm": _RMSNorm(dim),
                "attn": _GQAAttention(dim, heads, kv_heads, causal=True, rope=True, bias=False),
                "ffn_norm": _RMSNorm(dim),
                "shared": _SwiGLU(dim, ffn, bias=False),
                "routed": _SparseSwiGLUMoE(dim, ffn, experts=experts, top_k=top_k, scoring="sigmoid"),
            })
            for _ in range(layers)
        ])
        self.final_norm = _RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tok_emb(x)
        for blk in self.layers:
            h = h + blk["attn"](blk["attn_norm"](h))
            n = blk["ffn_norm"](h)
            h = h + (blk["shared"](n) + blk["routed"](n))
        return self.lm_head(self.final_norm(h))


def _build_deepseek_moe_scaled(device: torch.device):
    b, t, d, vocab, layers, heads, kv_heads, experts, top_k, ffn = 4, 256, 512, 1024, 4, 8, 4, 16, 2, 512
    source = f"""
    h = embedding({vocab}, {d}, name="tok_emb")
    for _ in range({layers}):
        a = attention(rms_norm(h, name="attn_norm"), {heads}, kv_heads={kv_heads}, causal=True, rope=True, bias=False, name="attn")
        h = add(h, a)
        n = rms_norm(h, name="ffn_norm")
        shared = swiglu(n, {ffn}, bias=False, name="shared_expert")
        routed = moe(n, {experts}, {ffn}, top_k={top_k}, expert_kind="swiglu", bias=False, scoring="sigmoid", name="routed_experts")
        h = add(h, add(shared, routed))
    rms_norm(h, name="final_norm")
    linear({vocab}, bias=False, name="lm_head")
    """
    plan = resolve(
        source,
        input_shape=("B", t),
        input_dtype="int64",
        output_shape=("B", t, vocab),
        dtype="bfloat16",
    )
    hndl_model = build(plan, device=device, initialization_seed=15)
    pt_model = _HandwrittenDeepSeekMoE(
        vocab, d, layers, heads, kv_heads, experts, top_k, ffn
    ).to(device=device, dtype=torch.bfloat16)

    param_pairs: list[tuple[str, nn.Parameter, nn.Parameter]] = []
    with torch.no_grad():
        def _bind(label: str, src: nn.Module, dst: nn.Module):
            src_map = dict(src.named_parameters())
            dst_map = dict(dst.named_parameters())
            assert set(src_map) == set(dst_map), f"{label}: {set(src_map) ^ set(dst_map)}"
            for pname in src_map:
                dst_map[pname].copy_(src_map[pname])
                param_pairs.append((f"{label}.{pname}", src_map[pname], dst_map[pname]))

        _bind("tok_emb", hndl_model.nodes["n_tok_emb"], pt_model.tok_emb)
        for i in range(layers):
            blk = pt_model.layers[i]
            _bind(f"L{i}.attn_norm", hndl_model.nodes[f"n_attn_norm{i}"], blk["attn_norm"])
            _bind(f"L{i}.attn", hndl_model.nodes[f"n_attn{i}"], blk["attn"])
            _bind(f"L{i}.ffn_norm", hndl_model.nodes[f"n_ffn_norm{i}"], blk["ffn_norm"])
            _bind(f"L{i}.shared", hndl_model.nodes[f"n_shared_expert{i}"], blk["shared"])
            _bind(f"L{i}.routed", hndl_model.nodes[f"n_routed_experts{i}"], blk["routed"])
        _bind("final_norm", hndl_model.nodes["n_final_norm"], pt_model.final_norm)
        _bind("lm_head", hndl_model.nodes["n_lm_head"], pt_model.lm_head)

    gen = torch.Generator(device=device).manual_seed(105)
    tokens = torch.randint(0, vocab, (b, t), device=device, generator=gen, dtype=torch.int64)
    return {
        "name": "deepseek_moe_scaled",
        "config": {"B": b, "T": t, "D": d, "layers": layers, "experts": experts, "top_k": top_k, "ffn": ffn, "dtype": "bfloat16"},
        "hndl": hndl_model,
        "pytorch": pt_model,
        "inputs": (tokens,),
        "param_pairs": param_pairs,
        "eager_out_tol": 1e-2,
        "eager_grad_tol": 1e-2,
        "compile_out_tol": 0.35,
        "compile_mean_out_tol": 1e-2,
        "compile_grad_tol": 8e-2,
    }


# ---------------------------------------------------------------------------
# Benchmark & Parity Measurement Harness
# ---------------------------------------------------------------------------

def _run_parity_step(model_fn, params, inputs, target_weight):
    for p in params:
        p.grad = None
    in_copies = tuple(
        t.detach().clone().requires_grad_(True) if t.is_floating_point() else t
        for t in inputs
    )
    out = model_fn(*in_copies)
    loss = (out.float() * target_weight.float()).mean()
    loss.backward()
    out_det = out.detach().float().clone()
    p_grads = [p.grad.detach().float().clone() if p.grad is not None else torch.zeros_like(p, dtype=torch.float32) for p in params]
    in_grads = [t.grad.detach().float().clone() for t in in_copies if t.is_floating_point() and t.grad is not None]
    for p in params:
        p.grad = None
    return out_det, p_grads, in_grads


def _max_diff_list(a_list: list[torch.Tensor], b_list: list[torch.Tensor]) -> float:
    worst = 0.0
    for a, b in zip(a_list, b_list):
        diff = float((a - b).abs().max().item())
        if diff > worst:
            worst = diff
    return worst


def _benchmark_training_path(
    model_fn,
    owner_module: nn.Module,
    inputs: tuple[torch.Tensor, ...],
    target_weight: torch.Tensor,
    device: torch.device,
    min_run_time: float,
) -> tuple[float, float, float]:
    """Return ``(median_us, mean_us, peak_vram_mib)`` for one training step (fwd + bwd)."""
    def _step():
        owner_module.zero_grad(set_to_none=True)
        out = model_fn(*inputs)
        loss = (out.float() * target_weight.float()).mean()
        loss.backward()

    # Warmup (triggers compilation / autotuning / allocator warmup)
    for _ in range(3):
        _step()
    torch.cuda.synchronize(device)

    # Isolated peak VRAM probe
    owner_module.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    _step()
    torch.cuda.synchronize(device)
    peak_vram_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    # Latency timing via torch.utils.benchmark.Timer
    m = measure(_step, min_run_time=min_run_time)
    owner_module.zero_grad(set_to_none=True)
    return m.median * 1e6, m.mean * 1e6, peak_vram_mib


def _format_table(workload_name: str, rows: list[dict[str, Any]]) -> str:
    header = (
        f"\n### Training Perf & Parity: {workload_name}\n"
        "| Path | Latency (us) | Speedup vs HNDL Eager | Peak VRAM (MiB) | Max Out Diff | Max Grad Diff |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: |"
    )
    lines = [header]
    for r in rows:
        lines.append(
            f"| {r['path']} | {r['latency_us']:,.1f} | {r['speedup_vs_hndl_eager']:.2f}x | "
            f"{r['peak_vram_mib']:.1f} | {r['max_out_diff']:.3e} | {r['max_grad_diff']:.3e} |"
        )
    return "\n".join(lines)


WORKLOAD_BUILDERS = [
    pytest.param(_build_llama_12l, id="llama_12l"),
    pytest.param(_build_mamba3_scaled, id="mamba3_scaled"),
    pytest.param(_build_qwen3_next_scaled, id="qwen3_next_scaled"),
    pytest.param(_build_dit_scaled, id="dit_scaled"),
    pytest.param(_build_deepseek_moe_scaled, id="deepseek_moe_scaled"),
]


@pytest.mark.parametrize("builder", WORKLOAD_BUILDERS)
def test_training_perf_and_parity_suite(builder, benchmark_min_time):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for canonical bf16 training benchmark suite")

    torch._dynamo.reset()
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda:0")
    spec = builder(device)

    name: str = spec["name"]
    hndl_model: nn.Module = spec["hndl"].train()
    pt_model: nn.Module = spec["pytorch"].train()
    inputs: tuple[torch.Tensor, ...] = spec["inputs"]
    param_pairs = spec["param_pairs"]
    eager_out_tol: float = spec["eager_out_tol"]
    eager_grad_tol: float = spec["eager_grad_tol"]
    compile_out_tol: float = spec["compile_out_tol"]
    compile_mean_out_tol: float = spec["compile_mean_out_tol"]
    compile_grad_tol: float = spec["compile_grad_tol"]

    hndl_params = [p1 for _, p1, _ in param_pairs]
    pt_params = [p2 for _, _, p2 in param_pairs]
    assert sum(p.numel() for p in hndl_model.parameters()) == sum(p.numel() for p in pt_model.parameters())
    assert len(hndl_params) == len(list(hndl_model.parameters()))

    # Non-uniform fixed loss weights so every output element contributes non-trivially to gradients.
    with torch.no_grad():
        probe_out = pt_model(*inputs)
        gen = torch.Generator(device=device).manual_seed(999)
        target_weight = torch.randn(probe_out.shape, device=device, dtype=torch.bfloat16, generator=gen)

    # ---- 1. Forward + Backward + Gradient Parity Check (untrained random weights) ----
    pt_out, pt_pgrads, pt_igrads = _run_parity_step(pt_model, pt_params, inputs, target_weight)
    assert pt_out.isfinite().all()

    configure_kernels(hndl_model, backend="reference")
    he_out, he_pgrads, he_igrads = _run_parity_step(hndl_model, hndl_params, inputs, target_weight)
    assert he_out.isfinite().all()

    he_out_diff = float((he_out - pt_out).abs().max().item())
    he_mean_out_diff = float((he_out - pt_out).abs().mean().item())
    he_grad_diff = max(_max_diff_list(he_pgrads, pt_pgrads), _max_diff_list(he_igrads, pt_igrads))

    # Prepared + torch.compile HNDL path
    prepared_hndl = hndl_model.prepare(backend="generated", kernels="auto")
    hndl_compiled_fn = torch.compile(prepared_hndl._export_module, fullgraph=True)
    hc_out, hc_pgrads, hc_igrads = _run_parity_step(hndl_compiled_fn, hndl_params, inputs, target_weight)
    assert hc_out.isfinite().all()
    hc_out_diff = float((hc_out - pt_out).abs().max().item())
    hc_mean_out_diff = float((hc_out - pt_out).abs().mean().item())
    hc_grad_diff = max(_max_diff_list(hc_pgrads, pt_pgrads), _max_diff_list(hc_igrads, pt_igrads))

    # Unified stacked HNDL path: IR optimizer + regional FX compile + reduce-overhead + auto Triton kernels + epoch verify
    hndl_stacked = hndl_model.prepare(
        optimize=True,
        backend="compile",
        compile_mode="reduce-overhead",
        kernels="auto",
        verify="epoch",
    )
    hs_out, hs_pgrads, hs_igrads = _run_parity_step(hndl_stacked, hndl_params, inputs, target_weight)
    assert hs_out.isfinite().all()
    hs_out_diff = float((hs_out - pt_out).abs().max().item())
    hs_mean_out_diff = float((hs_out - pt_out).abs().mean().item())
    hs_grad_diff = max(_max_diff_list(hs_pgrads, pt_pgrads), _max_diff_list(hs_igrads, pt_igrads))

    # Compiled handwritten PyTorch path
    pt_compiled_fn = torch.compile(pt_model, fullgraph=True)
    pc_out, pc_pgrads, pc_igrads = _run_parity_step(pt_compiled_fn, pt_params, inputs, target_weight)
    assert pc_out.isfinite().all()
    pc_out_diff = float((pc_out - pt_out).abs().max().item())
    pc_mean_out_diff = float((pc_out - pt_out).abs().mean().item())
    pc_grad_diff = max(_max_diff_list(pc_pgrads, pt_pgrads), _max_diff_list(pc_igrads, pt_igrads))

    assert he_out_diff <= eager_out_tol, f"{name} hndl_eager out diff {he_out_diff} > {eager_out_tol}"
    assert he_grad_diff <= eager_grad_tol, f"{name} hndl_eager grad diff {he_grad_diff} > {eager_grad_tol}"
    assert hc_out_diff <= compile_out_tol, f"{name} hndl_compile out diff {hc_out_diff} > {compile_out_tol}"
    assert hc_mean_out_diff <= compile_mean_out_tol, (
        f"{name} hndl_compile mean out diff {hc_mean_out_diff} > {compile_mean_out_tol}"
    )
    assert hc_grad_diff <= compile_grad_tol, f"{name} hndl_compile grad diff {hc_grad_diff} > {compile_grad_tol}"
    assert hs_out_diff <= compile_out_tol, f"{name} hndl_stacked out diff {hs_out_diff} > {compile_out_tol}"
    assert hs_mean_out_diff <= compile_mean_out_tol, (
        f"{name} hndl_stacked mean out diff {hs_mean_out_diff} > {compile_mean_out_tol}"
    )
    assert hs_grad_diff <= compile_grad_tol, f"{name} hndl_stacked grad diff {hs_grad_diff} > {compile_grad_tol}"
    assert pc_out_diff <= compile_out_tol, f"{name} pytorch_compile out diff {pc_out_diff} > {compile_out_tol}"
    assert pc_mean_out_diff <= compile_mean_out_tol, (
        f"{name} pytorch_compile mean out diff {pc_mean_out_diff} > {compile_mean_out_tol}"
    )
    assert pc_grad_diff <= compile_grad_tol, f"{name} pytorch_compile grad diff {pc_grad_diff} > {compile_grad_tol}"

    # Free parity tensors before isolated latency & peak VRAM measurements.
    del (
        pt_out, pt_pgrads, pt_igrads,
        he_out, he_pgrads, he_igrads,
        hc_out, hc_pgrads, hc_igrads,
        hs_out, hs_pgrads, hs_igrads,
        pc_out, pc_pgrads, pc_igrads,
    )

    # ---- 2. Isolated Latency & Peak VRAM Benchmarks ----
    # Move inactive model to CPU so peak_vram_mib reflects only the benchmarked model + activations/grads.
    pt_model.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()

    configure_kernels(hndl_model, backend="reference")
    he_us, he_mean_us, he_vram = _benchmark_training_path(
        hndl_model, hndl_model, inputs, target_weight, device, benchmark_min_time
    )

    configure_kernels(hndl_model, backend="auto")
    hc_us, hc_mean_us, hc_vram = _benchmark_training_path(
        hndl_compiled_fn, hndl_model, inputs, target_weight, device, benchmark_min_time
    )

    hs_us, hs_mean_us, hs_vram = _benchmark_training_path(
        hndl_stacked, hndl_model, inputs, target_weight, device, benchmark_min_time
    )

    hndl_model.to("cpu")
    pt_model.to(device)
    gc.collect()
    torch.cuda.empty_cache()

    pe_us, pe_mean_us, pe_vram = _benchmark_training_path(
        pt_model, pt_model, inputs, target_weight, device, benchmark_min_time
    )
    pc_us, pc_mean_us, pc_vram = _benchmark_training_path(
        pt_compiled_fn, pt_model, inputs, target_weight, device, benchmark_min_time
    )

    rows = [
        {
            "path": "hndl_eager",
            "latency_us": round(he_us, 2),
            "mean_us": round(he_mean_us, 2),
            "speedup_vs_hndl_eager": 1.0,
            "peak_vram_mib": round(he_vram, 2),
            "max_out_diff": he_out_diff,
            "mean_out_diff": he_mean_out_diff,
            "max_grad_diff": he_grad_diff,
        },
        {
            "path": "hndl_compile",
            "latency_us": round(hc_us, 2),
            "mean_us": round(hc_mean_us, 2),
            "speedup_vs_hndl_eager": round(he_us / hc_us, 4),
            "peak_vram_mib": round(hc_vram, 2),
            "max_out_diff": hc_out_diff,
            "mean_out_diff": hc_mean_out_diff,
            "max_grad_diff": hc_grad_diff,
        },
        {
            "path": "hndl_stacked",
            "latency_us": round(hs_us, 2),
            "mean_us": round(hs_mean_us, 2),
            "speedup_vs_hndl_eager": round(he_us / hs_us, 4),
            "peak_vram_mib": round(hs_vram, 2),
            "max_out_diff": hs_out_diff,
            "mean_out_diff": hs_mean_out_diff,
            "max_grad_diff": hs_grad_diff,
        },
        {
            "path": "pytorch_eager",
            "latency_us": round(pe_us, 2),
            "mean_us": round(pe_mean_us, 2),
            "speedup_vs_hndl_eager": round(he_us / pe_us, 4),
            "peak_vram_mib": round(pe_vram, 2),
            "max_out_diff": 0.0,
            "mean_out_diff": 0.0,
            "max_grad_diff": 0.0,
        },
        {
            "path": "pytorch_compile",
            "latency_us": round(pc_us, 2),
            "mean_us": round(pc_mean_us, 2),
            "speedup_vs_hndl_eager": round(he_us / pc_us, 4),
            "peak_vram_mib": round(pc_vram, 2),
            "max_out_diff": pc_out_diff,
            "mean_out_diff": pc_mean_out_diff,
            "max_grad_diff": pc_grad_diff,
        },
    ]

    record = {
        "workload": name,
        "device": torch.cuda.get_device_name(device),
        "config": spec["config"],
        "param_count": sum(p.numel() for p in hndl_model.parameters()),
        "paths": {r["path"]: r for r in rows},
    }
    _RESULTS_ACCUMULATOR.append(record)

    print(_format_table(name, rows))
    print("HNDL_TRAIN_PERF " + json.dumps(record, sort_keys=True))

    out_path = os.environ.get("HNDL_TRAIN_PERF_JSON")
    if out_path:
        Path(out_path).write_text(json.dumps(_RESULTS_ACCUMULATOR, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    for r in rows:
        assert math.isfinite(r["latency_us"]) and r["latency_us"] > 0
        assert math.isfinite(r["peak_vram_mib"]) and r["peak_vram_mib"] > 0

    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
