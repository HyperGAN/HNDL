"""Reference-PyTorch paper parity tests for Wave 1B residual breakthroughs:

1. DeepSeek mHC (arXiv:2512.24880): Manifold-Constrained Hyper-Connections
2. mHC-lite (arXiv:2601.05732): Exact Birkhoff-von Neumann Hyper-Connections
3. Kimi Block AttnRes (arXiv:2603.15031): Block Attention Residuals

Each paper is verified against a clean, standalone PyTorch reference module
with identical copied weights for:
- Forward output numerical parity (CPU & CUDA)
- Backward parameter gradient AND input gradient parity (CPU & CUDA)
- Paper-specific invariants (doubly-stochastic Birkhoff polytope row/col sums = 1,
  zero-init uniform AttnRes pooling)
- Incremental InferenceCache streaming parity
- Prepared execution (`model.prepare()`) parity
- Standalone PyTorch export (`plan.to_python_source()`) parity
"""

from __future__ import annotations

import itertools

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hndl import resolve
from hndl.operators.rope import compute_rope_tables
from hndl.testing import available_devices
from hndl.torch import InferenceCache, build

DEVICES = available_devices()


# ---------------------------------------------------------------------------
# Shared standalone PyTorch attention + SwiGLU reference primitives
# ---------------------------------------------------------------------------


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


class _RefCausalRoPEAttention(nn.Module):
    """Exact PyTorch reference for bias-free causal RoPE multi-head attention."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        cos, sin = compute_rope_tables(t, self.head_dim, x.device, x.dtype)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, t, d))


class _RefSwiGLU(nn.Module):
    """Exact PyTorch reference for bias-free SwiGLU feed-forward."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


def _copy_attn_weights(ref: _RefCausalRoPEAttention, hndl_attn: nn.Module) -> None:
    with torch.no_grad():
        ref.q_proj.weight.copy_(hndl_attn.q_proj.weight)
        ref.k_proj.weight.copy_(hndl_attn.k_proj.weight)
        ref.v_proj.weight.copy_(hndl_attn.v_proj.weight)
        ref.o_proj.weight.copy_(hndl_attn.o_proj.weight)


def _copy_swiglu_weights(ref: _RefSwiGLU, hndl_ffn: nn.Module) -> None:
    with torch.no_grad():
        ref.gate.weight.copy_(hndl_ffn.gate.weight)
        ref.up.weight.copy_(hndl_ffn.up.weight)
        ref.down.weight.copy_(hndl_ffn.down.weight)


# ---------------------------------------------------------------------------
# 1. DeepSeek mHC (arXiv:2512.24880) & mHC-lite (arXiv:2601.05732)
# ---------------------------------------------------------------------------


def _ref_sinkhorn(logits: torch.Tensor, iters: int = 20) -> torch.Tensor:
    log_p = logits.float()
    for _ in range(iters):
        log_p = F.log_softmax(log_p, dim=-1)
        log_p = F.log_softmax(log_p, dim=-2)
    return torch.exp(log_p).to(logits.dtype)


def _ref_birkhoff_mix(logits: torch.Tensor, n: int = 4) -> torch.Tensor:
    perms = list(itertools.permutations(range(n)))
    weights = F.softmax(logits.float(), dim=-1)
    out = torch.zeros((*logits.shape[:-1], n, n), device=logits.device, dtype=torch.float32)
    for idx, perm in enumerate(perms):
        w = weights[..., idx]
        for r, c in enumerate(perm):
            out[..., r, c] = out[..., r, c] + w
    return out.to(logits.dtype)


class _RefMHCWrapper(nn.Module):
    """Exact paper equations for mHC (2512.24880) and mHC-lite (2601.05732)."""

    def __init__(self, dim: int, n_streams: int, sublayer: nn.Module, *, mode: str):
        super().__init__()
        self.dim = dim
        self.n_streams = n_streams
        self.mode = mode
        flat_dim = n_streams * dim
        self.alpha_pre = nn.Parameter(torch.full((1,), 0.01))
        self.alpha_post = nn.Parameter(torch.full((1,), 0.01))
        self.alpha_res = nn.Parameter(torch.full((1,), 0.01))
        self.phi_pre = nn.Linear(flat_dim, n_streams)
        self.phi_post = nn.Linear(flat_dim, n_streams)
        res_out = 24 if mode == "lite" else n_streams * n_streams
        self.phi_res = nn.Linear(flat_dim, res_out)
        self.sub_norm = nn.RMSNorm(dim, eps=1e-6)
        self.sublayer = sublayer

    def forward(self, x_streams: torch.Tensor) -> torch.Tensor:
        # x_streams: [B, T, n, C]
        b, t, n, c = x_streams.shape
        x_flat = x_streams.reshape(b, t, n * c)
        x_norm = F.rms_norm(x_flat, (n * c,), None, 1e-6)
        pre_logits = self.phi_pre(self.alpha_pre * x_norm)     # [B, T, n]
        post_logits = self.phi_post(self.alpha_post * x_norm)  # [B, T, n]
        res_logits = self.phi_res(self.alpha_res * x_norm)     # [B, T, n^2 or n!]

        h_pre = torch.sigmoid(pre_logits)                      # [B, T, n]
        h_post = 2.0 * torch.sigmoid(post_logits)              # [B, T, n]
        if self.mode == "lite":
            h_res = _ref_birkhoff_mix(res_logits, n=n)         # [B, T, n, n]
        else:
            h_res = _ref_sinkhorn(res_logits.reshape(b, t, n, n), iters=20)

        # Eq. (3): x_{l+1} = H_res @ x_l + H_post^T @ F(RMSNorm(H_pre @ x_l))
        mixed = torch.matmul(h_res, x_streams)                 # [B, T, n, C]
        sub_in = (h_pre.unsqueeze(-1) * x_streams).sum(dim=-2) # [B, T, C]
        sub_out = self.sublayer(self.sub_norm(sub_in))         # [B, T, C]
        return mixed + h_post.unsqueeze(-1) * sub_out.unsqueeze(-2)


class _RefMHCNetwork(nn.Module):
    """2-layer continuous-input mHC / mHC-lite Transformer for exact grad parity."""

    def __init__(self, dim: int, heads: int, ffn_hidden: int, n_streams: int = 4, *, mode: str):
        super().__init__()
        self.n_streams = n_streams
        self.attn0 = _RefMHCWrapper(dim, n_streams, _RefCausalRoPEAttention(dim, heads), mode=mode)
        self.ffn0 = _RefMHCWrapper(dim, n_streams, _RefSwiGLU(dim, ffn_hidden), mode=mode)
        self.attn1 = _RefMHCWrapper(dim, n_streams, _RefCausalRoPEAttention(dim, heads), mode=mode)
        self.ffn1 = _RefMHCWrapper(dim, n_streams, _RefSwiGLU(dim, ffn_hidden), mode=mode)
        self.final_norm = nn.RMSNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        streams = x.unsqueeze(-2).expand(-1, -1, self.n_streams, -1).contiguous()
        streams = self.attn0(streams)
        streams = self.ffn0(streams)
        streams = self.attn1(streams)
        streams = self.ffn1(streams)
        pooled = streams.mean(dim=-2)
        return self.head(self.final_norm(pooled))


def _mhc_hndl_source(*, mode: str, dim: int = 32, heads: int = 4, ffn_hidden: int = 64) -> str:
    if mode == "lite":
        res_block = (
            '    res_logits = linear(learned_scale(x_norm, init_value=0.01, name="alpha_res"), 24, name="phi_res")\n'
            '    h_res = birkhoff_mix(res_logits, n=4, name="h_res")\n'
        )
    else:
        res_block = (
            '    res_logits = linear(learned_scale(x_norm, init_value=0.01, name="alpha_res"), 16, name="phi_res")\n'
            '    r0, r1, r2, r3 = chunk(res_logits, 4, dim=2)\n'
            '    h_res = sinkhorn(stack(r0, r1, r2, r3, axis=-2), iters=20, name="h_res")\n'
        )
    return f"""
def mhc_pre(s0, s1, s2, s3):
    x_flat = concat(s0, s1, s2, s3, axis=2)
    x_norm = rms_norm(x_flat, affine=False)
    pre_logits = linear(learned_scale(x_norm, init_value=0.01, name="alpha_pre"), 4, name="phi_pre")
    post_logits = linear(learned_scale(x_norm, init_value=0.01, name="alpha_post"), 4, name="phi_post")
{res_block}    h_pre = sigmoid(pre_logits)
    h_post = scale(sigmoid(post_logits), 2.0)
    x_stack = stack(s0, s1, s2, s3, axis=-2)
    mixed = matmul(h_res, x_stack)
    p0, p1, p2, p3 = chunk(h_pre, 4, dim=2)
    sub_in = add(
        add(broadcast_mul(s0, p0), broadcast_mul(s1, p1)),
        add(broadcast_mul(s2, p2), broadcast_mul(s3, p3)),
    )
    return sub_in, mixed, h_post


def mhc_post(mixed, h_post, y):
    m0, m1, m2, m3 = chunk(mixed, 4, dim=2)
    q0, q1, q2, q3 = chunk(h_post, 4, dim=2)
    o0 = add(sum(m0, dim=2), broadcast_mul(y, q0))
    o1 = add(sum(m1, dim=2), broadcast_mul(y, q1))
    o2 = add(sum(m2, dim=2), broadcast_mul(y, q2))
    o3 = add(sum(m3, dim=2), broadcast_mul(y, q3))
    return o0, o1, o2, o3


s0 = x
s1 = x
s2 = x
s3 = x

u, mixed, post = mhc_pre(s0, s1, s2, s3, name="a0")
y = attention(rms_norm(u, name="a0_norm"), {heads}, causal=True, rope=True, bias=False, name="a0_sub")
s0, s1, s2, s3 = mhc_post(mixed, post, y, name="a0_post")

u, mixed, post = mhc_pre(s0, s1, s2, s3, name="f0")
y = swiglu(rms_norm(u, name="f0_norm"), {ffn_hidden}, bias=False, name="f0_sub")
s0, s1, s2, s3 = mhc_post(mixed, post, y, name="f0_post")

u, mixed, post = mhc_pre(s0, s1, s2, s3, name="a1")
y = attention(rms_norm(u, name="a1_norm"), {heads}, causal=True, rope=True, bias=False, name="a1_sub")
s0, s1, s2, s3 = mhc_post(mixed, post, y, name="a1_post")

u, mixed, post = mhc_pre(s0, s1, s2, s3, name="f1")
y = swiglu(rms_norm(u, name="f1_norm"), {ffn_hidden}, bias=False, name="f1_sub")
s0, s1, s2, s3 = mhc_post(mixed, post, y, name="f1_post")

h = mean(stack(s0, s1, s2, s3, axis=-2), dim=2)
rms_norm(h, name="final_norm")
linear({dim}, bias=False, name="head")
"""


def _copy_mhc_weights(ref: _RefMHCNetwork, hndl_model: nn.Module) -> list[tuple[nn.Parameter, nn.Parameter, str]]:
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]] = []

    def pair(ref_p: nn.Parameter, hndl_p: nn.Parameter, label: str) -> None:
        with torch.no_grad():
            ref_p.copy_(hndl_p)
        pairs.append((ref_p, hndl_p, label))

    for prefix, wrap, is_attn in (
        ("a0", ref.attn0, True),
        ("f0", ref.ffn0, False),
        ("a1", ref.attn1, True),
        ("f1", ref.ffn1, False),
    ):
        pair(wrap.alpha_pre, hndl_model[f"{prefix}_alpha_pre"].gamma, f"{prefix}.alpha_pre")
        pair(wrap.alpha_post, hndl_model[f"{prefix}_alpha_post"].gamma, f"{prefix}.alpha_post")
        pair(wrap.alpha_res, hndl_model[f"{prefix}_alpha_res"].gamma, f"{prefix}.alpha_res")
        for tag, ref_lin in (("phi_pre", wrap.phi_pre), ("phi_post", wrap.phi_post), ("phi_res", wrap.phi_res)):
            hl = hndl_model[f"{prefix}_{tag}"]
            pair(ref_lin.weight, hl.weight, f"{prefix}.{tag}.weight")
            pair(ref_lin.bias, hl.bias, f"{prefix}.{tag}.bias")
        pair(wrap.sub_norm.weight, hndl_model[f"{prefix}_norm"].weight, f"{prefix}.norm")
        sub = hndl_model[f"{prefix}_sub"]
        if is_attn:
            _copy_attn_weights(wrap.sublayer, sub)
            for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
                pairs.append((getattr(wrap.sublayer, pname).weight, getattr(sub, pname).weight, f"{prefix}.{pname}"))
        else:
            _copy_swiglu_weights(wrap.sublayer, sub)
            for pname in ("gate", "up", "down"):
                pairs.append((getattr(wrap.sublayer, pname).weight, getattr(sub, pname).weight, f"{prefix}.{pname}"))

    pair(ref.final_norm.weight, hndl_model["final_norm"].weight, "final_norm")
    pair(ref.head.weight, hndl_model["head"].weight, "head")
    assert len(pairs) == len(list(ref.parameters())) == len(list(hndl_model.parameters()))
    return pairs


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["sinkhorn", "lite"])
def test_mhc_and_mhc_lite_paper_parity(device, mode):
    b, t, d, heads, ffn_hidden = 2, 8, 32, 4, 64
    plan = resolve(_mhc_hndl_source(mode=mode, dim=d, heads=heads, ffn_hidden=ffn_hidden),
                   input_shape=("B", t, d), output_shape=("B", t, d))
    hndl_model = build(plan, device=device, initialization_seed=11)
    ref_model = _RefMHCNetwork(d, heads, ffn_hidden, n_streams=4, mode=mode).to(device)
    param_pairs = _copy_mhc_weights(ref_model, hndl_model)

    # Capture every H_res matrix to assert doubly-stochastic Birkhoff invariants.
    captured_h_res: list[torch.Tensor] = []
    handles = [
        hndl_model[f"{prefix}_h_res"].register_forward_hook(lambda _m, _i, out: captured_h_res.append(out.detach()))
        for prefix in ("a0", "f0", "a1", "f1")
    ]
    try:
        x_hndl = torch.randn(b, t, d, device=device, requires_grad=True)
        x_ref = x_hndl.detach().clone().requires_grad_()

        y_hndl = hndl_model(x_hndl)
        y_ref = ref_model(x_ref)
        torch.testing.assert_close(y_hndl, y_ref, rtol=1e-4, atol=1e-4)

        assert len(captured_h_res) == 4
        tol = 1e-6 if mode == "lite" else 1e-5
        ones = torch.ones(b, t, 4, device=device)
        for mat in captured_h_res:
            assert mat.shape == (b, t, 4, 4)
            assert (mat >= 0).all()
            torch.testing.assert_close(mat.sum(dim=-1), ones, atol=tol, rtol=tol)
            torch.testing.assert_close(mat.sum(dim=-2), ones, atol=tol, rtol=tol)

        grad_out = torch.randn_like(y_hndl)
        y_hndl.backward(grad_out)
        y_ref.backward(grad_out)

        # Input gradient parity + every single parameter gradient parity.
        torch.testing.assert_close(x_hndl.grad, x_ref.grad, rtol=2e-4, atol=2e-4)
        for ref_p, hndl_p, label in param_pairs:
            assert hndl_p.grad is not None and ref_p.grad is not None, f"missing grad for {label}"
            torch.testing.assert_close(
                hndl_p.grad, ref_p.grad, rtol=2e-4, atol=2e-4,
                msg=lambda msg, lbl=label: f"{mode} param grad mismatch at {lbl}:\n{msg}",
            )
    finally:
        for h in handles:
            h.remove()

    # Streaming (InferenceCache) + prepared execution + standalone codegen parity.
    hndl_model.eval()
    x_eval = torch.randn(b, t, d, device=device)
    with torch.no_grad():
        expected = hndl_model(x_eval)
        fast = hndl_model.prepare()
        torch.testing.assert_close(fast(x_eval), expected, rtol=1e-4, atol=1e-4)

        cache = InferenceCache(max_seq_len=t)
        streamed = torch.cat([hndl_model(chunk, cache=cache) for chunk in x_eval.split((3, 1, 2, 2), dim=1)], dim=1)
        torch.testing.assert_close(streamed, expected, rtol=2e-4, atol=2e-4)

    if device == "cpu":
        ns: dict[str, object] = {}
        exec(plan.to_python_source(), ns)
        gen = ns["Model"]().eval()
        gen.load_state_dict(hndl_model.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(gen(x_eval), expected, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. Kimi Block AttnRes (arXiv:2603.15031)
# ---------------------------------------------------------------------------


class _RefDepthAttention(nn.Module):
    """Exact Kimi AttnRes (arXiv:2603.15031) RMSNorm-keyed pseudo-query pooling."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.query = nn.Parameter(torch.zeros(dim))

    def forward(self, sources: list[torch.Tensor]) -> torch.Tensor:
        values = torch.stack(sources, dim=-2)  # [B, T, K, D]
        keys = F.rms_norm(values.float(), (self.dim,), None, self.eps)
        logits = torch.einsum("btkd,d->btk", keys, self.query.float())
        weights = F.softmax(logits, dim=-1)
        return torch.einsum("btk,btkd->btd", weights, values.float()).to(values.dtype)


class _RefBlockAttnResNetwork(nn.Module):
    """4-layer (8-sublayer), 2-block Kimi Block AttnRes reference network."""

    def __init__(self, dim: int, heads: int, ffn_hidden: int):
        super().__init__()
        self.norms = nn.ModuleList([nn.RMSNorm(dim, eps=1e-6) for _ in range(8)])
        self.sublayers = nn.ModuleList([
            _RefCausalRoPEAttention(dim, heads), _RefSwiGLU(dim, ffn_hidden),
            _RefCausalRoPEAttention(dim, heads), _RefSwiGLU(dim, ffn_hidden),
            _RefCausalRoPEAttention(dim, heads), _RefSwiGLU(dim, ffn_hidden),
            _RefCausalRoPEAttention(dim, heads), _RefSwiGLU(dim, ffn_hidden),
        ])
        self.res_names = (
            "l0_ffn_res", "l1_attn_res", "l1_ffn_res",
            "l2_attn_res", "l2_ffn_res", "l3_attn_res", "l3_ffn_res", "final_res",
        )
        self.depth_attn = nn.ModuleDict({name: _RefDepthAttention(dim) for name in self.res_names})
        self.final_norm = nn.RMSNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, dim, bias=False)

    def forward(self, b0: torch.Tensor) -> torch.Tensor:
        # Block 1 (sublayers 0..3)
        p1 = self.sublayers[0](self.norms[0](b0))
        h = self.depth_attn["l0_ffn_res"]([b0, p1])
        p1 = p1 + self.sublayers[1](self.norms[1](h))
        h = self.depth_attn["l1_attn_res"]([b0, p1])
        p1 = p1 + self.sublayers[2](self.norms[2](h))
        h = self.depth_attn["l1_ffn_res"]([b0, p1])
        b1 = p1 + self.sublayers[3](self.norms[3](h))

        # Block 2 (sublayers 4..7)
        h = self.depth_attn["l2_attn_res"]([b0, b1])
        p2 = self.sublayers[4](self.norms[4](h))
        h = self.depth_attn["l2_ffn_res"]([b0, b1, p2])
        p2 = p2 + self.sublayers[5](self.norms[5](h))
        h = self.depth_attn["l3_attn_res"]([b0, b1, p2])
        p2 = p2 + self.sublayers[6](self.norms[6](h))
        h = self.depth_attn["l3_ffn_res"]([b0, b1, p2])
        b2 = p2 + self.sublayers[7](self.norms[7](h))

        # Final depth readout over [b0, b1, b2]
        h = self.depth_attn["final_res"]([b0, b1, b2])
        return self.head(self.final_norm(h))


def _attnres_hndl_source(dim: int = 32, heads: int = 4, ffn_hidden: int = 64) -> str:
    return f"""
def attn_sub(h):
    return attention(rms_norm(h, name="norm"), {heads}, causal=True, rope=True, bias=False, name="sub")

def ffn_sub(h):
    return swiglu(rms_norm(h, name="norm"), {ffn_hidden}, bias=False, name="sub")

b0 = x

p1 = attn_sub(b0, name="s0")

h = query_merge(b0, p1, name="l0_ffn_res")
p1 = add(p1, ffn_sub(h, name="s1"))

h = query_merge(b0, p1, name="l1_attn_res")
p1 = add(p1, attn_sub(h, name="s2"))

h = query_merge(b0, p1, name="l1_ffn_res")
b1 = add(p1, ffn_sub(h, name="s3"))

h = query_merge(b0, b1, name="l2_attn_res")
p2 = attn_sub(h, name="s4")

h = query_merge(b0, b1, p2, name="l2_ffn_res")
p2 = add(p2, ffn_sub(h, name="s5"))

h = query_merge(b0, b1, p2, name="l3_attn_res")
p2 = add(p2, attn_sub(h, name="s6"))

h = query_merge(b0, b1, p2, name="l3_ffn_res")
b2 = add(p2, ffn_sub(h, name="s7"))

h = query_merge(b0, b1, b2, name="final_res")
rms_norm(h, name="final_norm")
linear({dim}, bias=False, name="head")
"""


def _copy_attnres_weights(
    ref: _RefBlockAttnResNetwork, hndl_model: nn.Module,
) -> list[tuple[nn.Parameter, nn.Parameter, str]]:
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]] = []

    def pair(ref_p: nn.Parameter, hndl_p: nn.Parameter, label: str) -> None:
        with torch.no_grad():
            ref_p.copy_(hndl_p)
        pairs.append((ref_p, hndl_p, label))

    for idx in range(8):
        pair(ref.norms[idx].weight, hndl_model[f"s{idx}_norm"].weight, f"s{idx}.norm")
        sub_ref = ref.sublayers[idx]
        sub_hndl = hndl_model[f"s{idx}_sub"]
        if isinstance(sub_ref, _RefCausalRoPEAttention):
            _copy_attn_weights(sub_ref, sub_hndl)
            for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
                pairs.append((getattr(sub_ref, pname).weight, getattr(sub_hndl, pname).weight, f"s{idx}.{pname}"))
        else:
            _copy_swiglu_weights(sub_ref, sub_hndl)
            for pname in ("gate", "up", "down"):
                pairs.append((getattr(sub_ref, pname).weight, getattr(sub_hndl, pname).weight, f"s{idx}.{pname}"))

    for name in ref.res_names:
        pair(ref.depth_attn[name].query, hndl_model[name].query, f"{name}.query")

    pair(ref.final_norm.weight, hndl_model["final_norm"].weight, "final_norm")
    pair(ref.head.weight, hndl_model["head"].weight, "head")
    assert len(pairs) == len(list(ref.parameters())) == len(list(hndl_model.parameters()))
    return pairs


@pytest.mark.parametrize("device", DEVICES)
def test_kimi_block_attnres_paper_parity(device):
    b, t, d, heads, ffn_hidden = 2, 8, 32, 4, 64
    plan = resolve(_attnres_hndl_source(dim=d, heads=heads, ffn_hidden=ffn_hidden),
                   input_shape=("B", t, d), output_shape=("B", t, d))
    hndl_model = build(plan, device=device, initialization_seed=19)
    ref_model = _RefBlockAttnResNetwork(d, heads, ffn_hidden).to(device)

    # 1. Verify exact zero-init uniform pooling invariant before randomizing pseudo-queries.
    for name in ref_model.res_names:
        torch.testing.assert_close(hndl_model[name].query, torch.zeros(d, device=device))
    _copy_attnres_weights(ref_model, hndl_model)
    x_init = torch.randn(b, t, d, device=device)
    with torch.no_grad():
        torch.testing.assert_close(hndl_model(x_init), ref_model(x_init), rtol=1e-4, atol=1e-4)

    # 2. Randomize pseudo-queries to exercise non-uniform content-dependent depth routing
    #    and verify exact forward + backward (parameter & input) gradient parity.
    gen_rng = torch.Generator(device=device).manual_seed(42)
    with torch.no_grad():
        for name in ref_model.res_names:
            hndl_model[name].query.copy_(torch.randn(d, device=device, generator=gen_rng) * 0.6)
    param_pairs = _copy_attnres_weights(ref_model, hndl_model)

    x_hndl = torch.randn(b, t, d, device=device, requires_grad=True)
    x_ref = x_hndl.detach().clone().requires_grad_()
    y_hndl = hndl_model(x_hndl)
    y_ref = ref_model(x_ref)
    torch.testing.assert_close(y_hndl, y_ref, rtol=1e-4, atol=1e-4)

    grad_out = torch.randn_like(y_hndl)
    y_hndl.backward(grad_out)
    y_ref.backward(grad_out)

    torch.testing.assert_close(x_hndl.grad, x_ref.grad, rtol=2e-4, atol=2e-4)
    for ref_p, hndl_p, label in param_pairs:
        assert hndl_p.grad is not None and ref_p.grad is not None, f"missing grad for {label}"
        torch.testing.assert_close(
            hndl_p.grad, ref_p.grad, rtol=2e-4, atol=2e-4,
            msg=lambda msg, lbl=label: f"AttnRes param grad mismatch at {lbl}:\n{msg}",
        )

    # 3. Streaming (InferenceCache) + prepared execution + standalone codegen parity.
    hndl_model.eval()
    x_eval = torch.randn(b, t, d, device=device)
    with torch.no_grad():
        expected = hndl_model(x_eval)
        fast = hndl_model.prepare()
        torch.testing.assert_close(fast(x_eval), expected, rtol=1e-4, atol=1e-4)

        cache = InferenceCache(max_seq_len=t)
        streamed = torch.cat([hndl_model(chunk, cache=cache) for chunk in x_eval.split((3, 1, 2, 2), dim=1)], dim=1)
        torch.testing.assert_close(streamed, expected, rtol=2e-4, atol=2e-4)

    if device == "cpu":
        ns: dict[str, object] = {}
        exec(plan.to_python_source(), ns)
        gen = ns["Model"]().eval()
        gen.load_state_dict(hndl_model.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(gen(x_eval), expected, rtol=1e-5, atol=1e-5)
