"""Tests for PaTH Attention (arXiv:2505.16381) optional ports on ``sdpa``."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from torch.autograd import forward_ad

import hndl
from hndl import HNDLError, ResolvedPlan, ops, prepare_for_export, resolve, resolve_callable
from hndl.operators.sdpa import SDPA, _reference
from hndl.torch import InferenceCache, build, network

from .conftest import DEVICES


def _explicit_householder_oracle(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    path_w: torch.Tensor,
    path_beta: torch.Tensor,
    *,
    heads: int,
    kv_heads: int,
    qk_scale: float = 0.0,
    logit_softcap: float = 0.0,
    attn_bias: torch.Tensor | None = None,
    log_decay: torch.Tensor | None = None,
    window_size: int = 0,
    chunk_size: int = 0,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Completely independent textbook PaTH Attention oracle via explicit matrix products
    ``P_{i<-j} = H_i H_{i-1} ... H_{j+1}`` with ``H_tau = I - beta_tau w_tau w_tau^T``.
    """
    b, t, dq = q.shape
    hd = dq // heads
    vhd = v.shape[-1] // kv_heads
    rep = heads // kv_heads
    scale = qk_scale if qk_scale > 0.0 else (1.0 / math.sqrt(hd))
    calc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32

    qh = q.view(b, t, heads, hd).transpose(1, 2).to(calc_dtype)
    kh = k.view(b, t, kv_heads, hd).transpose(1, 2).to(calc_dtype)
    vh = v.view(b, t, kv_heads, vhd).transpose(1, 2)
    wh = path_w.view(b, t, kv_heads, hd).transpose(1, 2).to(calc_dtype)
    bh = path_beta.transpose(1, 2).to(calc_dtype)

    eye = torch.eye(hd, device=q.device, dtype=calc_dtype)
    h_mats = eye - bh[..., None, None] * (wh[..., :, None] * wh[..., None, :])

    rows = []
    for i in range(t):
        p_mat = eye.expand(b, kv_heads, hd, hd).clone()
        cols = [None] * t
        for j in range(i, -1, -1):
            if j < i:
                p_mat = p_mat @ h_mats[:, :, j + 1]
            pk = (p_mat @ kh[:, :, j, :, None]).squeeze(-1)
            pk_h = pk.repeat_interleave(rep, dim=1) if rep > 1 else pk
            cols[j] = (qh[:, :, i] * pk_h).sum(dim=-1) * scale
        for j in range(i + 1, t):
            cols[j] = qh.new_zeros((b, heads))
        rows.append(torch.stack(cols, dim=-1))
    scores = torch.stack(rows, dim=-2) + (wh.sum() + bh.sum()) * 0.0

    if logit_softcap > 0.0:
        scores = logit_softcap * torch.tanh(scores / logit_softcap)

    if attn_bias is not None:
        bias = attn_bias.unsqueeze(1) if attn_bias.ndim == 3 else attn_bias
        scores = scores + bias.to(calc_dtype)

    if log_decay is not None:
        c = torch.cumsum(log_decay.to(calc_dtype), dim=1).transpose(1, 2)
        scores = scores + (c.unsqueeze(-1) - c.unsqueeze(-2))

    idx = torch.arange(t, device=q.device)
    blocked = idx[None, :] > idx[:, None]
    if chunk_size > 0:
        blocked = blocked | ((idx[:, None] // chunk_size) != (idx[None, :] // chunk_size))
    elif window_size > 0:
        blocked = blocked | ((idx[:, None] - idx[None, :]) >= window_size)
    scores = scores.masked_fill(blocked, float("-inf"))

    if sinks is not None:
        sink_logits = sinks.to(calc_dtype).view(1, heads, 1, 1).expand(b, heads, t, 1)
        weights = torch.cat((scores, sink_logits), dim=-1).softmax(dim=-1)[..., :-1]
    else:
        weights = scores.softmax(dim=-1)

    vh_exp = vh.repeat_interleave(rep, dim=1) if rep > 1 else vh
    attended = weights.to(vh_exp.dtype) @ vh_exp
    return attended.transpose(1, 2).reshape(b, t, heads * vhd)


def _precision(device):
    if device == "cpu":
        return torch.float64, {"atol": 1e-10, "rtol": 1e-9}
    return torch.float32, {"atol": 1e-4, "rtol": 1e-4}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seq_len", [1, 2, 7, 32, 40])
@pytest.mark.parametrize(
    "heads,kv_heads,head_dim,v_head_dim",
    [
        (4, 4, 8, 8),
        (4, 2, 8, 8),
        (4, 1, 8, 12),
    ],
)
def test_path_attention_matches_explicit_householder_oracle_fwd_and_bwd(
    device, seq_len, heads, kv_heads, head_dim, v_head_dim
):
    dtype, tol = _precision(device)
    torch.manual_seed(101 + seq_len)
    mod = SDPA(
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        causal=True,
    ).to(device=device, dtype=dtype).eval()
    ref = _reference(mod)

    b = 2
    q = torch.randn(b, seq_len, heads * head_dim, device=device, dtype=dtype)
    k = torch.randn(b, seq_len, kv_heads * head_dim, device=device, dtype=dtype)
    v = torch.randn(b, seq_len, kv_heads * v_head_dim, device=device, dtype=dtype)
    w_raw = torch.randn(b, seq_len, kv_heads, head_dim, device=device, dtype=dtype)
    path_w = torch.nn.functional.normalize(w_raw, dim=-1).reshape(b, seq_len, kv_heads * head_dim)
    path_beta = 2.0 * torch.sigmoid(torch.randn(b, seq_len, kv_heads, device=device, dtype=dtype))

    qa, ka, va, wa, ba = (t.clone().requires_grad_() for t in (q, k, v, path_w, path_beta))
    qo, ko, vo, wo, bo = (t.clone().requires_grad_() for t in (q, k, v, path_w, path_beta))

    out_a = mod(qa, ka, va, path_w=wa, path_beta=ba)
    out_o = _explicit_householder_oracle(qo, ko, vo, wo, bo, heads=heads, kv_heads=kv_heads)
    out_r = ref(q, k, v, path_w=path_w, path_beta=path_beta)

    assert out_a.shape == (b, seq_len, heads * v_head_dim)
    torch.testing.assert_close(out_a, out_o, **tol)
    torch.testing.assert_close(out_a, out_r, **tol)

    grad_w = torch.randn_like(out_a) / math.sqrt(out_a.numel())
    (out_a * grad_w).sum().backward()
    (out_o * grad_w).sum().backward()
    for a, o, label in ((qa, qo, "q"), (ka, ko, "k"), (va, vo, "v"), (wa, wo, "path_w"), (ba, bo, "path_beta")):
        assert a.grad is not None and o.grad is not None
        torch.testing.assert_close(a.grad, o.grad, **tol, msg=f"grad mismatch for {label}")


@pytest.mark.parametrize("device", DEVICES)
def test_path_attention_identity_limit_beta_zero_matches_standard_sdpa(device):
    dtype, tol = _precision(device)
    torch.manual_seed(202)
    b, t, heads, kv_heads, hd = 2, 14, 4, 2, 8
    mod = SDPA(heads=heads, kv_heads=kv_heads, head_dim=hd, v_head_dim=hd, causal=True).to(device=device, dtype=dtype).eval()

    q = torch.randn(b, t, heads * hd, device=device, dtype=dtype)
    k = torch.randn(b, t, kv_heads * hd, device=device, dtype=dtype)
    v = torch.randn(b, t, kv_heads * hd, device=device, dtype=dtype)
    path_w = torch.randn(b, t, kv_heads * hd, device=device, dtype=dtype)
    path_beta = torch.zeros(b, t, kv_heads, device=device, dtype=dtype)

    qp, kp, vp = (x.clone().requires_grad_() for x in (q, k, v))
    qs, ks, vs = (x.clone().requires_grad_() for x in (q, k, v))
    out_path = mod(qp, kp, vp, path_w=path_w, path_beta=path_beta)
    out_std = mod(qs, ks, vs)
    torch.testing.assert_close(out_path, out_std, **tol)

    g = torch.randn_like(out_path)
    (out_path * g).sum().backward()
    (out_std * g).sum().backward()
    for a, s in ((qp, qs), (kp, ks), (vp, vs)):
        torch.testing.assert_close(a.grad, s.grad, **tol)


@pytest.mark.parametrize("device", DEVICES)
def test_path_attention_exact_orthogonal_preservation_at_beta_two(device):
    """At beta_t = 2 and ||w_t||_2 = 1, every H_t = I - 2 w_t w_t^T is orthogonal, so
    ||P_{i<-j} k_j||_2 == ||k_j||_2 for every (i, j) along the entire path."""
    torch.manual_seed(303)
    b, t, heads, kv_heads, hd = 2, 36, 4, 2, 8
    dtype = torch.float64 if device == "cpu" else torch.float32
    atol = 1e-12 if dtype == torch.float64 else 1e-5

    k = torch.randn(b, t, kv_heads * hd, device=device, dtype=dtype)
    v = torch.randn(b, t, kv_heads * hd, device=device, dtype=dtype)
    q = torch.randn(b, t, heads * hd, device=device, dtype=dtype)
    w = torch.nn.functional.normalize(
        torch.randn(b, t, kv_heads, hd, device=device, dtype=dtype), dim=-1
    ).reshape(b, t, kv_heads * hd)
    beta = torch.full((b, t, kv_heads), 2.0, device=device, dtype=dtype)

    # Stream token-by-token through InferenceCache so cache['key'] holds P_{T-1<-j} k_j for all j!
    mod = SDPA(heads=heads, kv_heads=kv_heads, head_dim=hd, v_head_dim=hd, causal=True).to(device=device, dtype=dtype).eval()
    cache = InferenceCache(max_seq_len=t + 4)
    with torch.no_grad():
        for step in range(t):
            mod(
                q[:, step : step + 1],
                k[:, step : step + 1],
                v[:, step : step + 1],
                path_w=w[:, step : step + 1],
                path_beta=beta[:, step : step + 1],
                cache=cache,
                node_id="path_orth",
            )
    transformed_k = cache._states["path_orth"].tensors["key"][..., :t, :]  # [B, kv_heads, T, hd]
    orig_k = k.view(b, t, kv_heads, hd).transpose(1, 2)
    torch.testing.assert_close(
        transformed_k.norm(dim=-1),
        orig_k.norm(dim=-1),
        atol=atol,
        rtol=atol,
    )
    # Also verify pairwise inner-product preservation on keys sharing the same prefix transition:
    # For keys transformed by the same orthogonal matrix P_{T-1<-0}, norm is preserved; additionally
    # verify full-sequence PaTH output matches streamed output at beta=2 across multiple chunks.
    with torch.no_grad():
        full = mod(q, k, v, path_w=w, path_beta=beta)
        cache.reset()
        streamed = torch.cat(
            [
                mod(
                    q[:, s : s + 1],
                    k[:, s : s + 1],
                    v[:, s : s + 1],
                    path_w=w[:, s : s + 1],
                    path_beta=beta[:, s : s + 1],
                    cache=cache,
                    node_id="path_orth",
                )
                for s in range(t)
            ],
            dim=1,
        )
        torch.testing.assert_close(streamed, full, atol=1e-5, rtol=1e-5)


def test_path_attention_non_commutativity_and_state_tracking_sensitivity():
    """Swapping two intermediate Householder reflections (H_1, H_2) strictly changes downstream
    logits/outputs (H_2 H_1 != H_1 H_2 when w_1 and w_2 are neither parallel nor orthogonal),
    unlike commutative relative positional encodings such as RoPE."""
    torch.manual_seed(404)
    b, t, heads, hd = 1, 6, 2, 8
    mod = SDPA(heads=heads, head_dim=hd, v_head_dim=hd, causal=True).double().eval()

    q = torch.randn(b, t, heads * hd, dtype=torch.float64)
    k = torch.randn(b, t, heads * hd, dtype=torch.float64)
    v = torch.randn(b, t, heads * hd, dtype=torch.float64)
    w = torch.nn.functional.normalize(torch.randn(b, t, heads, hd, dtype=torch.float64), dim=-1).reshape(b, t, heads * hd)
    beta = torch.full((b, t, heads), 1.7, dtype=torch.float64)

    w_swap = w.clone()
    w_swap[:, 1], w_swap[:, 2] = w[:, 2].clone(), w[:, 1].clone()
    beta_swap = beta.clone()
    beta_swap[:, 1], beta_swap[:, 2] = beta[:, 2].clone(), beta[:, 1].clone()

    with torch.no_grad():
        out_orig = mod(q, k, v, path_w=w, path_beta=beta)
        out_swap = mod(q, k, v, path_w=w_swap, path_beta=beta_swap)

    # Position 0 is untouched (P_{0<-0} = I).
    torch.testing.assert_close(out_orig[:, 0], out_swap[:, 0], atol=0.0, rtol=0.0)
    # Downstream positions t >= 2 depend on the non-commutative ordered product H_2 H_1 vs H_1 H_2!
    for pos in range(2, t):
        diff = (out_orig[:, pos] - out_swap[:, pos]).abs().max().item()
        assert diff > 1e-3, f"expected non-commutative sensitivity at position {pos}, got diff={diff}"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("window_size,chunk_size", [(0, 0), (4, 0), (0, 5)])
@pytest.mark.parametrize("attention_sinks", [False, True])
@pytest.mark.parametrize("softcap", [0.0, 15.0])
def test_path_attention_composes_with_fox_sinks_window_chunk_softcap_and_bias(
    device, window_size, chunk_size, attention_sinks, softcap
):
    dtype, tol = _precision(device)
    torch.manual_seed(505)
    b, t, heads, kv_heads, hd, vhd = 2, 11, 4, 2, 8, 6
    mod = SDPA(
        heads=heads,
        kv_heads=kv_heads,
        head_dim=hd,
        v_head_dim=vhd,
        causal=True,
        window_size=window_size,
        chunk_size=chunk_size,
        logit_softcap=softcap,
        attention_sinks=attention_sinks,
        qk_scale=0.35,
    ).to(device=device, dtype=dtype).eval()
    if attention_sinks:
        with torch.no_grad():
            mod.sinks.uniform_(-0.5, 0.8)

    q = torch.randn(b, t, heads * hd, device=device, dtype=dtype)
    k = torch.randn(b, t, kv_heads * hd, device=device, dtype=dtype)
    v = torch.randn(b, t, kv_heads * vhd, device=device, dtype=dtype)
    w = torch.nn.functional.normalize(
        torch.randn(b, t, kv_heads, hd, device=device, dtype=dtype), dim=-1
    ).reshape(b, t, kv_heads * hd)
    beta = 2.0 * torch.sigmoid(torch.randn(b, t, kv_heads, device=device, dtype=dtype))
    log_decay = -torch.nn.functional.softplus(torch.randn(b, t, heads, device=device, dtype=dtype))
    attn_bias = torch.randn(b, 1, t, t, device=device, dtype=dtype)

    inputs = (q, k, v, attn_bias, log_decay, w, beta)
    args_a = tuple(x.clone().requires_grad_() for x in inputs)
    args_o = tuple(x.clone().requires_grad_() for x in inputs)
    sinks_o = mod.sinks.detach().clone().requires_grad_() if attention_sinks else None

    out_a = mod(
        args_a[0], args_a[1], args_a[2],
        attn_bias=args_a[3], log_decay=args_a[4], path_w=args_a[5], path_beta=args_a[6],
    )
    out_o = _explicit_householder_oracle(
        args_o[0], args_o[1], args_o[2], args_o[5], args_o[6],
        heads=heads, kv_heads=kv_heads, qk_scale=0.35, logit_softcap=softcap,
        attn_bias=args_o[3], log_decay=args_o[4], window_size=window_size,
        chunk_size=chunk_size, sinks=sinks_o,
    )
    torch.testing.assert_close(out_a, out_o, **tol)

    gw = torch.randn_like(out_a) / math.sqrt(out_a.numel())
    (out_a * gw).sum().backward()
    (out_o * gw).sum().backward()
    for a, o in zip(args_a, args_o):
        torch.testing.assert_close(a.grad, o.grad, **tol)
    if attention_sinks:
        torch.testing.assert_close(mod.sinks.grad, sinks_o.grad, **tol)

    # +inf in strictly upper triangle of attn_bias must remain finite under causal PaTH.
    inf_bias = attn_bias.clone()
    inf_bias[..., torch.ones(t, t, device=device, dtype=torch.bool).triu(1)] = float("inf")
    with torch.no_grad():
        out_inf = mod(q, k, v, attn_bias=inf_bias, log_decay=log_decay, path_w=w, path_beta=beta)
        assert out_inf.isfinite().all()
        torch.testing.assert_close(out_inf, out_a.detach(), **tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_path_attention_fp32_and_bf16_fwd_bwd_on_cpu_and_cuda(device, dtype_name):
    td = getattr(torch, dtype_name)
    src = """
    q = linear(x, 32, bias=False)
    k = linear(x, 16, bias=False)
    v = linear(x, 16, bias=False)
    w = l2_norm(linear(x, 16, bias=False))
    beta = scale(sigmoid(linear(x, 2)), 2.0)
    f = linear(x, 4)
    log_f = scale(softplus(scale(f, -1.0)), -1.0)
    sdpa(q, k, v, 4, kv_heads=2, log_decay=log_f, path_w=w, path_beta=beta, causal=True)
    """
    plan = resolve(src, input_shape=("B", 36, 16), output_shape=("B", 36, 32), dtype=dtype_name)
    model = build(plan, device=device, initialization_seed=606)
    x = torch.randn(2, 36, 16, device=device, dtype=td, requires_grad=True)
    out = model(x=x)["output"]
    assert out.dtype == td and out.isfinite().all()
    out.float().square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()
    for p in model.parameters():
        assert p.grad is not None and p.grad.isfinite().all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize(
    "variant",
    ["path_gqa", "path_fox", "path_fox_sinks_softcap", "path_window", "path_chunk", "path_decoupled_long"],
)
def test_path_attention_inference_cache_streaming_parity(device, prepared, variant):
    sources = {
        "path_gqa": (
            "q = linear(x, 32, bias=False)\nk = linear(x, 16, bias=False)\nv = linear(x, 16, bias=False)\n"
            "w = l2_norm(linear(x, 16, bias=False))\nbeta = scale(sigmoid(linear(x, 2)), 2.0)\n"
            "sdpa(q, k, v, 4, kv_heads=2, path_w=w, path_beta=beta, causal=True, name='core')"
        ),
        "path_fox": (
            "q = linear(x, 32, bias=False)\nk = linear(x, 16, bias=False)\nv = linear(x, 16, bias=False)\n"
            "w = l2_norm(linear(x, 16, bias=False))\nbeta = scale(sigmoid(linear(x, 2)), 2.0)\n"
            "f = linear(x, 4)\nlog_f = scale(softplus(scale(f, -1.0)), -1.0)\n"
            "sdpa(q, k, v, 4, kv_heads=2, log_decay=log_f, path_w=w, path_beta=beta, causal=True, name='core')"
        ),
        "path_fox_sinks_softcap": (
            "q = linear(x, 32, bias=False)\nk = linear(x, 16, bias=False)\nv = linear(x, 16, bias=False)\n"
            "w = l2_norm(linear(x, 16, bias=False))\nbeta = scale(sigmoid(linear(x, 2)), 2.0)\n"
            "f = linear(x, 4)\nlog_f = scale(softplus(scale(f, -1.0)), -1.0)\n"
            "sdpa(q, k, v, 4, kv_heads=2, log_decay=log_f, path_w=w, path_beta=beta, "
            "causal=True, logit_softcap=15.0, attention_sinks=True, name='core')"
        ),
        "path_window": (
            "q = linear(x, 32, bias=False)\nk = linear(x, 16, bias=False)\nv = linear(x, 16, bias=False)\n"
            "w = l2_norm(linear(x, 16, bias=False))\nbeta = scale(sigmoid(linear(x, 2)), 2.0)\n"
            "f = linear(x, 4)\nlog_f = scale(softplus(scale(f, -1.0)), -1.0)\n"
            "sdpa(q, k, v, 4, kv_heads=2, log_decay=log_f, path_w=w, path_beta=beta, "
            "causal=True, window_size=4, name='core')"
        ),
        "path_chunk": (
            "q = linear(x, 32, bias=False)\nk = linear(x, 16, bias=False)\nv = linear(x, 16, bias=False)\n"
            "w = l2_norm(linear(x, 16, bias=False))\nbeta = scale(sigmoid(linear(x, 2)), 2.0)\n"
            "f = linear(x, 4)\nlog_f = scale(softplus(scale(f, -1.0)), -1.0)\n"
            "sdpa(q, k, v, 4, kv_heads=2, log_decay=log_f, path_w=w, path_beta=beta, "
            "causal=True, chunk_size=5, name='core')"
        ),
        "path_decoupled_long": (
            "q = linear(x, 16, bias=False)\nk = linear(x, 8, bias=False)\nv = linear(x, 16, bias=False)\n"
            "w = l2_norm(linear(x, 8, bias=False))\nbeta = scale(sigmoid(linear(x, 2)), 2.0)\n"
            "sdpa(q, k, v, 4, kv_heads=2, path_w=w, path_beta=beta, causal=True, qk_scale=0.5, name='core')"
        ),
    }
    seq_len = 38 if variant == "path_decoupled_long" else 13
    splits = (7, 1, 12, 1, 17) if variant == "path_decoupled_long" else (3, 1, 4, 1, 2, 2)
    cap = seq_len + 8

    model = network(
        sources[variant],
        input_shape=("B", seq_len, 16),
        output_shape=("B", seq_len, 32),
        device=device,
        initialization_seed=707,
    ).eval()
    if variant == "path_fox_sinks_softcap":
        with torch.no_grad():
            model["core"].sinks.uniform_(-0.3, 0.7)
    executor = model.prepare() if prepared else model
    prof = model.plan.profile(batch_size=2, cache_capacity=cap)

    torch.manual_seed(708)
    x = torch.randn(2, seq_len, 16, device=device)
    with torch.no_grad():
        expected = model(x)

        cache = InferenceCache(max_seq_len=cap)
        chunked = torch.cat([executor(part, cache=cache) for part in x.split(splits, dim=1)], dim=1)
        torch.testing.assert_close(chunked, expected, atol=1e-5, rtol=1e-4)
        # PaTH adds ZERO extra state tensors beyond standard KV (+ log_decay if connected).
        assert cache.allocated_bytes == prof.kv_cache_bytes

        cache.reset()
        tok_by_tok = torch.cat([executor(part, cache=cache) for part in x.split(1, dim=1)], dim=1)
        torch.testing.assert_close(tok_by_tok, expected, atol=1e-5, rtol=1e-4)
        assert cache.allocated_bytes == prof.kv_cache_bytes

        # Also verify initial prefill larger than window_size / chunk_size!
        if variant in ("path_window", "path_chunk"):
            cache.reset()
            over_splits = (7, 1, 2, 3)
            over_streamed = torch.cat([executor(part, cache=cache) for part in x.split(over_splits, dim=1)], dim=1)
            torch.testing.assert_close(over_streamed, expected, atol=1e-5, rtol=1e-4)
            assert cache.allocated_bytes == prof.kv_cache_bytes


@pytest.mark.parametrize("device", DEVICES)
def test_path_attention_checkpoint_and_flex_fallback_parity(device):
    src = """
    q = linear(x, 32, bias=False)
    k = linear(x, 16, bias=False)
    v = linear(x, 16, bias=False)
    w = l2_norm(linear(x, 16, bias=False))
    beta = scale(sigmoid(linear(x, 2)), 2.0)
    f = linear(x, 4)
    log_f = scale(softplus(scale(f, -1.0)), -1.0)
    sdpa(q, k, v, 4, kv_heads=2, log_decay=log_f, path_w=w, path_beta=beta, causal=True, name="core")
    """
    plan = resolve(src, input_shape=("B", 12, 16), output_shape=("B", 12, 32))
    m_plain = build(plan, device=device, initialization_seed=515, checkpoint=False)
    m_ckpt = build(plan, device=device, initialization_seed=515, checkpoint=True)

    torch.manual_seed(516)
    x_base = torch.randn(2, 12, 16, device=device)
    x1 = x_base.clone().requires_grad_()
    x2 = x_base.clone().requires_grad_()
    y1 = m_plain(x=x1)["output"]
    y2 = m_ckpt(x=x2)["output"]
    torch.testing.assert_close(y2, y1, atol=1e-5, rtol=1e-5)

    g = torch.randn_like(y1)
    (y1 * g).sum().backward()
    (y2 * g).sum().backward()
    torch.testing.assert_close(x2.grad, x1.grad, atol=1e-5, rtol=1e-5)
    for (n1, p1), (n2, p2) in zip(m_plain.named_parameters(), m_ckpt.named_parameters()):
        assert n1 == n2
        torch.testing.assert_close(p2.grad, p1.grad, atol=1e-5, rtol=1e-5)

    # Prepared with attention_backend="auto" (even on CUDA where FlexAttention is probed) stays exact.
    m_plain.eval()
    prep_auto = m_plain.prepare(attention_backend="auto")
    with torch.no_grad():
        torch.testing.assert_close(prep_auto(x_base), m_plain(x=x_base)["output"], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_path_attention_forward_ad_jvp_matches_finite_differences(device):
    torch.manual_seed(808)
    b, t, heads, kv_heads, hd = 2, 12, 4, 2, 6
    dtype = torch.float64 if device == "cpu" else torch.float32
    mod = SDPA(
        heads=heads,
        kv_heads=kv_heads,
        head_dim=hd,
        v_head_dim=hd,
        causal=True,
        logit_softcap=12.0,
        attention_sinks=True,
    ).to(device=device, dtype=dtype).eval()
    with torch.no_grad():
        mod.sinks.uniform_(-0.2, 0.4)

    q = torch.randn(b, t, heads * hd, device=device, dtype=dtype)
    k = torch.randn(b, t, kv_heads * hd, device=device, dtype=dtype)
    v = torch.randn(b, t, kv_heads * hd, device=device, dtype=dtype)
    w = torch.nn.functional.normalize(
        torch.randn(b, t, kv_heads, hd, device=device, dtype=dtype), dim=-1
    ).reshape(b, t, kv_heads * hd)
    beta = 2.0 * torch.sigmoid(torch.randn(b, t, kv_heads, device=device, dtype=dtype))
    log_decay = -torch.nn.functional.softplus(torch.randn(b, t, heads, device=device, dtype=dtype))

    primals = (q, k, v, log_decay, w, beta)
    tangents = tuple(torch.randn_like(p) * 0.2 for p in primals)
    with forward_ad.dual_level():
        dq, dk, dv, dd, dw, db = (forward_ad.make_dual(p, tg) for p, tg in zip(primals, tangents))
        dual_out = mod(dq, dk, dv, log_decay=dd, path_w=dw, path_beta=db)
        primal, jvp = forward_ad.unpack_dual(dual_out)

    eps = 1e-6 if dtype == torch.float64 else 1e-3
    plus = mod(
        q + eps * tangents[0],
        k + eps * tangents[1],
        v + eps * tangents[2],
        log_decay=log_decay + eps * tangents[3],
        path_w=w + eps * tangents[4],
        path_beta=beta + eps * tangents[5],
    )
    minus = mod(
        q - eps * tangents[0],
        k - eps * tangents[1],
        v - eps * tangents[2],
        log_decay=log_decay - eps * tangents[3],
        path_w=w - eps * tangents[4],
        path_beta=beta - eps * tangents[5],
    )
    fd = (plus - minus) / (2 * eps)
    tol = {"atol": 1e-6, "rtol": 1e-5} if dtype == torch.float64 else {"atol": 3e-3, "rtol": 3e-3}
    torch.testing.assert_close(jvp, fd, **tol)
    torch.testing.assert_close(primal, mod(q, k, v, log_decay=log_decay, path_w=w, path_beta=beta), atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_path_attention_torch_compile_fullgraph_prepare_export_and_codegen(device):
    src = """
    q = linear(x, 32, bias=False)
    k = linear(x, 16, bias=False)
    v = linear(x, 24, bias=False)
    w = l2_norm(linear(x, 16, bias=False))
    beta = scale(sigmoid(linear(x, 2)), 2.0)
    f = linear(x, 4)
    log_f = scale(softplus(scale(f, -1.0)), -1.0)
    sdpa(q, k, v, 4, kv_heads=2, log_decay=log_f, path_w=w, path_beta=beta, causal=True, name="core")
    """
    plan = resolve(src, input_shape=("B", 36, 16), output_shape=("B", 36, 48))
    model = build(plan, device=device, initialization_seed=909).eval()
    x = torch.randn(2, 36, 16, device=device)

    with torch.no_grad():
        ref_out = model(x=x)["output"]
        # prepare()
        prep = model.prepare()
        torch.testing.assert_close(prep(x), ref_out, atol=1e-5, rtol=1e-4)
        # prepare_for_export()
        exp = prepare_for_export(model)
        torch.testing.assert_close(exp(x), ref_out, atol=1e-5, rtol=1e-4)
        # Standalone zero-HNDL Python codegen
        ns = {}
        exec(plan.to_python_source(), ns)
        gen = ns["Model"]().to(device=device).eval()
        gen.load_state_dict(model.state_dict())
        torch.testing.assert_close(gen(x), ref_out, atol=1e-5, rtol=1e-4)

        # torch.compile(fullgraph=True) directly on exported module & SDPA core
        compiled = torch.compile(exp, fullgraph=True)
        torch.testing.assert_close(compiled(x), ref_out, atol=1e-4, rtol=1e-4)

    # Profile: PaTH FLOPs > non-PaTH FLOPs, 0 parameters, 0 extra KV bytes.
    prof_path = plan.profile(batch_size=2, cache_capacity=64)
    src_nopath = """
    q = linear(x, 32, bias=False)
    k = linear(x, 16, bias=False)
    v = linear(x, 24, bias=False)
    f = linear(x, 4)
    log_f = scale(softplus(scale(f, -1.0)), -1.0)
    sdpa(q, k, v, 4, kv_heads=2, log_decay=log_f, causal=True, name="core")
    """
    prof_base = resolve(src_nopath, input_shape=("B", 36, 16), output_shape=("B", 36, 48)).profile(
        batch_size=2, cache_capacity=64
    )
    assert prof_path["core"].total_parameters == 0
    assert prof_path["core"].forward_flops > prof_base["core"].forward_flops
    assert prof_path["core"].kv_cache_bytes == prof_base["core"].kv_cache_bytes
    assert ResolvedPlan.from_json(plan.to_json()).semantic_digest == plan.semantic_digest
    assert hndl.parameter_roles(model["core"]) == {}


def test_path_attention_bidirectional_shape_inference_and_native_python_parity():
    src = """
    q = linear(x, 32, bias=False)
    k = linear(x, bias=False)
    v = linear(x, bias=False)
    w = l2_norm(linear(x, bias=False))
    beta = scale(sigmoid(linear(x)), 2.0)
    sdpa(q, k, v, 4, kv_heads=2, path_w=w, path_beta=beta, causal=True)
    """
    plan = resolve(src, input_shape=("B", 8, 16), output_shape=("B", 8, 24))
    assert plan.nodes[1].output_shapes["out"] == ("B", 8, 16)  # k: 2 * 8
    assert plan.nodes[2].output_shapes["out"] == ("B", 8, 12)  # v: 2 * 6
    assert plan.nodes[3].output_shapes["out"] == ("B", 8, 16)  # path_w linear: 2 * 8
    assert plan.nodes[5].output_shapes["out"] == ("B", 8, 2)   # path_beta linear: kv_heads=2

    def fn(x):
        q = ops.linear(x, 32, bias=False)
        k = ops.linear(x, bias=False)
        v = ops.linear(x, bias=False)
        w = ops.l2_norm(ops.linear(x, bias=False))
        beta = ops.scale(ops.sigmoid(ops.linear(x)), 2.0)
        return ops.sdpa(q, k, v, 4, kv_heads=2, path_w=w, path_beta=beta, causal=True)

    native = resolve_callable(fn, input_shape=("B", 8, 16), output_shape=("B", 8, 24))
    assert native.semantic_digest == plan.semantic_digest


@pytest.mark.parametrize(
    "src,in_shape,out_shape,code",
    [
        # Half-specified path_w without path_beta
        (
            "sdpa(q, k, v, 4, kv_heads=2, path_w=w, causal=True)",
            {"q": ("B", 4, 16), "k": ("B", 4, 8), "v": ("B", 4, 8), "w": ("B", 4, 8)},
            ("B", 4, 16),
            "E_ARGUMENT",
        ),
        # Half-specified path_beta without path_w
        (
            "sdpa(q, k, v, 4, kv_heads=2, path_beta=b, causal=True)",
            {"q": ("B", 4, 16), "k": ("B", 4, 8), "v": ("B", 4, 8), "b": ("B", 4, 2)},
            ("B", 4, 16),
            "E_ARGUMENT",
        ),
        # causal=False rejected with PaTH ports
        (
            "sdpa(q, k, v, 4, kv_heads=2, path_w=w, path_beta=b, causal=False)",
            {"q": ("B", 4, 16), "k": ("B", 4, 8), "v": ("B", 4, 8), "w": ("B", 4, 8), "b": ("B", 4, 2)},
            ("B", 4, 16),
            "E_ARGUMENT",
        ),
        # Cross-attention T_q != T_kv rejected
        (
            "sdpa(q, k, v, 4, kv_heads=2, path_w=w, path_beta=b, causal=True)",
            {"q": ("B", 4, 16), "k": ("B", 6, 8), "v": ("B", 6, 8), "w": ("B", 6, 8), "b": ("B", 6, 2)},
            ("B", 4, 16),
            "E_CONSTRAINT",
        ),
        # Wrong path_w width (doesn't match kv_heads * head_dim)
        (
            "sdpa(q, k, v, 4, kv_heads=2, path_w=w, path_beta=b, causal=True)",
            {"q": ("B", 4, 16), "k": ("B", 4, 8), "v": ("B", 4, 8), "w": ("B", 4, 12), "b": ("B", 4, 2)},
            ("B", 4, 16),
            "E_CONSTRAINT",
        ),
        # Wrong path_beta width (heads instead of kv_heads)
        (
            "sdpa(q, k, v, 4, kv_heads=2, path_w=w, path_beta=b, causal=True)",
            {"q": ("B", 4, 16), "k": ("B", 4, 8), "v": ("B", 4, 8), "w": ("B", 4, 8), "b": ("B", 4, 4)},
            ("B", 4, 16),
            "E_CONSTRAINT",
        ),
        # Wrong path_w rank
        (
            "sdpa(q, k, v, 4, kv_heads=2, path_w=w, path_beta=b, causal=True)",
            {"q": ("B", 4, 16), "k": ("B", 4, 8), "v": ("B", 4, 8), "w": ("B", 8), "b": ("B", 4, 2)},
            ("B", 4, 16),
            "E_RANK",
        ),
        # Wrong path_w rank with matching axis-1 length (must report E_RANK, not IndexError)
        (
            "sdpa(q, k, v, 4, kv_heads=2, path_w=w, path_beta=b, causal=True)",
            {"q": ("B", 4, 16), "k": ("B", 4, 8), "v": ("B", 4, 8), "w": ("B", 4), "b": ("B", 4, 2)},
            ("B", 4, 16),
            "E_RANK",
        ),
        # Wrong path_beta rank
        (
            "sdpa(q, k, v, 4, kv_heads=2, path_w=w, path_beta=b, causal=True)",
            {"q": ("B", 4, 16), "k": ("B", 4, 8), "v": ("B", 4, 8), "w": ("B", 4, 8), "b": ("B", 4)},
            ("B", 4, 16),
            "E_RANK",
        ),
        # Wrong path_w sequence length
        (
            "sdpa(q, k, v, 4, kv_heads=2, path_w=w, path_beta=b, causal=True)",
            {"q": ("B", 4, 16), "k": ("B", 4, 8), "v": ("B", 4, 8), "w": ("B", 5, 8), "b": ("B", 4, 2)},
            ("B", 4, 16),
            "E_CONSTRAINT",
        ),
    ],
)
def test_path_attention_validation_errors(src, in_shape, out_shape, code):
    with pytest.raises(HNDLError) as exc:
        resolve(src, input_shape=in_shape, output_shape=out_shape)
    assert exc.value.code == code


def test_path_attention_direct_module_runtime_validation():
    mod_causal = SDPA(heads=4, kv_heads=2, head_dim=4, v_head_dim=4, causal=True)
    mod_noncausal = SDPA(heads=4, kv_heads=2, head_dim=4, v_head_dim=4, causal=False)
    q = torch.randn(2, 4, 16)
    k = torch.randn(2, 4, 8)
    v = torch.randn(2, 4, 8)
    w = torch.randn(2, 4, 8)
    b = torch.randn(2, 4, 2)

    with pytest.raises(HNDLError) as exc:
        mod_causal(q, k, v, path_w=w)
    assert exc.value.code == "E_ARGUMENT"

    with pytest.raises(HNDLError) as exc:
        mod_causal(q, k, v, path_beta=b)
    assert exc.value.code == "E_ARGUMENT"

    with pytest.raises(HNDLError) as exc:
        mod_noncausal(q, k, v, path_w=w, path_beta=b)
    assert exc.value.code == "E_ARGUMENT"

    with pytest.raises(HNDLError) as exc:
        mod_causal(q, k, v, path_w=w, path_beta=torch.randn(2, 4, 4))
    assert exc.value.code == "E_CONSTRAINT"

    # Empty batch with PaTH ports still returns empty output cleanly.
    empty_out = mod_causal(
        torch.empty(0, 4, 16),
        torch.empty(0, 4, 8),
        torch.empty(0, 4, 8),
        path_w=torch.empty(0, 4, 8),
        path_beta=torch.empty(0, 4, 2),
    )
    assert empty_out.shape == (0, 4, 16)


def test_legacy_plans_0_6_0_remain_byte_identical():
    fixtures = Path(__file__).resolve().parents[1] / "fixtures" / "plans_0_6_0"
    paths = sorted(fixtures.glob("*.json"))
    assert paths
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        plan = ResolvedPlan.from_json(record["plan"])
        assert plan.to_json() == record["plan"]
        extra = {"input_dtype": record["input_dtype"]} if "input_dtype" in record else {}
        rebuilt = resolve(
            record["source"],
            input_shape=tuple(record["input_shape"]),
            output_shape=tuple(record["output_shape"]),
            **extra,
        )
        saved = json.loads(record["plan"])
        assert rebuilt.semantic_digest == saved["semantic_digest"]
        assert rebuilt.to_json() == record["plan"]
