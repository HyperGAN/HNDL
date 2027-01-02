"""Comprehensive unit tests for Track 2E: hadamard, linear weight_quant/allow_nd,
quantize absmax, sdpa/attention sinks + chunk_size + fwAD fix,
block_sparse_attention staircase/neighborhood/v_head_dim, and moe weight_position='pre'.
"""

import math

import pytest
import torch
from torch import nn
from torch.autograd import forward_ad
from torch.nn import functional as F

from hndl import HNDLError, ResolvedPlan, align_plans, ops, prepare_for_export, resolve, resolve_callable
from hndl.operators.attention import Attention
from hndl.operators.block_sparse_attention import (
    BlockSparseAttention,
    _neighborhood_allowed,
    _reference as bsa_reference,
    _staircase_allowed,
)
from hndl.operators.hadamard import Hadamard, _reference as hadamard_reference
from hndl.operators.linear import Linear
from hndl.operators.moe import MixtureOfExperts
from hndl.operators.quantize import Quantize
from hndl.operators.sdpa import SDPA
from hndl.torch import InferenceCache, build

from .conftest import DEVICES


def _tol(device, dtype=torch.float32):
    if dtype == torch.float64:
        return {"atol": 1e-10, "rtol": 1e-9}
    if dtype in (torch.float16, torch.bfloat16):
        return {"atol": 2e-2, "rtol": 2e-2}
    if device == "cuda:0":
        return {"atol": 1e-4, "rtol": 1e-4}
    return {"atol": 1e-5, "rtol": 1e-5}


def _standalone(plan, ref_model, device):
    ns = {}
    exec(plan.to_python_source(), ns)
    gen = ns["Model"]().to(device=device).eval()
    gen.load_state_dict(ref_model.state_dict())
    return gen


# ===========================================================================
# 1. hadamard@1
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [
    (3, 1),
    (3, 2),
    (3, 16),
    (2, 5, 32),
    (2, 4, 6, 16),
    (2, 2, 3, 4, 8),
])
def test_hadamard_exact_orthogonality_involutivity_bwd_and_fwad(device, shape):
    dtype = torch.float64 if device == "cpu" else torch.float32
    tol = _tol(device, dtype)
    torch.manual_seed(101)
    mod = Hadamard().to(device=device, dtype=dtype)
    ref = hadamard_reference(mod)

    x = torch.randn(*shape, device=device, dtype=dtype)
    xa = x.clone().requires_grad_()
    xr = x.clone().requires_grad_()

    ya = mod(xa)
    yr = ref(xr)
    torch.testing.assert_close(ya, yr, **tol)

    # Exact involutory: H(H(x)) == x
    torch.testing.assert_close(mod(ya), xa, **tol)
    # Exact orthogonality: ||H x|| == ||x|| and <H x, H z> == <x, z>
    torch.testing.assert_close(ya.norm(dim=-1), xa.norm(dim=-1), **tol)
    z = torch.randn_like(x)
    torch.testing.assert_close((mod(x) * mod(z)).sum(dim=-1), (x * z).sum(dim=-1), **tol)

    # Backward gradient parity
    w = torch.randn_like(ya)
    (ya * w).sum().backward()
    (yr * w).sum().backward()
    torch.testing.assert_close(xa.grad, xr.grad, **tol)

    # fwAD parity: <dy, w> == <dx, grad_x>
    dx = torch.randn_like(x)
    with forward_ad.dual_level():
        dy = mod(forward_ad.make_dual(x, dx))
        yp, yt = forward_ad.unpack_dual(dy)
    torch.testing.assert_close(yp, ya.detach(), **tol)
    torch.testing.assert_close((yt * w).sum(), (xa.grad * dx).sum(), **tol)

    # Empty batch
    empty = mod(x[:0])
    assert empty.shape == (0, *shape[1:])


@pytest.mark.parametrize("device", DEVICES)
def test_hadamard_compile_export_codegen_streaming_profile_and_errors(device):
    plan = resolve(
        'hadamard(name="h0")\nlinear(16, bias=False, name="p")\nhadamard(name="h1")',
        input_shape=("B", 8, 16),
        output_shape=("B", 8, 16),
    )
    native = resolve_callable(
        lambda x: ops.hadamard(ops.linear(ops.hadamard(x, name="h0"), 16, bias=False, name="p"), name="h1"),
        input_shape=("B", 8, 16),
        output_shape=("B", 8, 16),
    )
    assert native.semantic_digest == plan.semantic_digest
    assert ResolvedPlan.from_json(plan.to_json()).semantic_digest == plan.semantic_digest

    # Analytical O(D log D) FLOPs and stateless matching
    prof = plan.profile(batch_size=2)
    assert prof["h0"].total_parameters == 0
    assert prof["h0"].kv_cache_bytes == 0
    assert prof["h0"].forward_flops == 2 * 8 * 16 * (4 + 1)

    plan2 = resolve('linear(16, bias=False, name="p")', input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    assert len(align_plans(plan, plan2).matches) == 1

    # Backward shape inference & non-power-of-2 rejection
    inferred = resolve("linear()\nhadamard()", input_shape=("B", 6), output_shape=("B", 8))
    assert inferred.nodes[0].args["out_features"] == 8
    for bad_d in (3, 6, 12, 24):
        with pytest.raises(HNDLError, match="E_CONSTRAINT"):
            resolve("hadamard()", input_shape=("B", bad_d), output_shape=("B", bad_d))

    # Build, prepare, export, compile, standalone codegen
    model = build(plan, device=device, initialization_seed=5).eval()
    x = torch.randn(2, 8, 16, device=device)
    tol = _tol(device)
    with torch.no_grad():
        eager = model(x)
        prepared = model.prepare()
        exported = prepare_for_export(model, example_inputs=x)
        compiled = torch.compile(exported, fullgraph=True)
        standalone = _standalone(plan, model, device)
        torch.testing.assert_close(prepared(x), eager, **tol)
        torch.testing.assert_close(exported(x), eager, **tol)
        torch.testing.assert_close(compiled(x), eager, **tol)
        torch.testing.assert_close(standalone(x), eager, **tol)

    # Tokenwise InferenceCache streaming parity
    stream_plan = resolve(
        'hadamard()\nattention(2, causal=True, rope=True, bias=False)\nhadamard()',
        input_shape=("B", 8, 16),
        output_shape=("B", 8, 16),
    )
    sm = build(stream_plan, device=device, initialization_seed=7).eval()
    cache = InferenceCache(max_seq_len=16)
    with torch.no_grad():
        full = sm(x)
        chunks = [sm(x[:, :3], cache=cache)]
        for t in range(3, 8):
            chunks.append(sm(x[:, t : t + 1], cache=cache))
        torch.testing.assert_close(torch.cat(chunks, dim=1), full, **tol)

    # Reduced precision on CUDA
    if device == "cuda:0":
        for dt in (torch.float16, torch.bfloat16):
            xh = x.to(dt)
            hm = Hadamard().to(device=device, dtype=dt)
            yh = hm(xh)
            assert yh.dtype == dt and yh.isfinite().all()
            torch.testing.assert_close(hm(yh), xh, atol=2e-2, rtol=2e-2)


# ===========================================================================
# 2. linear weight_quant & allow_nd (since="0.21.0")
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("weight_quant", ["ternary_absmean", "int8_absmax", "int4_absmax"])
@pytest.mark.parametrize("bias", [False, True])
def test_linear_weight_quant_ste_export_folding_and_codegen(device, weight_quant, bias):
    tol = _tol(device)
    plan = resolve(
        f'linear(16, bias={bias}, weight_quant="{weight_quant}", name="lin")',
        input_shape=("B", 6, 12),
        output_shape=("B", 6, 16),
    )
    assert plan.nodes[0].args["weight_quant"] == weight_quant
    assert ResolvedPlan.from_json(plan.to_json()).semantic_digest == plan.semantic_digest

    model = build(plan, device=device, initialization_seed=17)
    lin = model["lin"]
    assert isinstance(lin, Linear)

    torch.manual_seed(18)
    x = torch.randn(2, 6, 12, device=device, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    w_ref = lin.weight.detach().clone().requires_grad_()
    b_ref = lin.bias.detach().clone().requires_grad_() if bias else None

    # Textbook STE reference
    if weight_quant == "ternary_absmean":
        scale = w_ref.abs().mean().clamp(min=1e-5)
        w_q_val = torch.round(w_ref / scale).clamp(-1.0, 1.0) * scale
        # Ternary level invariant: every entry of effective_weight in {-scale, 0, +scale}
        eff = lin.effective_weight().detach()
        ratio = eff / scale.detach()
        torch.testing.assert_close(ratio, torch.round(ratio).clamp(-1.0, 1.0), atol=1e-5, rtol=1e-5)
    elif weight_quant == "int8_absmax":
        scale = w_ref.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0
        w_q_val = torch.round(torch.clamp(w_ref / scale, -127.0, 127.0)) * scale
    else:
        scale = w_ref.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 7.0
        w_q_val = torch.round(torch.clamp(w_ref / scale, -7.0, 7.0)) * scale
    w_ste = w_ref + (w_q_val - w_ref).detach()

    yh = model(x)
    yr = F.linear(x_ref, w_ste, b_ref)
    torch.testing.assert_close(yh, yr, **tol)

    g = torch.randn_like(yh)
    (yh * g).sum().backward()
    (yr * g).sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad, **tol)
    torch.testing.assert_close(lin.weight.grad, w_ref.grad, **tol)
    if bias:
        torch.testing.assert_close(lin.bias.grad, b_ref.grad, **tol)

    # fwAD check through quantized linear
    dx = torch.randn_like(x)
    with forward_ad.dual_level():
        dy = lin(forward_ad.make_dual(x.detach(), dx))
        yp, yt = forward_ad.unpack_dual(dy)
    torch.testing.assert_close(yp, yh.detach(), **tol)
    torch.testing.assert_close((yt * g).sum(), (x.grad * dx).sum(), **tol)

    # prepare_for_export(fold_weights=True) folds quantized weights into plain nn.Linear
    model.eval()
    raw_before = lin.weight.detach().clone()
    exported = prepare_for_export(model, example_inputs=x.detach(), fold_weights=True)
    assert type(exported["lin"]) is nn.Linear
    torch.testing.assert_close(exported["lin"].weight, lin.effective_weight().detach(), **tol)
    # Live model raw weights stay untouched
    assert torch.equal(lin.weight.detach(), raw_before)

    # Standalone codegen must NOT drop weight_quant
    standalone = _standalone(plan, model, device)
    assert getattr(standalone.nodes["n_lin"], "weight_quant", "none") == weight_quant
    with torch.no_grad():
        eager = model(x.detach())
        torch.testing.assert_close(exported(x.detach()), eager, **tol)
        torch.testing.assert_close(standalone(x.detach()), eager, **tol)


@pytest.mark.parametrize("device", DEVICES)
def test_linear_allow_nd_and_legacy_omission_and_errors(device):
    # Legacy omission check
    default_plan = resolve("linear(8)", input_shape=("B", 4), output_shape=("B", 8))
    explicit_default = resolve(
        'linear(8, weight_quant="none", allow_nd=False)', input_shape=("B", 4), output_shape=("B", 8)
    )
    assert "weight_quant" not in default_plan.nodes[0].args
    assert "allow_nd" not in default_plan.nodes[0].args
    assert default_plan.semantic_digest == explicit_default.semantic_digest

    # Default rank-4 guard preserved
    with pytest.raises(HNDLError, match="E_CONSTRAINT.*flatten"):
        resolve("linear(8)", input_shape=("B", 4, 4, 6), output_shape=("B", 4, 4, 8))

    # allow_nd=True works across rank 4 and rank 5
    for shape_in, shape_out in [
        (("B", 4, 4, 6), ("B", 4, 4, 8)),
        (("B", 2, 3, 4, 6), ("B", 2, 3, 4, 8)),
    ]:
        p = resolve("linear(8, allow_nd=True)", input_shape=shape_in, output_shape=shape_out)
        m = build(p, device=device, initialization_seed=3).eval()
        x = torch.randn(2, *shape_in[1:], device=device, requires_grad=True)
        y = m(x)
        assert y.shape == (2, *shape_out[1:])
        torch.testing.assert_close(y, F.linear(x, m["n0"].weight, m["n0"].bias), **_tol(device))
        y.square().mean().backward()
        assert x.grad is not None and m["n0"].weight.grad is not None
        standalone = _standalone(p, m, device)
        with torch.no_grad():
            torch.testing.assert_close(standalone(x.detach()), y.detach(), **_tol(device))

    # Invalid argument combinations
    for src in [
        'linear(8, weight_quant="ternary_absmean", spectral_norm=True)',
        'linear(8, weight_quant="ternary_absmean", equalized=True)',
        'linear(8, weight_quant="int8_absmax", weight_norm="l2_in")',
        'linear(8, weight_quant="invalid")',
    ]:
        with pytest.raises(HNDLError, match="E_ARGUMENT"):
            resolve(src, input_shape=("B", 4), output_shape=("B", 8))


# ===========================================================================
# 3. quantize(mode="absmax", bits=...) (since="0.21.0")
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("shape", [(3, 12), (2, 6, 16), (2, 3, 4, 8)])
def test_quantize_absmax_ste_indices_fwad_and_zero_stability(device, bits, shape):
    dtype = torch.float64 if device == "cpu" else torch.float32
    tol = _tol(device, dtype)
    q_max = float((1 << (bits - 1)) - 1)
    eps = 1e-5

    mod = Quantize(mode="absmax", bits=bits, eps=eps, return_indices=True).to(device=device, dtype=dtype)
    torch.manual_seed(23)
    x = torch.randn(*shape, device=device, dtype=dtype, requires_grad=True)
    xr = x.detach().clone().requires_grad_()

    out, idx = mod(x)
    scale = xr.abs().amax(dim=-1, keepdim=True).clamp(min=eps) / q_max
    q_int = torch.round(torch.clamp(xr / scale, -q_max, q_max))
    out_r = xr + (q_int * scale - xr).detach()

    torch.testing.assert_close(out, out_r, **tol)
    assert idx.dtype == torch.int64 and idx.shape == shape
    assert torch.equal(idx, q_int.to(torch.int64))
    assert idx.min().item() >= -q_max and idx.max().item() <= q_max

    # Exact identity STE backward gradient: x.grad == g
    g = torch.randn_like(out)
    (out * g).sum().backward()
    torch.testing.assert_close(x.grad, g, **tol)

    # fwAD identity STE tangent
    dx = torch.randn_like(x)
    with forward_ad.dual_level():
        dy, _ = mod(forward_ad.make_dual(x.detach(), dx))
        yp, yt = forward_ad.unpack_dual(dy)
    torch.testing.assert_close(yp, out.detach(), **tol)
    torch.testing.assert_close(yt, dx, **tol)

    # Zero-input stability
    z = torch.zeros(*shape, device=device, dtype=dtype)
    zo, zi = mod(z)
    assert zo.isfinite().all() and torch.equal(zo, z) and torch.equal(zi, torch.zeros_like(zi))


def test_quantize_absmax_plan_legacy_profile_streaming_and_errors():
    base = resolve('quantize("bsq")', input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    explicit = resolve('quantize("bsq", bits=8)', input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    assert "bits" not in base.nodes[0].args
    assert base.semantic_digest == explicit.semantic_digest

    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve('quantize("bsq", bits=4)', input_shape=("B", 8, 16), output_shape=("B", 8, 16))

    p = resolve('quantize("absmax", bits=4, name="q")', input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    prof = p.profile(batch_size=2)
    assert prof["q"].total_parameters == 0
    assert prof["q"].forward_flops == 6 * 2 * 8 * 16


# ===========================================================================
# 4. sdpa & attention: attention_sinks, chunk_size, and fwAD fix
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("heads,kv_heads", [(4, 4), (4, 2)])
@pytest.mark.parametrize("window_size,chunk_size", [(0, 0), (4, 0), (0, 4)])
def test_sdpa_and_attention_sinks_and_chunk_fwd_bwd_and_streaming(device, heads, kv_heads, window_size, chunk_size):
    tol = _tol(device)
    torch.manual_seed(31)
    b, t, d = 2, 10, 32  # non-divisible by chunk_size=4!
    hd = d // heads
    kv_dim = kv_heads * hd

    # 1) SDPA with attention_sinks=True + chunk/window
    sdpa_plan = resolve(
        f'q = linear(x, {d}, bias=False, name="q")\n'
        f'k = linear(x, {kv_dim}, bias=False, name="k")\n'
        f'v = linear(x, {kv_dim}, bias=False, name="v")\n'
        f'sdpa(q, k, v, {heads}, kv_heads={kv_heads}, causal=True, window_size={window_size}, '
        f'chunk_size={chunk_size}, attention_sinks=True, name="s")',
        input_shape=("B", t, d),
        output_shape=("B", t, d),
    )
    sdpa_m = build(sdpa_plan, device=device, initialization_seed=33)
    with torch.no_grad():
        sdpa_m["s"].sinks.copy_(torch.linspace(-1.0, 1.5, heads, device=device))

    # Reference check
    x = torch.randn(b, t, d, device=device, requires_grad=True)
    y = sdpa_m(x)
    # Direct manual sink reference
    with torch.no_grad():
        qh = sdpa_m["q"](x.detach()).view(b, t, heads, hd).transpose(1, 2)
        kh = sdpa_m["k"](x.detach()).view(b, t, kv_heads, hd).transpose(1, 2).repeat_interleave(heads // kv_heads, dim=1)
        vh = sdpa_m["v"](x.detach()).view(b, t, kv_heads, hd).transpose(1, 2).repeat_interleave(heads // kv_heads, dim=1)
        scores = (qh @ kh.transpose(-2, -1)) / math.sqrt(hd)
        idx = torch.arange(t, device=device)
        if chunk_size > 0:
            blocked = ((idx[:, None] // chunk_size) != (idx[None, :] // chunk_size)) | (idx[None, :] > idx[:, None])
        elif window_size > 0:
            diff = idx[:, None] - idx[None, :]
            blocked = (diff < 0) | (diff >= window_size)
        else:
            blocked = idx[None, :] > idx[:, None]
        scores = scores.masked_fill(blocked, float("-inf"))
        s_col = sdpa_m["s"].sinks.view(1, heads, 1, 1).expand(b, heads, t, 1)
        probs = torch.cat((scores, s_col), dim=-1).softmax(dim=-1)[..., :-1]
        assert (probs.sum(dim=-1) < 1.0).all()  # sink absorbs strictly positive probability mass
        expected = (probs @ vh).transpose(1, 2).reshape(b, t, d)
    torch.testing.assert_close(y.detach(), expected, **tol)

    y.square().mean().backward()
    assert sdpa_m["s"].sinks.grad is not None and sdpa_m["s"].sinks.grad.abs().sum() > 0

    # Streaming parity across chunk/window boundaries (prefill 5 + 1-by-1 + multi-token chunk 2)
    sdpa_m.eval()
    with torch.no_grad():
        full = sdpa_m(x.detach())
        cache = InferenceCache(max_seq_len=16)
        parts = [sdpa_m(x.detach()[:, :5], cache=cache)]
        parts.append(sdpa_m(x.detach()[:, 5:7], cache=cache))
        for pos in range(7, t):
            parts.append(sdpa_m(x.detach()[:, pos : pos + 1], cache=cache))
        torch.testing.assert_close(torch.cat(parts, dim=1), full, **tol)
        if chunk_size > 0:
            # Verify chunk-reset cache allocates O(chunk_size), NOT O(max_seq_len)
            expected_bytes = 2 * b * kv_heads * chunk_size * hd * 4
            assert cache.allocated_bytes == expected_bytes
            assert sdpa_plan.profile(batch_size=b, cache_capacity=16)["s"].kv_cache_bytes == expected_bytes

        # Export + compile + standalone codegen
        exported = prepare_for_export(sdpa_m, example_inputs=x.detach())
        compiled = torch.compile(exported, fullgraph=True)
        standalone = _standalone(sdpa_plan, sdpa_m, device)
        torch.testing.assert_close(exported(x.detach()), full, **tol)
        torch.testing.assert_close(compiled(x.detach()), full, **tol)
        torch.testing.assert_close(standalone(x.detach()), full, **tol)

    # 2) Attention with attention_sinks=True + chunk/window + rope
    attn_plan = resolve(
        f'attention({heads}, kv_heads={kv_heads}, causal=True, rope=True, window_size={window_size}, '
        f'chunk_size={chunk_size}, attention_sinks=True, name="a")',
        input_shape=("B", t, d),
        output_shape=("B", t, d),
    )
    attn_m = build(attn_plan, device=device, initialization_seed=35)
    with torch.no_grad():
        attn_m["a"].sinks.copy_(torch.linspace(-0.5, 1.0, heads, device=device))
    x2 = torch.randn(b, t, d, device=device, requires_grad=True)
    y2 = attn_m(x2)
    y2.square().mean().backward()
    assert attn_m["a"].sinks.grad is not None and attn_m["a"].sinks.grad.abs().sum() > 0

    attn_m.eval()
    with torch.no_grad():
        full2 = attn_m(x2.detach())
        cache2 = InferenceCache(max_seq_len=16)
        p2 = [attn_m(x2.detach()[:, :3], cache=cache2), attn_m(x2.detach()[:, 3:7], cache=cache2)]
        for pos in range(7, t):
            p2.append(attn_m(x2.detach()[:, pos : pos + 1], cache=cache2))
        torch.testing.assert_close(torch.cat(p2, dim=1), full2, **tol)
        if chunk_size > 0:
            expected_bytes = 2 * b * kv_heads * chunk_size * hd * 4
            assert cache2.allocated_bytes == expected_bytes
        exported2 = prepare_for_export(attn_m, example_inputs=x2.detach())
        standalone2 = _standalone(attn_plan, attn_m, device)
        torch.testing.assert_close(exported2(x2.detach()), full2, **tol)
        torch.testing.assert_close(standalone2(x2.detach()), full2, **tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("kv_heads", [4, 2])
@pytest.mark.parametrize("attention_sinks", [False, True])
def test_sdpa_and_attention_fwad_safe_on_cpu_and_cuda(device, dtype, causal, kv_heads, attention_sinks):
    if dtype == torch.bfloat16 and device == "cpu":
        pytest.skip("bfloat16 fwAD fast check on CUDA")
    tol = _tol(device, dtype)
    torch.manual_seed(41)
    b, t, d, heads = 2, 8, 32, 4
    hd = d // heads

    # SDPA fwAD check (specifically exercises the CUDA Flash/MemEfficient fwAD guard!)
    sdpa = SDPA(heads=heads, kv_heads=kv_heads, causal=causal, attention_sinks=attention_sinks).to(device=device, dtype=dtype)
    q = torch.randn(b, t, d, device=device, dtype=dtype)
    k = torch.randn(b, t, kv_heads * hd, device=device, dtype=dtype)
    v = torch.randn(b, t, kv_heads * hd, device=device, dtype=dtype)
    dq, dk, dv = torch.randn_like(q), torch.randn_like(k), torch.randn_like(v)

    qa, ka, va = (t_.clone().requires_grad_() for t_ in (q, k, v))
    out = sdpa(qa, ka, va)
    w = torch.randn_like(out)
    (out * w).sum().backward()

    with forward_ad.dual_level():
        dy = sdpa(forward_ad.make_dual(q, dq), forward_ad.make_dual(k, dk), forward_ad.make_dual(v, dv))
        yp, yt = forward_ad.unpack_dual(dy)
    assert yp.isfinite().all() and yt.isfinite().all()
    torch.testing.assert_close(yp, out.detach(), **tol)
    n_el = float(out.numel())
    lhs = (yt.float() * w.float()).sum() / n_el
    rhs = (
        (qa.grad.float() * dq.float()).sum()
        + (ka.grad.float() * dk.float()).sum()
        + (va.grad.float() * dv.float()).sum()
    ) / n_el
    torch.testing.assert_close(lhs, rhs, atol=2e-2 if dtype == torch.bfloat16 else 1e-4, rtol=2e-2)

    # Attention fwAD check
    attn = Attention(
        heads=heads, causal=causal, dropout=0.0, bias=False, rope=True, D=d,
        kv_heads=kv_heads, attention_sinks=attention_sinks,
    ).to(device=device, dtype=dtype)
    x = torch.randn(b, t, d, device=device, dtype=dtype)
    dx = torch.randn_like(x)
    xa = x.clone().requires_grad_()
    out_a = attn(xa)
    wa = torch.randn_like(out_a)
    (out_a * wa).sum().backward()
    with forward_ad.dual_level():
        dya = attn(forward_ad.make_dual(x, dx))
        ypa, yta = forward_ad.unpack_dual(dya)
    assert ypa.isfinite().all() and yta.isfinite().all()
    torch.testing.assert_close(ypa, out_a.detach(), **tol)
    n_ela = float(out_a.numel())
    torch.testing.assert_close(
        (yta.float() * wa.float()).sum() / n_ela,
        (xa.grad.float() * dx.float()).sum() / n_ela,
        atol=2e-2 if dtype == torch.bfloat16 else 1e-4,
        rtol=2e-2,
    )


def test_sdpa_and_attention_sinks_chunk_profile_matching_and_errors():
    # Legacy omission
    p_def = resolve("sdpa(x, x, x, 4, causal=True, name='s')", input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    p_exp = resolve(
        "sdpa(x, x, x, 4, causal=True, attention_sinks=False, chunk_size=0, name='s')",
        input_shape=("B", 8, 16),
        output_shape=("B", 8, 16),
    )
    assert p_def.semantic_digest == p_exp.semantic_digest
    assert "attention_sinks" not in p_def.nodes[0].args
    assert "chunk_size" not in p_def.nodes[0].args

    # Matching treats sdpa(attention_sinks=True) as stateful and False as stateless
    p_sink = resolve(
        "sdpa(x, x, x, 4, causal=True, attention_sinks=True, name='s')",
        input_shape=("B", 8, 16),
        output_shape=("B", 8, 16),
    )
    assert p_sink.profile()["s"].total_parameters == 4
    assert p_def.profile()["s"].total_parameters == 0
    assert len(align_plans(p_sink, p_sink).matches) == 1
    assert len(align_plans(p_def, p_def).matches) == 0

    # Mutually exclusive window_size and chunk_size
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("sdpa(x, x, x, 4, causal=True, window_size=4, chunk_size=4)", input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("attention(4, causal=True, window_size=4, chunk_size=4)", input_shape=("B", 8, 16), output_shape=("B", 8, 16))


# ===========================================================================
# 5. block_sparse_attention: staircase, neighborhood, v_head_dim
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("positions,block_size", [(16, 4), (14, 4)])
@pytest.mark.parametrize("heads,kv_heads", [(4, 4), (4, 2)])
def test_bsa_staircase_matches_reference_zero_leakage_and_flex(device, positions, block_size, heads, kv_heads):
    dtype = torch.float64 if device == "cpu" else torch.float32
    tol = _tol(device, dtype)
    torch.manual_seed(51)
    hd = 16  # >=16 & %8==0 for CUDA FlexAttention
    mod = BlockSparseAttention(
        heads=heads, kv_heads=kv_heads, head_dim=hd, pattern="staircase", block_size=block_size, causal=True
    ).to(device=device, dtype=dtype).eval()
    ref = bsa_reference(mod)

    q = torch.randn(2, positions, heads * hd, device=device, dtype=dtype)
    k = torch.randn(2, positions, kv_heads * hd, device=device, dtype=dtype)
    v = torch.randn(2, positions, kv_heads * hd, device=device, dtype=dtype)
    qa, ka, va = (t_.clone().requires_grad_() for t_ in (q, k, v))
    qr, kr, vr = (t_.clone().requires_grad_() for t_ in (q, k, v))

    ya = mod(qa, ka, va)
    yr = ref(qr, kr, vr)
    torch.testing.assert_close(ya, yr, **tol)

    w = torch.randn_like(ya)
    (ya * w).sum().backward()
    (yr * w).sum().backward()
    for a, r in ((qa, qr), (ka, kr), (va, vr)):
        torch.testing.assert_close(a.grad, r.grad, **tol)

    # Strict BD3-LM zero-leakage check:
    # 1) Clean tokens never attend to noisy tokens
    half = positions // 2
    q_p, k_p, v_p = q.clone(), k.clone(), v.clone()
    k_p[:, :half] += 10.0
    v_p[:, :half] += 10.0
    torch.testing.assert_close(mod(q_p, k_p, v_p)[:, half:], ya.detach()[:, half:], **tol)
    # 2) Noisy block 0 never attends to ANY clean token (clean blocks >= 0)
    k_c, v_c = k.clone(), v.clone()
    k_c[:, half:] += 10.0
    v_c[:, half:] += 10.0
    torch.testing.assert_close(mod(q, k_c, v_c)[:, :block_size], ya.detach()[:, :block_size], **tol)

    # Profiler analytical active pairs match exact mask
    plan = resolve(
        f'q = linear(x, {heads * hd}, bias=False)\nk = linear(x, {kv_heads * hd}, bias=False)\n'
        f'v = linear(x, {kv_heads * hd}, bias=False)\n'
        f'block_sparse_attention(q, k, v, {heads}, kv_heads={kv_heads}, pattern="staircase", block_size={block_size}, name="bsa")',
        input_shape=("B", positions, heads * hd),
        output_shape=("B", positions, heads * hd),
    )
    active = int(_staircase_allowed(positions, block_size, "cpu").sum().item())
    assert plan.profile()["bsa"].forward_flops == 1 * heads * active * (4 * hd + 3)

    if device == "cuda:0" and dtype == torch.float32:
        m = build(plan, device=device, initialization_seed=5).eval()
        xin = torch.randn(2, positions, heads * hd, device=device)
        with torch.no_grad():
            eager = m(xin)
            flex_p = m.prepare(attention_backend="flex")
            torch.testing.assert_close(flex_p(xin), eager, atol=2e-4, rtol=2e-4)
            assert m["bsa"]._hndl_attention_backend == "flex"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grid_shape,window_size,stride,dilation", [
    ((8,), (3,), (1,), (1,)),                 # 1D sliding
    ((8, 8), (3, 3), (2, 2), (1, 1)),         # 2D strided
    ((8, 8), (4, 4), (4, 4), (1, 1)),         # 2D blocked (s == w)
    ((8, 8), (3, 3), (1, 1), (2, 2)),         # 2D dilated
    ((3, 4, 4), (2, 3, 3), (1, 2, 2), (1, 1, 1)),  # 3D strided
    ((4, 4, 4), (2, 2, 2), (1, 1, 1), (2, 2, 2)),  # 3D dilated
])
@pytest.mark.parametrize("causal", [False, True])
def test_bsa_neighborhood_1d_2d_3d_matches_reference_profiler_and_flex(
    device, grid_shape, window_size, stride, dilation, causal
):
    dtype = torch.float64 if device == "cpu" else torch.float32
    tol = _tol(device, dtype)
    torch.manual_seed(61)
    heads, kv_heads, hd = 2, 2, 16
    positions = math.prod(grid_shape)

    mod = BlockSparseAttention(
        heads=heads,
        kv_heads=kv_heads,
        head_dim=hd,
        pattern="neighborhood",
        grid_shape=grid_shape,
        window_size=window_size,
        stride=stride,
        dilation=dilation,
        causal=causal,
    ).to(device=device, dtype=dtype).eval()
    ref = bsa_reference(mod)

    q = torch.randn(1, positions, heads * hd, device=device, dtype=dtype)
    k = torch.randn(1, positions, kv_heads * hd, device=device, dtype=dtype)
    v = torch.randn(1, positions, kv_heads * hd, device=device, dtype=dtype)
    qa, ka, va = (t_.clone().requires_grad_() for t_ in (q, k, v))
    qr, kr, vr = (t_.clone().requires_grad_() for t_ in (q, k, v))

    ya = mod(qa, ka, va)
    yr = ref(qr, kr, vr)
    torch.testing.assert_close(ya, yr, **tol)

    w = torch.randn_like(ya)
    (ya * w).sum().backward()
    (yr * w).sum().backward()
    for a, r in ((qa, qr), (ka, kr), (va, vr)):
        torch.testing.assert_close(a.grad, r.grad, **tol)

    # Exact cardinality invariant when causal=False
    allowed = _neighborhood_allowed(grid_shape, window_size, stride, dilation, causal, "cpu")
    assert allowed.diagonal().all()  # always self-inclusive
    if not causal:
        assert (allowed.sum(dim=-1) == math.prod(window_size)).all()

    # Exact analytical FLOPs match dense mask active pairs for both causal=False and causal=True
    plan = resolve(
        f'block_sparse_attention(x, x, x, {heads}, pattern="neighborhood", grid_shape={grid_shape!r}, '
        f'window_size={window_size!r}, stride={stride!r}, dilation={dilation!r}, causal={causal}, name="gna")',
        input_shape=("B", positions, heads * hd),
        output_shape=("B", positions, heads * hd),
    )
    active = int(allowed.sum().item())
    assert plan.profile()["gna"].forward_flops == 1 * heads * active * (4 * hd + 3)

    # Export + FlexAttention on CUDA
    if device == "cuda:0" and dtype == torch.float32:
        m = build(plan, device=device, initialization_seed=9).eval()
        xin = torch.randn(1, positions, heads * hd, device=device)
        with torch.no_grad():
            eager = m(xin)
            exported = prepare_for_export(m, example_inputs=xin)
            assert "_frozen_attn_mask" in exported["gna"]._buffers
            torch.testing.assert_close(exported(xin), eager, **tol)
            flex_p = m.prepare(attention_backend="flex")
            torch.testing.assert_close(flex_p(xin), eager, atol=2e-4, rtol=2e-4)
            assert m["gna"]._hndl_attention_backend == "flex"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pattern,extra,seq_len", [
    ("topk", {"block_size": 1, "top_k": 4, "causal": True}, 12),
    ("staircase", {"block_size": 4, "causal": True}, 16),
    ("neighborhood", {"grid_shape": (4, 4), "window_size": (3, 3), "causal": False}, 16),
])
def test_bsa_decoupled_v_head_dim_and_shared_block_scores(device, pattern, extra, seq_len):
    dtype = torch.float64 if device == "cpu" else torch.float32
    tol = _tol(device, dtype)
    torch.manual_seed(71)
    heads, kv_heads, hd, vhd = 4, 2, 20, 16  # decoupled QK=20 != V=16 (DeepSeek-V3.2 MLA)

    mod = BlockSparseAttention(
        heads=heads, kv_heads=kv_heads, head_dim=hd, v_head_dim=vhd, pattern=pattern, **extra
    ).to(device=device, dtype=dtype).eval()
    ref = bsa_reference(mod)

    q = torch.randn(2, seq_len, heads * hd, device=device, dtype=dtype)
    k = torch.randn(2, seq_len, kv_heads * hd, device=device, dtype=dtype)
    v = torch.randn(2, seq_len, kv_heads * vhd, device=device, dtype=dtype)
    scores = torch.randn(2, 1, seq_len, seq_len, device=device, dtype=dtype) if pattern == "topk" else None

    qa, ka, va = (t_.clone().requires_grad_() for t_ in (q, k, v))
    qr, kr, vr = (t_.clone().requires_grad_() for t_ in (q, k, v))

    ya = mod(qa, ka, va, scores)
    yr = ref(qr, kr, vr, scores)
    assert ya.shape == (2, seq_len, heads * vhd)
    torch.testing.assert_close(ya, yr, **tol)

    w = torch.randn_like(ya)
    (ya * w).sum().backward()
    (yr * w).sum().backward()
    for a, r in ((qa, qr), (ka, kr), (va, vr)):
        torch.testing.assert_close(a.grad, r.grad, **tol)

    # fwAD check with decoupled v_head_dim
    dq, dk, dv = torch.randn_like(q), torch.randn_like(k), torch.randn_like(v)
    with forward_ad.dual_level():
        dy = mod(forward_ad.make_dual(q, dq), forward_ad.make_dual(k, dk), forward_ad.make_dual(v, dv), scores)
        yp, yt = forward_ad.unpack_dual(dy)
    torch.testing.assert_close(yp, ya.detach(), **tol)
    lhs = (yt * w).sum()
    rhs = (qa.grad * dq).sum() + (ka.grad * dk).sum() + (va.grad * dv).sum()
    torch.testing.assert_close(lhs, rhs, **tol)


def test_bsa_new_pattern_validation_and_legacy_omission():
    p_def = resolve(
        'block_sparse_attention(x, x, x, 4, pattern="topk", block_size=4, top_k=2)',
        input_shape=("B", 16, 32),
        output_shape=("B", 16, 32),
    )
    for arg in ("window_size", "stride", "dilation", "v_head_dim"):
        assert arg not in p_def.nodes[0].args

    for src, code in [
        ('block_sparse_attention(x, x, x, 4, pattern="staircase", block_size=4)', "E_CONSTRAINT"),  # odd T=15 below
    ]:
        with pytest.raises(HNDLError, match=code):
            resolve(src, input_shape=("B", 15, 32), output_shape=("B", 15, 32))

    for src in [
        'block_sparse_attention(x, x, x, 4, pattern="staircase", block_size=4, causal=False)',
        'block_sparse_attention(x, x, x, 4, pattern="neighborhood", grid_shape=(4, 4), window_size=(3, 3), stride=(4, 3))',
        'block_sparse_attention(x, x, x, 4, pattern="neighborhood", grid_shape=(4, 4), window_size=(3, 3), dilation=(2, 1))',
        'block_sparse_attention(x, x, x, 4, pattern="neighborhood", grid_shape=(4, 4), window_size=(3,))',
        'block_sparse_attention(x, x, x, 4, pattern="topk", window_size=(3,))',
    ]:
        with pytest.raises(HNDLError, match="E_ARGUMENT"):
            resolve(src, input_shape=("B", 16, 32), output_shape=("B", 16, 32))

    # Downstream decoupled v_head_dim inference (mirrors sdpa: v & out must not lock to Q/K head_dim on pass 1)
    p_decoupled = resolve(
        """
q = linear(x, 80, bias=False)
k = linear(x, 80, bias=False)
v = linear(x, bias=False)
y = block_sparse_attention(q, k, v, 4, pattern="topk", block_size=4, top_k=2)
z = linear(x, 64, bias=False)
add(y, z)
""",
        input_shape=("B", 16, 32),
        output_shape=("B", 16, 64),
    )
    bsa_node = [n for n in p_decoupled.nodes if n.op == "block_sparse_attention@1"][0]
    assert bsa_node.input_shapes["q"] == ("B", 16, 80)
    assert bsa_node.input_shapes["k"] == ("B", 16, 80)
    assert bsa_node.input_shapes["v"] == ("B", 16, 64)
    assert bsa_node.output_shapes["out"] == ("B", 16, 64)
    m_decoupled = build(p_decoupled, device="cpu", initialization_seed=91)
    out_decoupled = m_decoupled(torch.randn(2, 16, 32))
    assert out_decoupled.shape == (2, 16, 64)

    # Static profile state check: cross_attention must not emit spurious sinks
    from hndl.profile import _static_node_state

    p_ca = resolve(
        "cross_attention(x, ctx, 4, bias=False)",
        input_shape={"x": ("B", 8, 32), "ctx": ("B", 6, 32)},
        output_shape=("B", 8, 32),
    )
    ca_node = p_ca.nodes[0]
    assert "sinks" not in _static_node_state(
        "cross_attention", {**ca_node.args, "attention_sinks": True}, ca_node.input_shapes, ca_node.output_shapes
    )[0]
    assert p_ca.profile().total_parameters == sum(p.numel() for p in build(p_ca, device="cpu").parameters())


# ===========================================================================
# 6. moe(weight_position="pre") (since="0.21.0")
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("expert_kind", ["mlp", "swiglu"])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("scoring", ["softmax", "sigmoid"])
@pytest.mark.parametrize("dispatch", ["auto", "sparse", "padded", "dense"])
def test_moe_pre_weight_position_all_dispatches_fwd_bwd_and_export(device, expert_kind, bias, scoring, dispatch):
    tol = _tol(device)
    torch.manual_seed(81)
    d, hidden, experts, top_k = 16, 32, 4, 2
    mod = MixtureOfExperts(
        experts=experts,
        hidden=hidden,
        top_k=top_k,
        activation="silu",
        D=d,
        expert_kind=expert_kind,
        bias=bias,
        scoring=scoring,
        weight_position="pre",
    ).to(device=device)
    mod.configure_dispatch(dispatch)

    x = torch.randn(2, 6, d, device=device, requires_grad=True)
    xr = x.detach().clone().requires_grad_()

    # Independent per-token textbook pre-weighted MoE reference
    flat_r = xr.reshape(-1, d)
    logits = F.linear(flat_r, mod.router.weight)
    vals, idx = torch.topk(logits, top_k, dim=-1)
    if scoring == "sigmoid":
        sc = torch.sigmoid(vals)
        ws = sc / sc.sum(dim=-1, keepdim=True).clamp(min=1e-4)
    else:
        ws = torch.softmax(vals, dim=-1)
    rows = []
    for tok in range(flat_r.shape[0]):
        acc = torch.zeros_like(flat_r[tok])
        for slot in range(top_k):
            e_id = idx[tok, slot].item()
            acc = acc + mod.experts[e_id](flat_r[tok] * ws[tok, slot])
        rows.append(acc)
    yr = torch.stack(rows).reshape(x.shape)
    ya = mod(x)
    torch.testing.assert_close(ya, yr, **tol)

    # Verify pre != post on non-homogeneous SwiGLU (or biased MLP)
    if expert_kind == "swiglu" or bias:
        post_mod = MixtureOfExperts(
            experts=experts, hidden=hidden, top_k=top_k, activation="silu", D=d,
            expert_kind=expert_kind, bias=bias, scoring=scoring, weight_position="post",
        ).to(device=device)
        post_mod.load_state_dict(mod.state_dict())
        assert not torch.allclose(ya.detach(), post_mod(x.detach()), atol=1e-3, rtol=1e-3)

    # Backward parity for input + router + all expert params
    w = torch.randn_like(ya)
    (ya * w).sum().backward()
    g_a = (x.grad.clone(), mod.router.weight.grad.clone())
    mod.zero_grad()
    (yr * w).sum().backward()
    torch.testing.assert_close(g_a[0], xr.grad, **tol)
    torch.testing.assert_close(g_a[1], mod.router.weight.grad, **tol)


@pytest.mark.parametrize("device", DEVICES)
def test_moe_pre_weight_export_compile_codegen_and_legacy_omission(device):
    tol = _tol(device)
    p_def = resolve("moe(4, 16, top_k=2)", input_shape=("B", 6, 8), output_shape=("B", 6, 8))
    p_exp = resolve('moe(4, 16, top_k=2, weight_position="post")', input_shape=("B", 6, 8), output_shape=("B", 6, 8))
    assert "weight_position" not in p_def.nodes[0].args
    assert p_def.semantic_digest == p_exp.semantic_digest

    p_pre = resolve(
        'moe(4, 16, top_k=2, expert_kind="swiglu", bias=True, scoring="sigmoid", weight_position="pre", name="m")',
        input_shape=("B", 6, 8),
        output_shape=("B", 6, 8),
    )
    assert p_pre.nodes[0].args["weight_position"] == "pre"
    assert ResolvedPlan.from_json(p_pre.to_json()).semantic_digest == p_pre.semantic_digest

    m = build(p_pre, device=device, initialization_seed=83).eval()
    x = torch.randn(2, 6, 8, device=device)
    with torch.no_grad():
        eager = m(x)
        prepared = m.prepare()
        exported = prepare_for_export(m, example_inputs=x)
        assert getattr(exported["m"], "_export_stacked", False)
        compiled = torch.compile(exported, fullgraph=True)
        standalone = _standalone(p_pre, m, device)
        torch.testing.assert_close(prepared(x), eager, **tol)
        torch.testing.assert_close(exported(x), eager, **tol)
        torch.testing.assert_close(compiled(x), eager, **tol)
        torch.testing.assert_close(standalone(x), eager, **tol)
