"""Numerics, streaming cache, preparation, profiling, matching, export, and errors for ``linear_attention``."""

import pytest
import torch
from torch.nn import functional as F

from hndl import HNDLError, Registry, align_plans, resolve
from hndl.operators.linear_attention import LinearAttention
from hndl.testing import check_operator
from hndl.torch import DTYPES, InferenceCache, build, parameter_counts, parameter_roles

REGISTRY = Registry.builtins()


def _explicit_reference(module: LinearAttention, x: torch.Tensor) -> torch.Tensor:
    """Quadratic (or step-by-step causal) reference in float64/float32."""
    b, t, _ = x.shape
    h, h_kv, dh = module.heads, module.kv_heads, module.head_dim
    q = F.linear(x, module.q_proj.weight, module.q_proj.bias).view(b, t, h, dh).transpose(1, 2)
    k = F.linear(x, module.k_proj.weight, module.k_proj.bias).view(b, t, h_kv, dh).transpose(1, 2)
    v = F.linear(x, module.v_proj.weight, module.v_proj.bias).view(b, t, h_kv, dh).transpose(1, 2)
    if h_kv != h:
        rep = h // h_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)

    calc = torch.float64 if x.dtype == torch.float64 else torch.float32
    qf, kf, vf = q.to(calc), k.to(calc), v.to(calc)
    if module.feature_map == "relu":
        qf, kf = F.relu(qf), F.relu(kf)
    elif module.feature_map == "elu_plus_one":
        qf, kf = F.elu(qf) + 1.0, F.elu(kf) + 1.0
    else:
        qf, kf = F.silu(qf), F.silu(kf)

    # Explicit quadratic kernel matrix K_ij = phi(q_i) . phi(k_j)
    sim = torch.matmul(qf, kf.transpose(-2, -1))
    if module.causal:
        sim = torch.tril(sim)
    num = torch.matmul(sim, vf)
    den = sim.sum(dim=-1, keepdim=True)
    denom = den.abs().clamp_min(1.0) + module.eps if module.feature_map == "silu" else den + module.eps
    out = (num / denom).to(x.dtype)
    merged = out.transpose(1, 2).reshape(b, t, h * dh)
    return F.linear(merged, module.o_proj.weight, module.o_proj.bias)


def test_passes_standard_operator_checks():
    check_operator(REGISTRY, "linear_attention")


@pytest.mark.parametrize("feature_map", ["relu", "elu_plus_one", "silu"])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("kv_heads", [0, 2, 1])
def test_forward_and_backward_parity_vs_quadratic_reference(device, feature_map, causal, kv_heads):
    torch.manual_seed(11)
    spec = f'linear_attention(4, kv_heads={kv_heads}, feature_map="{feature_map}", causal={causal}, qkv_bias=True, out_bias=True)'
    plan = resolve(spec, input_shape=("B", 10, 32), output_shape=("B", 10, 32))
    model = build(plan, device=device, initialization_seed=3)
    layer = model[plan.nodes[0].id]

    x1 = torch.randn(2, 10, 32, device=device, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    y_actual = layer(x1)
    y_ref = _explicit_reference(layer, x2)
    torch.testing.assert_close(y_actual, y_ref, rtol=1e-4, atol=1e-4)

    grad_out = torch.randn_like(y_actual)
    grads_actual = torch.autograd.grad(
        y_actual, (x1, *layer.parameters()), grad_outputs=grad_out, retain_graph=True
    )
    grads_ref = torch.autograd.grad(y_ref, (x2, *layer.parameters()), grad_outputs=grad_out)
    for ga, gr in zip(grads_actual, grads_ref):
        torch.testing.assert_close(ga, gr, rtol=1e-4, atol=1e-4)


def test_causal_multichunk_parity_above_chunk_boundary(device):
    """Sequence length T=80 (> chunk size 64) matches exact quadratic causal formula."""
    torch.manual_seed(19)
    plan = resolve(
        'linear_attention(4, kv_heads=2, head_dim=6, feature_map="relu", causal=True)',
        input_shape=("B", 80, 24),
        output_shape=("B", 80, 24),
    )
    model = build(plan, device=device, initialization_seed=5)
    layer = model[plan.nodes[0].id]
    x1 = torch.randn(2, 80, 24, device=device, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    y_actual = layer(x1)
    y_ref = _explicit_reference(layer, x2)
    torch.testing.assert_close(y_actual, y_ref, rtol=1e-4, atol=1e-4)

    loss_grad = torch.randn_like(y_actual)
    gx_a, = torch.autograd.grad(y_actual, (x1,), grad_outputs=loss_grad)
    gx_r, = torch.autograd.grad(y_ref, (x2,), grad_outputs=loss_grad)
    torch.testing.assert_close(gx_a, gx_r, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("feature_map", ["relu", "elu_plus_one", "silu"])
@pytest.mark.parametrize("kv_heads", [4, 2])
def test_causal_inference_cache_streaming_parity(device, feature_map, kv_heads):
    torch.manual_seed(23)
    plan = resolve(
        f'linear_attention(4, kv_heads={kv_heads}, feature_map="{feature_map}", causal=True)',
        input_shape=("B", 16, 32),
        output_shape=("B", 16, 32),
    )
    model = build(plan, device=device, initialization_seed=7).eval()
    layer = model[plan.nodes[0].id]
    assert layer._supports_inference_cache is True

    x = torch.randn(2, 16, 32, device=device)
    with torch.no_grad():
        full = model(x=x)["output"]

        # 1) Token-by-token streaming
        cache_tok = InferenceCache(max_seq_len=32)
        tok_outs = [model(x=x[:, t : t + 1, :], cache=cache_tok)["output"] for t in range(16)]
        streamed_tok = torch.cat(tok_outs, dim=1)
        torch.testing.assert_close(streamed_tok, full, rtol=1e-4, atol=1e-4)

        # Verify constant-size [B, kv_heads, D_h, D_h] and [B, kv_heads, D_h] state tensors
        state = cache_tok._states[plan.nodes[0].id]
        assert tuple(state.tensors["S"].shape) == (2, kv_heads, 8, 8)
        assert tuple(state.tensors["z"].shape) == (2, kv_heads, 8)
        assert state.position == 16

        # 2) Prefill (6) + irregular chunk (4) + 1-token steps (6)
        cache_mix = InferenceCache(max_seq_len=32)
        parts = [
            model(x=x[:, 0:6, :], cache=cache_mix)["output"],
            model(x=x[:, 6:10, :], cache=cache_mix)["output"],
        ]
        for t in range(10, 16):
            parts.append(model(x=x[:, t : t + 1, :], cache=cache_mix)["output"])
        streamed_mix = torch.cat(parts, dim=1)
        torch.testing.assert_close(streamed_mix, full, rtol=1e-4, atol=1e-4)


def test_non_causal_disables_inference_cache(device):
    plan = resolve("linear_attention(4, causal=False)", input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    model = build(plan, device=device).eval()
    layer = model[plan.nodes[0].id]
    assert layer._supports_inference_cache is False

    x = torch.randn(2, 4, 16, device=device)
    cache = InferenceCache(max_seq_len=16)
    with torch.no_grad():
        with pytest.raises(HNDLError, match="E_UNSUPPORTED"):
            model(x=x, cache=cache)
        with pytest.raises(HNDLError, match="E_UNSUPPORTED"):
            layer(x, cache=cache, node_id="n0")


@pytest.mark.parametrize("causal", [False, True])
def test_prepared_and_packed_parity(device, causal):
    torch.manual_seed(31)
    plan = resolve(
        f'linear_attention(4, kv_heads=2, feature_map="relu", causal={causal})',
        input_shape=("B", 12, 32),
        output_shape=("B", 12, 32),
    )
    model = build(plan, device=device, initialization_seed=9)
    prepared = model.prepare(pack=True)

    x1 = torch.randn(2, 12, 32, device=device, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y_eager = model(x=x1)["output"]
    y_prep = prepared(x=x2)["output"]
    torch.testing.assert_close(y_prep, y_eager, rtol=1e-5, atol=1e-5)

    g = torch.randn_like(y_eager)
    gx_e, = torch.autograd.grad(y_eager, (x1,), grad_outputs=g)
    gx_p, = torch.autograd.grad(y_prep, (x2,), grad_outputs=g)
    torch.testing.assert_close(gx_p, gx_e, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("causal", [False, True])
def test_standalone_export_parity(causal):
    plan = resolve(
        f'linear_attention(4, kv_heads=2, feature_map="elu_plus_one", causal={causal})',
        input_shape=("B", 12, 32),
        output_shape=("B", 12, 32),
    )
    namespace = {}
    exec(plan.to_python_source(), namespace)
    ref = build(plan, device="cpu", initialization_seed=13).eval()
    exported = namespace["Model"]().eval()
    exported.load_state_dict(ref.state_dict())

    x = torch.randn(2, 12, 32)
    with torch.no_grad():
        torch.testing.assert_close(exported(x), ref(x=x)["output"], rtol=1e-5, atol=1e-5)


def test_profile_matching_and_param_roles():
    plan_nc_a = resolve("linear_attention(4, kv_heads=2)", input_shape=("B", 16, 32), output_shape=("B", 16, 32))
    plan_nc_b = resolve("linear_attention(4, kv_heads=2)", input_shape=("B", 32, 32), output_shape=("B", 32, 32))
    plan_c = resolve("linear_attention(4, kv_heads=2, causal=True)", input_shape=("B", 16, 32), output_shape=("B", 16, 32))

    pa = plan_nc_a.profile(batch_size=2)
    pb = plan_nc_b.profile(batch_size=2)
    pc = plan_c.profile(batch_size=2, cache_capacity=2048)

    model = build(plan_nc_a, device="cpu")
    actual_params = sum(p.numel() for p in model.parameters())
    assert pa.total_parameters == actual_params == sum(parameter_counts(plan_nc_a).values())
    # Exact O(T) linear FLOPs scaling: doubling T doubles FLOPs
    assert pb.forward_flops == 2 * pa.forward_flops
    # Non-causal has 0 cache bytes; causal has constant S + z bytes independent of capacity
    assert pa.kv_cache_bytes == 0
    expected_state = 2 * 2 * (8 * 8 + 8) * 4
    assert pc.kv_cache_bytes == expected_state
    assert plan_c.profile(batch_size=2, cache_capacity=128).kv_cache_bytes == expected_state

    # Parameter roles cover all weights and biases
    roles = parameter_roles(model)
    assert roles
    assert all(r in ("projection_weight", "bias") for r in roles.values())

    # Matching aligns compatible linear_attention and rejects mismatched kv_heads
    aligned = align_plans(plan_nc_a, plan_c)
    assert len(aligned.matches) == 1
    plan_other_kv = resolve("linear_attention(4, kv_heads=1)", input_shape=("B", 16, 32), output_shape=("B", 16, 32))
    mismatched = align_plans(plan_nc_a, plan_other_kv)
    assert len(mismatched.matches) == 0


@pytest.mark.parametrize("feature_map", ["relu", "elu_plus_one", "silu"])
@pytest.mark.parametrize("causal", [False, True])
def test_gradcheck_double(feature_map, causal):
    torch.manual_seed(41)
    module = LinearAttention(heads=2, kv_heads=1, head_dim=4, feature_map=feature_map, causal=causal, D=8).double()
    x = torch.randn(1, 5, 8, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(module, (x,), eps=1e-6, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision is qualified on CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("feature_map", ["relu", "elu_plus_one", "silu"])
@pytest.mark.parametrize("causal", [False, True])
def test_cuda_reduced_precision_fp32_accumulation_stability(dtype, feature_map, causal):
    torch.manual_seed(55)
    plan = resolve(
        f'linear_attention(4, kv_heads=2, feature_map="{feature_map}", causal={causal})',
        input_shape=("B", 32, 32),
        output_shape=("B", 32, 32),
        dtype=dtype,
    )
    model = build(plan, device="cuda:0", initialization_seed=5)
    torch_dtype = DTYPES[dtype]
    # Scale up inputs so naive fp16 QK^T sum would risk overflow; fp32 accumulation stays finite.
    x = torch.randn(2, 32, 32, device="cuda:0", dtype=torch_dtype) * 4.0
    out = model(x=x)["output"]
    assert out.dtype == torch_dtype
    assert out.isfinite().all()


def test_empty_inputs_and_validation_errors():
    module = LinearAttention(heads=2, D=8)
    assert module(torch.empty(0, 4, 8)).shape == (0, 4, 8)
    assert module(torch.empty(2, 0, 8)).shape == (2, 0, 8)

    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("linear_attention(3)", input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("linear_attention(4, kv_heads=3)", input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve('linear_attention(4, feature_map="softmax")', input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("linear_attention(4, eps=0.0)", input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("linear_attention(0)", input_shape=("B", 8, 16), output_shape=("B", 8, 16))
