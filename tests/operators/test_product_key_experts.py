"""Brute-force product-key equivalence, million-expert sparsity, streaming, profiling, export, and error codes for ``product_key_experts``."""

import pytest
import torch
from torch.autograd import forward_ad

from hndl import HNDLError, Registry, align_plans, resolve
from hndl.operators.product_key_experts import ProductKeyExperts, _reference as peer_ref
from hndl.testing import available_devices, check_operator
from hndl.torch import DTYPES, InferenceCache, build, parameter_roles

REGISTRY = Registry.builtins()
DEVICES = available_devices()


def test_passes_standard_operator_checks():
    check_operator(REGISTRY, "product_key_experts")


def test_shape_inference_and_validation_errors():
    # Rank-2 and rank-3 bidirectional inference
    plan2 = resolve(
        "linear()\nproduct_key_experts(8, heads=2, top_k=4, key_dim=16)",
        input_shape=("B", 12),
        output_shape=("B", 24),
    )
    assert plan2.nodes[0].args["out_features"] == 24
    assert plan2.nodes[1].output_shapes["out"] == ("B", 24)

    plan3 = resolve(
        "product_key_experts(8, heads=4, top_k=6, key_dim=16)\nlinear(10)",
        input_shape=("B", 6, 20),
        output_shape=("B", 6, 10),
    )
    assert plan3.nodes[0].output_shapes["out"] == ("B", 6, 20)

    # Reject rank-4 image tensors
    with pytest.raises(HNDLError, match="E_RANK"):
        resolve(
            "product_key_experts(4, heads=2, top_k=2, key_dim=8)",
            input_shape=("B", 8, 4, 4),
            output_shape=("B", 8, 4, 4),
        )

    # Reject odd key_dim
    with pytest.raises(HNDLError, match="E_ARGUMENT.*even"):
        resolve(
            "product_key_experts(8, heads=2, top_k=4, key_dim=15)",
            input_shape=("B", 6, 16),
            output_shape=("B", 6, 16),
        )

    # Reject top_k > subkeys**2
    with pytest.raises(HNDLError, match="E_ARGUMENT.*exceed"):
        resolve(
            "product_key_experts(3, heads=2, top_k=10, key_dim=8)",
            input_shape=("B", 6, 16),
            output_shape=("B", 6, 16),
        )

    # Reject subkeys < 2
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve(
            "product_key_experts(1, heads=2, top_k=1, key_dim=8)",
            input_shape=("B", 6, 16),
            output_shape=("B", 6, 16),
        )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("subkeys,top_k", [(4, 3), (4, 6), (8, 8), (16, 6), (32, 8)])
@pytest.mark.parametrize("activation", ["gelu", "silu", "relu"])
@pytest.mark.parametrize("query_norm", ["layer_norm", "rms_norm", "none"])
def test_exact_bruteforce_full_cartesian_forward_and_backward_equivalence(
    device, subkeys, top_k, activation, query_norm
):
    """Prove O(sqrt(N)) 2D product-key top-k equals exact brute-force N-key search in forward & all grads."""
    torch.manual_seed(101)
    d = 16
    heads = 3
    key_dim = 12
    mod_fast = ProductKeyExperts(
        subkeys=subkeys,
        heads=heads,
        top_k=top_k,
        key_dim=key_dim,
        activation=activation,
        query_norm=query_norm,
        D=d,
    ).to(device)
    mod_ref = ProductKeyExperts(
        subkeys=subkeys,
        heads=heads,
        top_k=top_k,
        key_dim=key_dim,
        activation=activation,
        query_norm=query_norm,
        D=d,
    ).to(device)
    mod_ref.load_state_dict(mod_fast.state_dict())

    x_fast = torch.randn(2, 5, d, device=device, requires_grad=True)
    x_ref = x_fast.detach().clone().requires_grad_()

    y_fast = mod_fast(x_fast)
    y_ref = peer_ref(mod_ref)(x_ref)
    torch.testing.assert_close(y_fast, y_ref, atol=1e-5, rtol=1e-5)

    grad_out = torch.randn_like(y_fast)
    y_fast.backward(grad_out)
    y_ref.backward(grad_out)

    torch.testing.assert_close(x_fast.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    for (n1, p1), (n2, p2) in zip(mod_fast.named_parameters(), mod_ref.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-5, rtol=1e-5, msg=f"grad mismatch on {n1}")


@pytest.mark.parametrize("device", DEVICES)
def test_rank2_and_empty_batch_and_reduced_precision(device):
    torch.manual_seed(7)
    mod = ProductKeyExperts(subkeys=8, heads=4, top_k=6, key_dim=16, D=24).to(device)

    # Rank-2 [B, D]
    x2 = torch.randn(4, 24, device=device, requires_grad=True)
    y2 = mod(x2)
    assert y2.shape == (4, 24)
    y2.square().mean().backward()
    assert x2.grad is not None and x2.grad.isfinite().all()

    # Empty batch B=0
    x0 = torch.empty(0, 5, 24, device=device)
    assert mod(x0).shape == (0, 5, 24)

    # Reduced precision + autocast on CUDA
    if str(device).startswith("cuda"):
        for dtype_name in ("float16", "bfloat16"):
            dt = DTYPES[dtype_name]
            plan = resolve(
                "product_key_experts(16, heads=4, top_k=8, key_dim=16)",
                input_shape=("B", 6, 32),
                output_shape=("B", 6, 32),
                dtype=dtype_name,
            )
            m = build(plan, device=device, initialization_seed=5)
            x = torch.randn(2, 6, 32, device=device, dtype=dt, requires_grad=True)
            y = m(x)
            assert y.dtype == dt and y.isfinite().all()
            y.float().square().mean().backward()
            assert x.grad is not None and x.grad.isfinite().all()

        # Mixed-precision autocast with fp32 weights
        m_fp32 = ProductKeyExperts(subkeys=16, heads=4, top_k=8, key_dim=16, D=32).to(device)
        x_ac = torch.randn(2, 6, 32, device=device, requires_grad=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y_ac = m_fp32(x_ac)
        assert y_ac.isfinite().all()
        y_ac.float().square().mean().backward()
        assert x_ac.grad is not None and x_ac.grad.isfinite().all()


@pytest.mark.parametrize("device", DEVICES)
def test_million_expert_sparse_scalability_and_profile(device):
    """Verify N = 1,048,576 (subkeys=1024) runs cleanly with sparse gradients and exact total vs active profile."""
    plan = resolve(
        "product_key_experts(1024, heads=2, top_k=4, key_dim=8, query_norm=\"rms_norm\", name=\"peer_1m\")",
        input_shape=("B", 2, 4),
        output_shape=("B", 2, 4),
    )
    prof = plan.profile(batch_size=1)
    node_prof = prof["peer_1m"]
    # Router: query_proj (4*16=64) + q_norm (8) + subkeys (2*1024*8=16,384) = 16,456
    # Total tables: 2 * 1,048,576 * 4 = 8,388,608
    # Active tables per token: 2 * (2*4) * 4 = 64
    assert node_prof.total_parameters == 16_456 + 8_388_608
    assert node_prof.active_parameters == 16_456 + 64
    assert node_prof.active_parameters < node_prof.total_parameters * 0.003

    model = build(plan, device=device, initialization_seed=3)
    assert sum(p.numel() for p in model.parameters()) == node_prof.total_parameters
    roles = parameter_roles(model)
    assert roles["nodes.n_peer_1m.query_proj.weight"] == "projection_weight"
    assert roles["nodes.n_peer_1m.q_norm.weight"] == "norm_scale"
    assert roles["nodes.n_peer_1m.keys_a"] == "embedding"
    assert roles["nodes.n_peer_1m.keys_b"] == "embedding"
    assert roles["nodes.n_peer_1m.u_weights"] == "embedding"
    assert roles["nodes.n_peer_1m.v_weights"] == "embedding"

    x = torch.randn(1, 2, 4, device=device, requires_grad=True)
    y = model(x)
    assert y.shape == (1, 2, 4) and y.isfinite().all()
    y.square().mean().backward()
    mod = model["peer_1m"]
    # At most 2 tokens * 2 heads * 4 top_k = 16 expert rows touched out of 1,048,576!
    touched_u = (mod.u_weights.grad.abs().sum(dim=-1) > 0).sum().item()
    touched_v = (mod.v_weights.grad.abs().sum(dim=-1) > 0).sum().item()
    assert 1 <= touched_u <= 16
    assert 1 <= touched_v <= 16


@pytest.mark.parametrize("device", DEVICES)
def test_streaming_inference_cache_parity(device):
    plan = resolve(
        "h = rms_norm(x, name=\"norm1\")\n"
        "a = attention(h, 4, causal=True, rope=True, bias=False, name=\"attn\")\n"
        "r = add(x, a)\n"
        "p = product_key_experts(rms_norm(r, name=\"norm2\"), 16, heads=4, top_k=6, key_dim=16, name=\"peer\")\n"
        "add(r, p)",
        input_shape=("B", 12, 32),
        output_shape=("B", 12, 32),
    )
    model = build(plan, device=device, initialization_seed=19).eval()
    x = torch.randn(2, 12, 32, device=device)
    with torch.no_grad():
        full = model(x)
        cache = InferenceCache(max_seq_len=12)
        chunks = [model(x[:, :5], cache=cache), model(x[:, 5:9], cache=cache)]
        for t_idx in range(9, 12):
            chunks.append(model(x[:, t_idx : t_idx + 1], cache=cache))
        streamed = torch.cat(chunks, dim=1)
        torch.testing.assert_close(streamed, full, atol=1e-5, rtol=1e-5)
        prof = plan.profile(batch_size=2, cache_capacity=12)
        assert cache.allocated_bytes == prof.kv_cache_bytes


@pytest.mark.parametrize("device", DEVICES)
def test_fwad_matching_prepare_export_codegen_and_compile(device):
    plan_a = resolve(
        "product_key_experts(16, heads=4, top_k=6, key_dim=16, name=\"pke\")",
        input_shape=("B", 6, 24),
        output_shape=("B", 6, 24),
    )
    # Changing top_k keeps all parameter shapes identical -> aligns cleanly!
    plan_b = resolve(
        "product_key_experts(16, heads=4, top_k=10, key_dim=16, name=\"pke\")",
        input_shape=("B", 6, 24),
        output_shape=("B", 6, 24),
    )
    aligned_same = align_plans(plan_a, plan_b)
    assert len(aligned_same.matches) == 1 and aligned_same.matches[0].target_node == "pke"

    # Changing subkeys changes parameter shapes -> does NOT match!
    plan_c = resolve(
        "product_key_experts(8, heads=4, top_k=6, key_dim=16, name=\"pke\")",
        input_shape=("B", 6, 24),
        output_shape=("B", 6, 24),
    )
    aligned_diff = align_plans(plan_a, plan_c)
    assert len(aligned_diff.matches) == 0

    model = build(plan_a, device=device, initialization_seed=29).eval()
    x = torch.randn(2, 6, 24, device=device)
    with torch.no_grad():
        eager = model(x)
        torch.testing.assert_close(model.prepare()(x), eager, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(model.prepare_for_export()(x), eager, atol=1e-5, rtol=1e-5)

        ns = {}
        exec(plan_a.to_python_source("StandalonePEER"), ns)
        standalone = ns["StandalonePEER"]().to(device).eval()
        standalone.load_state_dict(model.state_dict())
        torch.testing.assert_close(standalone(x), eager, atol=1e-5, rtol=1e-5)

        compiled = torch.compile(model["pke"], fullgraph=True)
        torch.testing.assert_close(compiled(x), eager, atol=1e-5, rtol=1e-5)

    # fwAD JVP check vs central finite differences in float64
    mod64 = ProductKeyExperts(subkeys=8, heads=2, top_k=4, key_dim=8, D=12).to(device=device, dtype=torch.float64)
    x64 = torch.randn(2, 4, 12, device=device, dtype=torch.float64)
    dx64 = torch.randn_like(x64)
    with forward_ad.dual_level():
        y_dual = mod64(forward_ad.make_dual(x64, dx64))
        primal, tangent = forward_ad.unpack_dual(y_dual)
    eps = 1e-6
    fd = (mod64(x64 + eps * dx64) - mod64(x64 - eps * dx64)) / (2 * eps)
    torch.testing.assert_close(primal, mod64(x64), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(tangent, fd, atol=1e-5, rtol=1e-5)
