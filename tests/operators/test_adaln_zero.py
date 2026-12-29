"""Numerics, inference and error codes for the ``adaln_zero`` operator."""

import pytest
import torch
from torch.nn import functional as F

from hndl import HNDLError, Registry, resolve
from hndl.testing import check_operator
from hndl.torch import DTYPES, build, parameter_counts

REGISTRY = Registry.builtins()


def test_passes_standard_operator_checks():
    check_operator(REGISTRY, "adaln_zero")


def test_zero_initialization_invariant(device):
    plan = resolve(
        "c = mean(1)\ncond = linear(c, 16)\nnormed, gate = adaln_zero(x, cond)\nlinear(normed, 10)",
        input_shape=("B", 8, 32),
        output_shape=("B", 8, 10),
    )
    model = build(plan, device=device)
    adaln = model[plan.nodes[2].id]
    assert torch.all(adaln.modulation.weight == 0)
    assert torch.all(adaln.modulation.bias == 0)

    x = torch.randn(2, 8, 32, device=device)
    cond = torch.randn(2, 16, device=device)
    out, gate = adaln(x, cond)
    # At initialization, scale=0, shift=0, gate=0
    expected_norm = F.layer_norm(x, (32,), eps=adaln.eps)
    torch.testing.assert_close(out, expected_norm)
    torch.testing.assert_close(gate, torch.zeros_like(x))


def test_modulation_matches_handwritten_formula(device):
    plan = resolve(
        "c = mean(1)\ncond = linear(c, 24)\nnormed, gate = adaln_zero(x, cond)\nmul(normed, gate)",
        input_shape=("B", 5, 16),
        output_shape=("B", 5, 16),
    )
    model = build(plan, device=device)
    adaln = model[plan.nodes[2].id]
    with torch.no_grad():
        adaln.modulation.weight.normal_()
        adaln.modulation.bias.normal_()

    x = torch.randn(3, 5, 16, device=device)
    cond = torch.randn(3, 24, device=device)
    out, gate = adaln(x, cond)

    params = adaln.modulation(F.silu(cond))
    shift, scale, gate_expected = params.chunk(3, dim=-1)
    normed = F.layer_norm(x, (16,), eps=adaln.eps)
    expected_out = (1.0 + scale.unsqueeze(1)) * normed + shift.unsqueeze(1)
    expected_gate = gate_expected.unsqueeze(1).expand_as(x)

    torch.testing.assert_close(out, expected_out)
    torch.testing.assert_close(gate, expected_gate)


def test_parameter_counts():
    plan = resolve(
        "c = mean(1)\ncond = linear(c, 32)\nnormed, gate = adaln_zero(x, cond)\nmul(normed, gate)",
        input_shape=("B", 10, 64),
        output_shape=("B", 10, 64),
    )
    # D_cond=32, D=64 -> 32 * (3 * 64) + (3 * 64) = 6144 + 192 = 6336
    assert parameter_counts(plan)[plan.nodes[2].id] == 6336


@pytest.mark.parametrize("eps", [0.0, -1e-5])
def test_invalid_eps_raises_argument_error(eps):
    with pytest.raises(HNDLError, match="E_ARGUMENT.*eps"):
        resolve(
            f"c = mean(1)\ncond = linear(c, 16)\nnormed, gate = adaln_zero(x, cond, eps={eps})\nmul(normed, gate)",
            input_shape=("B", 8, 32),
            output_shape=("B", 8, 32),
        )


def test_gradcheck_double(device):
    from hndl.operators.adaln_zero import AdaLNZero

    module = AdaLNZero(eps=1e-5, D=8, D_cond=12).double().to(device)
    with torch.no_grad():
        module.modulation.weight.normal_()
        module.modulation.bias.normal_()

    x = torch.randn(2, 4, 8, dtype=torch.float64, device=device, requires_grad=True)
    cond = torch.randn(2, 12, dtype=torch.float64, device=device, requires_grad=True)
    assert torch.autograd.gradcheck(module, (x, cond), eps=1e-6, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision is qualified on CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_reduced_precision_on_cuda(dtype):
    plan = resolve(
        "c = mean(1)\ncond = linear(c, 16)\nnormed, gate = adaln_zero(x, cond)\nmul(normed, gate)",
        input_shape=("B", 6, 16),
        output_shape=("B", 6, 16),
        dtype=dtype,
    )
    model = build(plan, device="cuda:0")
    torch_dtype = DTYPES[dtype]
    x = torch.randn(2, 6, 16, device="cuda:0", dtype=torch_dtype)
    out = model(x=x)["output"]
    assert out.dtype == torch_dtype
    assert out.isfinite().all()


@pytest.mark.parametrize("gate_enabled", [True, False])
def test_rank3_per_token_conditioning_parity_and_backward(device, gate_enabled):
    if gate_enabled:
        src = "normed, gate = adaln_zero(x, cond)\nmul(normed, gate)"
    else:
        src = "adaln_zero(x, cond, gate=False)"
    plan = resolve(
        src,
        input_shape={"x": ("B", 6, 16), "cond": ("B", 6, 24)},
        output_shape=("B", 6, 16),
    )
    model = build(plan, device=device)
    adaln = model[plan.nodes[0].id]

    # Zero-initialization invariant for rank-3 per-token conditioning
    x = torch.randn(2, 6, 16, device=device)
    cond = torch.randn(2, 6, 24, device=device)
    expected_norm = F.layer_norm(x, (16,), eps=adaln.eps)
    if gate_enabled:
        out0, gate0 = adaln(x, cond)
        torch.testing.assert_close(out0, expected_norm)
        torch.testing.assert_close(gate0, torch.zeros_like(x))
    else:
        out0 = adaln(x, cond)
        torch.testing.assert_close(out0, expected_norm)

    # Non-zero weights: exact per-token modulation parity + backward grads
    torch.manual_seed(17)
    with torch.no_grad():
        adaln.modulation.weight.normal_()
        adaln.modulation.bias.normal_()

    x1 = torch.randn(2, 6, 16, device=device, requires_grad=True)
    c1 = torch.randn(2, 6, 24, device=device, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    c2 = c1.detach().clone().requires_grad_(True)

    params = F.linear(F.silu(c2), adaln.modulation.weight, adaln.modulation.bias)
    normed_ref = F.layer_norm(x2, (16,), eps=adaln.eps)
    if gate_enabled:
        out_a, gate_a = adaln(x1, c1)
        shift, scale, gate_r = params.chunk(3, dim=-1)
        out_r = (1.0 + scale) * normed_ref + shift
        torch.testing.assert_close(out_a, out_r)
        torch.testing.assert_close(gate_a, gate_r)
        loss_a = (out_a * gate_a).sum()
        loss_r = (out_r * gate_r).sum()
    else:
        out_a = adaln(x1, c1)
        shift, scale = params.chunk(2, dim=-1)
        out_r = (1.0 + scale) * normed_ref + shift
        torch.testing.assert_close(out_a, out_r)
        loss_a = out_a.square().sum()
        loss_r = out_r.square().sum()

    grads_a = torch.autograd.grad(loss_a, (x1, c1, adaln.modulation.weight, adaln.modulation.bias))
    grads_r = torch.autograd.grad(loss_r, (x2, c2, adaln.modulation.weight, adaln.modulation.bias))
    for ga, gr in zip(grads_a, grads_r):
        torch.testing.assert_close(ga, gr)


def test_rank3_gradcheck_double(device):
    from hndl.operators.adaln_zero import AdaLNZero

    module = AdaLNZero(eps=1e-5, D=8, D_cond=12).double().to(device)
    with torch.no_grad():
        module.modulation.weight.normal_()
        module.modulation.bias.normal_()

    x = torch.randn(2, 4, 8, dtype=torch.float64, device=device, requires_grad=True)
    cond = torch.randn(2, 4, 12, dtype=torch.float64, device=device, requires_grad=True)
    assert torch.autograd.gradcheck(module, (x, cond), eps=1e-6, atol=1e-4)


def test_rank3_profile_flops_streaming_export_and_errors(device):
    from hndl.torch import InferenceCache

    plan_r2 = resolve(
        "normed, gate = adaln_zero(x, cond)\nmul(normed, gate)",
        input_shape={"x": ("B", 8, 16), "cond": ("B", 12)},
        output_shape=("B", 8, 16),
    )
    plan_r3 = resolve(
        "normed, gate = adaln_zero(x, cond)\nmul(normed, gate)",
        input_shape={"x": ("B", 8, 16), "cond": ("B", 8, 12)},
        output_shape=("B", 8, 16),
    )
    # Zero new args on rank-2 plan: backward-compatible JSON args unchanged
    assert set(plan_r2.nodes[0].args) == {"eps"}

    # Rank-3 FLOPs scale projection by T=8 tokens instead of 1
    p2 = plan_r2.profile(batch_size=2)
    p3 = plan_r3.profile(batch_size=2)
    # Per-token modulation delta: (T - 1) * B * (2 * D_cond * 3*D + 8 * D_cond)
    expected_delta = (8 - 1) * 2 * (2 * 12 * 48 + 8 * 12)
    assert p3.forward_flops - p2.forward_flops == expected_delta

    # Standalone export parity for rank-3 cond
    ns = {}
    exec(plan_r3.to_python_source(), ns)
    ref = build(plan_r3, device="cpu", initialization_seed=5).eval()
    with torch.no_grad():
        ref[plan_r3.nodes[0].id].modulation.weight.normal_()
        ref[plan_r3.nodes[0].id].modulation.bias.normal_()
    exp = ns["Model"]().eval()
    exp.load_state_dict(ref.state_dict())
    x_cpu = torch.randn(2, 8, 16)
    c_cpu = torch.randn(2, 8, 12)
    torch.testing.assert_close(exp(x_cpu, c_cpu), ref(x=x_cpu, cond=c_cpu)["output"])

    # Streaming parity with rank-3 per-token adaln_zero + causal linear_attention
    stream_plan = resolve(
        "n, g = adaln_zero(x, cond)\na = linear_attention(n, 2, causal=True)\nadd(x, mul(a, g))",
        input_shape={"x": ("B", 8, 16), "cond": ("B", 8, 12)},
        output_shape=("B", 8, 16),
    )
    s_model = build(stream_plan, device=device, initialization_seed=3).eval()
    with torch.no_grad():
        s_model[stream_plan.nodes[0].id].modulation.weight.normal_(0.0, 0.2)
        s_model[stream_plan.nodes[0].id].modulation.bias.normal_(0.0, 0.2)
        x = torch.randn(2, 8, 16, device=device)
        c = torch.randn(2, 8, 12, device=device)
        full = s_model(x=x, cond=c)["output"]
        cache = InferenceCache(max_seq_len=16)
        stepped = torch.cat(
            [s_model(x=x[:, t : t + 1, :], cond=c[:, t : t + 1, :], cache=cache)["output"] for t in range(8)],
            dim=1,
        )
        torch.testing.assert_close(stepped, full, rtol=1e-4, atol=1e-4)

    # Mismatched sequence length or invalid rank raises E_CONSTRAINT
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve(
            "adaln_zero(x, cond, gate=False)",
            input_shape={"x": ("B", 8, 16), "cond": ("B", 6, 12)},
            output_shape=("B", 8, 16),
        )
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve(
            "adaln_zero(x, cond, gate=False)",
            input_shape={"x": ("B", 8, 16), "cond": ("B", 2, 4, 12)},
            output_shape=("B", 8, 16),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision is qualified on CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_rank3_reduced_precision_on_cuda(dtype):
    plan = resolve(
        "normed, gate = adaln_zero(x, cond)\nmul(normed, gate)",
        input_shape={"x": ("B", 6, 16), "cond": ("B", 6, 12)},
        output_shape=("B", 6, 16),
        dtype=dtype,
    )
    model = build(plan, device="cuda:0")
    torch_dtype = DTYPES[dtype]
    x = torch.randn(2, 6, 16, device="cuda:0", dtype=torch_dtype)
    cond = torch.randn(2, 6, 12, device="cuda:0", dtype=torch_dtype)
    out = model(x=x, cond=cond)["output"]
    assert out.dtype == torch_dtype
    assert out.isfinite().all()
