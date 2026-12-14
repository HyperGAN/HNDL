"""Numerics, routing semantics, inference, and error codes for the ``moe`` operator."""

import copy

import pytest
import torch
import torch.autograd.forward_ad as fwAD

from hndl import HNDLError, resolve
from hndl.operators._packing import prepare_packed
from hndl.operators import moe as moe_mod
from hndl.operators.moe import MixtureOfExperts, _RoutedLinear, _add_routed_bias, _reference as moe_reference
from hndl.torch import DTYPES, build


def layer(device, *, experts=4, hidden=16, top_k=2, activation="gelu", expert_kind="mlp", bias=True, scoring="softmax", d_model=8, seed=0):
    torch.manual_seed(seed)
    module = MixtureOfExperts(
        experts=experts,
        hidden=hidden,
        top_k=top_k,
        activation=activation,
        expert_kind=expert_kind,
        bias=bias,
        scoring=scoring,
        D=d_model,
    )
    return module.to(device)


def routing(module, flat):
    """Router decisions for already flattened tokens."""
    logits = module.router(flat)
    values, indices = torch.topk(logits, module.top_k, dim=-1)
    if getattr(module, "scoring", "softmax") == "sigmoid":
        scores = torch.sigmoid(values)
        weights = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20)
    else:
        weights = torch.softmax(values, dim=-1)
    return indices, weights


def per_token_reference(module, x):
    """Independent reference: one token at a time, one expert at a time."""
    flat = x.reshape(-1, module.d_model)
    indices, weights = routing(module, flat)
    rows = []
    for token in range(flat.shape[0]):
        total = torch.zeros_like(flat[token])
        for slot in range(module.top_k):
            total = total + weights[token, slot] * module.experts[indices[token, slot]](flat[token])
        rows.append(total)
    return torch.stack(rows).reshape(x.shape)


@pytest.mark.parametrize("shape", [(5, 8), (3, 7, 8)])
def test_forward_matches_a_per_token_dense_reference(device, shape):
    module = layer(device)
    x = torch.randn(*shape, device=device)
    torch.testing.assert_close(module(x), per_token_reference(module, x), atol=1e-5, rtol=1e-5)


def test_gate_weights_are_renormalized_over_the_selection(device):
    module = layer(device, experts=5, top_k=3)
    flat = torch.randn(16, 8, device=device)
    indices, weights = routing(module, flat)
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones(16, device=device))
    assert (weights > 0).all()
    assert all(len(set(row.tolist())) == 3 for row in indices)


def test_top_k_equal_to_experts_is_a_dense_softmax_mixture(device):
    module = layer(device, experts=3, top_k=3)
    x = torch.randn(6, 4, 8, device=device)
    flat = x.reshape(-1, 8)
    gates = torch.softmax(module.router(flat), dim=-1)
    dense = sum(gates[:, index, None] * expert(flat) for index, expert in enumerate(module.experts))
    torch.testing.assert_close(module(x), dense.reshape(x.shape), atol=1e-5, rtol=1e-5)


def test_top_k_one_selects_the_single_argmax_expert(device):
    module = layer(device, experts=4, top_k=1)
    x = torch.randn(9, 8, device=device)
    choice = module.router(x).argmax(dim=-1)
    expected = torch.stack([module.experts[choice[token]](x[token]) for token in range(x.shape[0])])
    torch.testing.assert_close(module(x), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("activation,reference", [
    ("gelu", lambda t: torch.nn.functional.gelu(t)),
    ("gelu_tanh", lambda t: torch.nn.functional.gelu(t, approximate="tanh")),
    ("relu", torch.relu),
    ("silu", torch.nn.functional.silu),
])
def test_every_activation_choice_matches_its_functional_form(device, activation, reference):
    module = layer(device, activation=activation)
    expert = module.experts[0]
    t = torch.randn(7, 8, device=device)
    torch.testing.assert_close(expert(t), expert.down(reference(expert.up(t))))


def test_gradients_reach_exactly_the_routed_experts(device):
    module = layer(device, experts=6, top_k=2, seed=3)
    with torch.no_grad():
        # A router that sends every strictly positive token to experts 0 and 1.
        module.router.weight.zero_()
        module.router.weight[0].fill_(10.0)
        module.router.weight[1].fill_(5.0)
    x = torch.rand(40, 8, device=device).add_(1).requires_grad_()
    selected = set(routing(module, x.detach())[0].flatten().tolist())
    assert selected == {0, 1}
    module(x).square().mean().backward()
    for index, expert in enumerate(module.experts):
        grads = [expert.up.weight.grad, expert.down.weight.grad]
        if index in selected:
            assert all(g is not None and g.abs().sum() > 0 for g in grads), f"expert {index} received no gradient"
        else:
            assert all(g is None or g.abs().sum() == 0 for g in grads), f"unrouted expert {index} received gradient"
    assert module.router.weight.grad is not None and module.router.weight.grad.isfinite().all()
    assert x.grad is not None and x.grad.isfinite().all()


def test_unrouted_tokens_do_not_leak_between_positions(device):
    module = layer(device, experts=3, top_k=1)
    x = torch.randn(4, 5, 8, device=device)
    out = module(x)
    torch.testing.assert_close(module(x[:, :1]), out[:, :1], atol=1e-5, rtol=1e-5)


def test_shapes_resolve_forward_and_backward_through_the_mixture():
    forward = resolve("moe(3, 8, top_k=1)\nlinear()", input_shape=("B", 4, 6), output_shape=("B", 4, 2))
    assert forward.nodes[0].output_shapes["out"] == ("B", 4, 6)
    assert forward.nodes[1].args["in_features"] == 6

    backward = resolve("linear()\nmoe(2, 8)\nrelu()", input_shape=("B", 7), output_shape=("B", 5))
    assert backward.nodes[0].args["out_features"] == 5
    assert backward.nodes[1].input_shapes["x"] == ("B", 5)


@pytest.mark.parametrize("source,code", [
    ("moe(2, 8, top_k=3)", "E_ARGUMENT"),
    ("moe(1, 8, top_k=2)", "E_ARGUMENT"),
    ("moe(0, 8)", "E_ARGUMENT"),
    ("moe(2, 0)", "E_ARGUMENT"),
    ('moe(2, 8, activation="tanh")', "E_ARGUMENT"),
])
def test_invalid_arguments_report_their_codes(source, code):
    with pytest.raises(HNDLError, match=code):
        resolve(source, input_shape=("B", 8), output_shape=("B", 8))


def test_image_tensors_are_rejected_with_a_constraint_error():
    with pytest.raises(HNDLError, match="E_CONSTRAINT.*flatten"):
        resolve("moe(2, 8)", input_shape=("B", 3, 4, 4), output_shape=("B", 3, 4, 4))


def test_built_plan_exposes_router_and_named_expert_parameters(device):
    plan = resolve("moe(3, 16, top_k=2)", input_shape=("B", 5, 8), output_shape=("B", 5, 8))
    model = build(plan, device=device, initialization_seed=1)
    names = dict(model["n0"].named_parameters())
    assert "router.weight" in names and "router.bias" not in names
    for index in range(3):
        for part in ("up", "down"):
            assert f"experts.{index}.{part}.weight" in names and f"experts.{index}.{part}.bias" in names
    assert sum(p.numel() for p in model["n0"].parameters()) == 3 * 8 + 3 * (16 * 8 + 16 + 8 * 16 + 8)
    out = model(x=torch.randn(2, 5, 8, device=device))["output"]
    assert out.shape == (2, 5, 8) and out.isfinite().all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision kernels are qualified on CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_reduced_precision_routing_agrees_with_float32_on_cuda(dtype):
    plan = resolve("moe(4, 16)", input_shape=("B", 6, 8), output_shape=("B", 6, 8), dtype=dtype)
    model = build(plan, device="cuda:0", initialization_seed=7)
    module = model["n0"]
    assert all(p.dtype == DTYPES[dtype] for p in module.parameters())
    x = torch.randn(3, 6, 8, device="cuda:0", dtype=DTYPES[dtype], requires_grad=True)
    out = model(x=x)["output"]
    assert out.dtype == DTYPES[dtype] and out.shape == (3, 6, 8) and out.isfinite().all()
    out.float().square().mean().backward()
    assert x.grad.isfinite().all()
    wide = build(resolve("moe(4, 16)", input_shape=("B", 6, 8), output_shape=("B", 6, 8)),
                 device="cuda:0", initialization_seed=7)["n0"]
    torch.testing.assert_close(out.float(), wide(x.detach().float()), atol=3e-2, rtol=3e-2)


def test_swiglu_expert_architecture_and_numerics(device):
    module = layer(device, experts=3, hidden=16, top_k=2, expert_kind="swiglu", seed=42)
    for expert in module.experts:
        assert hasattr(expert, "gate") and hasattr(expert, "up") and hasattr(expert, "down")
        assert expert.gate.weight.shape == (16, 8)
        assert expert.up.weight.shape == (16, 8)
        assert expert.down.weight.shape == (8, 16)
    x = torch.randn(4, 5, 8, device=device)
    ref = per_token_reference(module, x)
    out = module(x)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def test_sigmoid_scoring_numerics_and_reference_parity(device):
    module = layer(device, experts=4, hidden=16, top_k=2, scoring="sigmoid", seed=99)
    x = torch.randn(3, 7, 8, device=device)
    ref = per_token_reference(module, x)
    out = module(x)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def test_bias_false_experts(device):
    module = layer(device, experts=2, hidden=12, top_k=1, bias=False, expert_kind="mlp")
    for expert in module.experts:
        assert expert.up.bias is None
        assert expert.down.bias is None
    x = torch.randn(2, 4, 8, device=device)
    torch.testing.assert_close(module(x), per_token_reference(module, x), atol=1e-5, rtol=1e-5)

    swiglu_module = layer(device, experts=2, hidden=12, top_k=1, bias=False, expert_kind="swiglu")
    for expert in swiglu_module.experts:
        assert expert.gate.bias is None
        assert expert.up.bias is None
        assert expert.down.bias is None
    torch.testing.assert_close(swiglu_module(x), per_token_reference(swiglu_module, x), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("source,code", [
    ('moe(2, 8, expert_kind="invalid")', "E_ARGUMENT"),
    ('moe(2, 8, scoring="invalid")', "E_ARGUMENT"),
])
def test_invalid_sota_moe_arguments_raise_e_argument(source, code):
    with pytest.raises(HNDLError, match=code):
        resolve(source, input_shape=("B", 8), output_shape=("B", 8))


def test_moe_torch_compile_fullgraph(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    module = layer(device, experts=4, hidden=16, top_k=2, expert_kind="swiglu", scoring="sigmoid")
    x = torch.randn(4, 8, device=device)
    eager_out = module(x)
    compiled = torch.compile(module, backend="eager", fullgraph=True)
    compiled_out = compiled(x)
    torch.testing.assert_close(compiled_out, eager_out, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("d_model,hidden", [
    (10, 16),
    (18, 18),
    (7, 13),
    (11, 17),
])
def test_unaligned_hidden_dimensions_cpu_and_cuda(device, d_model, hidden):
    """Verify that unaligned byte strides fall back cleanly to bmm on CPU and CUDA."""
    module = layer(device, experts=4, hidden=hidden, top_k=2, activation="gelu", d_model=d_model, seed=42)
    x = torch.randn(3, 5, d_model, device=device)
    ref = per_token_reference(module, x)
    out = module(x)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def test_moe_torch_compile_float16_cuda():
    """Verify that MoE compiles under torch.compile in float16 without Dynamo fake tensor crash."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    module = MixtureOfExperts(experts=4, hidden=32, top_k=2, activation="gelu", expert_kind="mlp", D=16).to(
        device="cuda:0", dtype=torch.float16
    )
    x = torch.randn(4, 16, device="cuda:0", dtype=torch.float16)
    eager_out = module(x)
    compiled = torch.compile(module, backend="eager", fullgraph=True)
    compiled_out = compiled(x)
    torch.testing.assert_close(compiled_out, eager_out, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("expert_kind", ["mlp", "swiglu"])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("packed", [False, True])
def test_grouped_moe_forward_and_backward_parity_against_reference(device, expert_kind, bias, dtype, packed):
    """Verify grouped-path MoE forward and all parameter/input gradients match dense reference."""
    torch.manual_seed(17)
    module = MixtureOfExperts(
        experts=6,
        hidden=32,
        top_k=2,
        activation="gelu",
        D=16,
        expert_kind=expert_kind,
        bias=bias,
    ).to(device=device, dtype=dtype)
    with torch.no_grad():
        for p in module.parameters():
            p.normal_(std=0.2)
    ref_module = copy.deepcopy(module)
    if packed:
        prepare_packed(module)

    x = torch.randn(4, 9, 16, device=device, dtype=dtype, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()

    actual = module(x)
    expected = moe_reference(ref_module)(x_ref)
    tol = {"rtol": 1e-4, "atol": 1e-4} if dtype == torch.float32 else {"rtol": 4e-2, "atol": 4e-2}
    torch.testing.assert_close(actual, expected, **tol)

    actual.float().square().mean().backward()
    expected.float().square().mean().backward()
    grad_tol = {"rtol": 2e-4, "atol": 2e-4} if dtype == torch.float32 else {"rtol": 5e-2, "atol": 5e-2}
    torch.testing.assert_close(x.grad, x_ref.grad, **grad_tol)
    for (name, p), (_, q) in zip(module.named_parameters(), ref_module.named_parameters(), strict=True):
        assert p.grad is not None and q.grad is not None, f"missing grad for {name}"
        torch.testing.assert_close(p.grad, q.grad, **grad_tol, msg=f"grad mismatch for {name}")


def test_grouped_moe_large_swiglu_split_branch_parity(device):
    """Exercise the gate_w.numel() > 1_048_576 split-projection grouped SwiGLU bias path."""
    torch.manual_seed(23)
    # 6 * 768 * 256 = 1,179,648 > 1,048,576
    module = MixtureOfExperts(
        experts=6,
        hidden=768,
        top_k=2,
        activation="silu",
        D=256,
        expert_kind="swiglu",
        bias=True,
    ).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        for p in module.parameters():
            p.normal_(std=0.05)
    ref_module = copy.deepcopy(module)
    prepare_packed(module)

    x = torch.randn(2, 4, 256, device=device, dtype=torch.float32, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()

    actual = module(x)
    expected = moe_reference(ref_module)(x_ref)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)

    actual.square().mean().backward()
    expected.square().mean().backward()
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=5e-4, atol=5e-4)
    for (name, p), (_, q) in zip(module.named_parameters(), ref_module.named_parameters(), strict=True):
        assert p.grad is not None and q.grad is not None, f"missing grad for {name}"
        torch.testing.assert_close(p.grad, q.grad, rtol=5e-4, atol=5e-4, msg=f"grad mismatch for {name}")


@pytest.mark.parametrize("expert_kind", ["mlp", "swiglu"])
@pytest.mark.parametrize("pattern", ["middle_only", "edges_only", "skewed"])
def test_grouped_moe_unbalanced_and_zero_token_experts_parity(device, expert_kind, pattern):
    """Verify unbalanced routing and 0-token experts produce exact grads on grouped path."""
    torch.manual_seed(31)
    top_k = 1 if pattern == "middle_only" else 2
    module = MixtureOfExperts(
        experts=6,
        hidden=32,
        top_k=top_k,
        activation="gelu",
        D=16,
        expert_kind=expert_kind,
        bias=True,
    ).to(device=device)
    with torch.no_grad():
        for expert in module.experts:
            for p in expert.parameters():
                p.normal_(std=0.2)
        module.router.weight.zero_()
        if pattern == "middle_only":
            # Only expert 3 receives tokens; start (0,1,2) and end (4,5) experts are empty.
            module.router.weight[3].fill_(10.0)
            active = {3}
        elif pattern == "edges_only":
            # Only experts 0 and 5 receive tokens; middle experts (1,2,3,4) are empty.
            module.router.weight[0].fill_(10.0)
            module.router.weight[5].fill_(8.0)
            active = {0, 5}
        else:
            # Skewed: most tokens hit expert 0 + expert 4, a few hit expert 2, none hit 1,3,5.
            module.router.weight[0, 0] = 20.0
            module.router.weight[4, 1] = 10.0
            module.router.weight[2, 1] = -10.0
            active = {0, 2, 4}
    ref_module = copy.deepcopy(module)
    prepare_packed(module)

    x = torch.rand(24, 16, device=device) + 0.5
    if pattern == "skewed":
        x[:20, 1] = 2.0
        x[20:, 1] = -2.0
    x.requires_grad_(True)
    x_ref = x.detach().clone().requires_grad_()

    actual = module(x)
    expected = moe_reference(ref_module)(x_ref)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(module.router.weight.grad, ref_module.router.weight.grad, rtol=2e-4, atol=2e-4)
    for idx, (e_mod, e_ref) in enumerate(zip(module.experts, ref_module.experts, strict=True)):
        for p, q in zip(e_mod.parameters(), e_ref.parameters(), strict=True):
            if idx not in active:
                assert p.grad is None or p.grad.abs().max().item() == 0.0
            else:
                torch.testing.assert_close(p.grad, q.grad, rtol=2e-4, atol=2e-4)


def test_routed_bias_add_edge_cases_and_chunked_reduction(device, monkeypatch):
    """Cover E=1, N=0, large E, chunked mask path, frozen inputs, non-contiguous grads, inference_mode."""
    torch.manual_seed(41)

    # E=1 fast reduction path
    y1 = torch.randn(17, 16, device=device, requires_grad=True)
    b1 = torch.randn(1, 16, device=device, requires_grad=True)
    ids1 = torch.zeros(17, device=device, dtype=torch.long)
    out1 = _add_routed_bias(y1, b1, ids1)
    grad_out1 = torch.randn_like(out1)
    out1.backward(grad_out1)
    torch.testing.assert_close(out1, y1 + b1)
    torch.testing.assert_close(y1.grad, grad_out1)
    torch.testing.assert_close(b1.grad, grad_out1.sum(dim=0, keepdim=True), rtol=1e-5, atol=1e-5)

    # N=0 empty routes
    y0 = torch.empty(0, 16, device=device, requires_grad=True)
    b0 = torch.randn(6, 16, device=device, requires_grad=True)
    ids0 = torch.empty(0, device=device, dtype=torch.long)
    out0 = _add_routed_bias(y0, b0, ids0)
    assert out0.shape == (0, 16)
    out0.sum().backward()
    assert b0.grad is not None and b0.grad.shape == (6, 16) and b0.grad.abs().max().item() == 0.0

    # Large E (128 experts) with forced multi-chunk mask reduction + non-contiguous grad_output
    monkeypatch.setattr(moe_mod, "_ROUTED_BIAS_MAX_MASK_BYTES", 2048)
    ids_c = torch.randint(0, 128, (300,), device=device).sort().values
    ids_c[ids_c == 7] = 8  # guarantee 0-token expert 7
    y_c = torch.randn(300, 32, device=device, requires_grad=True)
    b_c = torch.randn(128, 32, device=device, requires_grad=True)
    y_r = y_c.detach().clone().requires_grad_()
    b_r = b_c.detach().clone().requires_grad_()
    out_c = _add_routed_bias(y_c, b_c, ids_c)
    out_r = y_r + b_r[ids_c]
    torch.testing.assert_close(out_c, out_r)
    g_raw = torch.randn(300, 64, device=device)
    g_nc = g_raw[:, ::2]  # non-unit stride on both axes
    out_c.backward(g_nc)
    out_r.backward(g_nc)
    torch.testing.assert_close(y_c.grad, y_r.grad)
    torch.testing.assert_close(b_c.grad, b_r.grad, rtol=1e-4, atol=1e-4)
    assert b_c.grad[7].abs().max().item() == 0.0

    # Frozen bias / frozen y
    y_f = torch.randn(12, 16, device=device, requires_grad=True)
    b_f = torch.randn(4, 16, device=device, requires_grad=False)
    ids_f = torch.randint(0, 4, (12,), device=device)
    _add_routed_bias(y_f, b_f, ids_f).square().sum().backward()
    assert y_f.grad is not None and b_f.grad is None

    y_f2 = torch.randn(12, 16, device=device, requires_grad=False)
    b_f2 = torch.randn(4, 16, device=device, requires_grad=True)
    _add_routed_bias(y_f2, b_f2, ids_f).square().sum().backward()
    assert y_f2.grad is None and b_f2.grad is not None

    # Mismatched dtype (bf16 y + fp32 bias)
    y_m = torch.randn(16, 16, device=device, dtype=torch.bfloat16, requires_grad=True)
    b_m = torch.randn(4, 16, device=device, dtype=torch.float32, requires_grad=True)
    ids_m = torch.randint(0, 4, (16,), device=device)
    out_m = _add_routed_bias(y_m, b_m, ids_m)
    assert out_m.dtype == torch.bfloat16
    out_m.float().square().sum().backward()
    assert y_m.grad.dtype == torch.bfloat16 and b_m.grad.dtype == torch.float32

    # inference_mode
    with torch.inference_mode():
        out_inf = _add_routed_bias(y_f.detach(), b_f.detach(), ids_f)
        torch.testing.assert_close(out_inf, y_f.detach() + b_f.detach()[ids_f])


def test_routed_bias_add_gradcheck_gradgradcheck_and_fwad(device, monkeypatch):
    """Verify 1st/2nd-order autograd and forward-mode AD (fwAD + reverse-over-fwAD)."""
    torch.manual_seed(53)
    ids = torch.tensor([0, 0, 2, 2, 2, 5], device=device)
    y = torch.randn(6, 4, device=device, dtype=torch.float64, requires_grad=True)
    b = torch.randn(6, 4, device=device, dtype=torch.float64, requires_grad=True)

    # Also force chunked reduction during gradcheck/gradgradcheck
    monkeypatch.setattr(moe_mod, "_ROUTED_BIAS_MAX_MASK_BYTES", 128)
    assert torch.autograd.gradcheck(lambda yt, bt: _add_routed_bias(yt, bt, ids), (y, b))
    assert torch.autograd.gradgradcheck(lambda yt, bt: _add_routed_bias(yt, bt, ids), (y, b))

    # Forward-mode AD (all dual combinations) + reverse backward on tangent
    for y_dual, b_dual in [(True, False), (False, True), (True, True)]:
        y_a = torch.randn(6, 8, device=device, dtype=torch.float64, requires_grad=True)
        b_a = torch.randn(6, 8, device=device, dtype=torch.float64, requires_grad=True)
        vy = torch.randn_like(y_a)
        vb = torch.randn_like(b_a)
        y_ref = y_a.detach().clone().requires_grad_()
        b_ref = b_a.detach().clone().requires_grad_()
        with fwAD.dual_level():
            yd = fwAD.make_dual(y_a, vy) if y_dual else y_a
            bd = fwAD.make_dual(b_a, vb) if b_dual else b_a
            yd_r = fwAD.make_dual(y_ref, vy) if y_dual else y_ref
            bd_r = fwAD.make_dual(b_ref, vb) if b_dual else b_ref
            out = torch.nn.functional.silu(_add_routed_bias(yd, bd, ids))
            primal, tangent = fwAD.unpack_dual(out)
            out_r = torch.nn.functional.silu(yd_r + bd_r[ids])
            primal_r, tangent_r = fwAD.unpack_dual(out_r)
        torch.testing.assert_close(primal, primal_r)
        torch.testing.assert_close(tangent, tangent_r)
        tangent.square().sum().backward()
        tangent_r.square().sum().backward()
        torch.testing.assert_close(y_a.grad, y_ref.grad)
        torch.testing.assert_close(b_a.grad, b_ref.grad)

    # Primal MixtureOfExperts forward inside an active fwAD dual_level (e.g., conditioning backbone)
    mod = MixtureOfExperts(4, 16, 2, "gelu", D=16, expert_kind="swiglu", bias=True).to(device)
    x_primal = torch.randn(2, 4, 16, device=device, requires_grad=True)
    with fwAD.dual_level():
        out_p = mod(x_primal)
        p_out, t_out = fwAD.unpack_dual(out_p)
    assert t_out is None and p_out.isfinite().all()
    p_out.square().sum().backward()
    assert x_primal.grad is not None and x_primal.grad.isfinite().all()


def test_routed_linear_bias_backward_parity_and_double_backward(device):
    """Verify _RoutedLinear bias backward uses contention-free reduction and passes gradgradcheck."""
    torch.manual_seed(61)
    ids = torch.tensor([0, 2, 1, 0, 2, 1], device=device)
    inp = torch.randn(6, 4, device=device, dtype=torch.float64, requires_grad=True)
    w = torch.randn(4, 5, 4, device=device, dtype=torch.float64, requires_grad=True)
    b = torch.randn(4, 5, device=device, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x, wt, bt: _RoutedLinear.apply(x, wt, ids, bt), (inp, w, b))
    assert torch.autograd.gradgradcheck(lambda x, wt, bt: _RoutedLinear.apply(x, wt, ids, bt), (inp, w, b))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("expert_kind", ["mlp", "swiglu"])
def test_grouped_moe_bf16_torch_compile_fullgraph_backward(expert_kind):
    """Verify grouped bfloat16 MoE with bias=True compiles fullgraph=True and matches eager grads."""
    torch.manual_seed(71)
    module = MixtureOfExperts(
        experts=6, hidden=32, top_k=2, activation="gelu", D=16, expert_kind=expert_kind, bias=True
    ).to(device="cuda:0", dtype=torch.bfloat16)
    ref_module = copy.deepcopy(module)
    x = torch.randn(4, 8, 16, device="cuda:0", dtype=torch.bfloat16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()

    compiled = torch.compile(module, backend="eager", fullgraph=True)
    out = compiled(x)
    ref_out = ref_module(x_ref)
    torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=2e-2)

    out.float().square().mean().backward()
    ref_out.float().square().mean().backward()
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=3e-2, atol=3e-2)
    for (name, p), (_, q) in zip(module.named_parameters(), ref_module.named_parameters(), strict=True):
        assert p.grad is not None and q.grad is not None, f"missing grad for {name}"
        torch.testing.assert_close(p.grad, q.grad, rtol=3e-2, atol=3e-2, msg=f"grad mismatch for {name}")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_routed_bias_backward_cuda_speedup(dtype):
    """Verify routed bias backward avoids atomicAdd serialization on N=77440, E=6, H=256."""
    torch.manual_seed(83)
    device = "cuda:0"
    n_routes, num_experts, hidden = 77440, 6, 256
    expert_ids = torch.randint(0, num_experts, (n_routes,), device=device).sort().values
    y = torch.randn(n_routes, hidden, device=device, dtype=dtype)
    bias_fast = torch.randn(num_experts, hidden, device=device, dtype=dtype, requires_grad=True)
    bias_slow = bias_fast.detach().clone().requires_grad_()
    grad_out = torch.randn(n_routes, hidden, device=device, dtype=dtype)

    # Numerical parity against exact fp32 per-expert sum (naive bf16 atomicAdd swamps at N=77440)
    out_fast = _add_routed_bias(y, bias_fast, expert_ids)
    out_slow = y + bias_slow[expert_ids]
    torch.testing.assert_close(out_fast, out_slow)
    out_fast.backward(grad_out)
    out_slow.backward(grad_out)
    ref_grad = torch.stack(
        [grad_out[expert_ids == e].float().sum(dim=0) for e in range(num_experts)]
    ).to(dtype)
    if dtype == torch.float32:
        torch.testing.assert_close(bias_fast.grad, ref_grad, rtol=1e-4, atol=1e-3)
        torch.testing.assert_close(bias_fast.grad, bias_slow.grad, rtol=1e-4, atol=1e-3)
    else:
        torch.testing.assert_close(bias_fast.grad, ref_grad, rtol=2e-2, atol=2.0)

    # Warmup
    for _ in range(3):
        bias_fast.grad = None
        _add_routed_bias(y, bias_fast, expert_ids).backward(grad_out)
        bias_slow.grad = None
        (y + bias_slow[expert_ids]).backward(grad_out)
    torch.cuda.synchronize()

    iters = 8
    s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s0.record()
    for _ in range(iters):
        bias_slow.grad = None
        (y + bias_slow[expert_ids]).backward(grad_out)
    e0.record()

    s1, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s1.record()
    for _ in range(iters):
        bias_fast.grad = None
        _add_routed_bias(y, bias_fast, expert_ids).backward(grad_out)
    e1.record()
    torch.cuda.synchronize()

    slow_ms = s0.elapsed_time(e0) / iters
    fast_ms = s1.elapsed_time(e1) / iters
    assert fast_ms < slow_ms / 5.0, (
        f"Expected >=5x speedup for routed bias fwd+bwd ({dtype}), got fast={fast_ms:.3f}ms vs slow={slow_ms:.3f}ms"
    )


