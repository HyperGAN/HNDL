"""Numerics, inference and error codes for the ``gated_delta_attention`` operator."""

import pytest
import torch

from hndl import HNDLError, Registry, resolve
from hndl.operators.gated_delta_attention import GatedDeltaAttention
from hndl.testing import check_operator
from hndl.torch import DTYPES, build, parameter_counts

REGISTRY = Registry.builtins()


def test_passes_standard_operator_checks():
    check_operator(REGISTRY, "gated_delta_attention")


def test_channel_decay_runs_and_preserves_shape(device):
    plan = resolve(
        'gated_delta_attention(4, decay_kind="channel", chunk_size=32)',
        input_shape=("B", 16, 64),
        output_shape=("B", 16, 64),
    )
    model = build(plan, device=device)
    x = torch.randn(2, 16, 64, device=device)
    out = model(x=x)["output"]
    assert out.shape == (2, 16, 64)
    assert out.isfinite().all()


def test_head_decay_runs_and_preserves_shape(device):
    plan = resolve(
        'gated_delta_attention(4, decay_kind="head", chunk_size=32)',
        input_shape=("B", 16, 64),
        output_shape=("B", 16, 64),
    )
    model = build(plan, device=device)
    x = torch.randn(2, 16, 64, device=device)
    out = model(x=x)["output"]
    assert out.shape == (2, 16, 64)
    assert out.isfinite().all()


def test_explicit_head_dim_and_conv_disabled(device):
    plan = resolve(
        "gated_delta_attention(2, head_dim=16, conv_size=0, chunk_size=16)",
        input_shape=("B", 12, 32),
        output_shape=("B", 12, 32),
    )
    model = build(plan, device=device)
    x = torch.randn(2, 12, 32, device=device)
    out = model(x=x)["output"]
    assert out.shape == (2, 12, 32)
    assert out.isfinite().all()


def test_parameter_counts_channel_decay():
    plan = resolve(
        'gated_delta_attention(4, decay_kind="channel", chunk_size=32, bias=False)',
        input_shape=("B", 16, 64),
        output_shape=("B", 16, 64),
    )
    assert parameter_counts(plan) == {"n0": 21888}


def test_parameter_counts_head_decay():
    plan = resolve(
        'gated_delta_attention(4, decay_kind="head", conv_size=0, chunk_size=32, bias=False)',
        input_shape=("B", 16, 64),
        output_shape=("B", 16, 64),
    )
    assert parameter_counts(plan) == {"n0": 19012}


def test_heads_not_dividing_d_reports_e_constraint():
    with pytest.raises(HNDLError, match="E_CONSTRAINT.*divide"):
        resolve(
            "gated_delta_attention(5, head_dim=0)",
            input_shape=("B", 16, 64),
            output_shape=("B", 16, 64),
        )


@pytest.mark.parametrize("seq_len", [1, 7, 16, 35, 64, 73])
@pytest.mark.parametrize("decay_kind", ["channel", "head"])
def test_sequential_reference_parity_across_sequence_lengths(device, seq_len, decay_kind):
    plan = resolve(
        f'gated_delta_attention(2, decay_kind="{decay_kind}", chunk_size=16)',
        input_shape=("B", seq_len, 32),
        output_shape=("B", seq_len, 32),
    )
    model = build(plan, device=device)
    module = model[plan.nodes[0].id]
    ref_fn = REGISTRY.get("gated_delta_attention").reference(module)

    x = torch.randn(2, seq_len, 32, device=device)
    actual = module(x)
    expected = ref_fn(x)
    torch.testing.assert_close(actual, expected)


def test_gradcheck_double(device):
    plan = resolve(
        "gated_delta_attention(2, head_dim=4, conv_size=2, chunk_size=4)",
        input_shape=("B", 6, 8),
        output_shape=("B", 6, 8),
    )
    model = build(plan, device=device)
    module = model[plan.nodes[0].id].double()
    x = torch.randn(2, 6, 8, dtype=torch.float64, device=device, requires_grad=True)
    assert torch.autograd.gradcheck(module, (x,), eps=1e-6, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision is qualified on CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_reduced_precision_on_cuda(dtype):
    plan = resolve(
        'gated_delta_attention(4, decay_kind="channel", chunk_size=32)',
        input_shape=("B", 16, 64),
        output_shape=("B", 16, 64),
        dtype=dtype,
    )
    model = build(plan, device="cuda:0")
    torch_dtype = DTYPES[dtype]
    x = torch.randn(2, 16, 64, device="cuda:0", dtype=torch_dtype)
    out = model(x=x)["output"]
    assert out.dtype == torch_dtype
    assert out.isfinite().all()


@pytest.mark.parametrize("decay_kind", ["channel", "head"])
def test_gated_delta_attention_empty_batch(device, decay_kind):
    """Verify that empty batch inputs (b=0) execute cleanly and propagate gradients."""
    layer = GatedDeltaAttention(heads=2, head_dim=16, chunk_size=32, decay_kind=decay_kind, D=32).to(device)
    x = torch.randn(0, 32, 32, device=device, requires_grad=True)
    out = layer(x)
    assert out.shape == (0, 32, 32)
    loss = out.sum()
    loss.backward()
    assert x.grad is not None
    assert x.grad.shape == (0, 32, 32)


@pytest.mark.parametrize("decay_kind", ["channel", "head"])
@pytest.mark.parametrize("a_val", [2.0, 5.0, 10.0])
def test_gated_delta_attention_backward_gradient_stability_under_strong_decay(device, decay_kind, a_val):
    """Verify that strong decay rates (A_log >= 2.0) produce 100% finite gradients."""
    layer = GatedDeltaAttention(
        heads=2, head_dim=16, chunk_size=16, conv_size=0, decay_kind=decay_kind, D=32
    ).to(device)
    with torch.no_grad():
        layer.A_log.fill_(a_val)
    x = torch.randn(2, 32, 32, device=device, requires_grad=True)
    out = layer(x)
    loss = out.sum()
    loss.backward()
    assert x.grad is not None
    assert torch.all(torch.isfinite(x.grad)), f"NaN gradients detected for {decay_kind} with A_log={a_val}"
    for name, p in layer.named_parameters():
        if p.grad is not None:
            assert torch.all(torch.isfinite(p.grad)), f"NaN param gradient in {name}"



@pytest.mark.parametrize("c_size", [8, 16, 32, 64, 128])
@pytest.mark.parametrize("decay_kind", ["channel", "head"])
@pytest.mark.parametrize("seq_len", [128, 256])
def test_reference_parity_across_chunk_sizes(device, c_size, decay_kind, seq_len):
    """Verify exact parity (< 1e-4) with _reference across chunk sizes C in [8, 16, 32, 64, 128]."""
    plan = resolve(
        f'gated_delta_attention(2, decay_kind="{decay_kind}", chunk_size={c_size})',
        input_shape=("B", seq_len, 32),
        output_shape=("B", seq_len, 32),
    )
    model = build(plan, device=device)
    module = model[plan.nodes[0].id]
    ref_fn = REGISTRY.get("gated_delta_attention").reference(module)

    x = torch.randn(2, seq_len, 32, device=device)
    actual = module(x)
    expected = ref_fn(x)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("a_val", [2.0, 5.0])
@pytest.mark.parametrize("c_size", [16, 64, 128])
@pytest.mark.parametrize("decay_kind", ["channel", "head"])
def test_reference_parity_under_strong_decay(device, a_val, c_size, decay_kind):
    """Verify exact parity (< 1e-4) with _reference under strong decay A_log in [2.0, 5.0]."""
    plan = resolve(
        f'gated_delta_attention(2, decay_kind="{decay_kind}", chunk_size={c_size})',
        input_shape=("B", 128, 32),
        output_shape=("B", 128, 32),
    )
    model = build(plan, device=device)
    module = model[plan.nodes[0].id]
    with torch.no_grad():
        module.A_log.fill_(a_val)
    ref_fn = REGISTRY.get("gated_delta_attention").reference(module)

    x = torch.randn(2, 128, 32, device=device)
    actual = module(x)
    expected = ref_fn(x)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("a_val", [2.0, 5.0, 10.0, 20.0, 50.0])
@pytest.mark.parametrize("c_size", [16, 64, 128])
@pytest.mark.parametrize("decay_kind", ["channel", "head"])
def test_extreme_decay_gradient_finiteness_full_range(device, a_val, c_size, decay_kind):
    """Verify 100% finite backward gradients under extreme decay rates A_log in [2.0..50.0]."""
    layer = GatedDeltaAttention(
        heads=2, head_dim=16, chunk_size=c_size, conv_size=4, decay_kind=decay_kind, D=32
    ).to(device)
    with torch.no_grad():
        layer.A_log.fill_(a_val)
    x = torch.randn(2, 64, 32, device=device, requires_grad=True)
    out = layer(x)
    loss = out.sum()
    loss.backward()

    assert x.grad is not None
    assert torch.all(torch.isfinite(x.grad)), (
        f"Non-finite x.grad detected for {decay_kind} with A_log={a_val}, C={c_size}"
    )
    for name, p in layer.named_parameters():
        if p.grad is not None:
            assert torch.all(torch.isfinite(p.grad)), (
                f"Non-finite param gradient in {name} for {decay_kind} with A_log={a_val}, C={c_size}"
            )


@pytest.mark.parametrize("c_size", [16, 64, 128])
@pytest.mark.parametrize("decay_kind", ["channel", "head"])
def test_empty_batch_gradient_propagation_chunk_sizes(device, c_size, decay_kind):
    """Verify empty batch (b=0) execution and gradient propagation across chunk sizes."""
    layer = GatedDeltaAttention(
        heads=2, head_dim=16, chunk_size=c_size, conv_size=4, decay_kind=decay_kind, D=32
    ).to(device)
    x = torch.randn(0, 64, 32, device=device, requires_grad=True)
    out = layer(x)
    assert out.shape == (0, 64, 32)
    loss = out.sum()
    loss.backward()
    assert x.grad is not None
    assert x.grad.shape == (0, 64, 32)


def test_rule_delta_digest_and_json_backward_compatibility():
    """Omitting rule or passing rule='delta' keeps resolved args and digest byte-identical."""
    from hndl import ResolvedPlan, align_plans

    omitted = resolve(
        'gated_delta_attention(4, decay_kind="channel", chunk_size=32)',
        input_shape=("B", 16, 64),
        output_shape=("B", 16, 64),
    )
    explicit = resolve(
        'gated_delta_attention(4, decay_kind="channel", chunk_size=32, rule="delta")',
        input_shape=("B", 16, 64),
        output_shape=("B", 16, 64),
    )
    dplr = resolve(
        'gated_delta_attention(4, decay_kind="channel", chunk_size=32, rule="dplr")',
        input_shape=("B", 16, 64),
        output_shape=("B", 16, 64),
    )
    assert "rule" not in omitted.nodes[0].args
    assert "rule" not in omitted.nodes[0].provenance
    assert omitted.to_json() == explicit.to_json()
    assert omitted.semantic_digest == explicit.semantic_digest
    assert dplr.nodes[0].args["rule"] == "dplr"
    assert dplr.semantic_digest != omitted.semantic_digest
    restored = ResolvedPlan.from_json(dplr.to_json())
    assert restored.semantic_digest == dplr.semantic_digest
    assert build(restored, device="cpu")[0].rule == "dplr"
    assert len(align_plans(omitted, dplr).matches) == 0


@pytest.mark.parametrize("seq_len", [1, 7, 16, 17, 35, 64])
@pytest.mark.parametrize("decay_kind", ["channel", "head"])
@pytest.mark.parametrize("conv_size", [0, 4])
def test_dplr_sequential_reference_parity_forward_and_backward(device, seq_len, decay_kind, conv_size):
    """Verify RWKV-7 rule='dplr' matches step-by-step DPLR recurrence in forward AND backward."""
    plan = resolve(
        f'gated_delta_attention(2, decay_kind="{decay_kind}", rule="dplr", conv_size={conv_size}, chunk_size=16)',
        input_shape=("B", seq_len, 32),
        output_shape=("B", seq_len, 32),
    )
    model_chunk = build(plan, device=device, initialization_seed=17)
    model_ref = build(plan, device=device, initialization_seed=17)
    mod_chunk = model_chunk[0]
    mod_ref = model_ref[0]
    mod_ref.load_state_dict(mod_chunk.state_dict())
    ref_fn = REGISTRY.get("gated_delta_attention").reference(mod_ref)

    x_chunk = torch.randn(2, seq_len, 32, device=device, requires_grad=True)
    x_ref = x_chunk.detach().clone().requires_grad_()

    y_chunk = mod_chunk(x_chunk)
    y_ref = ref_fn(x_ref)
    torch.testing.assert_close(y_chunk, y_ref, atol=1e-4, rtol=1e-4)

    grad_out = torch.randn_like(y_chunk) / (y_chunk.numel() ** 0.5)
    y_chunk.backward(grad_out)
    y_ref.backward(grad_out)
    torch.testing.assert_close(x_chunk.grad, x_ref.grad, atol=2e-4, rtol=2e-4)
    for (n1, p1), (n2, p2) in zip(mod_chunk.named_parameters(), mod_ref.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=2e-4, rtol=2e-4, msg=f"DPLR grad mismatch in {n1}")


@pytest.mark.parametrize("decay_kind", ["channel", "head"])
def test_dplr_float64_exact_forward_and_backward_parity(device, decay_kind):
    """Verify exact float64 forward and backward parity (<1e-11) between chunked WY and step-by-step DPLR."""
    plan = resolve(
        f'gated_delta_attention(2, decay_kind="{decay_kind}", rule="dplr", conv_size=0, chunk_size=8)',
        input_shape=("B", 19, 16),
        output_shape=("B", 19, 16),
    )
    mod_chunk = build(plan, device=device, initialization_seed=17)[0].double()
    mod_ref = build(plan, device=device, initialization_seed=17)[0].double()
    mod_ref.load_state_dict(mod_chunk.state_dict())
    ref_fn = REGISTRY.get("gated_delta_attention").reference(mod_ref)

    x_chunk = torch.randn(2, 19, 16, device=device, dtype=torch.float64, requires_grad=True)
    x_ref = x_chunk.detach().clone().requires_grad_()
    y_chunk = mod_chunk(x_chunk)
    y_ref = ref_fn(x_ref)
    torch.testing.assert_close(y_chunk, y_ref, atol=1e-11, rtol=1e-11)

    g = torch.randn_like(y_chunk)
    y_chunk.backward(g)
    y_ref.backward(g)
    torch.testing.assert_close(x_chunk.grad, x_ref.grad, atol=1e-11, rtol=1e-11)
    for (n1, p1), (_, p2) in zip(mod_chunk.named_parameters(), mod_ref.named_parameters()):
        torch.testing.assert_close(p1.grad, p2.grad, atol=1e-11, rtol=1e-11, msg=f"fp64 DPLR grad mismatch in {n1}")


@pytest.mark.parametrize("decay_kind", ["channel", "head"])
@pytest.mark.parametrize("conv_size", [0, 4])
def test_dplr_inference_cache_streaming_hooks_and_profile(device, decay_kind, conv_size):
    """Verify rule='dplr' InferenceCache parity, conv hook preservation, and exact kv_cache_bytes."""
    from hndl.torch import InferenceCache

    T = 25
    plan = resolve(
        f'gated_delta_attention(2, decay_kind="{decay_kind}", rule="dplr", conv_size={conv_size}, chunk_size=8)',
        input_shape=("B", T, 32),
        output_shape=("B", T, 32),
    )
    model = build(plan, device=device, initialization_seed=23).eval()
    prof = plan.profile(batch_size=2, cache_capacity=32)
    assert prof.total_parameters == sum(p.numel() for p in model.parameters())
    assert parameter_counts(plan) == {"n0": prof.total_parameters}

    x = torch.randn(2, T, 32, device=device)
    with torch.no_grad():
        expected = model(x)
        for splits in ((1,) * T, (10, 1, 7, 1, 6), (8, 8, 9)):
            cache = InferenceCache(max_seq_len=32)
            streamed = torch.cat([model(chunk, cache=cache) for chunk in x.split(splits, dim=1)], dim=1)
            torch.testing.assert_close(streamed, expected, atol=1e-4, rtol=1e-4)
            assert prof.kv_cache_bytes == cache.allocated_bytes

        if conv_size > 0:
            hook_hits = []
            handle = model[0].conv_kappa.register_forward_hook(lambda _m, _i, _o: hook_hits.append(1))
            try:
                cache = InferenceCache(max_seq_len=32)
                streamed_hooked = torch.cat(
                    [model(chunk, cache=cache) for chunk in x.split((9, 1, 15), dim=1)], dim=1
                )
                assert len(hook_hits) == 3
                torch.testing.assert_close(streamed_hooked, expected, atol=1e-4, rtol=1e-4)
            finally:
                handle.remove()


@pytest.mark.parametrize("decay_kind", ["channel", "head"])
@pytest.mark.parametrize("conv_size", [0, 2])
def test_dplr_gradcheck_double(device, decay_kind, conv_size):
    plan = resolve(
        f'gated_delta_attention(2, head_dim=4, decay_kind="{decay_kind}", rule="dplr", conv_size={conv_size}, chunk_size=3)',
        input_shape=("B", 5, 8),
        output_shape=("B", 5, 8),
    )
    model = build(plan, device=device)
    module = model[0].double()
    x = torch.randn(2, 5, 8, dtype=torch.float64, device=device, requires_grad=True)
    assert torch.autograd.gradcheck(module, (x,), eps=1e-6, atol=1e-4)


@pytest.mark.parametrize("a_val", [2.0, 10.0, 50.0])
@pytest.mark.parametrize("c_size", [1, 8, 16])
@pytest.mark.parametrize("decay_kind", ["channel", "head"])
def test_dplr_extreme_decay_gradient_finiteness(device, a_val, c_size, decay_kind):
    layer = GatedDeltaAttention(
        heads=2, head_dim=8, chunk_size=c_size, conv_size=0, decay_kind=decay_kind, rule="dplr", D=16
    ).to(device)
    with torch.no_grad():
        layer.A_log.fill_(a_val)
    x = torch.randn(2, 17, 16, device=device, requires_grad=True)
    out = layer(x)
    assert out.isfinite().all()
    out.sum().backward()
    assert x.grad is not None and x.grad.isfinite().all()
    for name, p in layer.named_parameters():
        if p.grad is not None:
            assert p.grad.isfinite().all(), f"Non-finite DPLR grad in {name}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision is qualified on CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_dplr_reduced_precision_and_export_on_cuda(dtype):
    plan = resolve(
        'gated_delta_attention(4, decay_kind="channel", rule="dplr", conv_size=0, chunk_size=8)',
        input_shape=("B", 19, 32),
        output_shape=("B", 19, 32),
        dtype=dtype,
    )
    model = build(plan, device="cuda:0").eval()
    torch_dtype = DTYPES[dtype]
    x = torch.randn(2, 19, 32, device="cuda:0", dtype=torch_dtype)
    with torch.no_grad():
        out = model(x=x)["output"]
        assert out.dtype == torch_dtype and out.isfinite().all()
        fast = model.prepare()
        torch.testing.assert_close(fast(x), out, atol=1e-3, rtol=1e-3)
        exported = model.prepare_for_export(x)
        torch.testing.assert_close(exported(x), out, atol=1e-3, rtol=1e-3)
        ns = {}
        exec(plan.to_python_source(), ns)
        standalone = ns["Model"]().to(device="cuda:0", dtype=torch_dtype).eval()
        standalone.load_state_dict(model.state_dict())
        torch.testing.assert_close(standalone(x), out, atol=1e-3, rtol=1e-3)
