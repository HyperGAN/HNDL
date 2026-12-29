"""Tests for the causal ``shift`` lag operator."""

import pytest
import torch

from hndl import HNDLError, ResolvedPlan, align_plans, prepare_for_export, resolve
from hndl.operators.shift import Shift, _reference
from hndl.torch import InferenceCache, build, network

from .conftest import DEVICES


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape,steps,dim", [
    ((2, 6), 1, 1),
    ((2, 6), 3, -1),
    ((2, 8, 12), 1, 1),
    ((2, 8, 12), 3, 1),
    ((2, 8, 12), 8, 1),
    ((2, 8, 12), 10, 1),
    ((2, 8, 12), 2, -2),
    ((2, 8, 12), 2, -1),
    ((2, 3, 5, 4), 2, 2),
    ((2, 2, 3, 4, 5), 2, -1),
])
def test_shift_matches_reference_forward_and_backward(device, shape, steps, dim):
    dtype = torch.float64 if device == "cpu" else torch.float32
    mod = Shift(steps=steps, dim=dim).to(device=device, dtype=dtype)
    ref = _reference(mod)
    x = torch.randn(shape, device=device, dtype=dtype)
    xa = x.clone().requires_grad_()
    xr = x.clone().requires_grad_()

    out_a = mod(xa)
    out_r = ref(xr)
    torch.testing.assert_close(out_a, out_r)

    w = torch.randn_like(out_a)
    (out_a * w).sum().backward()
    (out_r * w).sum().backward()
    torch.testing.assert_close(xa.grad, xr.grad)


def test_shift_shape_inference_and_errors():
    plan = resolve("linear()\nshift(2)", input_shape=("B", 6, 8), output_shape=("B", 6, 10))
    assert plan.nodes[0].args["out_features"] == 10
    assert ResolvedPlan.from_json(plan.to_json()).semantic_digest == plan.semantic_digest

    for src, shape in [
        ("shift(0)", ("B", 6, 8)),
        ("shift(-1)", ("B", 6, 8)),
        ("shift(1, dim=0)", ("B", 6, 8)),
        ("shift(1, dim=-3)", ("B", 6, 8)),
        ("shift(1, dim=3)", ("B", 6, 8)),
    ]:
        with pytest.raises(HNDLError) as exc:
            resolve(src, input_shape=shape, output_shape=shape)
        assert exc.value.code == "E_ARGUMENT"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("steps,dim,splits", [
    (1, 1, (3, 1, 2, 3)),
    (1, -2, (1, 1, 1, 1, 1, 1, 1, 1, 1)),
    (3, 1, (1, 1, 1, 1, 1, 1, 1, 1, 1)),
    (3, 1, (2, 1, 5, 1)),
    (3, 1, (5, 1, 2, 1)),
    (4, 1, (2, 2, 2, 3)),
])
def test_shift_streaming_inference_cache_parity(device, prepared, steps, dim, splits):
    model = network(
        f"linear(12)\nshift({steps}, dim={dim})",
        input_shape=("B", 9, 8),
        output_shape=("B", 9, 12),
        device=device,
        initialization_seed=6,
    ).eval()
    executor = model.prepare() if prepared else model
    x = torch.randn(2, 9, 8, device=device)
    with torch.no_grad():
        expected = model(x)
        cache = InferenceCache(max_seq_len=16)
        actual = torch.cat([executor(part, cache=cache) for part in x.split(splits, dim=1)], dim=1)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        assert cache.allocated_bytes == 2 * steps * 12 * 4

    # Pure shift without linear is bit-exact across arbitrary chunking.
    pure = network(f"shift({steps}, dim={dim})", input_shape=("B", 9, 12), output_shape=("B", 9, 12), device=device).eval()
    xp = torch.randn(2, 9, 12, device=device)
    with torch.no_grad():
        c2 = InferenceCache(max_seq_len=16)
        torch.testing.assert_close(
            torch.cat([pure(part, cache=c2) for part in xp.split(splits, dim=1)], dim=1),
            pure(xp),
            atol=0,
            rtol=0,
        )


@pytest.mark.parametrize("device", DEVICES)
def test_shift_feature_axis_is_tokenwise_in_streaming_graph(device):
    model = network(
        "attention(2, causal=True)\nshift(2, dim=-1)",
        input_shape=("B", 7, 8),
        output_shape=("B", 7, 8),
        device=device,
        initialization_seed=8,
    ).eval()
    assert model["n1"]._supports_inference_cache is False
    x = torch.randn(2, 7, 8, device=device)
    with torch.no_grad():
        expected = model(x)
        cache = InferenceCache(max_seq_len=16)
        actual = torch.cat([model(part, cache=cache) for part in x.split((3, 1, 3), dim=1)], dim=1)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
        assert "n1" not in cache


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_shift_reduced_precision_cuda(dtype):
    plan = resolve("shift(2)", input_shape=("B", 8, 16), output_shape=("B", 8, 16), dtype=dtype)
    model = build(plan, device="cuda:0")
    td = getattr(torch, dtype)
    x = torch.randn(2, 8, 16, device="cuda:0", dtype=td, requires_grad=True)
    out = model(x=x)["output"]
    assert out.dtype == td and out.isfinite().all()
    out.float().square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()


def test_shift_profile_matching_export_and_standalone():
    p_seq = resolve("shift(3, name='s')", input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    prof = p_seq.profile(batch_size=2)
    assert prof["s"].total_parameters == 0
    assert prof["s"].forward_flops == 0
    assert prof["s"].kv_cache_bytes == 2 * 3 * 16 * 4

    p_feat = resolve("shift(2, dim=-1, name='s')", input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    assert p_feat.profile(batch_size=2)["s"].kv_cache_bytes == 0

    assert align_plans(p_seq, p_seq).matches == ()

    model = build(p_seq, device="cpu").eval()
    ns = {}
    exec(p_seq.to_python_source(), ns)
    gen = ns["Model"]().eval()
    exp = prepare_for_export(model)
    x = torch.randn(2, 8, 16)
    with torch.no_grad():
        torch.testing.assert_close(gen(x), model(x=x)["output"])
        torch.testing.assert_close(exp(x), model(x=x)["output"])
