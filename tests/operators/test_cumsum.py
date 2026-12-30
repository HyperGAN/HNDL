"""Tests for the ``cumsum`` operator."""

import pytest
import torch

from hndl import HNDLError, ResolvedPlan, align_plans, prepare_for_export, resolve
from hndl.operators.cumsum import Cumsum
from hndl.torch import InferenceCache, build, network

from .conftest import DEVICES


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape,dim", [
    ((2, 7), 1),
    ((2, 7), -1),
    ((2, 6, 8), 1),
    ((2, 6, 8), -2),
    ((2, 6, 8), 2),
    ((2, 6, 8), -1),
    ((2, 3, 4, 5), 2),
    ((2, 3, 4, 5), -1),
    ((2, 2, 3, 4, 5), 3),
    ((2, 2, 3, 4, 5), -2),
])
def test_cumsum_matches_torch_forward_and_backward(device, shape, dim):
    dtype = torch.float64 if device == "cpu" else torch.float32
    mod = Cumsum(dim=dim).to(device=device, dtype=dtype)
    x = torch.randn(shape, device=device, dtype=dtype)
    xa = x.clone().requires_grad_()
    xr = x.clone().requires_grad_()

    out_a = mod(xa)
    out_r = torch.cumsum(xr, dim=dim)
    torch.testing.assert_close(out_a, out_r)

    w = torch.randn_like(out_a)
    (out_a * w).sum().backward()
    (out_r * w).sum().backward()
    torch.testing.assert_close(xa.grad, xr.grad)


def test_cumsum_shape_inference_and_errors():
    plan = resolve("linear()\ncumsum(dim=1)", input_shape=("B", 6, 8), output_shape=("B", 6, 12))
    assert plan.nodes[0].args["out_features"] == 12
    assert ResolvedPlan.from_json(plan.to_json()).semantic_digest == plan.semantic_digest

    for bad_dim, shape in [(0, ("B", 4, 8)), (-3, ("B", 4, 8)), (3, ("B", 4, 8)), (-2, ("B", 8))]:
        with pytest.raises(HNDLError) as exc:
            resolve(f"cumsum({bad_dim})", input_shape=shape, output_shape=shape)
        assert exc.value.code == "E_ARGUMENT"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("dim", [1, -2])
def test_cumsum_streaming_inference_cache_parity(device, prepared, dim):
    model = network(f"linear(12)\ncumsum({dim})", input_shape=("B", 9, 8), output_shape=("B", 9, 12), device=device, initialization_seed=3).eval()
    executor = model.prepare() if prepared else model
    x = torch.randn(2, 9, 8, device=device)
    with torch.no_grad():
        expected = model(x)
        cache = InferenceCache(max_seq_len=16)
        chunked = torch.cat([executor(part, cache=cache) for part in x.split((3, 1, 2, 3), dim=1)], dim=1)
        torch.testing.assert_close(chunked, expected, atol=1e-5, rtol=1e-5)
        assert cache.allocated_bytes == 2 * 1 * 12 * 4
        cache.reset()
        tok_by_tok = torch.cat([executor(part, cache=cache) for part in x.split(1, dim=1)], dim=1)
        torch.testing.assert_close(tok_by_tok, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_cumsum_feature_axis_is_tokenwise_in_streaming_graph(device):
    model = network(
        "attention(2, causal=True)\ncumsum(dim=-1)",
        input_shape=("B", 7, 8),
        output_shape=("B", 7, 8),
        device=device,
        initialization_seed=4,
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
def test_cumsum_reduced_precision_cuda(dtype):
    plan = resolve("cumsum(1)", input_shape=("B", 8, 16), output_shape=("B", 8, 16), dtype=dtype)
    model = build(plan, device="cuda:0")
    td = getattr(torch, dtype)
    x = torch.randn(2, 8, 16, device="cuda:0", dtype=td, requires_grad=True)
    out = model(x=x)["output"]
    assert out.dtype == td and out.isfinite().all()
    out.float().square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()


def test_cumsum_profile_matching_export_and_standalone():
    p_seq = resolve("cumsum(1, name='c')", input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    prof = p_seq.profile(batch_size=2)
    assert prof["c"].total_parameters == 0
    assert prof["c"].forward_flops == 2 * 8 * 16
    assert prof["c"].kv_cache_bytes == 2 * 16 * 4

    p_feat = resolve("cumsum(-1, name='c')", input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    assert p_feat.profile(batch_size=2)["c"].kv_cache_bytes == 0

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
