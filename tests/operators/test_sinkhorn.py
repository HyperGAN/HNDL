"""Numerics, Birkhoff invariants, fwAD, compile, streaming, and errors for ``sinkhorn``."""

import pytest
import torch
import torch.autograd.forward_ad as fwAD

import hndl
from hndl import HNDLError, align_plans, resolve
from hndl.operators.sinkhorn import Sinkhorn
from hndl.torch import DTYPES, InferenceCache, build, network, parameter_counts


@pytest.mark.parametrize("shape", [(2, 4, 4), (2, 5, 4, 4), (2, 2, 3, 4, 4)])
def test_sinkhorn_doubly_stochastic_invariants_and_gradients(device, shape):
    plan = resolve("sinkhorn(20)", input_shape=("B", *shape[1:]), output_shape=("B", *shape[1:]))
    model = build(plan, device=device)
    x = torch.randn(*shape, device=device, requires_grad=True)
    out = model(x=x)["output"]
    assert out.shape == shape
    assert (out >= 0).all()
    ones = torch.ones(*shape[:-1], device=device)
    torch.testing.assert_close(out.sum(dim=-1), ones, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out.sum(dim=-2), ones, atol=1e-5, rtol=1e-5)
    out.square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()


def test_sinkhorn_extreme_logits_log_domain_stability(device):
    mod = Sinkhorn(iters=20, temperature=1.0, eps=1e-6).to(device)
    base = torch.randn(2, 4, 4, 4, device=device)
    # Naive exp(x) overflows float32 around +89 and underflows around -89;
    # log-domain Sinkhorn is shift-invariant and stays exact and finite.
    expected = mod(base)
    for shift in (200.0, -200.0):
        out = mod(base + shift)
        assert out.isfinite().all()
        assert (out >= 0).all()
        ones = torch.ones(2, 4, 4, device=device)
        torch.testing.assert_close(out.sum(dim=-1), ones, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(out.sum(dim=-2), ones, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)


def test_sinkhorn_temperature_and_double_precision_gradcheck():
    mod = Sinkhorn(iters=6, temperature=0.7, eps=1e-6)
    x = torch.randn(2, 3, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(mod, (x,), eps=1e-6, atol=1e-4, rtol=1e-3)


def test_sinkhorn_fwad_and_compile_fullgraph(device):
    mod = Sinkhorn(iters=10, temperature=1.0, eps=1e-6).to(device)
    # Include exact ties in maxima to verify detached-max fwAD stability.
    x = torch.tensor(
        [[[1.0, 1.0, 0.0], [0.5, 0.5, -0.2], [-1.0, 0.0, 0.0]]],
        device=device,
        dtype=torch.float32,
    )
    tangent = torch.randn_like(x)
    with fwAD.dual_level():
        dual_y = mod(fwAD.make_dual(x, tangent))
        y, dy = fwAD.unpack_dual(dual_y)
    eps_fd = 1e-4
    fd = (mod(x + eps_fd * tangent) - mod(x - eps_fd * tangent)) / (2 * eps_fd)
    torch.testing.assert_close(dy, fd, atol=2e-3, rtol=2e-3)

    compiled = torch.compile(mod, fullgraph=True)
    torch.testing.assert_close(compiled(x), y, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision is qualified on CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_sinkhorn_reduced_precision_on_cuda(dtype):
    plan = resolve("sinkhorn(20)", input_shape=("B", 4, 4, 4), output_shape=("B", 4, 4, 4), dtype=dtype)
    model = build(plan, device="cuda:0")
    td = DTYPES[dtype]
    # Shift by +50.0 (past float16 exp overflow at ~11) to confirm fp32 accumulation.
    x = (torch.randn(2, 4, 4, 4, device="cuda:0", dtype=td) + 50.0).to(td)
    out = model(x=x)["output"]
    assert out.dtype == td and out.isfinite().all()
    ones = torch.ones(2, 4, 4, device="cuda:0", dtype=torch.float32)
    tol = 2e-2 if dtype == "bfloat16" else 5e-3
    torch.testing.assert_close(out.float().sum(dim=-1), ones, atol=tol, rtol=tol)
    torch.testing.assert_close(out.float().sum(dim=-2), ones, atol=tol, rtol=tol)


def test_sinkhorn_backward_shape_inference_and_stateless_metadata():
    plan = resolve("linear()\nreshape(4, 4)\nsinkhorn()", input_shape=("B", 12), output_shape=("B", 4, 4))
    assert plan.nodes[0].args["out_features"] == 16
    assert parameter_counts(plan) == {"n0": 12 * 16 + 16, "n1": 0, "n2": 0}
    prof = plan.profile()
    assert prof["n2"].total_parameters == 0
    assert prof["n2"].forward_flops == (8 * 20 + 1) * 16
    model = build(plan, device="cpu")
    assert hndl.parameter_roles(model["n2"]) == {}
    alignment = align_plans(plan, plan)
    assert all(m.source_node != "n2" for m in alignment.matches)


def test_sinkhorn_streaming_guards_and_rank4_streaming(device):
    # Rank-3 sinkhorn mixes axis 1 (sequence) and must be rejected for streaming.
    bad = network("attention(2, causal=True)\nsinkhorn()", input_shape=("B", 4, 4),
                  output_shape=("B", 4, 4), device=device).eval()
    with torch.no_grad(), pytest.raises(HNDLError, match="E_UNSUPPORTED"):
        bad(torch.randn(2, 1, 4, device=device), cache=InferenceCache(8))

    # Rank-4 [B, T, 4, 4] sinkhorn is strictly tokenwise and matches full sequence.
    src = (
        "h = attention(4, causal=True)\n"
        "r0, r1, r2, r3 = chunk(h, 4, dim=2)\n"
        "m = sinkhorn(stack(r0, r1, r2, r3, axis=-2), iters=15)\n"
        "mean(m, dim=2)\n"
    )
    good = network(src, input_shape=("B", 8, 16), output_shape=("B", 8, 4), device=device).eval()
    x = torch.randn(2, 8, 16, device=device)
    with torch.no_grad():
        expected = good(x)
        cache = InferenceCache(max_seq_len=8)
        streamed = torch.cat([good(p, cache=cache) for p in x.split((3, 1, 4), dim=1)], dim=1)
        torch.testing.assert_close(streamed, expected, rtol=1e-4, atol=1e-4)


def test_sinkhorn_validation_errors():
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("sinkhorn()", input_shape=("B", 4), output_shape=("B", 4))
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("sinkhorn()", input_shape=("B", 4, 5), output_shape=("B", 4, 5))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("sinkhorn(0)", input_shape=("B", 4, 4), output_shape=("B", 4, 4))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("sinkhorn(temperature=0.0)", input_shape=("B", 4, 4), output_shape=("B", 4, 4))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("sinkhorn(eps=-1.0)", input_shape=("B", 4, 4), output_shape=("B", 4, 4))
