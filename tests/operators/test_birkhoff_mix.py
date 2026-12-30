"""Exact Birkhoff-von Neumann mixing numerics, invariants, and integration for ``birkhoff_mix``."""

import math

import pytest
import torch
import torch.autograd.forward_ad as fwAD

import hndl
from hndl import HNDLError, align_plans, resolve
from hndl.operators.birkhoff_mix import BirkhoffMix
from hndl.torch import DTYPES, InferenceCache, build, network, parameter_counts


@pytest.mark.parametrize("n", [2, 3, 4])
@pytest.mark.parametrize("lead", [(), (5,), (2, 3)])
def test_birkhoff_mix_exact_doubly_stochastic_and_gradients(device, n, lead):
    n_fact = math.factorial(n)
    in_shape = ("B", *lead, n_fact)
    out_shape = ("B", *lead, n, n)
    plan = resolve(f"birkhoff_mix({n})", input_shape=in_shape, output_shape=out_shape)
    model = build(plan, device=device)
    x = (torch.randn(2, *lead, n_fact, device=device) * 3.0).requires_grad_(True)
    out = model(x=x)["output"]
    assert out.shape == (2, *lead, n, n)
    assert (out >= 0).all()
    ones = torch.ones(2, *lead, n, device=device)
    torch.testing.assert_close(out.sum(dim=-1), ones, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out.sum(dim=-2), ones, atol=1e-6, rtol=1e-6)
    out.square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()


def test_birkhoff_mix_index_zero_is_identity_permutation(device):
    mod = BirkhoffMix(n=4).to(device)
    logits = torch.full((2, 24), -40.0, device=device)
    logits[:, 0] = 40.0
    out = mod(logits)
    eye = torch.eye(4, device=device).unsqueeze(0).expand(2, -1, -1)
    torch.testing.assert_close(out, eye, atol=1e-6, rtol=1e-6)


def test_birkhoff_mix_gradcheck_fwad_and_compile(device):
    mod_f64 = BirkhoffMix(n=3, temperature=0.8)
    x64 = torch.randn(2, 6, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(mod_f64, (x64,), eps=1e-6, atol=1e-4, rtol=1e-3)

    mod = BirkhoffMix(n=4, temperature=1.0).to(device)
    x = torch.randn(2, 4, 24, device=device)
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
def test_birkhoff_mix_reduced_precision_on_cuda(dtype):
    plan = resolve("birkhoff_mix(4)", input_shape=("B", 6, 24), output_shape=("B", 6, 4, 4), dtype=dtype)
    model = build(plan, device="cuda:0")
    td = DTYPES[dtype]
    x = torch.randn(2, 6, 24, device="cuda:0", dtype=td) * 4.0
    out = model(x=x)["output"]
    assert out.dtype == td and out.isfinite().all()
    ones = torch.ones(2, 6, 4, device="cuda:0", dtype=torch.float32)
    tol = 2e-2 if dtype == "bfloat16" else 5e-3
    torch.testing.assert_close(out.float().sum(dim=-1), ones, atol=tol, rtol=tol)
    torch.testing.assert_close(out.float().sum(dim=-2), ones, atol=tol, rtol=tol)


def test_birkhoff_mix_nonpersistent_buffer_stateless_matching_and_codegen():
    plan = resolve("linear()\nbirkhoff_mix(4)", input_shape=("B", 6, 12), output_shape=("B", 6, 4, 4))
    assert plan.nodes[0].args["out_features"] == 24
    assert parameter_counts(plan) == {"n0": 12 * 24 + 24, "n1": 0}
    prof = plan.profile()
    assert prof["n1"].total_parameters == 0
    assert prof["n1"].forward_flops == 6 * (3 * 24 + 2 * 24 * 16)

    model = build(plan, device="cpu", initialization_seed=5).eval()
    assert hndl.parameter_roles(model["n1"]) == {}
    # Nonpersistent buffer is omitted from state_dict and matching alignment.
    assert model["n1"].state_dict() == {}
    assert "perm_basis" in dict(model["n1"].named_buffers())
    alignment = align_plans(plan, plan)
    assert all(m.source_node != "n1" for m in alignment.matches)

    ns = {}
    exec(plan.to_python_source(), ns)
    gen = ns["Model"]().eval()
    gen.load_state_dict(model.state_dict())
    x = torch.randn(2, 6, 12)
    with torch.no_grad():
        torch.testing.assert_close(gen(x), model(x), rtol=1e-5, atol=1e-5)


def test_birkhoff_mix_streaming_parity(device):
    src = (
        "h = attention(4, causal=True)\n"
        "logits = linear(h, 24)\n"
        "m = birkhoff_mix(logits, n=4)\n"
        "mean(m, dim=2)\n"
    )
    model = network(src, input_shape=("B", 8, 16), output_shape=("B", 8, 4), device=device).eval()
    x = torch.randn(2, 8, 16, device=device)
    with torch.no_grad():
        expected = model(x)
        cache = InferenceCache(max_seq_len=8)
        streamed = torch.cat([model(p, cache=cache) for p in x.split((3, 1, 4), dim=1)], dim=1)
        torch.testing.assert_close(streamed, expected, rtol=1e-4, atol=1e-4)


def test_birkhoff_mix_validation_errors():
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("birkhoff_mix(1)", input_shape=("B", 1), output_shape=("B", 1, 1))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("birkhoff_mix(5)", input_shape=("B", 120), output_shape=("B", 5, 5))
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("birkhoff_mix(4)", input_shape=("B", 16), output_shape=("B", 4, 4))
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("birkhoff_mix(4)\nflatten()", input_shape=("B", 2, 2, 2, 24), output_shape=("B", 128))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("birkhoff_mix(4, temperature=0.0)", input_shape=("B", 24), output_shape=("B", 4, 4))
