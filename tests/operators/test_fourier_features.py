"""Frequencies, determinism, derivative checks, DCT basis, and extra_repr for ``fourier_features``."""

import itertools
import math

import pytest
import torch

from hndl import HNDLError, align_plans, resolve
from hndl.operators.fourier_features import FourierFeatures
from hndl.torch import DTYPES, build


@pytest.mark.parametrize("num_frequencies,d_in", [(8, 2), (16, 3), (32, 4)])
def test_fourier_features_parity_and_derivatives(device, num_frequencies, d_in):
    torch.manual_seed(42)
    module = FourierFeatures(num_frequencies=num_frequencies, scale=8.0, D=d_in).to(device)
    x = torch.randn(2, 5, d_in, device=device, requires_grad=True)

    state = torch.get_rng_state()
    actual = module(x)
    assert torch.equal(torch.get_rng_state(), state), "Forward pass must not advance the RNG"

    phases = x @ module.frequencies.t()
    expected = torch.cat((phases.sin(), phases.cos()), dim=-1)
    assert actual.shape == (2, 5, 2 * num_frequencies)
    torch.testing.assert_close(actual, expected)

    grad_out = torch.randn_like(actual)
    gx_act, = torch.autograd.grad(actual, (x,), grad_outputs=grad_out, retain_graph=True)
    gx_exp, = torch.autograd.grad(expected, (x,), grad_outputs=grad_out)
    torch.testing.assert_close(gx_act, gx_exp)


def test_fourier_features_extra_repr():
    module = FourierFeatures(num_frequencies=16, scale=8.0, D=2)
    rep = module.extra_repr()
    assert "num_frequencies=16" in rep
    assert "scale=8.0" in rep
    dct_mod = FourierFeatures(num_frequencies=4, basis="dct", D=2)
    assert "num_frequencies=4" in dct_mod.extra_repr()
    assert "basis='dct'" in dct_mod.extra_repr()


def test_fourier_features_built_plan(device):
    plan = resolve("fourier_features(8, scale=8.0)", input_shape=("B", 16, 2), output_shape=("B", 16, 16))
    # Backward compatibility: default basis='fourier' is omitted via Arg(since=...)
    assert "basis" not in plan.nodes[0].args
    model = build(plan, device=device)
    x = torch.randn(2, 16, 2, device=device)
    out = model(x=x)["output"]
    assert out.shape == (2, 16, 16)


@pytest.mark.parametrize("num_frequencies,d_in", [(6, 1), (4, 2), (3, 3)])
def test_dct_basis_separable_nd_parity_and_gradients(device, num_frequencies, d_in):
    out_dim = num_frequencies ** d_in
    plan = resolve(
        f'fourier_features({num_frequencies}, basis="dct")',
        input_shape=("B", 8, d_in),
        output_shape=("B", 8, out_dim),
    )
    assert plan.nodes[0].args["basis"] == "dct"
    model = build(plan, device=device)

    x1 = torch.rand(2, 8, d_in, device=device, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    actual = model(x=x1)["output"]
    assert actual.shape == (2, 8, out_dim)

    # Explicit PixNerd separable tensor-product DCT cosines: prod_d cos(k_d * pi * x_d)
    cols = []
    for ks in itertools.product(range(1, num_frequencies + 1), repeat=d_in):
        term = torch.ones_like(x2[..., 0])
        for d, k in enumerate(ks):
            term = term * torch.cos(k * math.pi * x2[..., d])
        cols.append(term)
    expected = torch.stack(cols, dim=-1)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    grad_out = torch.randn_like(actual)
    gx_a, = torch.autograd.grad(actual, (x1,), grad_outputs=grad_out)
    gx_e, = torch.autograd.grad(expected, (x2,), grad_outputs=grad_out)
    torch.testing.assert_close(gx_a, gx_e, rtol=1e-5, atol=1e-5)


def test_dct_basis_gradcheck_double():
    module = FourierFeatures(num_frequencies=3, basis="dct", D=2).double()
    x = torch.rand(2, 4, 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(module, (x,), eps=1e-6, atol=1e-4)


def test_dct_backward_inference_export_and_matching():
    # Backward inference of D=3 from out_dim=64 = 4**3
    plan = resolve(
        'linear()\nfourier_features(4, basis="dct")',
        input_shape=("B", 8, 10),
        output_shape=("B", 8, 64),
    )
    assert plan.nodes[0].output_shapes["out"] == ("B", 8, 3)

    # Standalone export parity for basis='dct'
    plan_2d = resolve(
        'fourier_features(4, basis="dct")',
        input_shape=("B", 8, 2),
        output_shape=("B", 8, 16),
    )
    ns = {}
    exec(plan_2d.to_python_source(), ns)
    ref = build(plan_2d, device="cpu").eval()
    exp = ns["Model"]().eval()
    exp.load_state_dict(ref.state_dict())
    x = torch.rand(2, 8, 2)
    torch.testing.assert_close(exp(x), ref(x=x)["output"], rtol=0, atol=0)

    # Matching distinguishes basis='fourier' from basis='dct'
    plan_f = resolve("fourier_features(8)", input_shape=("B", 8, 2), output_shape=("B", 8, 16))
    plan_d = resolve('fourier_features(4, basis="dct")', input_shape=("B", 8, 2), output_shape=("B", 8, 16))
    assert len(align_plans(plan_f, plan_d).matches) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision is qualified on CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_dct_reduced_precision_on_cuda(dtype):
    plan = resolve(
        'fourier_features(4, basis="dct")',
        input_shape=("B", 8, 2),
        output_shape=("B", 8, 16),
        dtype=dtype,
    )
    model = build(plan, device="cuda:0")
    x = torch.rand(2, 8, 2, device="cuda:0", dtype=DTYPES[dtype])
    out = model(x=x)["output"]
    assert out.dtype == DTYPES[dtype]
    assert out.isfinite().all()


def test_fourier_features_invalid_arguments():
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("fourier_features(0)", input_shape=("B", 3, 2), output_shape=("B", 3, 4))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("fourier_features(2, scale=0.0)", input_shape=("B", 3, 2), output_shape=("B", 3, 4))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve('fourier_features(4, basis="chebyshev")', input_shape=("B", 3, 2), output_shape=("B", 3, 16))
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve('fourier_features(4, basis="dct")', input_shape=("B", 3, 2), output_shape=("B", 3, 12))
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve('linear()\nfourier_features(4, basis="dct")', input_shape=("B", 3, 8), output_shape=("B", 3, 12))
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve('fourier_features(4, basis="dct")', input_shape=("B", 3, 32), output_shape=("B", 3, 16))
