"""Numerics, axis resolution, bidirectional inference, streaming, and errors for ``stack``."""

import pytest
import torch

import hndl
from hndl import HNDLError, align_plans, resolve
from hndl.operators.stack import Stack
from hndl.torch import InferenceCache, build, network, parameter_counts


@pytest.mark.parametrize("axis", [-3, -2, -1, 1, 2, 3])
def test_stack_parity_and_gradients_on_rank3(device, axis):
    mod = Stack(input_count=3, axis=axis).to(device)
    a = torch.randn(2, 4, 6, device=device, requires_grad=True)
    b = torch.randn(2, 4, 6, device=device, requires_grad=True)
    c = torch.randn(2, 4, 6, device=device, requires_grad=True)
    actual = mod(a, b, c)
    expected = torch.stack((a, b, c), dim=axis)
    torch.testing.assert_close(actual, expected)
    grad_out = torch.randn_like(actual)
    ga, gb, gc = torch.autograd.grad(actual, (a, b, c), grad_outputs=grad_out)
    ea, eb, ec = torch.unbind(grad_out, dim=axis)
    torch.testing.assert_close(ga, ea)
    torch.testing.assert_close(gb, eb)
    torch.testing.assert_close(gc, ec)


def test_stack_bidirectional_shape_inference_and_profile():
    plan = resolve("a = linear()\nb = linear(x)\nc = linear(x)\nstack(a, b, c, axis=-2)",
                   input_shape=("B", 5, 8), output_shape=("B", 5, 3, 12))
    assert [plan.nodes[i].args["out_features"] for i in range(3)] == [12, 12, 12]
    assert parameter_counts(plan)["n3"] == 0
    prof = plan.profile()
    assert prof["n3"].total_parameters == 0
    assert prof["n3"].forward_flops == 5 * 3 * 12
    model = build(plan, device="cpu")
    assert hndl.parameter_roles(model["n3"]) == {}
    alignment = align_plans(plan, plan)
    assert all(m.source_node != "n3" for m in alignment.matches)


def test_stack_rank4_to_rank5(device):
    plan = resolve("a = conv(4, kernel_size=1)\nb = conv(x, 4, kernel_size=1)\nstack(a, b, axis=1)",
                   input_shape=("B", 3, 4, 4), output_shape=("B", 2, 4, 4, 4))
    model = build(plan, device=device)
    x = torch.randn(2, 3, 4, 4, device=device)
    out = model(x=x)["output"]
    assert out.shape == (2, 2, 4, 4, 4)


def test_stack_streaming_allowed_for_axis_ge_2_and_rejected_for_axis_1(device):
    bad = network(
        "h = attention(4, causal=True)\nstack(h, h, axis=1)",
        input_shape=("B", 6, 16), output_shape=("B", 2, 6, 16), device=device,
    ).eval()
    with torch.no_grad(), pytest.raises(HNDLError, match="E_UNSUPPORTED"):
        bad(torch.randn(2, 1, 16, device=device), cache=InferenceCache(8))

    good = network(
        "h = attention(4, causal=True)\nmean(stack(h, scale(h, 0.5), axis=-2), dim=2)",
        input_shape=("B", 6, 16), output_shape=("B", 6, 16), device=device,
    ).eval()
    x = torch.randn(2, 6, 16, device=device)
    with torch.no_grad():
        expected = good(x)
        cache = InferenceCache(max_seq_len=8)
        streamed = torch.cat([good(p, cache=cache) for p in x.split((2, 1, 3), dim=1)], dim=1)
        torch.testing.assert_close(streamed, expected, rtol=1e-4, atol=1e-4)


def test_stack_validation_errors():
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("stack(a, b, axis=0)",
                input_shape={"a": ("B", 4), "b": ("B", 4)}, output_shape=("B", 2, 4))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("stack(a, b, axis=-3)",
                input_shape={"a": ("B", 4), "b": ("B", 4)}, output_shape=("B", 2, 4))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("stack(a, b, axis=3)",
                input_shape={"a": ("B", 4), "b": ("B", 4)}, output_shape=("B", 4, 2))
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("stack(a, b, axis=-1)\nflatten()",
                input_shape={"a": ("B", 2, 2, 2, 2), "b": ("B", 2, 2, 2, 2)},
                output_shape=("B", 32))
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("stack(a, b, axis=-2)",
                input_shape={"a": ("B", 4, 8), "b": ("B", 4, 6)}, output_shape=("B", 4, 2, 8))
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("stack(a, b, axis=-2)",
                input_shape={"a": ("B", 4, 8), "b": ("B", 4, 8)}, output_shape=("B", 4, 3, 8))
    with pytest.raises(HNDLError, match="E_BINDING"):
        resolve("stack(x)", input_shape=("B", 4), output_shape=("B", 1, 4))
