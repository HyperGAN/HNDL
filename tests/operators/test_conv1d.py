"""Numerics, shape arithmetic, and error codes for the one-dimensional convolution."""

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrizations

from hndl import HNDLError, resolve
from hndl.operators.conv1d import _reference
from hndl.torch import DTYPES, build


COMBINATIONS = [
    # kernel_size, stride, padding, dilation, groups, length
    (1, 1, 0, 1, 1, 16),
    (3, 1, 1, 1, 1, 16),
    (3, 2, 1, 1, 1, 15),
    (4, 2, 1, 1, 1, 32),
    (3, 1, 0, 2, 1, 16),
    (5, 3, 2, 2, 1, 20),
    (3, 1, 1, 1, 2, 9),
]


def conv1d_source(out_channels, kernel_size, stride, padding, dilation, groups, bias=True):
    return (f"conv1d({out_channels}, kernel_size={kernel_size}, stride={stride}, padding={padding}, "
            f"dilation={dilation}, groups={groups}, bias={bias})")


def torch_conv(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias=True):
    return nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                     dilation=dilation, groups=groups, bias=bias)


@pytest.mark.parametrize("kernel_size,stride,padding,dilation,groups,length", COMBINATIONS)
def test_forward_length_arithmetic_agrees_with_torch(kernel_size, stride, padding, dilation, groups, length):
    in_channels, out_channels = 4 * groups, 6 * groups
    reference = torch_conv(in_channels, out_channels, kernel_size, stride, padding, dilation, groups)
    expected = reference(torch.zeros(1, in_channels, length)).shape[2]
    source = conv1d_source(out_channels, kernel_size, stride, padding, dilation, groups)
    plan = resolve(source, input_shape=("B", in_channels, length), output_shape=("B", out_channels, expected))
    assert plan.nodes[0].output_shapes["out"] == ("B", out_channels, expected)
    model = build(plan, device="cpu")
    assert model(x=torch.randn(2, in_channels, length))["output"].shape == (2, out_channels, expected)


@pytest.mark.parametrize("kernel_size,stride,padding,dilation,groups,length", COMBINATIONS)
def test_parity_with_nn_conv1d_forward_and_gradients(kernel_size, stride, padding, dilation, groups, length, device):
    torch.manual_seed(kernel_size * 100 + stride * 10 + padding)
    in_channels, out_channels = 4 * groups, 6 * groups
    reference = torch_conv(in_channels, out_channels, kernel_size, stride, padding, dilation, groups).to(device)
    expected_length = reference(torch.zeros(1, in_channels, length, device=device)).shape[2]
    source = conv1d_source(out_channels, kernel_size, stride, padding, dilation, groups)
    plan = resolve(source, input_shape=("B", in_channels, length),
                   output_shape=("B", out_channels, expected_length))
    model = build(plan, device=device, initialization_seed=11)
    module = model[plan.nodes[0].id]
    assert isinstance(module, nn.Conv1d)
    reference.load_state_dict(module.state_dict())

    x = torch.randn(3, in_channels, length, device=device)
    actual_input = x.clone().requires_grad_()
    expected_input = x.clone().requires_grad_()
    actual = model(x=actual_input)["output"]
    expected = reference(expected_input)
    torch.testing.assert_close(actual, expected)

    weights = torch.randn_like(actual)
    (actual * weights).sum().backward()
    (expected * weights).sum().backward()
    torch.testing.assert_close(actual_input.grad, expected_input.grad)
    torch.testing.assert_close(module.weight.grad, reference.weight.grad)
    torch.testing.assert_close(module.bias.grad, reference.bias.grad)


def test_bias_free_and_depthwise_parity(device):
    reference = torch_conv(8, 8, 3, 1, 1, 1, groups=8, bias=False).to(device)
    plan = resolve(conv1d_source(8, 3, 1, 1, 1, 8, bias=False),
                   input_shape=("B", 8, 12), output_shape=("B", 8, 12))
    model = build(plan, device=device, initialization_seed=2)
    module = model[plan.nodes[0].id]
    assert module.bias is None and module.weight.shape == (8, 1, 3)
    reference.load_state_dict(module.state_dict())
    x = torch.randn(2, 8, 12, device=device)
    torch.testing.assert_close(model(x=x)["output"], reference(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision kernels are qualified on CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_reduced_precision_matches_nn_conv1d_on_cuda(dtype):
    plan = resolve(conv1d_source(6, 3, 2, 1, 1, 1), input_shape=("B", 4, 17),
                   output_shape=("B", 6, 9), dtype=dtype)
    model = build(plan, device="cuda:0", initialization_seed=7)
    module = model[plan.nodes[0].id]
    assert module.weight.dtype == DTYPES[dtype]
    reference = torch_conv(4, 6, 3, 2, 1, 1, 1).to("cuda:0", DTYPES[dtype])
    reference.load_state_dict(module.state_dict())
    x = torch.randn(2, 4, 17, device="cuda:0", dtype=DTYPES[dtype])
    output = model(x=x)["output"]
    assert output.dtype == DTYPES[dtype]
    torch.testing.assert_close(output, reference(x))


def test_in_channels_and_out_channels_are_inferred_in_both_directions():
    plan = resolve("conv1d(kernel_size=3, padding=1)", input_shape=("B", 3, 20), output_shape=("B", 9, 20))
    node = plan.nodes[0]
    assert node.args["in_channels"] == 3 and node.args["out_channels"] == 9
    assert node.provenance["in_channels"] == "inferred" and node.provenance["out_channels"] == "inferred"
    assert node.provenance["stride"] == "operator default"
    model = build(plan, device="cpu")
    assert model[node.id].weight.shape == (9, 3, 3)


def test_input_length_is_inferred_backward_when_the_inverse_is_unique():
    plan = resolve("linear()\nreshape(2)\nconv1d(4, kernel_size=3, padding=1)",
                   input_shape=("B", 16), output_shape=("B", 4, 8))
    assert plan.nodes[0].args["out_features"] == 16
    assert plan.nodes[1].output_shapes["out"] == ("B", 2, 8)
    assert plan.nodes[2].args["in_channels"] == 2
    model = build(plan, device="cpu")
    assert model(x=torch.randn(2, 16))["output"].shape == (2, 4, 8)


def test_strided_inverse_leaves_an_interval_and_is_reported_as_ambiguous():
    with pytest.raises(HNDLError, match="E_AMBIGUOUS"):
        resolve("linear()\nreshape(1)\nconv1d(1, kernel_size=3, stride=2, padding=1)",
                input_shape=("B", 16), output_shape=("B", 1, 4))


def test_inverse_without_a_positive_input_length_is_a_constraint_error():
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("linear()\nreshape(1)\nconv1d(1, kernel_size=1, padding=3)",
                input_shape=("B", 16), output_shape=("B", 1, 1))


@pytest.mark.parametrize("in_channels,out_channels", [(8, 6), (6, 8)])
def test_groups_must_divide_both_channel_counts(in_channels, out_channels):
    with pytest.raises(HNDLError, match="E_CONSTRAINT.*must divide"):
        resolve(conv1d_source(out_channels, 1, 1, 0, 1, 4),
                input_shape=("B", in_channels, 8), output_shape=("B", out_channels, 8))


def test_contradictory_output_length_is_rejected():
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve(conv1d_source(4, 3, 1, 1, 1, 1), input_shape=("B", 2, 16), output_shape=("B", 4, 15))


@pytest.mark.parametrize("source,message", [
    ("conv1d(4, kernel_size=0)", "E_ARGUMENT"),
    ("conv1d(4, kernel_size=3, stride=0)", "E_ARGUMENT"),
    ("conv1d(4, kernel_size=3, padding=-1)", "E_ARGUMENT"),
    ("conv1d(4, kernel_size=3, dilation=0)", "E_ARGUMENT"),
    ("conv1d(4)", "kernel_size"),
])
def test_invalid_scalar_arguments_are_rejected(source, message):
    with pytest.raises(HNDLError, match=message):
        resolve(source, input_shape=("B", 2, 16), output_shape=("B", 4, 16))


def test_rank_two_and_rank_four_inputs_are_rejected():
    for input_shape, output_shape in ((("B", 16), ("B", 4, 16)), (("B", 2, 8, 8), ("B", 4, 8, 8))):
        with pytest.raises(HNDLError, match="E_CONSTRAINT"):
            resolve(conv1d_source(4, 3, 1, 1, 1, 1), input_shape=input_shape, output_shape=output_shape)


def spectral_singular_value(weight):
    return torch.linalg.matrix_norm(weight.detach().reshape(weight.shape[0], -1), 2).item()


def test_spectral_norm_matches_torch_and_renames_the_registered_state(device):
    source = conv1d_source(8, 4, 2, 1, 1, 1).replace(")", ", spectral_norm=True)")
    plan = resolve(source, input_shape=("B", 4, 32), output_shape=("B", 8, 16))
    assert plan.nodes[0].args["spectral_norm"] is True
    model = build(plan, device=device, initialization_seed=7)
    module = model[plan.nodes[0].id]
    assert sorted(name for name, _ in module.named_parameters()) == ["bias", "parametrizations.weight.original"]
    reference = parametrizations.spectral_norm(torch_conv(4, 8, 4, 2, 1, 1, 1)).to(device)
    reference.load_state_dict(module.state_dict())

    x = torch.randn(3, 4, 32, device=device)
    actual_input = x.clone().requires_grad_()
    expected_input = x.clone().requires_grad_()
    actual = model(x=actual_input)["output"]
    expected = reference(expected_input)
    torch.testing.assert_close(actual, expected)
    (actual.square().mean()).backward()
    (expected.square().mean()).backward()
    torch.testing.assert_close(actual_input.grad, expected_input.grad)
    torch.testing.assert_close(module.parametrizations.weight.original.grad,
                               reference.parametrizations.weight.original.grad)


def test_spectral_norm_drives_the_effective_kernel_to_unit_norm(device):
    source = conv1d_source(16, 4, 2, 1, 1, 1).replace(")", ", spectral_norm=True)")
    plan = resolve(source, input_shape=("B", 8, 32), output_shape=("B", 16, 16))
    model = build(plan, device=device, initialization_seed=11)
    module = model[plan.nodes[0].id]
    for _ in range(20):
        model(x=torch.randn(2, 8, 32, device=device))
    assert spectral_singular_value(module.weight) >= 1.0 - 1e-5
    assert spectral_singular_value(module.weight) == pytest.approx(1.0, abs=1e-2)


def test_spectral_norm_does_not_change_shape_inference():
    source = "linear()\nreshape(2)\nconv1d(4, kernel_size=3, padding=1, spectral_norm=True)"
    plan = resolve(source, input_shape=("B", 16), output_shape=("B", 4, 8))
    assert plan.nodes[0].args["out_features"] == 16
    assert plan.nodes[1].output_shapes["out"] == ("B", 2, 8)
    assert plan.nodes[2].args["in_channels"] == 2
    plain = resolve(source.replace(", spectral_norm=True", ""),
                    input_shape=("B", 16), output_shape=("B", 4, 8))
    assert [dict(n.output_shapes) for n in plan.nodes] == [dict(n.output_shapes) for n in plain.nodes]


def test_plain_convolution_is_unchanged_when_spectral_norm_is_disabled():
    plan = resolve(conv1d_source(4, 3, 1, 1, 1, 1), input_shape=("B", 2, 16), output_shape=("B", 4, 16))
    assert plan.nodes[0].args["spectral_norm"] is False
    module = build(plan, device="cpu", initialization_seed=3)[plan.nodes[0].id]
    assert sorted(name for name, _ in module.named_parameters()) == ["bias", "weight"]
    assert not list(module.named_buffers())


def test_causal_conv1d_bijective_solver_and_causality(device):
    # Bijective: with stride=1, output length is uniquely equal to input length
    plan = resolve("conv1d(16, kernel_size=4, causal=True)",
                   input_shape=("B", 8, 32), output_shape=("B", 16, 32))
    assert plan.nodes[0].output_shapes["out"] == ("B", 16, 32)

    # Backward solver: input length is inferred backward from output length
    plan_back = resolve("linear()\nreshape(2)\nconv1d(4, kernel_size=4, causal=True)",
                        input_shape=("B", 16), output_shape=("B", 4, 8))
    assert plan_back.nodes[1].output_shapes["out"] == ("B", 2, 8)
    assert plan_back.nodes[2].input_shapes["x"] == ("B", 2, 8)

    # Verify causality: gradient of output at position t w.r.t input at t+k (k>0) is 0
    model = build(plan, device=device, initialization_seed=42)
    x = torch.randn(2, 8, 32, device=device, requires_grad=True)
    out = model(x=x)["output"]

    # Target position t=10
    loss = out[:, :, 10].sum()
    loss.backward()
    # Gradient w.r.t future positions (> 10) must be exactly 0
    assert (x.grad[:, :, 11:] == 0).all(), "Future input positions leaked into past/present output"


def test_causal_conv1d_parity_against_explicit_pad(device):
    kernel_size, dilation, in_c, out_c, length = 5, 2, 4, 8, 20
    source = f"conv1d({out_c}, kernel_size={kernel_size}, dilation={dilation}, causal=True)"
    plan = resolve(source, input_shape=("B", in_c, length), output_shape=("B", out_c, length))
    model = build(plan, device=device, initialization_seed=7)
    module = model[plan.nodes[0].id]

    x = torch.randn(3, in_c, length, device=device, requires_grad=True)
    mirror = x.detach().clone().requires_grad_()
    actual = model(x=x)["output"]

    # Explicit left pad
    left_pad = dilation * (kernel_size - 1)
    padded = F.pad(mirror, (left_pad, 0))
    expected = F.conv1d(padded, module.weight, module.bias, stride=1, padding=0, dilation=dilation)
    torch.testing.assert_close(actual, expected)

    actual.square().mean().backward()
    expected.square().mean().backward()
    torch.testing.assert_close(x.grad, mirror.grad)


def test_causal_requires_zero_padding():
    with pytest.raises(HNDLError, match="E_ARGUMENT.*causal"):
        resolve("conv1d(8, kernel_size=3, padding=1, causal=True)",
                input_shape=("B", 4, 16), output_shape=("B", 8, 16))


def test_channels_last_sequence_format_parity(device):
    # channels_last format: [B, T, C]
    source = "conv1d(16, kernel_size=3, padding=1, channels_last=True)"
    plan = resolve(source, input_shape=("B", 24, 8), output_shape=("B", 24, 16))
    assert plan.nodes[0].input_shapes["x"] == ("B", 24, 8)
    assert plan.nodes[0].output_shapes["out"] == ("B", 24, 16)

    model = build(plan, device=device, initialization_seed=15)
    module = model[plan.nodes[0].id]

    x = torch.randn(2, 24, 8, device=device, requires_grad=True)
    mirror = x.detach().clone().requires_grad_()
    actual = model(x=x)["output"]

    # Reference via transposition
    transposed = mirror.transpose(1, 2)
    expected = F.conv1d(transposed, module.weight, module.bias, stride=1, padding=1, dilation=1)
    expected = expected.transpose(1, 2).contiguous()
    torch.testing.assert_close(actual, expected)

    actual.square().mean().backward()
    expected.square().mean().backward()
    torch.testing.assert_close(x.grad, mirror.grad)


def test_causal_and_channels_last_combined(device):
    # Modern sequence layer: causal depthwise conv1d on [B, T, D]
    source = "conv1d(32, kernel_size=4, groups=32, causal=True, channels_last=True)"
    plan = resolve(source, input_shape=("B", 16, 32), output_shape=("B", 16, 32))
    model = build(plan, device=device, initialization_seed=21)
    module = model[plan.nodes[0].id]

    x = torch.randn(2, 16, 32, device=device, requires_grad=True)
    actual = model(x=x)["output"]
    assert actual.shape == (2, 16, 32)

    # Reference check
    ref_fn = _reference(module)
    expected = ref_fn(x)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("kernel_size,dilation,groups", [(4, 1, 16), (3, 2, 1), (1, 1, 16)])
@pytest.mark.parametrize("parts", [(1,) * 10, (4, 1, 2, 3)])
def test_causal_channels_last_conv1d_inference_cache_parity(device, kernel_size, dilation, groups, parts):
    from hndl.torch import InferenceCache

    source = f"conv1d(16, kernel_size={kernel_size}, dilation={dilation}, groups={groups}, causal=True, channels_last=True)"
    plan = resolve(source, input_shape=("B", 10, 16), output_shape=("B", 10, 16))
    model = build(plan, device=device, initialization_seed=29).eval()
    x = torch.randn(2, 10, 16, device=device)

    with torch.no_grad():
        expected = model(x)
        cache = InferenceCache(max_seq_len=10)
        streamed = torch.cat([model(chunk, cache=cache) for chunk in x.split(parts, dim=1)], dim=1)
        torch.testing.assert_close(streamed, expected, rtol=1e-5, atol=1e-5)
        prof = plan.profile(batch_size=2, cache_capacity=10)
        assert prof.kv_cache_bytes == cache.allocated_bytes


@pytest.mark.parametrize("source", [
    "conv1d(16, kernel_size=3, padding=1, channels_last=True)",
    "conv1d(16, kernel_size=3, causal=True)",
])
def test_non_streaming_conv1d_rejected_by_inference_cache(source):
    from hndl.torch import InferenceCache

    in_shape = ("B", 8, 16) if "channels_last=True" in source else ("B", 16, 8)
    plan = resolve(source, input_shape=in_shape, output_shape=in_shape)
    model = build(plan, device="cpu").eval()
    with torch.no_grad(), pytest.raises(HNDLError, match="E_UNSUPPORTED"):
        model(torch.randn(1, *in_shape[1:]), cache=InferenceCache(max_seq_len=8))
