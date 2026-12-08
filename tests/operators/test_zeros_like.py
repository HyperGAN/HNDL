"""Numerics, inference, dtype handling, and error codes for ``zeros_like``."""

import subprocess
import sys

import pytest
import torch

from hndl import HNDLError, Registry, parameter_roles, resolve
from hndl.testing import check_operator
from hndl.torch import DTYPES, build

REGISTRY = Registry.builtins()

SHAPES = [
    pytest.param(("B", 8), id="rank2"),
    pytest.param(("B", 5, 12), id="rank3"),
    pytest.param(("B", 3, 6, 6), id="rank4"),
    pytest.param(("B", 2, 3, 4, 4), id="rank5"),
]


def test_passes_standard_operator_checks():
    check_operator(REGISTRY, "zeros_like")


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("value", [0.0, 1.0, -2.5])
def test_emits_matching_shape_and_constant_value(shape, value, device):
    plan = resolve(f"zeros_like(value={value})", input_shape=shape, output_shape=shape)
    model = build(plan, device=device)
    x = torch.randn(3, *shape[1:], device=device, requires_grad=True)
    out = model(x=x)["output"]
    assert tuple(out.shape) == (3, *shape[1:])
    assert out.dtype == torch.float32
    assert out.device == x.device
    torch.testing.assert_close(out, torch.full((3, *shape[1:]), value, device=device))
    assert not out.requires_grad and out.grad_fn is None


def test_default_value_is_zero(device):
    plan = resolve("zeros_like()", input_shape=("B", 6, 8), output_shape=("B", 6, 8))
    assert plan.nodes[0].args["value"] == 0.0
    model = build(plan, device=device)
    x = torch.randn(2, 6, 8, device=device)
    out = model(x=x)["output"]
    assert torch.equal(out, torch.zeros(2, 6, 8, device=device))


def test_dynamic_batch_and_sequence_length(device):
    plan = resolve("zeros_like(value=0.5)", input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    model = build(plan, device=device)
    for batch, seq_len in ((1, 5), (3, 17)):
        x = torch.randn(batch, seq_len, 16, device=device)
        out = model["n0"](x)
        assert tuple(out.shape) == (batch, seq_len, 16)
        torch.testing.assert_close(out, torch.full((batch, seq_len, 16), 0.5, device=device))


@pytest.mark.parametrize("input_dtype", ["int64", "int32", "bool"])
@pytest.mark.parametrize("plan_dtype", ["float32", "float16", "bfloat16"])
def test_non_float_inputs_emit_compute_dtype(input_dtype, plan_dtype, device):
    plan = resolve(
        "zeros_like(value=1.5)",
        input_shape=("B", 4, 6),
        output_shape=("B", 4, 6),
        input_dtype=input_dtype,
        dtype=plan_dtype,
    )
    model = build(plan, device=device)
    if input_dtype == "bool":
        x = torch.rand(2, 4, 6, device=device) > 0.5
    else:
        x = torch.randint(0, 8, (2, 4, 6), device=device, dtype=getattr(torch, input_dtype))
    out = model(x=x)["output"]
    expected_dtype = DTYPES[plan_dtype]
    assert out.dtype == expected_dtype
    torch.testing.assert_close(out, torch.full((2, 4, 6), 1.5, device=device, dtype=expected_dtype))


def test_stateless_and_parameter_roles(device):
    plan = resolve("zeros_like(value=2.0)", input_shape=("B", 4), output_shape=("B", 4))
    model = build(plan, device=device)
    node = model["n0"]
    assert list(node.parameters()) == []
    assert list(node.buffers()) == []
    assert node.state_dict() == {}
    assert model.build_receipt["state_bytes"] == 0
    assert parameter_roles(model) == {}
    assert "value=2.0" in repr(node)


def test_train_and_eval_agree_and_no_grad_flows_through_zeros_like(device):
    plan = resolve("h = linear(8)\nz = zeros_like(h, value=2.0)\nadd(h, z)",
                   input_shape=("B", 4), output_shape=("B", 8))
    model = build(plan, device=device, initialization_seed=7)
    x = torch.randn(3, 4, device=device, requires_grad=True)
    mirror = x.detach().clone().requires_grad_()

    model.train()
    out_train = model(x=x)["output"]
    model.eval()
    out_eval = model(x=x.detach())["output"]
    torch.testing.assert_close(out_train.detach(), out_eval)

    ref = model["n0"](mirror) + 2.0
    torch.testing.assert_close(out_train, ref)
    out_train.square().mean().backward()
    ref.square().mean().backward()
    torch.testing.assert_close(x.grad, mirror.grad)


def test_bidirectional_shape_inference():
    backward = resolve("linear()\nzeros_like()", input_shape=("B", 12), output_shape=("B", 7))
    assert backward.nodes[0].args["out_features"] == 7
    assert backward.nodes[1].input_shapes["x"] == ("B", 7)

    forward = resolve("zeros_like()\nlinear()", input_shape=("B", 5, 9), output_shape=("B", 5, 3))
    assert forward.nodes[0].output_shapes["out"] == ("B", 5, 9)
    assert forward.nodes[1].args["in_features"] == 9


def test_moves_with_device_and_dtype():
    plan = resolve("zeros_like(value=3.0)", input_shape=("B", 4), output_shape=("B", 4))
    model = build(plan, device="cpu")
    model = model.to(dtype=torch.bfloat16)
    out_bf16 = model["n0"](torch.randn(2, 4, dtype=torch.bfloat16))
    assert out_bf16.dtype == torch.bfloat16
    torch.testing.assert_close(out_bf16, torch.full((2, 4), 3.0, dtype=torch.bfloat16))

    if torch.cuda.is_available():
        model = model.to(device="cuda:0", dtype=torch.float16)
        out_cuda = model["n0"](torch.randn(2, 4, device="cuda:0", dtype=torch.float16))
        assert out_cuda.device.type == "cuda" and out_cuda.dtype == torch.float16
        torch.testing.assert_close(out_cuda, torch.full((2, 4), 3.0, device="cuda:0", dtype=torch.float16))


@pytest.mark.parametrize("source", [
    "zeros_like(1.0)",
    "zeros_like(value='zero')",
    "zeros_like(value=True)",
    "zeros_like(unknown=1)",
])
def test_invalid_arguments_report_e_argument(source):
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve(source, input_shape=("B", 4), output_shape=("B", 4))


def test_static_inspection_does_not_import_torch():
    code = (
        "import sys\n"
        "from hndl._inspection import InspectionRegistry\n"
        "spec = InspectionRegistry().get('zeros_like')\n"
        "assert spec.alias == 'zeros_like'\n"
        "assert 'torch' not in sys.modules, 'torch was imported during static inspection!'\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_standalone_export_round_trip():
    plan = resolve("z = zeros_like(x, value=1.0)\nadd(x, z)", input_shape=("B", 4), output_shape=("B", 4))
    ns = {}
    exec(plan.to_python_source(), ns)
    exported = ns["Model"]().eval()
    x = torch.randn(2, 4)
    torch.testing.assert_close(exported(x), x + 1.0)
