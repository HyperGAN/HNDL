"""Detach semantics, inference, and error codes for ``stop_grad``."""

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
    check_operator(REGISTRY, "stop_grad")


@pytest.mark.parametrize("shape", SHAPES)
def test_preserves_values_and_detaches_output(shape, device):
    plan = resolve("stop_grad()", input_shape=shape, output_shape=shape)
    model = build(plan, device=device)
    x = torch.randn(3, *shape[1:], device=device, requires_grad=True)
    out = model(x=x)["output"]
    assert tuple(out.shape) == (3, *shape[1:])
    assert out.dtype == x.dtype and out.device == x.device
    assert torch.equal(out, x)
    assert out.requires_grad is False
    assert out.grad_fn is None


def test_zero_gradient_flows_through_detached_path(device):
    plan = resolve(
        'h = linear(8, name="upstream")\ns = stop_grad(h, name="sg")\nlinear(s, 4, name="downstream")',
        input_shape=("B", 6),
        output_shape=("B", 4),
    )
    model = build(plan, device=device, initialization_seed=3)
    x = torch.randn(3, 6, device=device, requires_grad=True)
    out = model(x=x)["output"]
    assert out.requires_grad is True
    out.square().mean().backward()

    assert x.grad is None
    assert model["upstream"].weight.grad is None
    assert model["upstream"].bias.grad is None
    assert model["downstream"].weight.grad is not None
    assert model["downstream"].weight.grad.isfinite().all()
    assert model["downstream"].weight.grad.abs().sum() > 0


def test_residual_with_stop_grad_halves_gradient_relative_to_live_sum(device):
    plan = resolve("add(x, stop_grad(x))", input_shape=("B", 8), output_shape=("B", 8))
    model = build(plan, device=device)
    x = torch.randn(3, 8, device=device, requires_grad=True)
    out = model(x=x)["output"]
    torch.testing.assert_close(out, 2.0 * x)
    out.sum().backward()
    # Gradient flows only through the live branch (1.0), not through stop_grad(x) (0.0).
    torch.testing.assert_close(x.grad, torch.ones_like(x))


def test_stateless_and_parameter_roles(device):
    plan = resolve("stop_grad()", input_shape=("B", 8), output_shape=("B", 8))
    model = build(plan, device=device)
    node = model["n0"]
    assert list(node.parameters()) == []
    assert list(node.buffers()) == []
    assert node.state_dict() == {}
    assert model.build_receipt["state_bytes"] == 0
    assert parameter_roles(model) == {}


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_preserves_compute_dtype(dtype, device):
    plan = resolve("stop_grad()", input_shape=("B", 4, 8), output_shape=("B", 4, 8), dtype=dtype)
    model = build(plan, device=device)
    torch_dtype = DTYPES[dtype]
    x = torch.randn(2, 4, 8, device=device, dtype=torch_dtype, requires_grad=True)
    out = model(x=x)["output"]
    assert out.dtype == torch_dtype
    assert out.requires_grad is False
    assert torch.equal(out, x)


def test_bidirectional_shape_inference():
    backward = resolve("linear()\nstop_grad()", input_shape=("B", 16), output_shape=("B", 7))
    assert backward.nodes[0].args["out_features"] == 7
    assert backward.nodes[1].input_shapes["x"] == ("B", 7)

    forward = resolve("stop_grad()\nlinear()", input_shape=("B", 3, 6), output_shape=("B", 3, 4))
    assert forward.nodes[0].output_shapes["out"] == ("B", 3, 6)
    assert forward.nodes[1].args["in_features"] == 6


@pytest.mark.parametrize("source", ["stop_grad(1)", "stop_grad(alpha=1.0)"])
def test_unexpected_arguments_report_e_argument(source):
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve(source, input_shape=("B", 8), output_shape=("B", 8))


def test_static_inspection_does_not_import_torch():
    code = (
        "import sys\n"
        "from hndl._inspection import InspectionRegistry\n"
        "spec = InspectionRegistry().get('stop_grad')\n"
        "assert spec.alias == 'stop_grad'\n"
        "assert 'torch' not in sys.modules, 'torch was imported during static inspection!'\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_standalone_export_round_trip():
    plan = resolve("add(x, stop_grad(x))", input_shape=("B", 6), output_shape=("B", 6))
    ns = {}
    exec(plan.to_python_source(), ns)
    exported = ns["Model"]().eval()
    x = torch.randn(2, 6, requires_grad=True)
    out = exported(x)
    torch.testing.assert_close(out, 2.0 * x)
    out.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
