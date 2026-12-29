"""Tests for the ``flip`` operator."""

import pytest
import torch
from torch.autograd import forward_ad

from hndl import HNDLError, Registry, resolve
from hndl.deployment import export_program
from hndl.export import prepare_for_export
from hndl.matching import _is_stateful_node
from hndl.testing import check_operator
from hndl.torch import DTYPES, InferenceCache, build

REGISTRY = Registry.builtins()
DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _compile_standalone(plan, model, device):
    ns = {}
    exec(plan.to_python_source(), ns)
    gen = ns["Model"]().to(device=device).eval()
    gen.load_state_dict(model.state_dict())
    return gen


def test_passes_standard_operator_checks():
    check_operator(REGISTRY, "flip")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "shape,dim",
    [
        ((2, 6), 1),
        ((2, 6), -1),
        ((2, 5, 8), 1),
        ((2, 5, 8), 2),
        ((2, 5, 8), -2),
        ((2, 3, 4, 5), 2),
        ((2, 3, 4, 5), -1),
        ((2, 2, 3, 4, 5), 3),
        ((2, 2, 3, 4, 5), -3),
    ],
)
def test_exact_reversal_self_inverse_and_gradients(device, shape, dim):
    contract = ("B", *shape[1:])
    plan = resolve(f"a = flip(x, {dim}, name='f1')\nflip(a, {dim}, name='f2')", input_shape=contract, output_shape=contract)
    model = build(plan, device=device)
    x = torch.randn(*shape, device=device, requires_grad=True)
    flipped = model["f1"](x)
    resolved = dim + len(shape) if dim < 0 else dim
    torch.testing.assert_close(flipped, torch.flip(x, dims=(resolved,)))
    restored = model(x=x)["output"]
    torch.testing.assert_close(restored, x)

    weight = torch.randn_like(x)
    (flipped * weight).sum().backward()
    torch.testing.assert_close(x.grad, torch.flip(weight, dims=(resolved,)))


def test_bidirectional_inference_and_zero_profile_cost():
    plan = resolve("linear(name='proj')\nflip(1, name='rev')", input_shape=("B", 6, 8), output_shape=("B", 6, 12))
    nodes = {n.id: n for n in plan.nodes}
    assert nodes["proj"].args["out_features"] == 12
    assert not _is_stateful_node(nodes["rev"])
    prof = plan.profile(batch_size=2)
    assert prof["rev"].total_parameters == 0
    assert prof["rev"].forward_flops == 0


@pytest.mark.parametrize(
    "source,shape",
    [
        ("flip(0)", ("B", 4, 8)),
        ("flip(-3)", ("B", 4, 8)),
        ("flip(3)", ("B", 4, 8)),
        ("flip(-2)", ("B", 8)),
    ],
)
def test_rejects_batch_and_out_of_range_axes(source, shape):
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve(source, input_shape=shape, output_shape=shape)


def test_streaming_guards_sequence_axis_but_allows_feature_axis():
    # Feature-axis flip streams tokenwise cleanly alongside causal attention.
    ok_plan = resolve(
        "flip(-1)\nattention(2, causal=True)",
        input_shape=("B", 6, 8),
        output_shape=("B", 6, 8),
    )
    model = build(ok_plan, device="cpu", initialization_seed=5).eval()
    x = torch.randn(2, 6, 8)
    with torch.no_grad():
        full = model(x)
        cache = InferenceCache(max_seq_len=8)
        parts = [model(x[:, :3], cache=cache), *(model(x[:, i : i + 1], cache=cache) for i in range(3, 6))]
        torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=1e-5, rtol=1e-5)

    # Sequence-axis flip must be rejected for incremental streaming.
    bad_plan = resolve(
        "flip(1)\nattention(2, causal=True)",
        input_shape=("B", 6, 8),
        output_shape=("B", 6, 8),
    )
    bad_model = build(bad_plan, device="cpu", initialization_seed=5).eval()
    with torch.no_grad(), pytest.raises(HNDLError, match="E_UNSUPPORTED"):
        bad_model(x[:, :2], cache=InferenceCache(max_seq_len=8))


@pytest.mark.parametrize("device", DEVICES)
def test_fwad_gradcheck_prepared_compile_and_export(device):
    plan = resolve("flip(1, name='rev')", input_shape=("B", 6, 8), output_shape=("B", 6, 8))
    model = build(plan, device=device).eval()
    x = torch.randn(2, 6, 8, device=device)

    with torch.no_grad():
        ref = model(x=x)["output"]
        torch.testing.assert_close(model.prepare()(x), ref)
        torch.testing.assert_close(_compile_standalone(plan, model, device)(x), ref)
        exported_mod = prepare_for_export(model, x)
        torch.testing.assert_close(exported_mod(x), ref)
        ep = export_program(model, x, dynamic_batch=True)
        torch.testing.assert_close(ep.module()(x), ref)
        compiled = torch.compile(exported_mod, fullgraph=True)
        torch.testing.assert_close(compiled(x), ref)

    t_x = torch.randn_like(x)
    with forward_ad.dual_level():
        dx = forward_ad.make_dual(x, t_x)
        primal, tangent = forward_ad.unpack_dual(model["rev"](dx))
        torch.testing.assert_close(primal, ref)
        torch.testing.assert_close(tangent, torch.flip(t_x, dims=(1,)))

    x64 = torch.randn(2, 6, 8, device=device, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(model["rev"], (x64,), eps=1e-6, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision qualified on CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_reduced_precision_cuda(dtype):
    plan = resolve("flip(-2)", input_shape=("B", 4, 6, 8), output_shape=("B", 4, 6, 8), dtype=dtype)
    model = build(plan, device="cuda:0")
    x = torch.randn(2, 4, 6, 8, device="cuda:0", dtype=DTYPES[dtype])
    out = model(x=x)["output"]
    assert out.dtype == DTYPES[dtype]
    torch.testing.assert_close(out, torch.flip(x, dims=(2,)))
