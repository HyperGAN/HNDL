"""Tests for ``fold_batch`` and ``unfold_batch`` operators."""

import pytest
import torch
from torch.autograd import forward_ad

from hndl import HNDLError, Registry, ResolvedPlan, resolve
from hndl.deployment import export_program
from hndl.export import prepare_for_export
from hndl.matching import _is_stateful_node
from hndl.testing import check_operator
from hndl.torch import DTYPES, build

REGISTRY = Registry.builtins()
DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _compile_standalone(plan, model, device):
    ns = {}
    exec(plan.to_python_source(), ns)
    gen = ns["Model"]().to(device=device).eval()
    gen.load_state_dict(model.state_dict())
    return gen


def test_passes_standard_operator_checks():
    check_operator(REGISTRY, "fold_batch")
    check_operator(REGISTRY, "unfold_batch")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "shape,axis,expected_folded",
    [
        ((2, 4, 8), 1, (8, 8)),
        ((3, 4, 8), -1, (24, 4)),
        ((2, 3, 5, 6), 1, (6, 5, 6)),
        ((2, 3, 5, 6), 2, (10, 3, 6)),
        ((2, 3, 5, 6), -1, (12, 3, 5)),
        ((2, 3, 5, 6), -2, (10, 3, 6)),
        ((2, 2, 3, 4, 5), 2, (6, 2, 4, 5)),
        ((2, 1, 5, 6), 1, (2, 5, 6)),
    ],
)
def test_exact_lossless_roundtrip_and_gradients(device, shape, axis, expected_folded):
    rank = len(shape)
    resolved = axis + rank if axis < 0 else axis
    size = shape[resolved]
    contract = ("B", *shape[1:])
    plan = resolve(
        f"a = fold_batch(x, {axis}, name='fold')\nunfold_batch(a, {size}, {axis}, name='unfold')",
        input_shape=contract,
        output_shape=contract,
    )
    model = build(plan, device=device)
    x = torch.randn(*shape, device=device, requires_grad=True)
    folded = model["fold"](x)
    assert tuple(folded.shape) == expected_folded
    restored = model(x=x)["output"]
    torch.testing.assert_close(restored, x)

    weight = torch.randn_like(x)
    (restored * weight).sum().backward()
    torch.testing.assert_close(x.grad, weight)


@pytest.mark.parametrize("device", DEVICES)
def test_stacked_batch_multiples(device):
    src = """
    a = fold_batch(x, 1, name="f1")
    b = fold_batch(a, 1, name="f2")
    c = linear(b, 6, name="proj")
    d = unfold_batch(c, 3, 1, name="u2")
    unfold_batch(d, 2, 1, name="u1")
    """
    plan = resolve(src, input_shape=("B", 2, 3, 4), output_shape=("B", 2, 3, 6))
    nodes = {n.id: n for n in plan.nodes}
    assert nodes["f1"].output_shapes["out"] == ("2*B", 3, 4)
    assert nodes["f2"].output_shapes["out"] == ("6*B", 4)
    assert nodes["u2"].output_shapes["out"] == ("2*B", 3, 6)
    assert nodes["u1"].output_shapes["out"] == ("B", 2, 3, 6)

    # Round-trip JSON preserves stacked symbolic multiples
    restored = ResolvedPlan.from_json(plan.to_json())
    assert restored.semantic_digest == plan.semantic_digest

    model = build(plan, device=device, initialization_seed=7).eval()
    for b in (1, 3):
        x = torch.randn(b, 2, 3, 4, device=device)
        out = model(x=x)["output"]
        expected = model["proj"](x.reshape(b * 6, 4)).reshape(b, 2, 3, 6)
        torch.testing.assert_close(out, expected)


def test_unit_axis_fold_keeps_single_plan_batch():
    plan = resolve(
        "a = fold_batch(x, 1, name='fold')\nb = linear(a, 6, name='proj')\nunfold_batch(b, 1, 1, name='unfold')",
        input_shape=("B", 1, 4, 8),
        output_shape=("B", 1, 4, 6),
    )
    nodes = {n.id: n for n in plan.nodes}
    assert nodes["fold"].output_shapes["out"] == ("B", 4, 8)
    assert nodes["unfold"].output_shapes["out"] == ("B", 1, 4, 6)


def test_bidirectional_shape_inference():
    plan = resolve(
        "fold_batch(1, name='f')\nlinear(name='proj')\nunfold_batch(4, 1, name='u')",
        input_shape=("B", 4, 6, 8),
        output_shape=("B", 4, 6, 12),
    )
    nodes = {n.id: n for n in plan.nodes}
    assert nodes["proj"].input_shapes["x"] == ("4*B", 6, 8)
    assert nodes["proj"].output_shapes["out"] == ("4*B", 6, 12)
    assert nodes["proj"].args["in_features"] == 8
    assert nodes["proj"].args["out_features"] == 12


def test_profile_and_matching_stateless():
    plan = resolve(
        "fold_batch(1, name='f')\nunfold_batch(4, 1, name='u')",
        input_shape=("B", 4, 8, 16),
        output_shape=("B", 4, 8, 16),
    )
    prof = plan.profile(batch_size=2)
    assert prof.total_parameters == 0
    assert prof.forward_flops == 0
    for node in plan.nodes:
        assert not _is_stateful_node(node)
        assert prof[node.id].forward_flops == 0
        assert prof[node.id].total_parameters == 0


@pytest.mark.parametrize(
    "source,in_shape,out_shape,code",
    [
        ("fold_batch(0)\nunfold_batch(2, 1)", ("B", 2, 4), ("B", 2, 4), "E_ARGUMENT"),
        ("fold_batch(-3)\nunfold_batch(2, 1)", ("B", 2, 4), ("B", 2, 4), "E_ARGUMENT"),
        ("fold_batch(3)\nunfold_batch(2, 1)", ("B", 2, 4), ("B", 2, 4), "E_ARGUMENT"),
        ("fold_batch(1)", ("B", 8), ("B", 8), "E_CONSTRAINT"),
        ("fold_batch(1)\nunfold_batch(2048, 1)", ("B", 2048, 4), ("B", 2048, 4), "E_RESOURCE"),
        ("fold_batch(1)\nunfold_batch(2, 0)", ("B", 2, 4), ("B", 2, 4), "E_ARGUMENT"),
        ("fold_batch(1)\nunfold_batch(2, -3)", ("B", 2, 4), ("B", 2, 4), "E_ARGUMENT"),
        ("fold_batch(1)\nunfold_batch(2, 3)", ("B", 2, 4), ("B", 2, 4), "E_ARGUMENT"),
        ("unfold_batch(2, 1)", ("B", 2, 4), ("B", 2, 2, 4), "E_CONSTRAINT"),
        ("fold_batch(1)\nunfold_batch(3, 1)", ("B", 4, 8), ("B", 3, 8), "E_CONSTRAINT"),
        ("unfold_batch(1, 1)\nfold_batch(1)", ("B", 2, 2, 2, 2), ("B", 2, 2, 2, 2), "E_CONSTRAINT"),
    ],
)
def test_validation_and_constraint_errors(source, in_shape, out_shape, code):
    with pytest.raises(HNDLError, match=code):
        resolve(source, input_shape=in_shape, output_shape=out_shape)


def test_runtime_indivisible_batch_rejected():
    plan = resolve(
        "fold_batch(1, name='f')\nunfold_batch(3, 1, name='u')",
        input_shape=("B", 3, 4),
        output_shape=("B", 3, 4),
    )
    model = build(plan, device="cpu")
    with pytest.raises(HNDLError, match="E_RUNTIME"):
        model["u"](torch.randn(5, 4))


@pytest.mark.parametrize("device", DEVICES)
def test_fwad_gradcheck_prepared_compile_and_export(device):
    src = "fold_batch(1, name='f')\nlinear(6, name='proj')\nunfold_batch(3, 1, name='u')"
    plan = resolve(src, input_shape=("B", 3, 4, 8), output_shape=("B", 3, 4, 6))
    model = build(plan, device=device, initialization_seed=11).eval()
    x = torch.randn(2, 3, 4, 8, device=device)

    with torch.no_grad():
        ref = model(x=x)["output"]
        prepared = model.prepare()
        torch.testing.assert_close(prepared(x), ref)

        standalone = _compile_standalone(plan, model, device)
        torch.testing.assert_close(standalone(x), ref)

        exported_mod = prepare_for_export(model, x)
        torch.testing.assert_close(exported_mod(x), ref)

        ep = export_program(model, x, dynamic_batch=True)
        torch.testing.assert_close(ep.module()(x), ref)
        x_other_b = torch.randn(5, 3, 4, 8, device=device)
        torch.testing.assert_close(ep.module()(x_other_b), model(x=x_other_b)["output"])

        compiled = torch.compile(exported_mod, fullgraph=True)
        torch.testing.assert_close(compiled(x), ref, atol=1e-5, rtol=1e-4)

    # Forward-mode AD (fwAD)
    t_x = torch.randn_like(x)
    with forward_ad.dual_level():
        dx = forward_ad.make_dual(x, t_x)
        dy = model["u"](model["proj"](model["f"](dx)))
        primal, tangent = forward_ad.unpack_dual(dy)
        torch.testing.assert_close(primal, ref)
        assert tangent is not None and tangent.isfinite().all()

    # Double gradcheck on fold + unfold
    model_f64 = model.double()
    x64 = torch.randn(2, 3, 4, 8, device=device, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t: model_f64["u"](model_f64["f"](t)), (x64,), eps=1e-6, atol=1e-4
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision qualified on CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_reduced_precision_cuda(dtype):
    plan = resolve(
        "fold_batch(2)\nlinear(8)\nunfold_batch(3, 2)",
        input_shape=("B", 4, 3, 6),
        output_shape=("B", 4, 3, 8),
        dtype=dtype,
    )
    model = build(plan, device="cuda:0")
    x = torch.randn(2, 4, 3, 6, device="cuda:0", dtype=DTYPES[dtype])
    out = model(x=x)["output"]
    assert out.dtype == DTYPES[dtype]
    assert out.isfinite().all()
