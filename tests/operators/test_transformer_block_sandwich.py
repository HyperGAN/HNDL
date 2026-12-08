"""Sandwich normalization tests for ``transformer_block`` (Huginn / Gemma-2 style)."""

import subprocess
import sys

import pytest
import torch

from hndl import HNDLError, Registry, ResolvedPlan, parameter_roles, resolve
from hndl.operators.transformer_block import TransformerBlock, _reference
from hndl.testing import check_operator
from hndl.torch import InferenceCache, build, parameter_counts

from .conftest import DEVICES

REGISTRY = Registry.builtins()


def test_passes_standard_operator_checks():
    check_operator(REGISTRY, "transformer_block")


def test_backward_compat_omits_default_and_preserves_digest():
    contract = dict(input_shape=("B", 8, 32), output_shape=("B", 8, 32))
    plan_default = resolve("transformer_block(4)", **contract)
    plan_explicit_false = resolve("transformer_block(4, sandwich_norm=False)", **contract)

    assert "sandwich_norm" not in plan_default.nodes[0].args
    assert "sandwich_norm" not in plan_default.nodes[0].provenance
    assert "sandwich_norm" not in plan_explicit_false.nodes[0].args
    assert plan_default.to_json() == plan_explicit_false.to_json()
    assert plan_default.semantic_digest == plan_explicit_false.semantic_digest

    model_default = build(plan_default, device="cpu", initialization_seed=1)
    assert not hasattr(model_default["n0"], "norm1_post")
    assert not hasattr(model_default["n0"], "norm2_post")
    assert "sandwich_norm" not in repr(model_default["n0"])

    plan_enabled = resolve("transformer_block(4, sandwich_norm=True)", **contract)
    assert plan_enabled.nodes[0].args["sandwich_norm"] is True
    assert plan_enabled.semantic_digest != plan_default.semantic_digest
    restored = ResolvedPlan.from_json(plan_enabled.to_json(), registry=REGISTRY)
    assert restored.to_json() == plan_enabled.to_json()
    assert restored.semantic_digest == plan_enabled.semantic_digest


def _composed_sandwich(module, x):
    """Explicit sandwich-norm block formula: norm_post precedes layer_scale and residual add."""
    branch = module.norm1_post(module.attn(module.norm1(x)))
    if module.gamma1 is not None:
        branch = branch * module.gamma1
    x = x + branch
    branch = module.norm2_post(module.ffn(module.norm2(x)))
    if module.gamma2 is not None:
        branch = branch * module.gamma2
    return x + branch


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "norm,zero_centered,bias,layer_scale,ffn_kind",
    [
        ("layer_norm", False, True, False, "mlp"),
        ("layer_norm", False, False, True, "mlp"),
        ("rms_norm", False, False, False, "swiglu"),
        ("rms_norm", True, False, True, "swiglu"),
    ],
)
def test_sandwich_norm_matches_composed_and_reference_forward_and_backward(
    device, norm, zero_centered, bias, layer_scale, ffn_kind
):
    dtype = torch.float64 if device == "cpu" else torch.float32
    tol = {} if device == "cpu" else {"atol": 1e-5, "rtol": 1e-4}
    torch.manual_seed(19)
    module = TransformerBlock(
        heads=4,
        mlp_ratio=2,
        activation="gelu",
        norm=norm,
        causal=True,
        dropout=0.0,
        layer_scale=layer_scale,
        layer_scale_init=0.25,
        eps=1e-5,
        D=16,
        ffn_kind=ffn_kind,
        bias=bias,
        zero_centered=zero_centered,
        sandwich_norm=True,
    ).to(device=device, dtype=dtype).eval()

    assert "sandwich_norm=True" in repr(module)
    if norm == "rms_norm":
        assert module.norm1_post.zero_centered is zero_centered
        assert module.norm2_post.zero_centered is zero_centered
        assert module.norm1_post.eps == 1e-5
    else:
        assert (module.norm1_post.bias is not None) is bias
        assert (module.norm2_post.bias is not None) is bias
        assert module.norm1_post.eps == 1e-5

    x = torch.randn(3, 6, 16, device=device, dtype=dtype)
    x_actual = x.detach().clone().requires_grad_()
    x_composed = x.detach().clone().requires_grad_()
    x_ref = x.detach().clone().requires_grad_()

    actual = module(x_actual)
    expected = _composed_sandwich(module, x_composed)
    ref_out = _reference(module)(x_ref)

    torch.testing.assert_close(actual, expected, **tol)
    torch.testing.assert_close(actual, ref_out, **tol)

    weight = torch.randn_like(actual)
    (actual * weight).sum().backward()
    actual_grads = {name: p.grad.clone() for name, p in module.named_parameters()}
    module.zero_grad()
    (expected * weight).sum().backward()
    torch.testing.assert_close(x_actual.grad, x_composed.grad, **tol)
    for name, p in module.named_parameters():
        assert actual_grads[name].isfinite().all(), name
        torch.testing.assert_close(actual_grads[name], p.grad, **tol)


def test_sandwich_norm_cannot_combine_with_post_norm():
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve(
            "transformer_block(4, sandwich_norm=True, post_norm=True)",
            input_shape=("B", 6, 16),
            output_shape=("B", 6, 16),
        )
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        TransformerBlock(
            heads=4,
            mlp_ratio=2,
            activation="gelu",
            norm="layer_norm",
            causal=False,
            dropout=0.0,
            layer_scale=False,
            layer_scale_init=1e-5,
            eps=1e-5,
            D=16,
            post_norm=True,
            sandwich_norm=True,
        )


@pytest.mark.parametrize("norm", ["layer_norm", "rms_norm"])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("layer_scale", [False, True])
def test_sandwich_norm_parameter_roles_and_counts(norm, bias, layer_scale):
    source = f'transformer_block(4, norm="{norm}", bias={bias}, layer_scale={layer_scale}, sandwich_norm=True)'
    plan = resolve(source, input_shape=("B", 6, 16), output_shape=("B", 6, 16))
    model = build(plan, device="cpu", initialization_seed=3)

    model_roles = parameter_roles(model)
    assert set(model_roles) == {name for name, _ in model.named_parameters()}
    roles = parameter_roles(model["n0"])
    assert roles["norm1_post.weight"] == "norm_scale"
    assert roles["norm2_post.weight"] == "norm_scale"
    if norm == "layer_norm" and bias:
        assert roles["norm1_post.bias"] == "norm_bias"
        assert roles["norm2_post.bias"] == "norm_bias"
    else:
        assert "norm1_post.bias" not in roles
        assert "norm2_post.bias" not in roles
    if layer_scale:
        assert roles["gamma1"] == "residual_gate"
        assert roles["gamma2"] == "residual_gate"

    counts = parameter_counts(plan)
    actual_count = sum(p.numel() for p in model["n0"].parameters())
    assert counts == {"n0": actual_count}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision is qualified on CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("norm", ["layer_norm", "rms_norm"])
def test_sandwich_norm_reduced_precision_on_cuda(dtype, norm):
    source = f'transformer_block(4, causal=True, norm="{norm}", sandwich_norm=True, layer_scale=True, layer_scale_init=0.5)'
    contract = dict(input_shape=("B", 10, 32), output_shape=("B", 10, 32))
    plan = resolve(source, dtype=dtype, **contract)
    model = build(plan, device="cuda:0", initialization_seed=5)
    torch_dtype = getattr(torch, dtype)
    assert all(p.dtype == torch_dtype for p in model.parameters())
    x = torch.randn(2, 10, 32, device="cuda:0", dtype=torch_dtype, requires_grad=True)
    out = model(x=x)["output"]
    assert out.dtype == torch_dtype and out.shape == (2, 10, 32) and out.isfinite().all()
    out.float().square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()

    exact = build(resolve(source, **contract), device="cuda:0", initialization_seed=5)
    torch.testing.assert_close(out.float(), exact(x=x.detach().float())["output"], atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("device", DEVICES)
def test_sandwich_norm_incremental_decoding_matches_full(device):
    plan = resolve(
        'transformer_block(4, causal=True, rope=True, norm="rms_norm", ffn_kind="swiglu", sandwich_norm=True)',
        input_shape=("B", 8, 16),
        output_shape=("B", 8, 16),
    )
    model = build(plan, device=device, initialization_seed=7).eval()
    x = torch.randn(2, 8, 16, device=device)
    full = model(x=x)["output"]

    cache = InferenceCache(max_seq_len=16)
    with torch.no_grad():
        first = model(x=x[:, :5], cache=cache)["output"]
        second = model(x=x[:, 5:], cache=cache)["output"]
    incremental = torch.cat([first, second], dim=1)
    torch.testing.assert_close(incremental, full, atol=2e-5, rtol=2e-5)


def test_static_inspection_does_not_import_torch():
    code = (
        "import sys\n"
        "from hndl._inspection import InspectionRegistry\n"
        "spec = InspectionRegistry().get('transformer_block')\n"
        "assert 'sandwich_norm' in spec.args\n"
        "assert 'torch' not in sys.modules, 'torch was imported during static inspection!'\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_standalone_export_round_trip():
    plan = resolve(
        'transformer_block(4, norm="rms_norm", sandwich_norm=True, zero_centered=True)',
        input_shape=("B", 6, 16),
        output_shape=("B", 6, 16),
    )
    ns = {}
    exec(plan.to_python_source(), ns)
    reference = build(plan, device="cpu", initialization_seed=5).eval()
    exported = ns["Model"]().eval()
    exported.load_state_dict(reference.state_dict())
    x = torch.randn(2, 6, 16)
    with torch.no_grad():
        torch.testing.assert_close(exported(x), reference(x=x)["output"])
