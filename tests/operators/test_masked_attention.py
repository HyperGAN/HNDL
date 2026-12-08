"""Numerics, mask guards, inference, and error codes for ``masked_attention``."""

import subprocess
import sys

import pytest
import torch

from hndl import HNDLError, Registry, parameter_roles, resolve
from hndl.operators._packing import clear_packed, prepare_packed
from hndl.operators.masked_attention import MaskedAttention, _reference
from hndl.testing import check_operator
from hndl.torch import build

from .conftest import DEVICES

REGISTRY = Registry.builtins()


def test_passes_standard_operator_checks():
    check_operator(REGISTRY, "masked_attention")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "heads,kv_heads,head_dim,causal,bias,qk_norm",
    [
        (4, 0, 0, False, True, "none"),
        (4, 2, 0, False, True, "none"),
        (4, 1, 8, True, False, "rms_norm"),
        (2, 0, 0, True, True, "layer_norm"),
    ],
)
def test_2d_key_mask_matches_reference_forward_and_backward(
    device, heads, kv_heads, head_dim, causal, bias, qk_norm
):
    torch.manual_seed(17)
    width = 16
    with torch.device(device):
        module = MaskedAttention(
            heads=heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            causal=causal,
            dropout=0.0,
            bias=bias,
            qk_norm=qk_norm,
            D=width,
        )
    module.eval()
    x = torch.randn(3, 7, width, device=device, requires_grad=True)
    mirror = x.detach().clone().requires_grad_()
    # Mix full-valid, prefix-valid, and sparse masks (Louapre loopexp style).
    mask = torch.tensor(
        [
            [True, True, True, True, True, True, True],
            [True, True, True, False, False, False, False],
            [False, True, False, True, False, True, False],
        ],
        device=device,
        dtype=torch.bool,
    )

    actual = module(x, mask)
    expected = _reference(module)(mirror, mask)
    assert actual.shape == (3, 7, width)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    weight = torch.randn_like(actual)
    (actual * weight).sum().backward()
    actual_param_grads = {name: p.grad.clone() for name, p in module.named_parameters()}
    module.zero_grad()
    (expected * weight).sum().backward()

    torch.testing.assert_close(x.grad, mirror.grad, atol=2e-5, rtol=2e-5)
    for name, p in module.named_parameters():
        assert actual_param_grads[name].isfinite().all(), name
        torch.testing.assert_close(actual_param_grads[name], p.grad, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("kv_heads,qk_norm", [(0, "none"), (2, "rms_norm"), (0, "layer_norm")])
def test_3d_pairwise_mask_matches_reference_forward_and_backward(device, causal, kv_heads, qk_norm):
    torch.manual_seed(23)
    with torch.device(device):
        module = MaskedAttention(
            heads=4,
            kv_heads=kv_heads,
            causal=causal,
            dropout=0.0,
            bias=True,
            qk_norm=qk_norm,
            D=16,
        )
    module.eval()
    x = torch.randn(2, 6, 16, device=device, requires_grad=True)
    mirror = x.detach().clone().requires_grad_()
    mask = torch.rand(2, 6, 6, device=device) > 0.45

    actual = module(x, mask)
    expected = _reference(module)(mirror, mask)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    weight = torch.randn_like(actual)
    (actual * weight).sum().backward()
    (expected * weight).sum().backward()
    torch.testing.assert_close(x.grad, mirror.grad, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_masked_out_keys_do_not_influence_outputs(device):
    torch.manual_seed(5)
    with torch.device(device):
        module = MaskedAttention(heads=2, bias=True, D=8).eval()
    x = torch.randn(2, 6, 8, device=device)
    mask = torch.tensor(
        [
            [True, True, True, False, False, False],
            [True, False, True, False, True, False],
        ],
        device=device,
        dtype=torch.bool,
    )
    perturbed = x.clone()
    perturbed[~mask] = 1e4
    # Outputs at query positions whose inputs didn't change must agree exactly.
    out_a = module(x, mask)
    out_b = module(perturbed, mask)
    torch.testing.assert_close(out_a[mask], out_b[mask], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mask_rank", [2, 3])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_all_false_mask_rows_produce_finite_outputs_and_gradients(device, mask_rank, causal, bias):
    torch.manual_seed(9)
    with torch.device(device):
        module = MaskedAttention(heads=4, kv_heads=2, causal=causal, bias=bias, D=16).eval()

    x = torch.randn(2, 5, 16, device=device, requires_grad=True)
    mirror = x.detach().clone().requires_grad_()
    if mask_rank == 2:
        # Batch 0 is completely all-False; Batch 1 has valid positions.
        mask = torch.tensor(
            [
                [False, False, False, False, False],
                [False, True, False, True, True],
            ],
            device=device,
            dtype=torch.bool,
        )
    else:
        mask = torch.zeros(2, 5, 5, device=device, dtype=torch.bool)
        # Batch 0 is completely all-False; Batch 1 has a mix of all-False and valid rows.
        mask[1, 2, 0] = True
        mask[1, 3, :3] = True
        mask[1, 4, 1] = True

    actual = module(x, mask)
    expected = _reference(module)(mirror, mask)

    assert actual.isfinite().all()
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    if not bias:
        # All-False batch 0 must produce exact zero outputs.
        assert torch.equal(actual[0], torch.zeros_like(actual[0]))
    else:
        torch.testing.assert_close(actual[0], module.o_proj.bias.expand_as(actual[0]))

    (actual.square().mean()).backward()
    (expected.square().mean()).backward()
    assert x.grad is not None and x.grad.isfinite().all()
    torch.testing.assert_close(x.grad, mirror.grad, atol=2e-5, rtol=2e-5)
    # Batch 0 had no valid keys at all, so its input gradient must be identically zero.
    assert torch.equal(x.grad[0], torch.zeros_like(x.grad[0]))
    for name, p in module.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision kernels are qualified on CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("kv_heads", [0, 2])
def test_all_false_rows_reduced_precision_cuda(dtype, kv_heads):
    torch.manual_seed(11)
    with torch.device("cuda:0"):
        module = MaskedAttention(heads=4, kv_heads=kv_heads, causal=True, bias=False, D=16).to(dtype).eval()
    x = torch.randn(2, 6, 16, device="cuda:0", dtype=dtype, requires_grad=True)
    mask = torch.zeros(2, 6, device="cuda:0", dtype=torch.bool)
    mask[1, 2:] = True  # For batch 1, queries 0 and 1 have all-False causal rows!
    out = module(x, mask)
    assert out.dtype == dtype and out.isfinite().all()
    assert torch.equal(out[0], torch.zeros_like(out[0]))
    assert torch.equal(out[1, :2], torch.zeros_like(out[1, :2]))
    out.float().square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()


def test_gradcheck_in_double_precision():
    torch.manual_seed(3)
    module = MaskedAttention(heads=2, bias=True, causal=True, D=4).double()
    x = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
    mask_2d = torch.tensor([[True, False, True], [False, False, False]], dtype=torch.bool)
    assert torch.autograd.gradcheck(lambda inp: module(inp, mask_2d), (x,))
    mask_3d = torch.tensor(
        [
            [[True, False, False], [True, True, False], [False, False, False]],
            [[False, False, False], [False, True, False], [True, False, True]],
        ],
        dtype=torch.bool,
    )
    assert torch.autograd.gradcheck(lambda inp: module(inp, mask_3d), (x,))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mask_shape", [("B", 8), ("B", 8, 8)])
def test_named_inputs_plan_resolution_and_execution(device, mask_shape):
    plan = resolve(
        "out = masked_attention(x, mask, 4, causal=True)",
        input_shape={"x": ("B", 8, 16), "mask": mask_shape},
        input_dtype={"x": "float32", "mask": "bool"},
        output_shape={"out": ("B", 8, 16)},
    )
    model = build(plan, device=device, initialization_seed=2)
    x = torch.randn(2, 8, 16, device=device, requires_grad=True)
    mask = torch.rand(2, *mask_shape[1:], device=device) > 0.3
    out = model(x=x, mask=mask)["out"]
    assert out.shape == (2, 8, 16) and out.isfinite().all()
    out.square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()


@pytest.mark.parametrize("device", DEVICES)
def test_dynamic_sequence_length_at_runtime(device):
    plan = resolve(
        "out = masked_attention(x, mask, 4)",
        input_shape={"x": ("B", 8, 16), "mask": ("B", 8)},
        input_dtype={"x": "float32", "mask": "bool"},
        output_shape={"out": ("B", 8, 16)},
    )
    model = build(plan, device=device, initialization_seed=4)
    node = model["n0"]
    for seq_len in (3, 13):
        x = torch.randn(2, seq_len, 16, device=device)
        mask = torch.ones(2, seq_len, device=device, dtype=torch.bool)
        mask[:, -1] = False
        out = node(x, mask)
        assert out.shape == (2, seq_len, 16)
        torch.testing.assert_close(out, _reference(node)(x, mask), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_packed_execution_matches_unpacked(device):
    torch.manual_seed(13)
    with torch.device(device):
        module = MaskedAttention(heads=4, kv_heads=2, bias=True, D=16).eval()
    x = torch.randn(2, 6, 16, device=device, requires_grad=True)
    mask = torch.rand(2, 6, device=device) > 0.3
    unpacked = module(x, mask)
    unpacked.square().mean().backward()
    unpacked_x_grad = x.grad.clone()

    x2 = x.detach().clone().requires_grad_()
    module.zero_grad()
    prepare_packed(module)
    packed = module(x2, mask)
    packed.square().mean().backward()
    torch.testing.assert_close(packed, unpacked, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(x2.grad, unpacked_x_grad, atol=2e-5, rtol=2e-5)
    clear_packed(module)


@pytest.mark.parametrize("device", DEVICES)
def test_dropout_only_active_in_training_mode(device):
    torch.manual_seed(8)
    with torch.device(device):
        module = MaskedAttention(heads=2, dropout=0.5, D=8)
    x = torch.randn(2, 6, 8, device=device)
    mask = torch.ones(2, 6, device=device, dtype=torch.bool)

    module.eval()
    clean = module(x, mask)
    torch.testing.assert_close(module(x, mask), clean)

    module.train()
    torch.manual_seed(0)
    first = module(x, mask)
    torch.manual_seed(1)
    assert not torch.allclose(first, module(x, mask))


@pytest.mark.parametrize("qk_norm", ["none", "layer_norm", "rms_norm"])
@pytest.mark.parametrize("bias", [True, False])
def test_parameter_roles_classifies_all_parameters(qk_norm, bias):
    plan = resolve(
        f'out = masked_attention(x, mask, 4, bias={bias}, qk_norm="{qk_norm}")',
        input_shape={"x": ("B", 6, 16), "mask": ("B", 6)},
        input_dtype={"x": "float32", "mask": "bool"},
        output_shape={"out": ("B", 6, 16)},
    )
    model = build(plan, device="cpu", initialization_seed=1)
    model_roles = parameter_roles(model)
    assert set(model_roles) == {name for name, _ in model.named_parameters()}
    roles = parameter_roles(model["n0"])
    assert roles["q_proj.weight"] == "projection_weight"
    if bias:
        assert roles["o_proj.bias"] == "bias"
    if qk_norm == "rms_norm":
        assert roles["q_norm.weight"] == "norm_scale"
        assert roles["k_norm.weight"] == "norm_scale"
    elif qk_norm == "layer_norm":
        assert roles["q_norm.weight"] == "norm_scale"
        assert roles["q_norm.bias"] == "norm_bias"


def test_bidirectional_shape_inference():
    plan = resolve(
        "h = linear(x)\nout = masked_attention(h, mask, 4)",
        input_shape={"x": ("B", 6, 8), "mask": ("B", 6)},
        input_dtype={"x": "float32", "mask": "bool"},
        output_shape={"out": ("B", 6, 16)},
    )
    assert plan.nodes[0].args["out_features"] == 16
    assert plan.nodes[1].input_shapes["x"] == ("B", 6, 16)


def test_invalid_masks_and_arguments_report_expected_codes():
    # Non-bool mask -> E_DTYPE
    with pytest.raises(HNDLError, match="E_DTYPE"):
        resolve(
            "out = masked_attention(x, mask, 4)",
            input_shape={"x": ("B", 6, 16), "mask": ("B", 6)},
            input_dtype={"x": "float32", "mask": "float32"},
            output_shape={"out": ("B", 6, 16)},
        )

    # Rank-4 mask -> E_RANK
    with pytest.raises(HNDLError, match="E_RANK"):
        resolve(
            "out = masked_attention(x, mask, 4)",
            input_shape={"x": ("B", 6, 16), "mask": ("B", 1, 6, 6)},
            input_dtype={"x": "float32", "mask": "bool"},
            output_shape={"out": ("B", 6, 16)},
        )

    # Mismatched 2D mask length -> E_CONSTRAINT
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve(
            "out = masked_attention(x, mask, 4)",
            input_shape={"x": ("B", 6, 16), "mask": ("B", 5)},
            input_dtype={"x": "float32", "mask": "bool"},
            output_shape={"out": ("B", 6, 16)},
        )

    # Non-square 3D mask -> E_CONSTRAINT
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve(
            "out = masked_attention(x, mask, 4)",
            input_shape={"x": ("B", 6, 16), "mask": ("B", 6, 4)},
            input_dtype={"x": "float32", "mask": "bool"},
            output_shape={"out": ("B", 6, 16)},
        )

    # heads does not divide D -> E_CONSTRAINT
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve(
            "out = masked_attention(x, mask, 5)",
            input_shape={"x": ("B", 6, 16), "mask": ("B", 6)},
            input_dtype={"x": "float32", "mask": "bool"},
            output_shape={"out": ("B", 6, 16)},
        )

    # kv_heads does not divide heads -> E_CONSTRAINT
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve(
            "out = masked_attention(x, mask, 4, kv_heads=3)",
            input_shape={"x": ("B", 6, 16), "mask": ("B", 6)},
            input_dtype={"x": "float32", "mask": "bool"},
            output_shape={"out": ("B", 6, 16)},
        )

    # Invalid scalar arguments -> E_ARGUMENT
    for bad in (
        'out = masked_attention(x, mask, 4, qk_norm="l2_norm")',
        "out = masked_attention(x, mask, 4, dropout=1.0)",
        "out = masked_attention(x, mask, 0)",
        "out = masked_attention(x, mask, 4, eps=0.0)",
    ):
        with pytest.raises(HNDLError, match="E_ARGUMENT"):
            resolve(
                bad,
                input_shape={"x": ("B", 6, 16), "mask": ("B", 6)},
                input_dtype={"x": "float32", "mask": "bool"},
                output_shape={"out": ("B", 6, 16)},
            )


def test_static_inspection_does_not_import_torch():
    code = (
        "import sys\n"
        "from hndl._inspection import InspectionRegistry\n"
        "spec = InspectionRegistry().get('masked_attention')\n"
        "assert spec.alias == 'masked_attention'\n"
        "assert 'torch' not in sys.modules, 'torch was imported during static inspection!'\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_standalone_export_round_trip():
    plan = resolve(
        'out = masked_attention(x, mask, 4, causal=True, qk_norm="rms_norm")',
        input_shape={"x": ("B", 6, 16), "mask": ("B", 6)},
        input_dtype={"x": "float32", "mask": "bool"},
        output_shape={"out": ("B", 6, 16)},
    )
    ns = {}
    exec(plan.to_python_source(), ns)
    reference = build(plan, device="cpu", initialization_seed=5).eval()
    exported = ns["Model"]().eval()
    exported.load_state_dict(reference.state_dict())
    x = torch.randn(2, 6, 16)
    mask = torch.rand(2, 6) > 0.2
    with torch.no_grad():
        torch.testing.assert_close(exported(x=x, mask=mask), reference(x=x, mask=mask)["out"])
