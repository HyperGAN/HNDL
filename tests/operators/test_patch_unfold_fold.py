"""Numerics, lossless invertibility, bidirectional inference, fwAD, compile, and export for ``patch_unfold`` / ``patch_fold``."""

import pytest
import torch
from torch.autograd import forward_ad
from torch.nn import functional as F

from hndl import HNDLError, Registry, resolve
from hndl.matching import _is_stateful_node
from hndl.operators.patch_fold import PatchFold
from hndl.operators.patch_unfold import PatchUnfold
from hndl.testing import check_operator
from hndl.torch import DTYPES, build

REGISTRY = Registry.builtins()


def test_passes_standard_operator_checks():
    check_operator(REGISTRY, "patch_unfold")
    check_operator(REGISTRY, "patch_fold")


@pytest.mark.parametrize(
    "shape,patch_size",
    [
        ((2, 3, 16, 16), 4),
        ((2, 3, 8, 16), (2, 4)),
        ((2, 5, 6, 9), (3, 3)),
        ((2, 4, 8, 8), 1),
    ],
)
def test_exact_round_trip_and_torch_unfold_fold_parity(device, shape, patch_size):
    ph, pw = (patch_size, patch_size) if isinstance(patch_size, int) else patch_size
    b, c, h, w = shape
    t = (h // ph) * (w // pw)
    d = c * ph * pw

    plan = resolve(
        f"tokens = patch_unfold(x, {patch_size!r})\npatch_fold(tokens, {patch_size!r})",
        input_shape=("B", c, h, w),
        output_shape=("B", c, h, w),
    )
    model = build(plan, device=device)
    unfold_mod = model[plan.nodes[0].id]
    fold_mod = model[plan.nodes[1].id]

    x = torch.randn(*shape, device=device, requires_grad=True)
    tokens = unfold_mod(x)
    assert tokens.shape == (b, t, d)

    # Exact parity with F.unfold
    ref_tokens = F.unfold(x, kernel_size=(ph, pw), stride=(ph, pw)).transpose(1, 2)
    torch.testing.assert_close(tokens, ref_tokens, rtol=0, atol=0)

    # Exact lossless spatial inverse
    reconstructed = fold_mod(tokens)
    torch.testing.assert_close(reconstructed, x, rtol=0, atol=0)

    # Exact parity with F.fold
    ref_recon = F.fold(tokens.transpose(1, 2), output_size=(h, w), kernel_size=(ph, pw), stride=(ph, pw))
    torch.testing.assert_close(reconstructed, ref_recon, rtol=0, atol=0)

    # Backward gradient identity
    g = torch.randn_like(x)
    gx, = torch.autograd.grad(reconstructed, (x,), grad_outputs=g)
    torch.testing.assert_close(gx, g, rtol=0, atol=0)


def test_bidirectional_shape_inference_and_ambiguity():
    # Backward channel inference through patch_unfold
    p1 = resolve("conv(kernel_size=3, padding=1)\npatch_unfold(2)", input_shape=("B", 3, 8, 8), output_shape=("B", 16, 32))
    assert p1.nodes[0].output_shapes["out"] == ("B", 8, 8, 8)

    # Backward feature inference through patch_fold
    p2 = resolve("linear()\npatch_fold(4)", input_shape=("B", 16, 20), output_shape=("B", 3, 16, 16))
    assert p2.nodes[0].output_shapes["out"] == ("B", 16, 48)

    # Non-square (H, W) inferred backward through downstream conv when spatial_shape is omitted
    p3 = resolve(
        "patch_fold(4)\nconv(3, kernel_size=3, padding=1)",
        input_shape=("B", 16, 48),
        output_shape=("B", 3, 8, 32),
    )
    assert p3.nodes[0].output_shapes["out"] == ("B", 3, 8, 32)

    # Unambiguous T=1 patch_fold infers (p_h, p_w) even without downstream spatial constraint
    p4 = resolve(
        "patch_fold((2, 4))\nglobal_avg_pool()",
        input_shape=("B", 1, 24),
        output_shape=("B", 3),
    )
    assert p4.nodes[0].output_shapes["out"] == ("B", 3, 2, 4)

    # Explicit spatial_shape resolves unconstrained downstream pooling cleanly
    p5 = resolve(
        "patch_fold(4, spatial_shape=(8, 16))\nglobal_avg_pool()",
        input_shape=("B", 8, 48),
        output_shape=("B", 3),
    )
    assert p5.nodes[0].output_shapes["out"] == ("B", 3, 8, 16)

    # Unconstrained T > 1 without spatial_shape reports E_AMBIGUOUS cleanly
    with pytest.raises(HNDLError, match="E_AMBIGUOUS"):
        resolve("patch_fold(4)\nglobal_avg_pool()", input_shape=("B", 8, 48), output_shape=("B", 3))


def test_direct_module_square_inference_and_non_square_error():
    fold = PatchFold(patch_size=4)
    tokens = torch.randn(2, 16, 48)
    out = fold(tokens)
    assert out.shape == (2, 3, 16, 16)

    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        fold(torch.randn(2, 8, 48))


def test_fwad_and_torch_compile_parity(device):
    unfold = PatchUnfold((2, 4)).to(device)
    fold = PatchFold((2, 4), spatial_shape=(8, 16)).to(device)

    x = torch.randn(2, 3, 8, 16, device=device)
    tx = torch.randn_like(x)
    with forward_ad.dual_level():
        dual_x = forward_ad.make_dual(x, tx)
        dual_tok = unfold(dual_x)
        dual_out = fold(dual_tok)
        primal, tangent = forward_ad.unpack_dual(dual_out)
    torch.testing.assert_close(primal, x, rtol=0, atol=0)
    torch.testing.assert_close(tangent, tx, rtol=0, atol=0)

    def fn(inp):
        return fold(unfold(inp))

    compiled = torch.compile(fn)
    torch.testing.assert_close(compiled(x), x, rtol=0, atol=0)


def test_standalone_export_profile_and_stateless_matching():
    plan = resolve(
        "t = patch_unfold(x, (2, 4))\npatch_fold(t, (2, 4))",
        input_shape=("B", 3, 8, 16),
        output_shape=("B", 3, 8, 16),
    )
    prof = plan.profile(batch_size=2)
    assert prof.total_parameters == 0
    assert prof.forward_flops == 0
    assert prof.kv_cache_bytes == 0
    for node in plan.nodes:
        assert _is_stateful_node(node) is False

    namespace = {}
    exec(plan.to_python_source(), namespace)
    exported = namespace["Model"]().eval()
    ref = build(plan, device="cpu").eval()
    x = torch.randn(2, 3, 8, 16)
    torch.testing.assert_close(exported(x), ref(x=x)["output"], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision is qualified on CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_cuda_reduced_precision(dtype):
    plan = resolve(
        "t = patch_unfold(x, 4)\npatch_fold(t, 4)",
        input_shape=("B", 3, 16, 16),
        output_shape=("B", 3, 16, 16),
        dtype=dtype,
    )
    model = build(plan, device="cuda:0")
    x = torch.randn(2, 3, 16, 16, device="cuda:0", dtype=DTYPES[dtype])
    out = model(x=x)["output"]
    assert out.dtype == DTYPES[dtype]
    torch.testing.assert_close(out, x, rtol=0, atol=0)


def test_validation_and_constraint_errors():
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("patch_unfold(4)", input_shape=("B", 3, 14, 16), output_shape=("B", 16, 48))
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("patch_unfold(4)", input_shape=("B", 3, 16, 16), output_shape=("B", 16, 50))
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("patch_fold(4)", input_shape=("B", 16, 50), output_shape=("B", 3, 16, 16))
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("patch_fold(4, spatial_shape=(16, 16))", input_shape=("B", 8, 48), output_shape=("B", 3, 16, 16))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("patch_fold(4, spatial_shape=(0, 16))", input_shape=("B", 16, 48), output_shape=("B", 3, 16, 16))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("patch_unfold(0)", input_shape=("B", 3, 16, 16), output_shape=("B", 16, 48))
