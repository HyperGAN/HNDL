"""Numerics, invertibility, FNO truncation convention, bidirectional inference,
fwAD, torch.compile, streaming guard, Torch-free profiling, and export tests
for ``rfft`` and ``irfft``.
"""

import math
import subprocess
import sys

import pytest
import torch
from torch.autograd import forward_ad

from hndl import HNDLError, Registry, resolve
from hndl.export import prepare_for_export
from hndl.matching import _is_stateful_node
from hndl.operators.irfft import IRFFT
from hndl.operators.rfft import RFFT
from hndl.testing import check_operator
from hndl.torch import DTYPES, InferenceCache, build

REGISTRY = Registry.builtins()
DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def test_passes_standard_operator_checks():
    check_operator(REGISTRY, "rfft")
    check_operator(REGISTRY, "irfft")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("norm", ["ortho", "forward", "backward"])
@pytest.mark.parametrize(
    "shape,dims",
    [
        ((2, 16), (-1,)),
        ((2, 15), (1,)),
        ((2, 4, 16), (-1,)),
        ((2, 4, 13), (2,)),
        ((2, 4, 8, 10), (-2, -1)),
        ((2, 4, 9, 11), (2, 3)),
        ((2, 4, 8, 10), (-1, -2)),
        ((2, 3, 6, 8, 7), (-3, -2, -1)),
        ((2, 3, 4, 5, 6), (1, 2, 3, 4)),
    ],
)
def test_exact_untruncated_round_trip_ranks_2_to_5(device, norm, shape, dims):
    rank = len(shape)
    rdims = tuple(d + rank if d < 0 else d for d in dims)
    sizes = tuple(shape[ax] for ax in rdims)

    plan = resolve(
        f're, im = rfft(x, dims={dims!r}, norm="{norm}")\n'
        f'irfft(re, im, sizes={sizes!r}, dims={dims!r}, norm="{norm}")',
        input_shape=("B", *shape[1:]),
        output_shape=("B", *shape[1:]),
    )
    model = build(plan, device=device)
    x = torch.randn(*shape, device=device, requires_grad=True)
    out = model(x=x)["output"]
    assert out.shape == shape
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, x, atol=1e-5, rtol=1e-4)

    g = torch.randn_like(x)
    (gx,) = torch.autograd.grad(out, (x,), grad_outputs=g)
    torch.testing.assert_close(gx, g, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_parseval_energy_conservation_ortho(device):
    # Under norm="ortho", total real-space L2 energy equals full-spectrum energy
    # (accounting for conjugate-symmetric interior modes along the half-spectrum axis).
    for shape, dims in [((2, 4, 16), (-1,)), ((2, 4, 15), (-1,)), ((2, 3, 8, 10), (-2, -1))]:
        rfft_mod = RFFT(dims=dims, norm="ortho").to(device)
        x = torch.randn(*shape, device=device)
        re, im = rfft_mod(x)
        mag2 = re.square() + im.square()
        n_last = shape[dims[-1]]
        weights = torch.full((mag2.shape[dims[-1]],), 2.0, device=device)
        weights[0] = 1.0
        if n_last % 2 == 0:
            weights[-1] = 1.0
        w_shape = [1] * mag2.ndim
        w_shape[dims[-1]] = weights.shape[0]
        spec_energy = (mag2 * weights.view(*w_shape)).sum()
        spatial_energy = x.square().sum()
        torch.testing.assert_close(spec_energy, spatial_energy, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "shape,dims,modes",
    [
        ((2, 4, 16), (-1,), (5,)),
        ((2, 4, 16), (-1,), (1,)),
        ((2, 4, 16, 16), (-2, -1), (8, 4)),
        ((2, 4, 16, 16), (-2, -1), (7, 5)),
        ((2, 4, 16, 16), (-2, -1), (1, 1)),
        ((2, 4, 16, 16), (-2, -1), (16, 9)),
        ((2, 3, 15, 13), (-2, -1), (6, 4)),
        ((2, 2, 6, 8, 10), (-3, -2, -1), (4, 5, 3)),
    ],
)
def test_mode_truncation_and_zero_pad_fno_convention(device, shape, dims, modes):
    rank = len(shape)
    rdims = tuple(d + rank if d < 0 else d for d in dims)
    sizes = tuple(shape[ax] for ax in rdims)

    rfft_mod = RFFT(dims=dims, modes=modes, norm="ortho").to(device)
    irfft_mod = IRFFT(sizes=sizes, dims=dims, norm="ortho").to(device)

    x = torch.randn(*shape, device=device, requires_grad=True)
    re, im = rfft_mod(x)

    # Check exact spectral shapes
    expected_spec = list(shape)
    for ax, m in zip(rdims, modes):
        expected_spec[ax] = m
    assert tuple(re.shape) == tuple(expected_spec)
    assert tuple(im.shape) == tuple(expected_spec)

    # Independent verification against raw torch.fft.rfftn corner slicing
    full_fft = torch.fft.rfftn(x.detach(), dim=rdims, norm="ortho")
    if len(rdims) == 2:
        ax0, ax1 = rdims
        m0, m1 = modes
        pos0, neg0 = (m0 + 1) // 2, m0 // 2
        if neg0 > 0:
            expected_c = torch.cat(
                (full_fft.narrow(ax0, 0, pos0), full_fft.narrow(ax0, shape[ax0] - neg0, neg0)),
                dim=ax0,
            ).narrow(ax1, 0, m1)
        else:
            expected_c = full_fft.narrow(ax0, 0, pos0).narrow(ax1, 0, m1)
        torch.testing.assert_close(re, expected_c.real, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(im, expected_c.imag, atol=1e-5, rtol=1e-4)

    # Zero-padded inverse and gradient parity with full complex torch.fft reference
    y = irfft_mod(re, im)
    assert y.shape == shape

    # Full-spectrum modes == untruncated round-trip
    if all(
        m == ((sz // 2 + 1) if j == len(rdims) - 1 else sz)
        for j, (m, sz) in enumerate(zip(modes, sizes))
    ):
        torch.testing.assert_close(y, x, atol=1e-5, rtol=1e-4)

    # Projection idempotence on 1D or symmetric odd preceding modes (and DC-only)
    if all((j == len(rdims) - 1) or (m % 2 == 1) or (m == sz) for j, (m, sz) in enumerate(zip(modes, sizes))):
        re2, im2 = rfft_mod(y)
        torch.testing.assert_close(re2, re, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(im2, im, atol=1e-5, rtol=1e-4)

    # Backward gradient finite and matches module reference
    g = torch.randn_like(y)
    (gx,) = torch.autograd.grad(y, (x,), grad_outputs=g)
    assert gx.isfinite().all()

    x_ref = x.detach().clone().requires_grad_(True)
    ref_rfft = REGISTRY.get("rfft").reference(rfft_mod)
    ref_irfft = REGISTRY.get("irfft").reference(irfft_mod)
    y_ref = ref_irfft(*ref_rfft(x_ref))
    torch.testing.assert_close(y, y_ref, atol=1e-5, rtol=1e-4)
    (gx_ref,) = torch.autograd.grad(y_ref, (x_ref,), grad_outputs=g)
    torch.testing.assert_close(gx, gx_ref, atol=1e-5, rtol=1e-4)


def test_bidirectional_shape_inference_and_ambiguity():
    # Backward channel inference through rfft into conv
    p1 = resolve(
        "conv(kernel_size=1)\nre, im = rfft(dims=(-2, -1))\nadd(re, im)",
        input_shape=("B", 3, 8, 8),
        output_shape=("B", 12, 8, 5),
    )
    assert p1.nodes[0].output_shapes["out"] == ("B", 12, 8, 8)

    # Backward channel inference through irfft into linear/conv
    p2 = resolve(
        "h = conv(x, kernel_size=1)\nre, im = rfft(h, dims=(-2, -1), modes=(6, 4))\n"
        "irfft(re, im, sizes=(16, 16), dims=(-2, -1))",
        input_shape=("B", 3, 16, 16),
        output_shape=("B", 10, 16, 16),
    )
    assert p2.nodes[0].output_shapes["out"] == ("B", 10, 16, 16)

    # Backward inference of non-last transformed axis through untruncated 2D rfft
    p3 = resolve(
        "h = reshape(4, -1, 8)\nre, im = rfft(h, dims=(-2, -1))\nadd(re, im)",
        input_shape=("B", 256),
        output_shape=("B", 4, 8, 5),
    )
    assert p3.nodes[0].output_shapes["out"] == ("B", 4, 8, 8)

    # Last transformed axis spec_ext == 1 uniquely solves N == 1 backward
    p4 = resolve(
        "h = linear()\nre, im = rfft(h, dims=(-1,))\nadd(re, im)",
        input_shape=("B", 4),
        output_shape=("B", 1),
    )
    assert p4.nodes[0].output_shapes["out"] == ("B", 1)

    # Last transformed axis spec_ext > 1 is ambiguous between 2*(k-1) and 2*(k-1)+1
    with pytest.raises(HNDLError, match="E_AMBIGUOUS"):
        resolve(
            "h = linear()\nre, im = rfft(h, dims=(-1,))\nadd(re, im)",
            input_shape=("B", 4),
            output_shape=("B", 5),
        )

    # irfft with sizes=(1,) uniquely constrains input spectrum extent to 1
    p5 = resolve(
        "a = linear(x)\nb = linear(x)\nirfft(a, b, sizes=(1,), dims=(-1,))",
        input_shape=("B", 4),
        output_shape=("B", 1),
    )
    assert p5.nodes[0].output_shapes["out"] == ("B", 1)

    # irfft with sizes=(16,) leaves unconstrained spectral input ambiguous (1..9 valid)
    with pytest.raises(HNDLError, match="E_AMBIGUOUS"):
        resolve(
            "a = linear(x)\nb = linear(x)\nirfft(a, b, sizes=(16,), dims=(-1,))",
            input_shape=("B", 4),
            output_shape=("B", 16),
        )


@pytest.mark.parametrize("device", DEVICES)
def test_fwad_and_torch_compile_fullgraph(device):
    rfft_full = RFFT(dims=(-2, -1), norm="ortho").to(device)
    irfft_full = IRFFT(sizes=(8, 10), dims=(-2, -1), norm="ortho").to(device)
    rfft_trunc = RFFT(dims=(-2, -1), modes=(6, 4), norm="ortho").to(device)
    irfft_trunc = IRFFT(sizes=(8, 10), dims=(-2, -1), norm="ortho").to(device)

    x = torch.randn(2, 4, 8, 10, device=device)
    tx = torch.randn_like(x)

    # Untruncated fwAD round-trip: primal == x, tangent == tx
    with forward_ad.dual_level():
        dx = forward_ad.make_dual(x, tx)
        dr, di = rfft_full(dx)
        dy = irfft_full(dr, di)
        py, ty = forward_ad.unpack_dual(dy)
    torch.testing.assert_close(py, x, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(ty, tx, atol=1e-5, rtol=1e-4)

    # Truncated linear projection fwAD: tangent == irfft_trunc(rfft_trunc(tx))
    expected_p = irfft_trunc(*rfft_trunc(x))
    expected_t = irfft_trunc(*rfft_trunc(tx))
    with forward_ad.dual_level():
        dx = forward_ad.make_dual(x, tx)
        dr, di = rfft_trunc(dx)
        dy = irfft_trunc(dr, di)
        py, ty = forward_ad.unpack_dual(dy)
    torch.testing.assert_close(py, expected_p, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(ty, expected_t, atol=1e-5, rtol=1e-4)

    # torch.compile(fullgraph=True)
    compiled = torch.compile(lambda inp: irfft_trunc(*rfft_trunc(inp)), fullgraph=True)
    torch.testing.assert_close(compiled(x), expected_p, atol=1e-5, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision is qualified on CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_cuda_reduced_precision_non_power_of_two(dtype):
    # Non-power-of-2 spatial extents (15, 13) would fail raw cuFFT fp16 without fp32 promotion.
    plan = resolve(
        "re, im = rfft(x, dims=(-2, -1))\nirfft(re, im, sizes=(15, 13), dims=(-2, -1))",
        input_shape=("B", 4, 15, 13),
        output_shape=("B", 4, 15, 13),
        dtype=dtype,
    )
    model = build(plan, device="cuda:0")
    x = torch.randn(2, 4, 15, 13, device="cuda:0", dtype=DTYPES[dtype], requires_grad=True)
    out = model(x=x)["output"]
    assert out.dtype == DTYPES[dtype]
    assert out.isfinite().all()
    tol = {"atol": 2e-2, "rtol": 2e-2} if dtype == "bfloat16" else {"atol": 5e-3, "rtol": 5e-3}
    torch.testing.assert_close(out.float(), x.float(), **tol)
    out.float().square().mean().backward()
    assert x.grad is not None and x.grad.dtype == DTYPES[dtype] and x.grad.isfinite().all()


def test_analytical_flops_profile_stateless_matching_and_torch_free():
    plan_small = resolve(
        "re, im = rfft(x, dims=(-2, -1), modes=(4, 4))\n"
        "irfft(re, im, sizes=(8, 8), dims=(-2, -1))",
        input_shape=("B", 4, 8, 8),
        output_shape=("B", 4, 8, 8),
    )
    plan_large = resolve(
        "re, im = rfft(x, dims=(-2, -1), modes=(4, 4))\n"
        "irfft(re, im, sizes=(16, 16), dims=(-2, -1))",
        input_shape=("B", 4, 16, 16),
        output_shape=("B", 4, 16, 16),
    )
    prof_small = plan_small.profile(batch_size=2)
    prof_large = plan_large.profile(batch_size=2)
    assert prof_small.total_parameters == 0
    assert prof_small.kv_cache_bytes == 0

    expected_small_one = int(round(2.5 * (2 * 4 * 8 * 8) * math.log2(8 * 8)))
    assert prof_small.nodes[0].forward_flops == expected_small_one
    assert prof_small.nodes[1].forward_flops == expected_small_one
    assert prof_small.forward_flops == 2 * expected_small_one

    expected_large_one = int(round(2.5 * (2 * 4 * 16 * 16) * math.log2(16 * 16)))
    assert prof_large.nodes[0].forward_flops == expected_large_one
    assert prof_large.forward_flops > 4 * prof_small.forward_flops  # O(N log N) grows faster than O(N)

    # Size-1 transform has 0 FLOPs
    plan_one = resolve(
        "re, im = rfft(x, dims=(-1,))\nirfft(re, im, sizes=(1,), dims=(-1,))",
        input_shape=("B", 4, 1),
        output_shape=("B", 4, 1),
    )
    assert plan_one.profile(batch_size=2).forward_flops == 0

    # Both rfft and irfft are stateless in matching
    for node in plan_small.nodes:
        assert _is_stateful_node(node) is False

    # Verify InspectionRegistry + profile stays 100% Torch-free in a fresh interpreter
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from hndl import resolve; from hndl._inspection import InspectionRegistry; "
                "p = resolve('re, im = rfft(x, dims=(-2, -1), modes=(4, 4))\\n"
                "irfft(re, im, sizes=(16, 16), dims=(-2, -1))', "
                "input_shape=('B', 4, 16, 16), output_shape=('B', 4, 16, 16), registry=InspectionRegistry()); "
                "prof = p.profile(batch_size=1); "
                "assert prof.forward_flops > 0 and 'torch' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert probe.returncode == 0


def test_streaming_inference_cache_guard_and_tokenwise_parity():
    # Mixing sequence axis (dim=1) must be rejected under InferenceCache
    bad_plan = resolve(
        "h = attention(x, 2, causal=True)\nre, im = rfft(h, dims=(1,))\nirfft(re, im, sizes=(8,), dims=(1,))",
        input_shape=("B", 8, 16),
        output_shape=("B", 8, 16),
    )
    bad_model = build(bad_plan, device="cpu").eval()
    x = torch.randn(2, 8, 16)
    with torch.no_grad(), pytest.raises(HNDLError, match="E_UNSUPPORTED.*sequence axis"):
        bad_model(x=x[:, :4], cache=InferenceCache())

    # Feature-axis spectral transform (dims=(-1,)) is tokenwise and matches full sequence under InferenceCache
    good_plan = resolve(
        "h = attention(x, 2, causal=True)\n"
        "re, im = rfft(h, dims=(-1,), modes=(6,))\n"
        "irfft(re, im, sizes=(16,), dims=(-1,))",
        input_shape=("B", 8, 16),
        output_shape=("B", 8, 16),
    )
    good_model = build(good_plan, device="cpu", initialization_seed=11).eval()
    with torch.no_grad():
        full = good_model(x=x)["output"]
        cache = InferenceCache()
        y0 = good_model(x=x[:, :3], cache=cache)["output"]
        y1 = good_model(x=x[:, 3:6], cache=cache)["output"]
        y2 = good_model(x=x[:, 6:], cache=cache)["output"]
        streamed = torch.cat((y0, y1, y2), dim=1)
    torch.testing.assert_close(streamed, full, atol=1e-5, rtol=1e-4)


def test_standalone_export_and_prepare_for_export():
    plan = resolve(
        "re, im = rfft(x, dims=(-2, -1), modes=(6, 4))\n"
        "irfft(re, im, sizes=(12, 10), dims=(-2, -1))",
        input_shape=("B", 3, 12, 10),
        output_shape=("B", 3, 12, 10),
    )
    source = plan.to_python_source()
    assert "import hndl" not in source and "from hndl" not in source
    ns = {}
    exec(source, ns)
    standalone = ns["Model"]().eval()
    model = build(plan, device="cpu").eval()
    exported = prepare_for_export(model, torch.randn(2, 3, 12, 10))
    ep = torch.export.export(exported, (torch.randn(2, 3, 12, 10),))

    x = torch.randn(2, 3, 12, 10)
    with torch.no_grad():
        ref = model(x=x)["output"]
        torch.testing.assert_close(standalone(x), ref, rtol=0, atol=0)
        torch.testing.assert_close(exported(x), ref, rtol=0, atol=0)
        torch.testing.assert_close(ep.module()(x), ref, rtol=0, atol=0)


def test_validation_and_runtime_error_codes():
    # Empty dims / batch dim 0 / negative dim resolving to 0 / duplicate dims / out-of-range
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("re, im = rfft(x, dims=())\nadd(re, im)", input_shape=("B", 4, 8), output_shape=("B", 4, 8))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("re, im = rfft(x, dims=(0,))\nadd(re, im)", input_shape=("B", 4, 8), output_shape=("B", 4, 8))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("re, im = rfft(x, dims=(-3,))\nadd(re, im)", input_shape=("B", 4, 8), output_shape=("B", 4, 8))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("re, im = rfft(x, dims=(2, 2))\nadd(re, im)", input_shape=("B", 4, 8), output_shape=("B", 4, 5))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("re, im = rfft(x, dims=(-1, 2))\nadd(re, im)", input_shape=("B", 4, 8), output_shape=("B", 4, 5))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("re, im = rfft(x, dims=(3,))\nadd(re, im)", input_shape=("B", 4, 8), output_shape=("B", 4, 5))

    # modes length mismatch / modes exceeding spectrum bounds / invalid norm
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve(
            "re, im = rfft(x, dims=(-2, -1), modes=(4,))\nadd(re, im)",
            input_shape=("B", 4, 8, 8),
            output_shape=("B", 4, 4, 5),
        )
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve(
            "re, im = rfft(x, dims=(-2, -1), modes=(9, 4))\nadd(re, im)",
            input_shape=("B", 4, 8, 8),
            output_shape=("B", 4, 9, 4),
        )
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve(
            "re, im = rfft(x, dims=(-2, -1), modes=(4, 6))\nadd(re, im)",
            input_shape=("B", 4, 8, 8),
            output_shape=("B", 4, 4, 6),
        )
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve('re, im = rfft(x, norm="invalid")\nadd(re, im)', input_shape=("B", 4, 8), output_shape=("B", 4, 5))

    # irfft argument & constraint errors
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve(
            "re, im = rfft(x, dims=(-2, -1))\nirfft(re, im, sizes=(8,), dims=(-2, -1))",
            input_shape=("B", 4, 8, 8),
            output_shape=("B", 4, 8, 8),
        )
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve(
            "re, im = rfft(x, dims=(-2, -1))\nirfft(re, im, sizes=(6, 8), dims=(-2, -1))",
            input_shape=("B", 4, 8, 8),
            output_shape=("B", 4, 6, 8),
        )
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve(
            "re, im = rfft(x, dims=(-2, -1))\nirfft(re, im, sizes=(8, 6), dims=(-2, -1))",
            input_shape=("B", 4, 8, 8),
            output_shape=("B", 4, 8, 6),
        )

    # Direct module runtime checks
    with pytest.raises(HNDLError, match="E_RANK"):
        RFFT()(torch.randn(8))
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        IRFFT(sizes=(8,))(torch.randn(2, 5), torch.randn(2, 4))
    with pytest.raises(HNDLError, match="E_DTYPE"):
        IRFFT(sizes=(8,))(torch.randn(2, 5), torch.randn(2, 5, dtype=torch.float64))
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        IRFFT(sizes=(6,))(torch.randn(2, 5), torch.randn(2, 5))
