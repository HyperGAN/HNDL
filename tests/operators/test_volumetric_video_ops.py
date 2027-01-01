"""Comprehensive operator tests for Track 2D 5D volumetric & wavelet primitives:

- conv3d (standard, causal_temporal, feat_cache InferenceCache streaming, padding_mode, spectral_norm)
- deconv3d (standard, causal_temporal trailing crop, spectral_norm)
- haar_dwt & haar_idwt (2D & 3D orthonormal invertibility, Parseval energy, bidirectional shapes)
- upsample (rank-5, scale_factors, trilinear, since='0.21.0' backward compatibility)
- rms_norm (channel_first=True on 4D/5D, zero temporal smearing, since='0.21.0' backward compatibility)
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn
from torch.autograd import forward_ad
from torch.nn import functional as F
from torch.nn.utils import parametrizations

from hndl import HNDLError, ResolvedPlan, resolve
from hndl.export import prepare_for_export
from hndl.matching import align_plans
from hndl.operators.rms_norm import RMSNorm
from hndl.torch import DTYPES, InferenceCache, build, parameter_roles

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _tol(device: str) -> dict[str, float]:
    return {"atol": 2e-5, "rtol": 1e-4} if device == "cuda:0" else {"atol": 1e-5, "rtol": 1e-4}


def _compile_standalone(plan: ResolvedPlan, ref_model: nn.Module, device: str) -> nn.Module:
    ns: dict[str, object] = {}
    exec(plan.to_python_source(), ns)
    gen = ns["Model"]().to(device=device).eval()
    gen.load_state_dict(ref_model.state_dict())
    return gen


def _assert_fwad_matches_finite_diff(model: nn.Module, x: torch.Tensor, *, eps: float = 1e-3, atol: float = 1e-2):
    model.eval()
    tangent = torch.randn_like(x)
    with forward_ad.dual_level():
        dual_x = forward_ad.make_dual(x, tangent)
        dual_out = model(dual_x)
        primal, jvp = forward_ad.unpack_dual(dual_out)
    assert primal.isfinite().all() and jvp is not None and jvp.isfinite().all()
    with torch.no_grad():
        fd = (model(x + eps * tangent) - model(x - eps * tangent)) / (2.0 * eps)
    torch.testing.assert_close(jvp, fd, atol=atol, rtol=1e-2)


# ===========================================================================
# 1. conv3d
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "k,st,pad,dil,groups,bias,pmode,in_shape",
    [
        (3, 1, 1, 1, 1, True, "zeros", ("B", 4, 4, 6, 6)),
        ((2, 3, 3), (2, 2, 2), (0, 1, 1), 1, 1, True, "zeros", ("B", 4, 4, 8, 8)),
        ((3, 3, 3), (1, 1, 1), (1, 1, 1), (2, 1, 1), 2, False, "zeros", ("B", 4, 6, 6, 6)),
        ((3, 3, 3), 1, (1, 1, 1), 1, "depthwise", True, "zeros", ("B", 6, 4, 6, 6)),
        ((1, 3, 3), 1, (0, 1, 1), 1, 1, True, "reflect", ("B", 3, 3, 6, 6)),
        ((3, 3, 3), 1, (1, 1, 1), 1, 1, True, "replicate", ("B", 3, 4, 5, 5)),
        ((3, 3, 3), 1, (1, 1, 1), 1, 1, True, "circular", ("B", 3, 4, 5, 5)),
    ],
)
def test_conv3d_parity_forward_and_backward(device, k, st, pad, dil, groups, bias, pmode, in_shape):
    cin = in_shape[1]
    cout = cin if groups == "depthwise" else 6
    g_torch = cin if groups == "depthwise" else groups
    ref = nn.Conv3d(cin, cout, k, stride=st, padding=pad, dilation=dil, groups=g_torch, bias=bias, padding_mode=pmode).to(device)
    probe = ref(torch.zeros(1, *in_shape[1:], device=device))
    out_shape = ("B", *probe.shape[1:])

    g_src = "'depthwise'" if groups == "depthwise" else str(groups)
    src = (
        f"conv3d({cout}, kernel_size={k!r}, stride={st!r}, padding={pad!r}, dilation={dil!r}, "
        f"groups={g_src}, bias={bias}, padding_mode={pmode!r})"
    )
    plan = resolve(src, input_shape=in_shape, output_shape=out_shape)
    model = build(plan, device=device, initialization_seed=17)
    layer = model[plan.nodes[0].id]
    assert isinstance(layer, nn.Conv3d)
    ref.load_state_dict(layer.state_dict())

    x = torch.randn(2, *in_shape[1:], device=device)
    x_h = x.clone().requires_grad_()
    x_r = x.clone().requires_grad_()
    y_h = model(x_h)
    y_r = ref(x_r)
    torch.testing.assert_close(y_h, y_r, **_tol(device))

    w = torch.randn_like(y_h)
    (y_h * w).sum().backward()
    (y_r * w).sum().backward()
    torch.testing.assert_close(x_h.grad, x_r.grad, **_tol(device))
    torch.testing.assert_close(layer.weight.grad, ref.weight.grad, **_tol(device))
    if bias:
        torch.testing.assert_close(layer.bias.grad, ref.bias.grad, **_tol(device))
    else:
        assert layer.bias is None

    # Analytical profile & roles
    prof = plan.profile(batch_size=2)
    assert prof.total_parameters == sum(p.numel() for p in layer.parameters())
    expected_flops = (
        2 * 2 * out_shape[2] * out_shape[3] * out_shape[4] * cout * (cin // g_torch)
        * layer.kernel_size[0] * layer.kernel_size[1] * layer.kernel_size[2]
    )
    assert prof.forward_flops == expected_flops
    roles = parameter_roles(model)
    assert roles["nodes.n_n0.weight"] == "projection_weight"
    if bias:
        assert roles["nodes.n_n0.bias"] == "bias"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kt,dt,st_t,t_in", [(3, 1, 1, 5), (4, 1, 1, 6), (3, 2, 1, 6), (3, 1, 2, 5), (3, 1, 2, 1)])
def test_conv3d_causal_temporal_parity_and_strict_causality(device, kt, dt, st_t, t_in):
    t_out = (t_in - 1) // st_t + 1
    src = (
        f"conv3d(6, kernel_size=({kt}, 3, 3), stride=({st_t}, 1, 1), padding=(0, 1, 1), "
        f"dilation=({dt}, 1, 1), causal_temporal=True)"
    )
    plan = resolve(src, input_shape=("B", 4, t_in, 6, 6), output_shape=("B", 6, t_out, 6, 6))
    model = build(plan, device=device, initialization_seed=23)
    layer = model[plan.nodes[0].id]

    x = torch.randn(2, 4, t_in, 6, 6, device=device)
    x_h = x.clone().requires_grad_()
    x_r = x.clone().requires_grad_()
    y_h = model(x_h)

    left_pad = dt * (kt - 1)
    x_pad = F.pad(x_r, (0, 0, 0, 0, left_pad, 0)) if left_pad > 0 else x_r
    y_r = F.conv3d(x_pad, layer.weight, layer.bias, stride=(st_t, 1, 1), padding=(0, 1, 1), dilation=(dt, 1, 1))
    torch.testing.assert_close(y_h, y_r, **_tol(device))

    w = torch.randn_like(y_h)
    (y_h * w).sum().backward()
    (y_r * w).sum().backward()
    torch.testing.assert_close(x_h.grad, x_r.grad, **_tol(device))

    # Strict temporal causality: output at t_idx cannot depend on input frames > t_idx * st_t
    if t_in > 1 and t_out > 1:
        x_c = x.detach().clone().requires_grad_()
        out_c = model(x_c)
        out_c[:, :, 0, :, :].sum().backward()
        assert torch.equal(x_c.grad[:, :, 1:, :, :], torch.zeros_like(x_c.grad[:, :, 1:, :, :]))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kt,dt,st_hw,groups", [(3, 1, 1, 1), (4, 1, 2, 1), (3, 2, 1, 1), (1, 1, 1, 4), (3, 1, 1, 4)])
@pytest.mark.parametrize("parts", [(1,) * 6, (1, 2, 3), (4, 2)])
@pytest.mark.parametrize("prepared", [False, True])
def test_conv3d_causal_inference_cache_feat_cache_streaming_parity(device, kt, dt, st_hw, groups, parts, prepared):
    h_out = 8 // st_hw
    src = (
        f"conv3d(4, kernel_size=({kt}, 3, 3), stride=(1, {st_hw}, {st_hw}), padding=(0, 1, 1), "
        f"dilation=({dt}, 1, 1), groups={groups}, causal_temporal=True)"
    )
    plan = resolve(src, input_shape=("B", 4, 6, 8, 8), output_shape=("B", 4, 6, h_out, h_out))
    model = build(plan, device=device, initialization_seed=31).eval()
    executor = model.prepare() if prepared else model
    x = torch.randn(2, 4, 6, 8, 8, device=device)

    with torch.no_grad():
        expected = model(x)
        cache = InferenceCache(max_seq_len=6)
        chunks = [executor(part, cache=cache) for part in x.split(parts, dim=2)]
        streamed = torch.cat(chunks, dim=2)
        torch.testing.assert_close(streamed, expected, **_tol(device))
        assert cache.position("n0") == 6
        prof = plan.profile(batch_size=2, cache_capacity=6)
        assert prof.kv_cache_bytes == cache.allocated_bytes

        # Reset and replay full clip in one shot
        cache.reset()
        torch.testing.assert_close(executor(x, cache=cache), expected, **_tol(device))


@pytest.mark.parametrize(
    "src,out_shape",
    [
        ("conv3d(4, kernel_size=3, padding=1)", ("B", 4, 6, 8, 8)),
        ("conv3d(4, kernel_size=(3, 3, 3), stride=(2, 1, 1), padding=(0, 1, 1), causal_temporal=True)", ("B", 4, 3, 8, 8)),
    ],
)
def test_non_streamable_conv3d_rejected_by_inference_cache(src, out_shape):
    plan = resolve(src, input_shape=("B", 4, 6, 8, 8), output_shape=out_shape)
    model = build(plan, device="cpu").eval()
    with torch.no_grad(), pytest.raises(HNDLError, match="E_UNSUPPORTED"):
        model(torch.randn(1, 4, 2, 8, 8), cache=InferenceCache(max_seq_len=6))


def test_conv3d_bidirectional_inference_and_errors():
    # Both channel counts inferred
    p = resolve("conv3d(kernel_size=3, padding=1)", input_shape=("B", 3, 4, 8, 8), output_shape=("B", 7, 4, 8, 8))
    assert p.nodes[0].args["in_channels"] == 3 and p.nodes[0].args["out_channels"] == 7
    assert p.nodes[0].args["kernel_size"] == (3, 3, 3)

    # Backward inference through causal conv3d (bijective T) + reshape + linear
    pb = resolve(
        "linear()\nreshape(4, 3, 4, 4)\nconv3d(8, kernel_size=(3, 3, 3), padding=(0, 1, 1), causal_temporal=True)",
        input_shape=("B", 16),
        output_shape=("B", 8, 3, 4, 4),
    )
    assert pb.nodes[0].args["out_features"] == 4 * 3 * 4 * 4
    assert pb.nodes[2].input_shapes["x"] == ("B", 4, 3, 4, 4)

    # Strided inverse ambiguity
    with pytest.raises(HNDLError, match="E_AMBIGUOUS"):
        resolve(
            "linear()\nreshape(1)\nconv3d(1, kernel_size=3, stride=2, padding=1)",
            input_shape=("B", 16),
            output_shape=("B", 1, 2, 2, 2),
        )

    # Invalid arguments
    for bad, code in [
        ("conv3d(4, kernel_size=(3, 3))", "E_ARGUMENT"),
        ("conv3d(4, kernel_size=3, padding=1, causal_temporal=True)", "E_ARGUMENT"),
        ("conv3d(4, kernel_size=3, padding=(1, 1, 1), causal_temporal=True)", "E_ARGUMENT"),
        ("conv3d(4, kernel_size=3, padding_mode='invalid')", "E_ARGUMENT"),
        ("conv3d(5, kernel_size=3, padding=1, groups=2)", "E_CONSTRAINT"),
    ]:
        with pytest.raises(HNDLError, match=code):
            resolve(bad, input_shape=("B", 4, 4, 6, 6), output_shape=("B", 4, 4, 6, 6))

    # Wrong rank
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("conv3d(4, kernel_size=3, padding=1)", input_shape=("B", 3, 8, 8), output_shape=("B", 4, 8, 8))


@pytest.mark.parametrize("device", DEVICES)
def test_conv3d_spectral_norm_export_bn_folding_fwad_compile_codegen(device):
    # Spectral norm + prepare_for_export folding + standalone codegen
    plan_sn = resolve(
        "conv3d(6, kernel_size=(3, 3, 3), padding=(0, 1, 1), causal_temporal=True, spectral_norm=True)",
        input_shape=("B", 4, 4, 6, 6),
        output_shape=("B", 6, 4, 6, 6),
    )
    model_sn = build(plan_sn, device=device, initialization_seed=5).eval()
    ref_sn = parametrizations.spectral_norm(nn.Conv3d(4, 6, 3, padding=(0, 1, 1))).to(device).eval()
    ref_sn.load_state_dict(model_sn["n0"].state_dict())
    x = torch.randn(2, 4, 4, 6, 6, device=device)
    with torch.no_grad():
        expected = ref_sn(F.pad(x, (0, 0, 0, 0, 2, 0)))
        torch.testing.assert_close(model_sn(x), expected, **_tol(device))
        exported_sn = prepare_for_export(model_sn, (x,))
        torch.testing.assert_close(exported_sn(x), expected, **_tol(device))
        standalone_sn = _compile_standalone(plan_sn, model_sn, device)
        torch.testing.assert_close(standalone_sn(x), expected, **_tol(device))

    # Conv3d + BatchNorm folding in prepare_for_export
    plan_bn = resolve(
        "conv3d(6, kernel_size=(3, 3, 3), padding=(0, 1, 1), causal_temporal=True)\nbatch_norm()\nsilu()",
        input_shape=("B", 4, 4, 6, 6),
        output_shape=("B", 6, 4, 6, 6),
    )
    model_bn = build(plan_bn, device=device, initialization_seed=9)
    # Run one train pass so BN running stats are non-trivial
    model_bn(torch.randn(2, 4, 4, 6, 6, device=device))
    model_bn.eval()
    exported_bn = prepare_for_export(model_bn, (x,))
    assert isinstance(exported_bn.nodes["n_n1"], nn.Identity)
    with torch.no_grad():
        torch.testing.assert_close(exported_bn(x), model_bn(x), **_tol(device))

    # fwAD and torch.compile(fullgraph=True)
    plan_c = resolve(
        "conv3d(6, kernel_size=(3, 3, 3), padding=(0, 1, 1), causal_temporal=True)",
        input_shape=("B", 4, 4, 6, 6),
        output_shape=("B", 6, 4, 6, 6),
    )
    model_c = build(plan_c, device=device, initialization_seed=11).eval()
    _assert_fwad_matches_finite_diff(model_c, x)
    compiled = torch.compile(model_c["n0"], fullgraph=True)
    with torch.no_grad():
        torch.testing.assert_close(compiled(x), model_c["n0"](x), **_tol(device))

    # Matching alignment
    aln = align_plans(plan_c, plan_c)
    assert aln.semantic_identical and len(aln.matches) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision qualified on CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_conv3d_reduced_precision_cuda(dtype):
    dt = DTYPES[dtype]
    plan = resolve(
        "conv3d(8, kernel_size=(3, 3, 3), padding=(0, 1, 1), causal_temporal=True)",
        input_shape=("B", 4, 5, 8, 8),
        output_shape=("B", 8, 5, 8, 8),
        dtype=dtype,
    )
    model = build(plan, device="cuda:0", initialization_seed=3).eval()
    x = torch.randn(2, 4, 5, 8, 8, device="cuda:0", dtype=dt)
    with torch.no_grad():
        full = model(x)
        assert full.dtype == dt and full.isfinite().all()
        cache = InferenceCache(max_seq_len=5)
        streamed = torch.cat([model(chunk, cache=cache) for chunk in x.split((1, 2, 2), dim=2)], dim=2)
        torch.testing.assert_close(streamed, full, atol=2e-2, rtol=2e-2)


# ===========================================================================
# 2. deconv3d
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "k,st,pad,dil,opad,groups,bias",
    [
        (2, 2, 0, 1, 0, 1, True),
        ((4, 4, 4), (2, 2, 2), (1, 1, 1), 1, 0, 1, True),
        ((3, 3, 3), (1, 2, 2), (1, 1, 1), 1, (0, 1, 1), 2, False),
    ],
)
def test_deconv3d_parity_forward_and_backward(device, k, st, pad, dil, opad, groups, bias):
    in_shape = ("B", 4, 2, 4, 4)
    ref = nn.ConvTranspose3d(4, 6, k, stride=st, padding=pad, dilation=dil, output_padding=opad, groups=groups, bias=bias).to(device)
    probe = ref(torch.zeros(1, *in_shape[1:], device=device))
    out_shape = ("B", *probe.shape[1:])

    src = (
        f"deconv3d(6, kernel_size={k!r}, stride={st!r}, padding={pad!r}, dilation={dil!r}, "
        f"output_padding={opad!r}, groups={groups}, bias={bias})"
    )
    plan = resolve(src, input_shape=in_shape, output_shape=out_shape)
    model = build(plan, device=device, initialization_seed=19)
    layer = model[plan.nodes[0].id]
    assert isinstance(layer, nn.ConvTranspose3d)
    ref.load_state_dict(layer.state_dict())

    x = torch.randn(2, *in_shape[1:], device=device)
    x_h = x.clone().requires_grad_()
    x_r = x.clone().requires_grad_()
    y_h = model(x_h)
    y_r = ref(x_r)
    torch.testing.assert_close(y_h, y_r, **_tol(device))

    w = torch.randn_like(y_h)
    (y_h * w).sum().backward()
    (y_r * w).sum().backward()
    torch.testing.assert_close(x_h.grad, x_r.grad, **_tol(device))
    torch.testing.assert_close(layer.weight.grad, ref.weight.grad, **_tol(device))
    if bias:
        torch.testing.assert_close(layer.bias.grad, ref.bias.grad, **_tol(device))

    prof = plan.profile(batch_size=2)
    assert prof.total_parameters == sum(p.numel() for p in layer.parameters())
    assert prof.forward_flops == (
        2 * 2 * 2 * 4 * 4 * 4 * (6 // groups) * layer.kernel_size[0] * layer.kernel_size[1] * layer.kernel_size[2]
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kt,st_t", [(4, 2), (3, 1), (3, 2)])
def test_deconv3d_causal_temporal_parity_and_causality(device, kt, st_t):
    t_in = 3
    t_out = t_in * st_t
    src = f"deconv3d(6, kernel_size=({kt}, 4, 4), stride=({st_t}, 2, 2), padding=(0, 1, 1), causal_temporal=True)"
    plan = resolve(src, input_shape=("B", 4, t_in, 4, 4), output_shape=("B", 6, t_out, 8, 8))
    model = build(plan, device=device, initialization_seed=29)
    layer = model[plan.nodes[0].id]

    x = torch.randn(2, 4, t_in, 4, 4, device=device)
    x_h = x.clone().requires_grad_()
    x_r = x.clone().requires_grad_()
    y_h = model(x_h)
    y_r = F.conv_transpose3d(x_r, layer.weight, layer.bias, stride=(st_t, 2, 2), padding=(0, 1, 1))[:, :, :t_out]
    torch.testing.assert_close(y_h, y_r, **_tol(device))

    w = torch.randn_like(y_h)
    (y_h * w).sum().backward()
    (y_r * w).sum().backward()
    torch.testing.assert_close(x_h.grad, x_r.grad, **_tol(device))

    # Strict causality: output frames [:st_t] depend ONLY on input frame 0
    x_c = x.detach().clone().requires_grad_()
    out_c = model(x_c)
    out_c[:, :, :st_t, :, :].sum().backward()
    assert torch.equal(x_c.grad[:, :, 1:, :, :], torch.zeros_like(x_c.grad[:, :, 1:, :, :]))


@pytest.mark.parametrize("device", DEVICES)
def test_deconv3d_export_bn_folding_fwad_compile_codegen(device):
    plan = resolve(
        "deconv3d(6, kernel_size=(3, 4, 4), stride=(1, 2, 2), padding=(0, 1, 1), causal_temporal=True)\nbatch_norm()",
        input_shape=("B", 4, 3, 4, 4),
        output_shape=("B", 6, 3, 8, 8),
    )
    model = build(plan, device=device, initialization_seed=7)
    x = torch.randn(2, 4, 3, 4, 4, device=device)
    model(x)
    model.eval()
    exported = prepare_for_export(model, (x,))
    assert isinstance(exported.nodes["n_n1"], nn.Identity)
    standalone = _compile_standalone(plan, model, device)
    with torch.no_grad():
        torch.testing.assert_close(exported(x), model(x), **_tol(device))
        torch.testing.assert_close(standalone(x), model(x), **_tol(device))

    _assert_fwad_matches_finite_diff(model, x)
    compiled = torch.compile(model["n0"], fullgraph=True)
    with torch.no_grad():
        torch.testing.assert_close(compiled(x), model["n0"](x), **_tol(device))

    aln = align_plans(plan, plan)
    assert aln.semantic_identical and len(aln.matches) == 2


def test_deconv3d_backward_inference_and_errors():
    plan = resolve(
        "linear()\nreshape(4)\ndeconv3d(6, kernel_size=(4, 4, 4), stride=(2, 2, 2), padding=(0, 1, 1), causal_temporal=True)",
        input_shape=("B", 16),
        output_shape=("B", 6, 6, 8, 8),
    )
    assert plan.nodes[2].input_shapes["x"] == ("B", 4, 3, 4, 4)
    assert plan.nodes[0].args["out_features"] == 4 * 3 * 4 * 4

    for bad, out_shape, code in [
        ("deconv3d(6, kernel_size=4, stride=2, padding=1, causal_temporal=True)", ("B", 6, 4, 8, 8), "E_ARGUMENT"),
        ("deconv3d(6, kernel_size=(1, 4, 4), stride=(2, 2, 2), padding=(0, 1, 1), causal_temporal=True)", ("B", 6, 4, 8, 8), "E_ARGUMENT"),
        ("deconv3d(6, kernel_size=4, stride=2, output_padding=2)", ("B", 6, 4, 8, 8), "E_ARGUMENT"),
        ("deconv3d(6, kernel_size=(4, 4, 4), stride=(2, 2, 2), padding=(0, 1, 1), causal_temporal=True)", ("B", 6, 5, 8, 8), "E_CONSTRAINT"),
    ]:
        with pytest.raises(HNDLError, match=code):
            resolve(bad, input_shape=("B", 4, 2, 4, 4), output_shape=out_shape)


# ===========================================================================
# 3. haar_dwt & haar_idwt (2D and 3D)
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dims,shape", [(2, ("B", 3, 8, 10)), (3, ("B", 3, 4, 8, 6))])
def test_haar_dwt_idwt_orthonormal_invertibility_and_parseval(device, dims, shape):
    factor = 1 << dims
    mid_shape = ("B", shape[1] * factor, *(d // 2 for d in shape[2:]))
    plan_rt = resolve(f"haar_dwt(dims={dims})\nhaar_idwt(dims={dims})", input_shape=shape, output_shape=shape)
    plan_inv = resolve(f"haar_idwt(dims={dims})\nhaar_dwt(dims={dims})", input_shape=mid_shape, output_shape=mid_shape)
    plan_dwt = resolve(f"haar_dwt(dims={dims})", input_shape=shape, output_shape=mid_shape)

    model_rt = build(plan_rt, device=device).eval()
    model_inv = build(plan_inv, device=device).eval()
    model_dwt = build(plan_dwt, device=device).eval()

    x = torch.randn(2, *shape[1:], device=device, requires_grad=True)
    y = model_dwt(x)
    x_rec = model_rt(x)
    torch.testing.assert_close(x_rec, x, **_tol(device))

    # Parseval energy conservation: ||DWT(x)||^2 == ||x||^2
    torch.testing.assert_close(y.square().sum(dim=tuple(range(1, y.ndim))), x.square().sum(dim=tuple(range(1, x.ndim))), **_tol(device))

    # Reverse round-trip: DWT(IDWT(y)) == y
    y_in = torch.randn(2, *mid_shape[1:], device=device)
    torch.testing.assert_close(model_inv(y_in), y_in, **_tol(device))

    # Constant tensor maps exclusively to LL / LLL subband with factor sqrt(2^dims)
    c_val = 2.5
    x_const = torch.full((2, *shape[1:]), c_val, device=device)
    y_const = model_dwt(x_const)
    c = shape[1]
    torch.testing.assert_close(y_const[:, :c], torch.full_like(y_const[:, :c], c_val * math.sqrt(factor)), **_tol(device))
    torch.testing.assert_close(y_const[:, c:], torch.zeros_like(y_const[:, c:]), atol=1e-6, rtol=0)

    # Gradients through round-trip are exact identity
    w = torch.randn_like(x)
    (x_rec * w).sum().backward()
    torch.testing.assert_close(x.grad, w, **_tol(device))

    # Double-precision exactness (< 1e-12)
    x64 = torch.randn(2, *shape[1:], device=device, dtype=torch.float64)
    torch.testing.assert_close(model_rt.double()(x64), x64, atol=1e-12, rtol=1e-12)
    model_rt.float()

    # fwAD, torch.compile, prepare_for_export, standalone codegen, profile, matching
    x_det = x.detach()
    _assert_fwad_matches_finite_diff(model_rt, x_det)
    compiled = torch.compile(model_rt["n0"], fullgraph=True)
    with torch.no_grad():
        torch.testing.assert_close(compiled(x_det), model_rt["n0"](x_det), **_tol(device))
        exported = prepare_for_export(model_rt, (x_det,))
        standalone = _compile_standalone(plan_rt, model_rt, device)
        torch.testing.assert_close(exported(x_det), x_det, **_tol(device))
        torch.testing.assert_close(standalone(x_det), x_det, **_tol(device))

    prof = plan_dwt.profile(batch_size=2)
    assert prof.total_parameters == 0
    assert prof.forward_flops == 2 * dims * (2 * math.prod(mid_shape[1:]))
    aln = align_plans(plan_rt, plan_rt)
    assert aln.semantic_identical and len(aln.matches) == 0


def test_haar_bidirectional_inference_and_errors():
    p2 = resolve("conv(kernel_size=3, padding=1)\nhaar_dwt(dims=2)", input_shape=("B", 3, 8, 8), output_shape=("B", 16, 4, 4))
    assert p2.nodes[0].args["out_channels"] == 4
    p3 = resolve("conv3d(kernel_size=3, padding=1)\nhaar_idwt(dims=3)", input_shape=("B", 4, 2, 4, 4), output_shape=("B", 3, 4, 8, 8))
    assert p3.nodes[0].args["out_channels"] == 24

    for src, inp, out, code in [
        ("haar_dwt(dims=3)", ("B", 3, 5, 8, 8), ("B", 24, 2, 4, 4), "E_CONSTRAINT"),
        ("haar_dwt(dims=2)", ("B", 3, 8, 9), ("B", 12, 4, 4), "E_CONSTRAINT"),
        ("haar_idwt(dims=3)", ("B", 10, 2, 4, 4), ("B", 1, 4, 8, 8), "E_CONSTRAINT"),
        ("haar_dwt(dims=4)", ("B", 3, 4, 8, 8), ("B", 24, 2, 4, 4), "E_ARGUMENT"),
        ("haar_idwt(dims=1)", ("B", 3, 4, 8, 8), ("B", 3, 4, 8, 8), "E_ARGUMENT"),
    ]:
        with pytest.raises(HNDLError, match=code):
            resolve(src, input_shape=inp, output_shape=out)


# ===========================================================================
# 4. upsample (rank-5 + scale_factors + trilinear, since='0.21.0')
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "src,in_shape,out_shape,sf_torch,mode,ac",
    [
        ('upsample(scale_factors=(1, 2, 2), mode="nearest")', ("B", 4, 5, 4, 4), ("B", 4, 5, 8, 8), (1.0, 2.0, 2.0), "nearest", None),
        ('upsample(2, mode="nearest")', ("B", 4, 2, 4, 4), ("B", 4, 4, 8, 8), 2.0, "nearest", None),
        ('upsample(2, mode="trilinear")', ("B", 4, 2, 4, 4), ("B", 4, 4, 8, 8), 2.0, "trilinear", False),
        ('upsample(scale_factors=(2, 2, 3), mode="trilinear", align_corners=True)', ("B", 3, 2, 3, 4), ("B", 3, 4, 6, 12), (2.0, 2.0, 3.0), "trilinear", True),
        ('upsample(scale_factors=(2, 3), mode="bilinear")', ("B", 3, 4, 5), ("B", 3, 8, 15), (2.0, 3.0), "bilinear", False),
    ],
)
def test_upsample_rank5_and_scale_factors_parity(device, src, in_shape, out_shape, sf_torch, mode, ac):
    plan = resolve(src, input_shape=in_shape, output_shape=out_shape)
    model = build(plan, device=device).eval()
    x = torch.randn(2, *in_shape[1:], device=device, requires_grad=True)
    x_r = x.detach().clone().requires_grad_()

    y = model(x)
    y_r = F.interpolate(x_r, scale_factor=sf_torch, mode=mode, align_corners=ac)
    torch.testing.assert_close(y, y_r, **_tol(device))

    w = torch.randn_like(y)
    (y * w).sum().backward()
    (y_r * w).sum().backward()
    torch.testing.assert_close(x.grad, x_r.grad, **_tol(device))

    x_det = x.detach()
    _assert_fwad_matches_finite_diff(model, x_det)
    with torch.no_grad():
        exported = prepare_for_export(model, (x_det,))
        standalone = _compile_standalone(plan, model, device)
        torch.testing.assert_close(exported(x_det), y.detach(), **_tol(device))
        torch.testing.assert_close(standalone(x_det), y.detach(), **_tol(device))


def test_upsample_since_0_21_0_compat_and_errors():
    legacy = resolve("upsample(2)", input_shape=("B", 3, 4, 4), output_shape=("B", 3, 8, 8))
    explicit = resolve("upsample(2, scale_factors=())", input_shape=("B", 3, 4, 4), output_shape=("B", 3, 8, 8))
    assert "scale_factors" not in legacy.nodes[0].args
    assert legacy.semantic_digest == explicit.semantic_digest
    assert ResolvedPlan.from_json(legacy.to_json()).to_json() == legacy.to_json()

    # Backward inference for 5D
    back = resolve(
        'linear()\nreshape(4)\nupsample(scale_factors=(1, 2, 2), mode="nearest")',
        input_shape=("B", 16),
        output_shape=("B", 4, 3, 8, 8),
    )
    assert back.nodes[2].input_shapes["x"] == ("B", 4, 3, 4, 4)

    for src, inp, out, code in [
        ('upsample(2, mode="bilinear")', ("B", 4, 2, 4, 4), ("B", 4, 4, 8, 8), "E_ARGUMENT"),
        ('upsample(2, mode="bicubic")', ("B", 4, 2, 4, 4), ("B", 4, 4, 8, 8), "E_ARGUMENT"),
        ('upsample(2, mode="trilinear")', ("B", 4, 4, 4), ("B", 4, 8, 8), "E_ARGUMENT"),
        ('upsample(scale_factors=(2, 2))', ("B", 4, 2, 4, 4), ("B", 4, 2, 8, 8), "E_ARGUMENT"),
        ('upsample(scale_factors=(1, 2, 2))', ("B", 4, 4, 4), ("B", 4, 8, 8), "E_ARGUMENT"),
        ('upsample(scale_factors=(2,))', ("B", 4, 4, 4), ("B", 4, 8, 8), "E_ARGUMENT"),
    ]:
        with pytest.raises(HNDLError, match=code):
            resolve(src, input_shape=inp, output_shape=out)


# ===========================================================================
# 5. rms_norm (channel_first=True on 4D/5D, since='0.21.0')
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [("B", 8, 6, 7), ("B", 8, 5, 4, 6)])
@pytest.mark.parametrize("affine,zc", [(True, False), (False, False), (True, True)])
def test_rms_norm_channel_first_parity_and_no_temporal_smearing(device, shape, affine, zc):
    src = f"rms_norm(channel_first=True, affine={affine}, zero_centered={zc})"
    plan = resolve(src, input_shape=shape, output_shape=shape)
    model = build(plan, device=device, initialization_seed=13)
    layer = model["n0"]
    assert layer.channel_first is True
    if affine:
        assert layer.weight.shape == (shape[1],)
        with torch.no_grad():
            layer.weight.normal_(mean=0.5, std=0.2)
    else:
        assert layer.weight is None

    prof = plan.profile(batch_size=2)
    assert prof.total_parameters == (shape[1] if affine else 0)

    x = torch.randn(2, *shape[1:], device=device, requires_grad=True)
    x_r = x.detach().clone().requires_grad_()
    y = model(x)

    x_last = x_r.movedim(1, -1)
    y_r = F.rms_norm(x_last, (shape[1],), (1.0 + layer.weight if zc else layer.weight) if affine else None, layer.eps)
    y_r = y_r.movedim(-1, 1)
    torch.testing.assert_close(y, y_r, **_tol(device))

    w = torch.randn_like(y)
    (y * w).sum().backward()
    (y_r * w).sum().backward()
    torch.testing.assert_close(x.grad, x_r.grad, **_tol(device))

    # Zero temporal smearing for 5D: perturbing frame t != 0 cannot alter frame 0!
    if len(shape) == 5:
        x_pert = x.detach().clone()
        x_pert[:, :, 1:, :, :] += 10.0
        with torch.no_grad():
            torch.testing.assert_close(model(x_pert)[:, :, 0], model(x.detach())[:, :, 0], atol=0.0, rtol=0.0)

    # fwAD, torch.compile, prepare_for_export, standalone codegen
    x_det = x.detach()
    model.eval()
    _assert_fwad_matches_finite_diff(model, x_det)
    torch._dynamo.reset()
    compiled = torch.compile(layer, fullgraph=True)
    with torch.no_grad():
        torch.testing.assert_close(compiled(x_det), layer(x_det), **_tol(device))
        exported = prepare_for_export(model, (x_det,))
        standalone = _compile_standalone(plan, model, device)
        torch.testing.assert_close(exported(x_det), layer(x_det), **_tol(device))
        torch.testing.assert_close(standalone(x_det), layer(x_det), **_tol(device))


def test_rms_norm_channel_first_since_0_21_0_compat_gradcheck_and_errors():
    legacy = resolve("rms_norm()", input_shape=("B", 4, 16), output_shape=("B", 4, 16))
    explicit = resolve("rms_norm(channel_first=False)", input_shape=("B", 4, 16), output_shape=("B", 4, 16))
    assert "channel_first" not in legacy.nodes[0].args
    assert legacy.semantic_digest == explicit.semantic_digest
    assert "nn.RMSNorm(16, eps=1e-06, elementwise_affine=True)" in legacy.to_python_source()

    cf_plan = resolve("rms_norm(channel_first=True)", input_shape=("B", 6, 3, 4, 5), output_shape=("B", 6, 3, 4, 5))
    assert cf_plan.nodes[0].args["channel_first"] is True
    assert "nn.RMSNorm(" not in cf_plan.to_python_source()
    assert align_plans(cf_plan, cf_plan).semantic_identical

    # Rank-2 and rank-3 rejected for channel_first=True
    for bad_shape in [("B", 16), ("B", 4, 16)]:
        with pytest.raises(HNDLError, match="E_CONSTRAINT"):
            resolve("rms_norm(channel_first=True)", input_shape=bad_shape, output_shape=bad_shape)

    # Double-precision gradcheck on 5D
    norm = RMSNorm(eps=1e-5, affine=True, D=4, channel_first=True, input_shapes={"x": ("B", 6, 2, 3, 4)}).double()
    with torch.no_grad():
        norm.weight.normal_(mean=1.0, std=0.2)
    x = torch.randn(2, 6, 2, 3, 4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(norm, (x,), eps=1e-6, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="float16 qualified on CUDA")
def test_rms_norm_channel_first_fp16_no_overflow_cuda():
    plan = resolve("rms_norm(channel_first=True, affine=False)", input_shape=("B", 16, 3, 4, 4), output_shape=("B", 16, 3, 4, 4), dtype="float16")
    model = build(plan, device="cuda:0").eval()
    x = torch.full((2, 16, 3, 4, 4), 300.0, device="cuda:0", dtype=torch.float16)
    with torch.no_grad():
        out = model(x)
    assert out.dtype == torch.float16 and out.isfinite().all()
    torch.testing.assert_close(out.float(), torch.ones_like(out, dtype=torch.float32), atol=1e-2, rtol=1e-2)
