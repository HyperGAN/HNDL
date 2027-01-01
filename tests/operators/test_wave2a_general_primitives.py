"""Comprehensive unit tests for Track 2A general primitives and surgical extensions:

New operators (7):
- parameter@1 (core)
- slice@1 (shape)
- pixel_unshuffle@1 (spatial, 4D + 5D)
- erf@1 (activation)
- sqrt@1, log@1, floor@1 (arithmetic)

Backward-compatible surgical extensions (since="0.21.0") (3):
- dy_tanh: fn="tanh"|"erf", learn_shift=bool (Derf)
- scale: bias=float (add_scalar & exact one-sided bounds)
- rope: axes_dims, partial_rotary_factor, skip_prefix
"""

import pytest
import torch
from torch.autograd import forward_ad
from torch.nn import functional as F

from hndl import HNDLError, Registry, ResolvedPlan, resolve
from hndl.deployment import export_program
from hndl.export import prepare_for_export
from hndl.matching import _is_stateful_node, align_plans
from hndl.operator import PARAMETER_ROLES
from hndl.testing import check_operator
from hndl.torch import DTYPES, InferenceCache, build, parameter_roles

REGISTRY = Registry.builtins()
DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _tol(device):
    return {"atol": 2e-5, "rtol": 1e-4} if device == "cuda:0" else {"atol": 1e-5, "rtol": 1e-4}


def _compile_standalone(plan, model, device):
    ns = {}
    exec(plan.to_python_source(), ns)
    gen = ns["Model"]().to(device=device).eval()
    gen.load_state_dict(model.state_dict())
    return gen


# ---------------------------------------------------------------------------
# 1. Standard operator harness checks for all 7 new operators
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alias", ["parameter", "slice", "pixel_unshuffle", "erf", "sqrt", "log", "floor"])
def test_new_operators_pass_standard_harness(alias):
    check_operator(REGISTRY, alias)


# ---------------------------------------------------------------------------
# 2. parameter@1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_parameter_ranks_init_kinds_roles_and_grads(device):
    # Positional shape + normal init + custom role
    plan = resolve(
        'p = parameter(x, 5, 12, init_std=0.05, init_kind="normal", role="embedding", name="tok")\n'
        "concat(p, x, axis=1)",
        input_shape=("B", 4, 12),
        output_shape=("B", 9, 12),
    )
    assert _is_stateful_node(plan.nodes[0])
    prof = plan.profile(batch_size=3)
    assert prof.total_parameters == 5 * 12
    assert prof["tok"].forward_flops == 0

    model = build(plan, device=device, initialization_seed=7)
    assert sum(p.numel() for p in model.parameters()) == 5 * 12
    assert parameter_roles(model["tok"]) == {"weight": "embedding"}

    x = torch.randn(3, 4, 12, device=device, requires_grad=True)
    out = model(x=x)["output"]
    assert out.shape == (3, 9, 12)
    torch.testing.assert_close(out[:, :5], model["tok"].weight.expand(3, 5, 12))
    torch.testing.assert_close(out[:, 5:], x)

    out.sum().backward()
    assert x.grad is not None and torch.allclose(x.grad, torch.ones_like(x))
    assert model["tok"].weight.grad is not None
    torch.testing.assert_close(model["tok"].weight.grad, torch.full_like(model["tok"].weight, 3.0))

    # Constant initialization + all PARAMETER_ROLES + omitted shape inferred via finalize
    for role in sorted(PARAMETER_ROLES):
        p_role = resolve(
            f'h = linear(8)\np = parameter(h, init_kind="constant", init_value=1.25, role="{role}", name="p")\nadd(h, p)',
            input_shape=("B", 4),
            output_shape=("B", 8),
        )
        assert p_role.nodes[1].args["shape"] == (8,)
        m_role = build(p_role, device=device)
        assert parameter_roles(m_role["p"]) == {"weight": role}
        torch.testing.assert_close(m_role["p"].weight, torch.full((1, 8), 1.25, device=device))

    # Accepts integer input port and emits compute dtype
    p_int = resolve(
        'e = embedding(16, 8)\np = parameter(x, 2, 8, init_kind="constant", init_value=0.5, name="reg")\nconcat(p, e, axis=1)',
        input_shape=("B", 4),
        output_shape=("B", 6, 8),
        input_dtype="int64",
    )
    m_int = build(p_int, device=device)
    ids = torch.randint(0, 16, (2, 4), device=device)
    y_int = m_int(x=ids)["output"]
    assert y_int.shape == (2, 6, 8) and y_int.dtype == torch.float32


@pytest.mark.parametrize("device", DEVICES)
def test_parameter_streaming_export_compile_fwad_matching(device):
    # Static [B, 1, D] broadcast parameter in an incremental streaming graph
    src = (
        'p = parameter(x, 1, 16, init_std=0.1, name="bias_tok")\n'
        "h = broadcast_add(x, p)\n"
        "attention(h, 4, causal=True, name='attn')"
    )
    plan = resolve(src, input_shape=("B", 6, 16), output_shape=("B", 6, 16))
    model = build(plan, device=device, initialization_seed=11).eval()
    x = torch.randn(2, 6, 16, device=device)
    with torch.no_grad():
        full = model(x)
        cache = InferenceCache(max_seq_len=6)
        chunks = [model(x[:, i : i + 2], cache=cache) for i in range(0, 6, 2)]
        torch.testing.assert_close(torch.cat(chunks, dim=1), full, **_tol(device))

        # Prepared, export, dynamic batch export, standalone codegen, torch.compile
        torch.testing.assert_close(model.prepare()(x), full, **_tol(device))
        torch.testing.assert_close(prepare_for_export(model, x)(x), full, **_tol(device))
        ep = export_program(model, x, dynamic_batch=True)
        torch.testing.assert_close(ep.module()(x), full, **_tol(device))
        torch.testing.assert_close(_compile_standalone(plan, model, device)(x), full, **_tol(device))
        torch._dynamo.reset()
        cm = torch.compile(model["bias_tok"], fullgraph=True)
        torch.testing.assert_close(cm(x), model["bias_tok"](x))

    # fwAD check on parameter + broadcast_add (without flash attention)
    p_fwad = resolve(
        'p = parameter(x, 1, 16, init_std=0.1, name="bias_tok")\nbroadcast_add(x, p)',
        input_shape=("B", 6, 16),
        output_shape=("B", 6, 16),
    )
    m_fwad = build(p_fwad, device=device, initialization_seed=11).eval()
    tx = torch.randn_like(x)
    with forward_ad.dual_level():
        dx = forward_ad.make_dual(x, tx)
        primal, tangent = forward_ad.unpack_dual(m_fwad(dx))
        torch.testing.assert_close(primal, x + m_fwad["bias_tok"].weight, **_tol(device))
        torch.testing.assert_close(tangent, tx, **_tol(device))

    # Plan matching alignment
    plan2 = resolve(src, input_shape=("B", 6, 16), output_shape=("B", 6, 16))
    alignment = align_plans(plan, plan2)
    assert alignment.semantic_identical
    assert any(m.source_node == "bias_tok" and m.target_node == "bias_tok" for m in alignment.matches)


def test_parameter_error_codes():
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("parameter(1, 2, 3, 4, 5)", input_shape=("B", 4), output_shape=("B", 1, 2, 3, 4, 5))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve('parameter(4, init_kind="xavier")', input_shape=("B", 4), output_shape=("B", 4))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve('parameter(4, role="unknown_role")', input_shape=("B", 4), output_shape=("B", 4))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("parameter(4, init_std=-0.1)", input_shape=("B", 4), output_shape=("B", 4))


# ---------------------------------------------------------------------------
# 3. slice@1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "shape,args,py_slice",
    [
        (("B", 10), "1, 2, 7", lambda x: x[:, 2:7]),
        (("B", 12, 8), "1, 4, 0", lambda x: x[:, 4:]),
        (("B", 12, 8), "-1, 0, -2", lambda x: x[:, :, :-2]),
        (("B", 12, 8), "1, -3, 0", lambda x: x[:, -3:]),
        (("B", 12, 8), "1, 1, 10, 2", lambda x: x[:, 1:10:2]),
        (("B", 4, 6, 8), "2, 1, 5, 2", lambda x: x[:, :, 1:5:2, :]),
        (("B", 2, 4, 6, 8), "-2, -4, -1", lambda x: x[:, :, :, -4:-1, :]),
    ],
)
def test_slice_forward_backward_and_compile(device, shape, args, py_slice):
    x0 = torch.randn(2, *shape[1:], device=device, requires_grad=True)
    expected = py_slice(x0.detach().clone().requires_grad_(True))
    out_shape = ("B", *expected.shape[1:])
    plan = resolve(f"slice({args})", input_shape=shape, output_shape=out_shape)
    assert not _is_stateful_node(plan.nodes[0])
    prof = plan.profile(batch_size=2)
    assert prof.total_parameters == 0 and prof.forward_flops == 0

    model = build(plan, device=device)
    mirror = x0.detach().clone().requires_grad_(True)
    actual = model(x=x0)["output"]
    ref = py_slice(mirror)
    torch.testing.assert_close(actual, ref)
    actual.square().mean().backward()
    ref.square().mean().backward()
    torch.testing.assert_close(x0.grad, mirror.grad)

    # fwAD + compile + export + standalone
    model.eval()
    x_det = x0.detach()
    tx = torch.randn_like(x_det)
    with forward_ad.dual_level():
        p, t = forward_ad.unpack_dual(model(forward_ad.make_dual(x_det, tx)))
        torch.testing.assert_close(p, ref.detach())
        torch.testing.assert_close(t, py_slice(tx))
    with torch.no_grad():
        torch._dynamo.reset()
        torch.testing.assert_close(torch.compile(model["n0"], fullgraph=True)(x_det), ref.detach())
        torch.testing.assert_close(prepare_for_export(model, x_det)(x_det), ref.detach())
        torch.testing.assert_close(_compile_standalone(plan, model, device)(x_det), ref.detach())


def test_slice_bidirectional_inference():
    # Backward inference: start >= 0, end == 0, step == 1 -> L = start + out_len
    p1 = resolve("linear()\nslice(2, 4, 0)", input_shape=("B", 6, 8), output_shape=("B", 6, 12))
    assert p1.nodes[0].args["out_features"] == 16
    # Backward inference: start >= 0, end < 0, step == 1 -> L = start - end + out_len
    p2 = resolve("linear()\nslice(2, 2, -3)", input_shape=("B", 6, 8), output_shape=("B", 6, 10))
    assert p2.nodes[0].args["out_features"] == 15
    # Backward inference: start < 0, end > 0, step == 1 -> L = end - start - out_len
    p3 = resolve("linear()\nslice(2, -10, 12)", input_shape=("B", 6, 8), output_shape=("B", 6, 6))
    assert p3.nodes[0].args["out_features"] == 16


@pytest.mark.parametrize("device", DEVICES)
def test_slice_streaming_tokenwise_vs_rejected_seq_axis(device):
    # Slicing feature dim (-1 / 2) is streaming-safe
    p_ok = resolve(
        "h = linear(x, 16)\ns = slice(h, -1, 0, 8)\nattention(s, 2, causal=True)",
        input_shape=("B", 6, 8),
        output_shape=("B", 6, 8),
    )
    m_ok = build(p_ok, device=device, initialization_seed=5).eval()
    x = torch.randn(2, 6, 8, device=device)
    with torch.no_grad():
        full = m_ok(x)
        cache = InferenceCache(max_seq_len=6)
        chunks = [m_ok(x[:, i : i + 2], cache=cache) for i in range(0, 6, 2)]
        torch.testing.assert_close(torch.cat(chunks, dim=1), full, **_tol(device))

    # Slicing sequence axis 1 (or -2 on rank 3) is rejected under InferenceCache
    for dim_arg in (1, -2):
        p_bad = resolve(
            f"s = slice(x, {dim_arg}, 2, 0)\nattention(s, 2, causal=True)",
            input_shape=("B", 6, 8),
            output_shape=("B", 4, 8),
        )
        m_bad = build(p_bad, device=device).eval()
        with torch.no_grad(), pytest.raises(HNDLError, match="E_UNSUPPORTED"):
            m_bad(x[:, :2], cache=InferenceCache(max_seq_len=6))


@pytest.mark.parametrize(
    "source,shape,out_shape,code",
    [
        ("slice(0, 0, 2)", ("B", 8), ("B", 8), "E_ARGUMENT"),
        ("slice(-2, 0, 2)", ("B", 8), ("B", 8), "E_ARGUMENT"),
        ("slice(1, 5, 3)", ("B", 8), ("B", 2), "E_ARGUMENT"),
        ("slice(1, -2, -5)", ("B", 8), ("B", 3), "E_ARGUMENT"),
        ("slice(1, 0, 4, 0)", ("B", 8), ("B", 4), "E_ARGUMENT"),
        ("slice(1, 10, 0)", ("B", 8), ("B", 1), "E_CONSTRAINT"),
        ("slice(1, 0, 12)", ("B", 8), ("B", 12), "E_CONSTRAINT"),
        ("slice(3, 0, 2)", ("B", 4, 8), ("B", 4, 2), "E_ARGUMENT"),
    ],
)
def test_slice_error_codes(source, shape, out_shape, code):
    with pytest.raises(HNDLError, match=code):
        resolve(source, input_shape=shape, output_shape=out_shape)


# ---------------------------------------------------------------------------
# 4. pixel_unshuffle@1 (4D & 5D)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("r", [1, 2, 3, 4])
def test_pixel_unshuffle_4d_exact_inverse_of_pixel_shuffle(device, r):
    c, h, w = 3, 4, 5
    in_shape = ("B", c, h * r, w * r)
    out_shape = ("B", c * r * r, h, w)
    plan = resolve(f"pixel_unshuffle({r})", input_shape=in_shape, output_shape=out_shape)
    assert not _is_stateful_node(plan.nodes[0])
    assert plan.profile(batch_size=2).forward_flops == 0

    model = build(plan, device=device).eval()
    x = torch.randn(2, c, h * r, w * r, device=device, requires_grad=True)
    y = model(x=x)["output"]
    ref = F.pixel_unshuffle(x, r)
    torch.testing.assert_close(y, ref)
    # Exact round-trip with pixel_shuffle
    rt_plan = resolve(f"pixel_unshuffle({r})\npixel_shuffle({r})", input_shape=in_shape, output_shape=in_shape)
    rt_model = build(rt_plan, device=device)
    torch.testing.assert_close(rt_model(x=x.detach())["output"], x.detach())

    # fwAD + compile + export + standalone (4D emits nn.PixelUnshuffle)
    src_py = plan.to_python_source()
    assert f"nn.PixelUnshuffle({r})" in src_py
    tx = torch.randn_like(x)
    with forward_ad.dual_level():
        p, t = forward_ad.unpack_dual(model(forward_ad.make_dual(x.detach(), tx)))
        torch.testing.assert_close(p, ref.detach())
        torch.testing.assert_close(t, F.pixel_unshuffle(tx, r))
    with torch.no_grad():
        torch._dynamo.reset()
        torch.testing.assert_close(torch.compile(model["n0"], fullgraph=True)(x.detach()), ref.detach())
        torch.testing.assert_close(prepare_for_export(model, x.detach())(x.detach()), ref.detach())
        torch.testing.assert_close(_compile_standalone(plan, model, device)(x.detach()), ref.detach())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tf,r", [(1, 2), (2, 2), (2, 3)])
def test_pixel_unshuffle_5d_spatiotemporal(device, tf, r):
    c, t, h, w = 3, 2, 4, 4
    in_shape = ("B", c, t * tf, h * r, w * r)
    out_shape = ("B", c * tf * r * r, t, h, w)
    plan = resolve(f"pixel_unshuffle({r}, temporal_factor={tf})", input_shape=in_shape, output_shape=out_shape)
    model = build(plan, device=device).eval()
    x = torch.randn(2, c, t * tf, h * r, w * r, device=device, requires_grad=True)
    y = model(x=x)["output"]
    expected = (
        x.reshape(2, c, t, tf, h, r, w, r)
        .permute(0, 1, 3, 5, 7, 2, 4, 6)
        .reshape(2, c * tf * r * r, t, h, w)
    )
    torch.testing.assert_close(y, expected)
    y.square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()

    with torch.no_grad():
        torch._dynamo.reset()
        torch.testing.assert_close(torch.compile(model["n0"], fullgraph=True)(x.detach()), expected.detach())
        torch.testing.assert_close(prepare_for_export(model, x.detach())(x.detach()), expected.detach())
        torch.testing.assert_close(_compile_standalone(plan, model, device)(x.detach()), expected.detach())


def test_pixel_unshuffle_bidirectional_and_errors():
    p_back = resolve(
        "conv(kernel_size=3, padding=1)\npixel_unshuffle(2)",
        input_shape=("B", 3, 8, 8),
        output_shape=("B", 20, 4, 4),
    )
    assert p_back.nodes[0].args["out_channels"] == 5

    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("pixel_unshuffle(2)", input_shape=("B", 3, 7, 8), output_shape=("B", 12, 3, 4))
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("pixel_unshuffle(2, temporal_factor=2)", input_shape=("B", 3, 8, 8), output_shape=("B", 24, 4, 4))
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("pixel_unshuffle(2)", input_shape=("B", 16), output_shape=("B", 64))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("pixel_unshuffle(0)", input_shape=("B", 3, 8, 8), output_shape=("B", 3, 8, 8))


# ---------------------------------------------------------------------------
# 5. Elementary math/activation ops: erf, sqrt, log, floor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_erf_sqrt_log_floor_numerics_streaming_export_and_fwad(device):
    # erf
    p_erf = resolve("erf()", input_shape=("B", 4, 8), output_shape=("B", 4, 8))
    m_erf = build(p_erf, device=device).eval()
    x = torch.randn(2, 4, 8, device=device, requires_grad=True)
    torch.testing.assert_close(m_erf(x=x)["output"], torch.erf(x))
    assert not _is_stateful_node(p_erf.nodes[0])

    # sqrt with eps=0 and eps=1e-6 (verify exact grad 0.5/sqrt(eps) at x=0 and finite clamp on x < 0)
    p_sq0 = resolve("sqrt()", input_shape=("B", 5), output_shape=("B", 5))
    p_sqe = resolve("sqrt(eps=1e-6)", input_shape=("B", 5), output_shape=("B", 5))
    m_sq0, m_sqe = build(p_sq0, device=device), build(p_sqe, device=device)
    vals = torch.tensor([[-1.0, 0.0, 0.25, 1.0, 4.0]], device=device, requires_grad=True)
    y0 = m_sq0(x=vals)["output"]
    torch.testing.assert_close(y0, torch.tensor([[0.0, 0.0, 0.5, 1.0, 2.0]], device=device))
    y0.sum().backward()
    assert vals.grad.isfinite().all()

    vals2 = torch.tensor([[-1.0, 0.0, 0.25, 1.0, 4.0]], device=device, requires_grad=True)
    ye = m_sqe(x=vals2)["output"]
    ye.sum().backward()
    assert vals2.grad.isfinite().all()
    torch.testing.assert_close(vals2.grad[0, 1], torch.tensor(500.0, device=device), atol=1e-2, rtol=1e-3)

    # log ("log" and "log1p")
    for mode, ref_fn in (("log", torch.log), ("log1p", torch.log1p)):
        p_log = resolve(f'log(mode="{mode}")', input_shape=("B", 4, 8), output_shape=("B", 4, 8))
        m_log = build(p_log, device=device).eval()
        xpos = torch.rand(2, 4, 8, device=device) + 0.1
        torch.testing.assert_close(m_log(x=xpos)["output"], ref_fn(xpos))
        # Out-of-domain negative values stay finite with zero gradient
        xneg = torch.tensor([[-2.0, -1.0, 0.5, 2.0]], device=device, requires_grad=True)
        p_neg = resolve(f'log(mode="{mode}")', input_shape=("B", 4), output_shape=("B", 4))
        y_neg = build(p_neg, device=device)(x=xneg)["output"]
        y_neg.sum().backward()
        assert y_neg.isfinite().all() and xneg.grad.isfinite().all()

    # floor
    p_fl = resolve("floor()", input_shape=("B", 4, 8), output_shape=("B", 4, 8))
    m_fl = build(p_fl, device=device).eval()
    xf = torch.randn(2, 4, 8, device=device, requires_grad=True)
    yf = m_fl(x=xf)["output"]
    torch.testing.assert_close(yf, torch.floor(xf))
    yf.sum().backward()
    torch.testing.assert_close(xf.grad, torch.zeros_like(xf))

    # Streaming tokenwise parity with causal attention + all 4 elementary ops
    stream_src = (
        "h = erf(x)\n"
        "p = softplus(h)\n"
        "a = sqrt(p, eps=1e-6)\n"
        'b = log(a, mode="log1p")\n'
        "c = floor(b)\n"
        "d = add(h, scale(c, 0.1))\n"
        "attention(d, 2, causal=True)"
    )
    p_st = resolve(stream_src, input_shape=("B", 6, 8), output_shape=("B", 6, 8))
    m_st = build(p_st, device=device, initialization_seed=9).eval()
    xs = torch.randn(2, 6, 8, device=device)
    with torch.no_grad():
        full = m_st(xs)
        cache = InferenceCache(max_seq_len=6)
        chunks = [m_st(xs[:, i : i + 2], cache=cache) for i in range(0, 6, 2)]
        torch.testing.assert_close(torch.cat(chunks, dim=1), full, **_tol(device))
        torch.testing.assert_close(prepare_for_export(m_st, xs)(xs), full, **_tol(device))
        torch.testing.assert_close(_compile_standalone(p_st, m_st, device)(xs), full, **_tol(device))

    # Invalid arguments
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("sqrt(eps=-1e-6)", input_shape=("B", 4), output_shape=("B", 4))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve('log(mode="log2")', input_shape=("B", 4), output_shape=("B", 4))


# ---------------------------------------------------------------------------
# 6. Surgical Extensions (since="0.21.0") & Legacy Digest Preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_dy_tanh_derf_extension_and_legacy_digest(device):
    # Legacy defaults omitted from JSON and preserve digest
    p_legacy = resolve("dy_tanh(dim=16)", input_shape=("B", 4, 16), output_shape=("B", 4, 16))
    p_default = resolve(
        'dy_tanh(dim=16, fn="tanh", learn_shift=False)', input_shape=("B", 4, 16), output_shape=("B", 4, 16)
    )
    assert p_legacy.semantic_digest == p_default.semantic_digest
    assert "fn" not in p_legacy.nodes[0].args and "learn_shift" not in p_legacy.nodes[0].args
    assert "learn_shift" not in p_legacy.to_json()

    # Derf: gamma * erf(alpha * x + shift) + beta
    p_derf = resolve(
        'dy_tanh(dim=8, init_alpha=0.5, fn="erf", learn_shift=True, name="derf")',
        input_shape=("B", 4, 8),
        output_shape=("B", 4, 8),
    )
    assert p_derf.nodes[0].args["fn"] == "erf" and p_derf.nodes[0].args["learn_shift"] is True
    assert p_derf.profile(batch_size=2).total_parameters == 1 + 1 + 2 * 8

    m_derf = build(p_derf, device=device)
    layer = m_derf["derf"]
    assert parameter_roles(layer) == {
        "alpha": "norm_scale",
        "shift": "norm_bias",
        "gamma": "norm_scale",
        "beta": "norm_bias",
    }
    with torch.no_grad():
        layer.shift.fill_(0.25)
    x = torch.randn(2, 4, 8, device=device, requires_grad=True)
    out = m_derf(x=x)["output"]
    expected = layer.gamma * torch.erf(layer.alpha * x + layer.shift) + layer.beta
    torch.testing.assert_close(out, expected)
    out.square().mean().backward()
    assert layer.alpha.grad is not None and layer.shift.grad is not None
    assert layer.gamma.grad is not None and layer.beta.grad is not None

    # Gradcheck in float64
    layer64 = build(p_derf, device=device).double()["derf"]
    with torch.no_grad():
        layer64.shift.fill_(0.3)
    x64 = torch.randn(2, 3, 8, device=device, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda x_in, *_: layer64(x_in), (x64, *layer64.parameters()), eps=1e-6, atol=1e-4
    )

    # Round-trip, export, standalone
    assert ResolvedPlan.from_json(p_derf.to_json()).semantic_digest == p_derf.semantic_digest
    m_derf.eval()
    with torch.no_grad():
        ref = m_derf(x.detach())
        torch.testing.assert_close(prepare_for_export(m_derf, x.detach())(x.detach()), ref)
        torch.testing.assert_close(_compile_standalone(p_derf, m_derf, device)(x.detach()), ref)


@pytest.mark.parametrize("device", DEVICES)
def test_scale_bias_extension_and_one_sided_clip(device):
    # Legacy digest preservation
    p_leg = resolve("scale(0.5)", input_shape=("B", 8), output_shape=("B", 8))
    p_def = resolve("scale(0.5, bias=0.0)", input_shape=("B", 8), output_shape=("B", 8))
    assert p_leg.semantic_digest == p_def.semantic_digest
    assert "bias" not in p_leg.nodes[0].args and "bias" not in p_leg.to_json()

    # add_scalar: scale(1.0, bias=1.0)
    p_add = resolve("scale(1.0, bias=1.0)", input_shape=("B", 4, 8), output_shape=("B", 4, 8))
    m_add = build(p_add, device=device).eval()
    x = torch.randn(2, 4, 8, device=device, requires_grad=True)
    torch.testing.assert_close(m_add(x=x)["output"], x + 1.0)

    # Exact one-sided upper bound min(x, 7.0) = 7.0 - relu(7.0 - x)
    p_clip = resolve(
        "h = scale(x, -1.0, bias=7.0)\nh = relu(h)\nscale(h, -1.0, bias=7.0)",
        input_shape=("B", 16),
        output_shape=("B", 16),
    )
    m_clip = build(p_clip, device=device).eval()
    xc = torch.linspace(-10.0, 15.0, 16, device=device).unsqueeze(0).requires_grad_(True)
    yc = m_clip(x=xc)["output"]
    torch.testing.assert_close(yc, xc.clamp(max=7.0))
    yc.sum().backward()
    torch.testing.assert_close(xc.grad, (xc < 7.0).to(xc.dtype))

    # fwAD + standalone + export
    tx = torch.ones_like(xc)
    with forward_ad.dual_level():
        p, t = forward_ad.unpack_dual(m_clip(forward_ad.make_dual(xc.detach(), tx)))
        torch.testing.assert_close(p, xc.detach().clamp(max=7.0))
        assert t.isfinite().all()
    with torch.no_grad():
        torch.testing.assert_close(prepare_for_export(m_clip, xc.detach())(xc.detach()), yc.detach())
        torch.testing.assert_close(_compile_standalone(p_clip, m_clip, device)(xc.detach()), yc.detach())


@pytest.mark.parametrize("device", DEVICES)
def test_rope_axes_dims_partial_rotary_and_skip_prefix(device):
    # Legacy digest preservation: new 0.21.0 args omitted at defaults
    p_leg = resolve("rope(heads=4, spatial_shape=(2, 4))", input_shape=("B", 8, 32), output_shape=("B", 8, 32))
    p_def = resolve(
        "rope(heads=4, spatial_shape=(2, 4), axes_dims=(), partial_rotary_factor=1.0, skip_prefix=0)",
        input_shape=("B", 8, 32),
        output_shape=("B", 8, 32),
    )
    assert p_leg.semantic_digest == p_def.semantic_digest
    for key in ("axes_dims", "partial_rotary_factor", "skip_prefix"):
        assert key not in p_leg.nodes[0].args
        assert key not in p_leg.to_json()

    # 1. Non-uniform 4D axes_dims with dynamic coords (FLUX.2 / HunyuanVideo style)
    p_4d = resolve(
        "rope(x, 2, coords=coords, axes_dims=(2, 6, 6, 2), name='r')",
        input_shape={"x": ("B", 10, 32), "coords": ("B", 10, 4)},
        output_shape=("B", 10, 32),
    )
    m_4d = build(p_4d, device=device).eval()
    x4 = torch.randn(2, 10, 32, device=device, requires_grad=True)
    c4 = torch.randn(2, 10, 4, device=device)
    y4 = m_4d(x=x4, coords=c4)["output"]
    # Uniform axes_dims=(4, 4, 4, 4) matches default 4D coords bit-for-bit
    p_u4 = resolve(
        "rope(x, 2, coords=coords, axes_dims=(4, 4, 4, 4))",
        input_shape={"x": ("B", 10, 32), "coords": ("B", 10, 4)},
        output_shape=("B", 10, 32),
    )
    p_u4_ref = resolve(
        "rope(x, 2, coords=coords)",
        input_shape={"x": ("B", 10, 32), "coords": ("B", 10, 4)},
        output_shape=("B", 10, 32),
    )
    torch.testing.assert_close(
        build(p_u4, device=device)(x=x4.detach(), coords=c4)["output"],
        build(p_u4_ref, device=device)(x=x4.detach(), coords=c4)["output"],
    )
    y4.square().mean().backward()
    assert x4.grad is not None and x4.grad.isfinite().all()

    # 2. partial_rotary_factor=0.25 (Qwen3-Next/3.5 style): trailing 75% unchanged + streaming parity!
    p_part = resolve(
        "rope(2, partial_rotary_factor=0.25, name='r')", input_shape=("B", 8, 32), output_shape=("B", 8, 32)
    )
    m_part = build(p_part, device=device).eval()
    xp = torch.randn(2, 8, 32, device=device)
    yp = m_part(xp)
    # Trailing 12 of each 16-dim head are untouched
    torch.testing.assert_close(yp.view(2, 8, 2, 16)[..., 4:], xp.view(2, 8, 2, 16)[..., 4:])
    assert not torch.allclose(yp.view(2, 8, 2, 16)[:, 1:, :, :4], xp.view(2, 8, 2, 16)[:, 1:, :, :4])
    # Incremental InferenceCache streaming works with 1D axial partial RoPE!
    with torch.no_grad():
        cache = InferenceCache(max_seq_len=8)
        chunks = [m_part(xp[:, i : i + 2], cache=cache) for i in range(0, 8, 2)]
        torch.testing.assert_close(torch.cat(chunks, dim=1), yp, **_tol(device))
        torch.testing.assert_close(prepare_for_export(m_part, xp)(xp), yp, **_tol(device))
        torch.testing.assert_close(_compile_standalone(p_part, m_part, device)(xp), yp, **_tol(device))

    # 3. skip_prefix=5 (DINOv3 [CLS] + 4 registers) with 2D spatial_shape=(4, 4)
    p_skip = resolve(
        "rope(2, spatial_shape=(4, 4), skip_prefix=5, name='r')",
        input_shape=("B", 21, 16),
        output_shape=("B", 21, 16),
    )
    m_skip = build(p_skip, device=device).eval()
    xs = torch.randn(2, 21, 16, device=device)
    ys = m_skip(xs)
    # Prefix tokens [0:5] are bit-identically untouched
    torch.testing.assert_close(ys[:, :5], xs[:, :5], atol=0, rtol=0)
    # Tail tokens [5:21] match plain 2D RoPE on the 16 patches alone
    p_patch = resolve("rope(2, spatial_shape=(4, 4))", input_shape=("B", 16, 16), output_shape=("B", 16, 16))
    torch.testing.assert_close(ys[:, 5:], build(p_patch, device=device)(xs[:, 5:]))
    # Export freezes exact rot_len=16 tables + standalone matches
    with torch.no_grad():
        exp_skip = prepare_for_export(m_skip, xs)
        assert exp_skip["r"]._frozen_rope_cos.shape[-2] == 16
        torch.testing.assert_close(exp_skip(xs), ys, **_tol(device))
        torch.testing.assert_close(_compile_standalone(p_skip, m_skip, device)(xs), ys, **_tol(device))

    # 4. Combined partial_rotary_factor + axes_dims + skip_prefix + rank-4
    p_combo = resolve(
        "rope(2, grid_shape=(2, 3), axes_dims=(2, 6), partial_rotary_factor=0.5, skip_prefix=2, name='r')",
        input_shape=("B", 2, 8, 16),
        output_shape=("B", 2, 8, 16),
    )
    m_combo = build(p_combo, device=device).eval()
    xc4 = torch.randn(2, 2, 8, 16, device=device)
    yc4 = m_combo(xc4)
    torch.testing.assert_close(yc4[:, :, :2, :], xc4[:, :, :2, :], atol=0, rtol=0)
    torch.testing.assert_close(yc4[:, :, 2:, 8:], xc4[:, :, 2:, 8:], atol=0, rtol=0)
    with torch.no_grad():
        torch.testing.assert_close(prepare_for_export(m_combo, xc4)(xc4), yc4, **_tol(device))
        torch.testing.assert_close(_compile_standalone(p_combo, m_combo, device)(xc4), yc4, **_tol(device))

    # 5. Learnable mode (mixed) with partial_rotary_factor=0.5: profile matches param count
    p_mix = resolve(
        "rope(2, grid_shape=(2, 3), mode='mixed', partial_rotary_factor=0.5, skip_prefix=1, name='r')",
        input_shape=("B", 7, 32),
        output_shape=("B", 7, 32),
    )
    m_mix = build(p_mix, device=device).eval()
    assert p_mix.profile(batch_size=2).total_parameters == sum(p.numel() for p in m_mix.parameters())
    assert p_mix.profile(batch_size=2).total_parameters == 2 * (8 // 2) * 2
    xm = torch.randn(2, 7, 32, device=device)
    with torch.no_grad():
        ym = m_mix(xm)
        torch.testing.assert_close(ym[:, :1], xm[:, :1], atol=0, rtol=0)
        torch.testing.assert_close(prepare_for_export(m_mix, xm)(xm), ym, **_tol(device))

    # 6. Streaming rejects skip_prefix > 0 and axes_dims
    with torch.no_grad(), pytest.raises(HNDLError, match="E_UNSUPPORTED"):
        m_skip(xs[:, :4], cache=InferenceCache(max_seq_len=21))


@pytest.mark.parametrize(
    "source,shape,code",
    [
        ("rope(2, grid_shape=(2, 2), axes_dims=(3, 5))", ("B", 4, 16), "E_ARGUMENT"),
        ("rope(2, grid_shape=(2, 2), axes_dims=(4, 4, 4))", ("B", 4, 24), "E_CONSTRAINT"),
        ("rope(2, grid_shape=(2, 2), axes_dims=(2, 4))", ("B", 4, 16), "E_CONSTRAINT"),
        ("rope(2, mode='mixed', axes_dims=(4, 4))", ("B", 4, 16), "E_ARGUMENT"),
        ("rope(2, partial_rotary_factor=0.0)", ("B", 4, 16), "E_ARGUMENT"),
        ("rope(2, partial_rotary_factor=1.5)", ("B", 4, 16), "E_ARGUMENT"),
        ("rope(2, partial_rotary_factor=0.1)", ("B", 4, 16), "E_CONSTRAINT"),
        ("rope(2, skip_prefix=4)", ("B", 4, 16), "E_CONSTRAINT"),
        ("rope(2, spatial_shape=(2, 2), skip_prefix=2)", ("B", 5, 16), "E_CONSTRAINT"),
    ],
)
def test_rope_new_extension_error_codes(source, shape, code):
    with pytest.raises(HNDLError, match=code):
        resolve(source, input_shape=shape, output_shape=shape)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision is qualified on CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_wave2a_ops_reduced_precision_cuda(dtype):
    dt = DTYPES[dtype]
    src = (
        "p = parameter(x, 2, 16)\n"
        "h = concat(p, x, axis=1)\n"
        'h = dy_tanh(h, init_alpha=0.5, fn="erf", learn_shift=True)\n'
        "h = rope(h, 2, spatial_shape=(2, 2), skip_prefix=2, partial_rotary_factor=0.5)\n"
        "h = slice(h, 1, 2, 0)\n"
        "h = scale(h, 1.0, bias=1.0)\n"
        "h = erf(h)\n"
        "pos = softplus(h)\n"
        'add(sqrt(pos, eps=1e-4), log(pos, mode="log1p"))'
    )
    plan = resolve(src, input_shape=("B", 4, 16), output_shape=("B", 4, 16), dtype=dtype)
    model = build(plan, device="cuda:0", initialization_seed=3)
    x = torch.randn(2, 4, 16, device="cuda:0", dtype=dt, requires_grad=True)
    y = model(x=x)["output"]
    assert y.dtype == dt and y.isfinite().all()
    y.float().square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()
