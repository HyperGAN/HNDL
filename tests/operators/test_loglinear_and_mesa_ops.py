"""Unit, numerical, streaming, compile, fwAD, export, and error tests for ``log_linear_scan`` and ``mesa_scan``."""

from __future__ import annotations

import pytest
import torch
from torch.autograd import forward_ad
from torch.nn import functional as F

from hndl import HNDLError, Registry, ResolvedPlan, align_plans, ops, resolve, resolve_callable
from hndl.operators.log_linear_scan import LogLinearScan, _reference as log_linear_ref
from hndl.operators.mesa_scan import MesaScan, _reference as mesa_ref
from hndl.testing import available_devices, check_operator
from hndl.torch import DTYPES, InferenceCache, build, parameter_roles

REGISTRY = Registry.builtins()
DEVICES = available_devices()


# ---------------------------------------------------------------------------
# Standard HNDL operator harness
# ---------------------------------------------------------------------------


def test_log_linear_scan_passes_standard_operator_checks():
    check_operator(REGISTRY, "log_linear_scan")


def test_mesa_scan_passes_standard_operator_checks():
    check_operator(REGISTRY, "mesa_scan")


# ---------------------------------------------------------------------------
# Log-Linear Scan: shape inference, validation, numerics, streaming, export
# ---------------------------------------------------------------------------


def test_log_linear_scan_bidirectional_shape_inference_and_native_python_parity():
    src = """
    q = linear(x, 32, bias=False)
    k = linear(x, bias=False)
    v = linear(x, bias=False)
    lam = sigmoid(linear(x))
    g = scale(softplus(linear(x)), -1.0)
    log_linear_scan(q, k, v, lam, 4, log_decay=g, max_levels=3)
    """
    plan = resolve(src, input_shape=("B", 8, 16), output_shape=("B", 8, 24))
    assert plan.nodes[1].output_shapes["out"] == ("B", 8, 32)  # k inferred from q
    assert plan.nodes[2].output_shapes["out"] == ("B", 8, 24)  # v inferred from output
    assert plan.nodes[3].output_shapes["out"] == ("B", 8, 12)  # lam inferred from heads * max_levels
    assert plan.nodes[5].output_shapes["out"] == ("B", 8, 4)   # log_decay inferred from heads

    def fn(x):
        q = ops.linear(x, 32, bias=False)
        k = ops.linear(x, bias=False)
        v = ops.linear(x, bias=False)
        lam = ops.sigmoid(ops.linear(x))
        g = ops.scale(ops.softplus(ops.linear(x)), -1.0)
        return ops.log_linear_scan(q, k, v, lam, 4, log_decay=g, max_levels=3)

    native = resolve_callable(fn, input_shape=("B", 8, 16), output_shape=("B", 8, 24))
    assert native.semantic_digest == plan.semantic_digest
    assert ResolvedPlan.from_json(plan.to_json()).semantic_digest == plan.semantic_digest


@pytest.mark.parametrize("src,in_shape,out_shape,code", [
    (
        "log_linear_scan(q, k, v, lam, 3)",
        {"q": ("B", 8, 16), "k": ("B", 8, 16), "v": ("B", 8, 15), "lam": ("B", 8, 12)},
        ("B", 8, 15),
        "E_CONSTRAINT",
    ),
    (
        "log_linear_scan(q, k, v, lam, 4)",
        {"q": ("B", 8, 16), "k": ("B", 8, 16), "v": ("B", 8, 14), "lam": ("B", 8, 12)},
        ("B", 8, 14),
        "E_CONSTRAINT",
    ),
    (
        "log_linear_scan(q, k, v, lam, 4)",
        {"q": ("B", 8, 16), "k": ("B", 8, 16), "v": ("B", 8, 16), "lam": ("B", 8, 10)},
        ("B", 8, 16),
        "E_CONSTRAINT",
    ),
    (
        "log_linear_scan(q, k, v, lam, 4, log_decay=g)",
        {"q": ("B", 8, 16), "k": ("B", 8, 16), "v": ("B", 8, 16), "lam": ("B", 8, 12), "g": ("B", 6, 4)},
        ("B", 8, 16),
        "E_CONSTRAINT",
    ),
    (
        "log_linear_scan(q, k, v, lam, 4, log_decay=g)",
        {"q": ("B", 8, 16), "k": ("B", 8, 16), "v": ("B", 8, 16), "lam": ("B", 8, 12), "g": ("B", 8, 2)},
        ("B", 8, 16),
        "E_CONSTRAINT",
    ),
    (
        "log_linear_scan(q, k, v, 4)",
        {"q": ("B", 8, 16), "k": ("B", 8, 16), "v": ("B", 8, 16)},
        ("B", 8, 16),
        "E_BINDING",
    ),
])
def test_log_linear_scan_validation_errors(src, in_shape, out_shape, code):
    with pytest.raises(HNDLError) as exc:
        resolve(src, input_shape=in_shape, output_shape=out_shape)
    assert exc.value.code == code


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seq_len,levels", [(1, 1), (1, 3), (7, 1), (7, 3), (16, 4), (21, 3)])
@pytest.mark.parametrize("head_dim,v_head_dim", [(8, 8), (4, 8), (8, 4)])
@pytest.mark.parametrize("use_decay,normalize", [(False, False), (True, False), (True, True)])
def test_log_linear_scan_forward_backward_vs_dense_fenwick_oracle(
    device, seq_len, levels, head_dim, v_head_dim, use_decay, normalize
):
    dtype = torch.float64 if device == "cpu" else torch.float32
    tol = {"atol": 1e-11, "rtol": 1e-11} if dtype == torch.float64 else {"atol": 2e-5, "rtol": 1e-4}
    heads = 2
    torch.manual_seed(17)

    mod = LogLinearScan(
        heads=heads, head_dim=head_dim, v_head_dim=v_head_dim, max_levels=levels, normalize=normalize
    ).to(device=device, dtype=dtype)
    ref = log_linear_ref(mod)

    q = torch.randn(2, seq_len, heads * head_dim, device=device, dtype=dtype) * 0.5
    k = torch.randn(2, seq_len, heads * head_dim, device=device, dtype=dtype) * 0.5
    v = torch.randn(2, seq_len, heads * v_head_dim, device=device, dtype=dtype) * 0.5
    lam = torch.sigmoid(torch.randn(2, seq_len, heads * levels, device=device, dtype=dtype))
    g = -F.softplus(torch.randn(2, seq_len, heads, device=device, dtype=dtype)) if use_decay else None

    qa, ka, va, la = (t.clone().requires_grad_() for t in (q, k, v, lam))
    qr, kr, vr, lr = (t.clone().requires_grad_() for t in (q, k, v, lam))
    ga = g.clone().requires_grad_() if g is not None else None
    gr = g.clone().requires_grad_() if g is not None else None

    out_a = mod(qa, ka, va, la, ga)
    out_r = ref(qr, kr, vr, lr, gr)
    torch.testing.assert_close(out_a, out_r, **tol)

    w = torch.randn_like(out_a)
    (out_a * w).sum().backward()
    (out_r * w).sum().backward()
    pairs = [(qa, qr), (ka, kr), (va, vr), (la, lr)]
    if g is not None:
        pairs.append((ga, gr))
    for a, r in pairs:
        torch.testing.assert_close(a.grad, r.grad, **tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("use_decay,normalize", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("seq_len,levels,splits", [
    (16, 4, ((1,) * 16, (5, 3, 1, 7), (8, 8))),
    (21, 3, ((1,) * 21, (4, 1, 6, 3, 7), (21,))),  # Extrapolates past 2^L = 8
    (9, 1, ((1,) * 9, (3, 2, 4))),  # L=1 degenerates to standard gated linear attention
])
def test_log_linear_scan_inference_cache_streaming_and_profile_bytes(
    device, use_decay, normalize, seq_len, levels, splits
):
    decay_line = "g = scale(softplus(linear(x, 2)), -1.0)\n" if use_decay else ""
    decay_arg = ", log_decay=g" if use_decay else ""
    src = (
        "q = silu(linear(x, 12, bias=False))\n"
        "k = silu(linear(x, 12, bias=False))\n"
        "v = linear(x, 16, bias=False)\n"
        f"lam = sigmoid(linear(x, {2 * levels}))\n"
        f"{decay_line}"
        f"log_linear_scan(q, k, v, lam, 2{decay_arg}, max_levels={levels}, normalize={normalize}, name='scan')"
    )
    plan = resolve(src, input_shape=("B", seq_len, 16), output_shape=("B", seq_len, 16))
    model = build(plan, device=device, initialization_seed=7).eval()
    x = torch.randn(2, seq_len, 16, device=device)

    with torch.no_grad():
        expected = model(x)
        prof = plan.profile(batch_size=2, cache_capacity=32)
        assert prof.total_parameters == sum(p.numel() for p in model.parameters())
        assert prof["scan"].total_parameters == 0

        for split_sizes in splits:
            cache = InferenceCache(max_seq_len=32)
            streamed = torch.cat([model(chunk, cache=cache) for chunk in x.split(split_sizes, dim=1)], dim=1)
            torch.testing.assert_close(streamed, expected, atol=1e-5, rtol=1e-4)
            assert cache.position("scan") == seq_len
            assert prof.kv_cache_bytes == cache.allocated_bytes


def test_log_linear_scan_profile_flops_scales_as_t_log_t():
    def _flops_at(t, levels):
        src = (
            "q = linear(x, 32, bias=False)\nk = linear(x, 32, bias=False)\n"
            "v = linear(x, 32, bias=False)\n"
            f"lam = sigmoid(linear(x, {4 * levels}))\n"
            f"log_linear_scan(q, k, v, lam, 4, max_levels={levels}, name='scan')"
        )
        plan = resolve(src, input_shape=("B", t, 32), output_shape=("B", t, 32))
        return plan.profile(batch_size=1)["scan"].forward_flops, plan.profile(batch_size=1)["scan"].kv_cache_bytes

    f16, b16 = _flops_at(16, 4)
    f64, b64 = _flops_at(64, 6)
    # T quadruples (4x) and log2(T) grows 1.5x -> FLOPs grow ~6x, state bytes grow 1.5x.
    ratio_flops = f64 / f16
    assert 5.5 < ratio_flops < 6.5
    assert b64 * 4 == b16 * 6


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("g_val", [-10.0, -50.0, -200.0])
def test_log_linear_scan_extreme_decay_gradient_stability(device, g_val):
    mod = LogLinearScan(heads=2, head_dim=8, v_head_dim=8, max_levels=4, normalize=True).to(device)
    q = torch.randn(2, 16, 16, device=device, requires_grad=True)
    k = torch.randn(2, 16, 16, device=device, requires_grad=True)
    v = torch.randn(2, 16, 16, device=device, requires_grad=True)
    lam = torch.sigmoid(torch.randn(2, 16, 8, device=device)).detach().requires_grad_()
    g = torch.full((2, 16, 2), g_val, device=device, requires_grad=True)

    out = mod(q, k, v, lam, g)
    assert out.isfinite().all()
    out.sum().backward()
    for t in (q, k, v, lam, g):
        assert t.grad is not None and t.grad.isfinite().all()


@pytest.mark.parametrize("use_decay,normalize", [(False, False), (True, True)])
def test_log_linear_scan_gradcheck_and_fwad_jvp(use_decay, normalize):
    mod = LogLinearScan(heads=2, head_dim=4, v_head_dim=4, max_levels=3, normalize=normalize).double()
    torch.manual_seed(3)
    q = torch.randn(1, 6, 8, dtype=torch.float64, requires_grad=True)
    k = torch.randn(1, 6, 8, dtype=torch.float64, requires_grad=True)
    v = torch.randn(1, 6, 8, dtype=torch.float64, requires_grad=True)
    lam = torch.sigmoid(torch.randn(1, 6, 6, dtype=torch.float64)).detach().requires_grad_()
    inputs = (q, k, v, lam)
    if use_decay:
        g = (-F.softplus(torch.randn(1, 6, 2, dtype=torch.float64))).detach().requires_grad_()
        inputs = (*inputs, g)

    assert torch.autograd.gradcheck(mod, inputs, eps=1e-6, atol=1e-4)

    tangents = tuple(torch.randn_like(t) for t in inputs)
    primals = tuple(t.detach() for t in inputs)
    with forward_ad.dual_level():
        duals = tuple(forward_ad.make_dual(p, t) for p, t in zip(primals, tangents))
        jvp = forward_ad.unpack_dual(mod(*duals)).tangent
    eps = 1e-6
    with torch.no_grad():
        plus = mod(*(p + eps * t for p, t in zip(primals, tangents)))
        minus = mod(*(p - eps * t for p, t in zip(primals, tangents)))
        fd = (plus - minus) / (2 * eps)
    torch.testing.assert_close(jvp, fd, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision qualified on CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_log_linear_scan_reduced_precision_on_cuda(dtype):
    src = (
        "q = silu(linear(x, 16, bias=False))\nk = silu(linear(x, 16, bias=False))\n"
        "v = linear(x, 16, bias=False)\nlam = sigmoid(linear(x, 16))\n"
        "g = scale(softplus(linear(x, 4)), -1.0)\n"
        "log_linear_scan(q, k, v, lam, 4, log_decay=g, max_levels=4, normalize=True)"
    )
    plan = resolve(src, input_shape=("B", 16, 16), output_shape=("B", 16, 16), dtype=dtype)
    model = build(plan, device="cuda:0")
    td = DTYPES[dtype]
    x = torch.randn(2, 16, 16, device="cuda:0", dtype=td, requires_grad=True)
    out = model(x=x)["output"]
    assert out.dtype == td and out.isfinite().all()
    out.float().square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()


@pytest.mark.parametrize("device", DEVICES)
def test_log_linear_scan_prepare_export_standalone_compile_matching_and_empty_batch(device):
    src = (
        "q = silu(linear(x, 16, bias=False))\nk = silu(linear(x, 16, bias=False))\n"
        "v = linear(x, 16, bias=False)\nlam = sigmoid(linear(x, 12))\n"
        "g = scale(softplus(linear(x, 4)), -1.0)\n"
        "log_linear_scan(q, k, v, lam, 4, log_decay=g, max_levels=3, name='scan')"
    )
    plan = resolve(src, input_shape=("B", 11, 16), output_shape=("B", 11, 16))
    model = build(plan, device=device, initialization_seed=19).eval()
    x = torch.randn(2, 11, 16, device=device)

    with torch.no_grad():
        base = model(x)
        fast = model.prepare()
        torch.testing.assert_close(fast(x), base, atol=1e-5, rtol=1e-5)

        exported = model.prepare_for_export(x)
        torch.testing.assert_close(exported(x), base, atol=1e-5, rtol=1e-5)

        ns = {}
        exec(plan.to_python_source(), ns)
        standalone = ns["Model"]().to(device).eval()
        standalone.load_state_dict(model.state_dict())
        torch.testing.assert_close(standalone(x), base, atol=1e-5, rtol=1e-5)

        compiled = torch.compile(model["scan"], fullgraph=True)
        q = F.silu(model["n0"](x))
        k = F.silu(model["n2"](x))
        v = model["n4"](x)
        lam = torch.sigmoid(model["n5"](x))
        g = -F.softplus(model["n7"](x))
        torch.testing.assert_close(compiled(q, k, v, lam, g), model["scan"](q, k, v, lam, g), atol=1e-5, rtol=1e-5)

    # Stateless alignment: scan node should not appear as a stateful parameter node.
    align = align_plans(plan, plan)
    assert align.semantic_identical
    assert all(m.target_node != "scan" for m in align.matches)

    # Empty batch gradient propagation on operator module directly.
    q_e = torch.randn(0, 11, 16, device=device, requires_grad=True)
    k_e = torch.randn(0, 11, 16, device=device, requires_grad=True)
    v_e = torch.randn(0, 11, 16, device=device, requires_grad=True)
    l_e = torch.randn(0, 11, 12, device=device, requires_grad=True)
    g_e = torch.randn(0, 11, 4, device=device, requires_grad=True)
    y_empty = model["scan"](q_e, k_e, v_e, l_e, g_e)
    assert y_empty.shape == (0, 11, 16)
    y_empty.sum().backward()
    for t_e in (q_e, k_e, v_e, l_e, g_e):
        assert t_e.grad is not None and t_e.grad.shape == t_e.shape


# ---------------------------------------------------------------------------
# Mesa Scan: shape inference, validation, numerics, CG convergence, streaming
# ---------------------------------------------------------------------------


def test_mesa_scan_bidirectional_shape_inference_and_native_python_parity():
    src = """
    q = l2_norm(linear(x, 32, bias=False))
    k = l2_norm(linear(x, bias=False))
    v = linear(x, bias=False)
    forget = sigmoid(linear(x))
    beta = sigmoid(linear(x))
    mesa_scan(q, k, v, forget, beta, 4, cg_steps=4, init_lambda=0.25, chunk_size=8)
    """
    plan = resolve(src, input_shape=("B", 10, 16), output_shape=("B", 10, 24))
    assert plan.nodes[2].output_shapes["out"] == ("B", 10, 32)  # k inferred from q
    assert plan.nodes[4].output_shapes["out"] == ("B", 10, 24)  # v inferred from output
    assert plan.nodes[5].output_shapes["out"] == ("B", 10, 4)   # forget inferred from heads=4
    assert plan.nodes[7].output_shapes["out"] == ("B", 10, 4)   # beta inferred from heads=4

    def fn(x):
        q = ops.l2_norm(ops.linear(x, 32, bias=False))
        k = ops.l2_norm(ops.linear(x, bias=False))
        v = ops.linear(x, bias=False)
        forget = ops.sigmoid(ops.linear(x))
        beta = ops.sigmoid(ops.linear(x))
        return ops.mesa_scan(q, k, v, forget, beta, 4, cg_steps=4, init_lambda=0.25, chunk_size=8)

    native = resolve_callable(fn, input_shape=("B", 10, 16), output_shape=("B", 10, 24))
    assert native.semantic_digest == plan.semantic_digest
    assert ResolvedPlan.from_json(plan.to_json()).semantic_digest == plan.semantic_digest


@pytest.mark.parametrize("src,in_shape,out_shape,code", [
    (
        "mesa_scan(q, k, v, f, b, 3)",
        {"q": ("B", 6, 16), "k": ("B", 6, 16), "v": ("B", 6, 15), "f": ("B", 6, 3), "b": ("B", 6, 3)},
        ("B", 6, 15),
        "E_CONSTRAINT",
    ),
    (
        "mesa_scan(q, k, v, f, b, 4)",
        {"q": ("B", 6, 16), "k": ("B", 6, 16), "v": ("B", 6, 14), "f": ("B", 6, 4), "b": ("B", 6, 4)},
        ("B", 6, 14),
        "E_CONSTRAINT",
    ),
    (
        "mesa_scan(q, k, v, f, b, 4)",
        {"q": ("B", 6, 16), "k": ("B", 6, 16), "v": ("B", 6, 16), "f": ("B", 6, 2), "b": ("B", 6, 4)},
        ("B", 6, 16),
        "E_CONSTRAINT",
    ),
    (
        "mesa_scan(q, k, v, f, b, 4, cg_steps=0)",
        {"q": ("B", 6, 16), "k": ("B", 6, 16), "v": ("B", 6, 16), "f": ("B", 6, 4), "b": ("B", 6, 4)},
        ("B", 6, 16),
        "E_ARGUMENT",
    ),
    (
        "mesa_scan(q, k, v, f, 4)",
        {"q": ("B", 6, 16), "k": ("B", 6, 16), "v": ("B", 6, 16), "f": ("B", 6, 4)},
        ("B", 6, 16),
        "E_BINDING",
    ),
])
def test_mesa_scan_validation_errors(src, in_shape, out_shape, code):
    with pytest.raises(HNDLError) as exc:
        resolve(src, input_shape=in_shape, output_shape=out_shape)
    assert exc.value.code == code


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seq_len,chunk_size", [(1, 4), (4, 4), (7, 4), (13, 4), (17, 8)])
@pytest.mark.parametrize("head_dim,v_head_dim", [(8, 8), (4, 8), (8, 4)])
@pytest.mark.parametrize("cg_steps,init_lambda", [(1, 0.0), (4, 0.0), (6, -0.5)])
def test_mesa_scan_chunked_vs_sequential_cg_oracle_forward_and_backward(
    device, seq_len, chunk_size, head_dim, v_head_dim, cg_steps, init_lambda
):
    dtype = torch.float64 if device == "cpu" else torch.float32
    tol = {"atol": 1e-10, "rtol": 1e-10} if dtype == torch.float64 else {"atol": 5e-5, "rtol": 2e-4}
    heads = 2
    torch.manual_seed(29)

    mod_a = MesaScan(
        heads=heads, head_dim=head_dim, v_head_dim=v_head_dim,
        cg_steps=cg_steps, init_lambda=init_lambda, chunk_size=chunk_size,
    ).to(device=device, dtype=dtype)
    mod_r = MesaScan(
        heads=heads, head_dim=head_dim, v_head_dim=v_head_dim,
        cg_steps=cg_steps, init_lambda=init_lambda, chunk_size=chunk_size,
    ).to(device=device, dtype=dtype)
    with torch.no_grad():
        mod_a.lambda_raw.normal_(init_lambda, 0.3)
        mod_r.lambda_raw.copy_(mod_a.lambda_raw)

    q = F.normalize(torch.randn(2, seq_len, heads, head_dim, device=device, dtype=dtype), dim=-1).reshape(2, seq_len, -1)
    k = F.normalize(torch.randn(2, seq_len, heads, head_dim, device=device, dtype=dtype), dim=-1).reshape(2, seq_len, -1)
    v = torch.randn(2, seq_len, heads * v_head_dim, device=device, dtype=dtype)
    forget = torch.sigmoid(torch.randn(2, seq_len, heads, device=device, dtype=dtype))
    beta = torch.sigmoid(torch.randn(2, seq_len, heads, device=device, dtype=dtype))

    qa, ka, va, fa, ba = (t.clone().requires_grad_() for t in (q, k, v, forget, beta))
    qr, kr, vr, fr, br = (t.clone().requires_grad_() for t in (q, k, v, forget, beta))

    out_a = mod_a(qa, ka, va, fa, ba)
    out_r = mesa_ref(mod_r)(qr, kr, vr, fr, br)
    torch.testing.assert_close(out_a, out_r, **tol)

    w = torch.randn_like(out_a)
    (out_a * w).sum().backward()
    (out_r * w).sum().backward()
    for a, r in ((qa, qr), (ka, kr), (va, vr), (fa, fr), (ba, br)):
        torch.testing.assert_close(a.grad, r.grad, **tol)
    torch.testing.assert_close(mod_a.lambda_raw.grad, mod_r.lambda_raw.grad, **tol)


@pytest.mark.parametrize("device", DEVICES)
def test_mesa_scan_converges_to_exact_linalg_solve_and_runtime_cg_steps(device):
    """Prove runtime-tunable cg_steps drives mesa_scan to exact torch.linalg.solve(H_t + diag(lambda), q_t)."""
    dtype = torch.float64 if device == "cpu" else torch.float32
    eps = 1e-24 if dtype == torch.float64 else 1e-10
    heads, head_dim, v_head_dim, seq_len = 2, 8, 6, 12
    torch.manual_seed(41)

    mod = MesaScan(
        heads=heads, head_dim=head_dim, v_head_dim=v_head_dim,
        cg_steps=1, init_lambda=0.0, eps=eps, chunk_size=5,
    ).to(device=device, dtype=dtype).eval()
    with torch.no_grad():
        mod.lambda_raw.normal_(0.0, 0.4)

    q = F.normalize(torch.randn(2, seq_len, heads, head_dim, device=device, dtype=dtype), dim=-1).reshape(2, seq_len, -1)
    k = F.normalize(torch.randn(2, seq_len, heads, head_dim, device=device, dtype=dtype), dim=-1).reshape(2, seq_len, -1)
    v = torch.randn(2, seq_len, heads * v_head_dim, device=device, dtype=dtype)
    forget = torch.sigmoid(torch.randn(2, seq_len, heads, device=device, dtype=dtype))
    beta = torch.sigmoid(torch.randn(2, seq_len, heads, device=device, dtype=dtype))

    # Exact closed-form ridge regression oracle via torch.linalg.solve.
    with torch.no_grad():
        qh = q.view(2, seq_len, heads, head_dim).transpose(1, 2)
        kh = k.view(2, seq_len, heads, head_dim).transpose(1, 2)
        vh = v.view(2, seq_len, heads, v_head_dim).transpose(1, 2)
        fh = forget.transpose(1, 2)
        bh = beta.transpose(1, 2)
        reg = torch.diag_embed(F.softplus(mod.lambda_raw)).unsqueeze(0)
        H = torch.zeros(2, heads, head_dim, head_dim, device=device, dtype=dtype)
        G = torch.zeros(2, heads, v_head_dim, head_dim, device=device, dtype=dtype)
        exact_steps = []
        for t in range(seq_len):
            H = fh[:, :, t, None, None] * H + bh[:, :, t, None, None] * (kh[:, :, t, :, None] * kh[:, :, t, None, :])
            G = fh[:, :, t, None, None] * G + bh[:, :, t, None, None] * (vh[:, :, t, :, None] * kh[:, :, t, None, :])
            x_star = torch.linalg.solve(H + reg, qh[:, :, t].unsqueeze(-1))
            exact_steps.append(torch.matmul(G, x_star).squeeze(-1))
        exact_out = torch.stack(exact_steps, dim=2).transpose(1, 2).reshape(2, seq_len, heads * v_head_dim)

        errs = {}
        for k_steps in (1, 2, 4, 8, 12):
            mod.configure_cg_steps(k_steps)
            out_k = mod(q, k, v, forget, beta)
            # Direct cg_steps kwarg override must match configure_cg_steps identically.
            mod.configure_cg_steps(1)
            out_kw = mod(q, k, v, forget, beta, cg_steps=k_steps)
            torch.testing.assert_close(out_k, out_kw, atol=0.0, rtol=0.0)
            errs[k_steps] = (out_k - exact_out).abs().max().item()

    assert errs[1] > errs[2] > errs[4] > errs[8]
    if dtype == torch.float64:
        assert errs[8] < 1e-10
        assert errs[12] < 1e-11
    else:
        assert errs[8] < 1e-5
        assert errs[12] < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_mesa_scan_hard_reset_and_zero_query_gradient_stability(device):
    """Exact reset (forget=0) and zero queries must yield exact outputs and finite gradients."""
    mod = MesaScan(heads=2, head_dim=6, v_head_dim=6, cg_steps=4, chunk_size=4).to(device)
    torch.manual_seed(55)
    q = torch.randn(2, 10, 12, device=device)
    q[:, 3, :] = 0.0
    k = F.normalize(torch.randn(2, 10, 2, 6, device=device), dim=-1).reshape(2, 10, 12)
    v = torch.randn(2, 10, 12, device=device)
    forget = torch.sigmoid(torch.randn(2, 10, 2, device=device))
    forget[:, 5, :] = 0.0  # Exact hard memory reset at t=5 (across chunk boundary!)
    beta = torch.sigmoid(torch.randn(2, 10, 2, device=device))

    qa, ka, va, fa, ba = (t.clone().requires_grad_() for t in (q, k, v, forget, beta))
    qr, kr, vr, fr, br = (t.clone().requires_grad_() for t in (q, k, v, forget, beta))

    out_a = mod(qa, ka, va, fa, ba)
    out_r = mesa_ref(mod)(qr, kr, vr, fr, br)
    assert out_a.isfinite().all()
    torch.testing.assert_close(out_a[:, 3, :], torch.zeros_like(out_a[:, 3, :]), atol=1e-7, rtol=0.0)
    torch.testing.assert_close(out_a, out_r, atol=2e-5, rtol=1e-4)

    out_a.square().mean().backward()
    out_r.square().mean().backward()
    for a, r in ((qa, qr), (ka, kr), (va, vr), (fa, fr), (ba, br)):
        assert a.grad is not None and a.grad.isfinite().all()
        torch.testing.assert_close(a.grad, r.grad, atol=5e-5, rtol=2e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_mesa_scan_inference_cache_streaming_and_profile_bytes(device):
    seq_len = 19
    src = (
        "q = l2_norm(linear(x, 16, bias=False))\n"
        "k = l2_norm(linear(x, 16, bias=False))\n"
        "v = linear(x, 24, bias=False)\n"
        "forget = sigmoid(linear(x, 2))\n"
        "beta = sigmoid(linear(x, 2))\n"
        "mesa_scan(q, k, v, forget, beta, 2, cg_steps=4, chunk_size=6, name='mesa')"
    )
    plan = resolve(src, input_shape=("B", seq_len, 16), output_shape=("B", seq_len, 24))
    model = build(plan, device=device, initialization_seed=13).eval()
    x = torch.randn(2, seq_len, 16, device=device)

    with torch.no_grad():
        expected = model(x)
        prof = plan.profile(batch_size=2, cache_capacity=32)
        assert prof.total_parameters == sum(p.numel() for p in model.parameters())
        assert prof["mesa"].total_parameters == 2 * 8
        # State bytes: B * H * (Dk^2 + Dv*Dk) * 4
        assert prof["mesa"].kv_cache_bytes == 2 * 2 * (8 * 8 + 12 * 8) * 4

        for split_sizes in ((1,) * seq_len, (5, 1, 7, 2, 4), (6, 6, 7), (seq_len,)):
            cache = InferenceCache(max_seq_len=32)
            streamed = torch.cat([model(chunk, cache=cache) for chunk in x.split(split_sizes, dim=1)], dim=1)
            torch.testing.assert_close(streamed, expected, atol=2e-5, rtol=1e-4)
            assert cache.position("mesa") == seq_len
            assert prof.kv_cache_bytes == cache.allocated_bytes

        # Dynamic mid-session test-time compute scaling: changing cg_steps without resetting (H, G).
        model["mesa"].configure_cg_steps(8)
        expected_k8 = model(x)
        model["mesa"].configure_cg_steps(4)
        cache = InferenceCache(max_seq_len=32)
        _ = model(x[:, :10], cache=cache)
        model["mesa"].configure_cg_steps(8)
        tail_k8 = model(x[:, 10:], cache=cache)
        torch.testing.assert_close(tail_k8, expected_k8[:, 10:], atol=2e-5, rtol=1e-4)


def test_mesa_scan_gradcheck_and_fwad_jvp():
    mod = MesaScan(heads=2, head_dim=4, v_head_dim=4, cg_steps=3, chunk_size=3).double()
    torch.manual_seed(9)
    q = F.normalize(torch.randn(1, 5, 2, 4, dtype=torch.float64), dim=-1).reshape(1, 5, 8).requires_grad_()
    k = F.normalize(torch.randn(1, 5, 2, 4, dtype=torch.float64), dim=-1).reshape(1, 5, 8).requires_grad_()
    v = torch.randn(1, 5, 8, dtype=torch.float64, requires_grad=True)
    forget = torch.sigmoid(torch.randn(1, 5, 2, dtype=torch.float64)).detach().requires_grad_()
    beta = torch.sigmoid(torch.randn(1, 5, 2, dtype=torch.float64)).detach().requires_grad_()
    inputs = (q, k, v, forget, beta)

    assert torch.autograd.gradcheck(mod, inputs, eps=1e-6, atol=1e-4)

    tangents = tuple(torch.randn_like(t) for t in inputs)
    primals = tuple(t.detach() for t in inputs)
    with forward_ad.dual_level():
        duals = tuple(forward_ad.make_dual(p, t) for p, t in zip(primals, tangents))
        jvp = forward_ad.unpack_dual(mod(*duals)).tangent
    eps = 1e-6
    with torch.no_grad():
        plus = mod(*(p + eps * t for p, t in zip(primals, tangents)))
        minus = mod(*(p - eps * t for p, t in zip(primals, tangents)))
        fd = (plus - minus) / (2 * eps)
    torch.testing.assert_close(jvp, fd, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision qualified on CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_mesa_scan_reduced_precision_on_cuda(dtype):
    src = (
        "q = l2_norm(linear(x, 16, bias=False))\nk = l2_norm(linear(x, 16, bias=False))\n"
        "v = linear(x, 16, bias=False)\nforget = sigmoid(linear(x, 2))\nbeta = sigmoid(linear(x, 2))\n"
        "mesa_scan(q, k, v, forget, beta, 2, cg_steps=4, chunk_size=6, name='mesa')"
    )
    plan = resolve(src, input_shape=("B", 13, 16), output_shape=("B", 13, 16), dtype=dtype)
    model = build(plan, device="cuda:0")
    td = DTYPES[dtype]
    x = torch.randn(2, 13, 16, device="cuda:0", dtype=td, requires_grad=True)
    out = model(x=x)["output"]
    assert out.dtype == td and out.isfinite().all()
    out.float().square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()
    assert model["mesa"].lambda_raw.grad is not None and model["mesa"].lambda_raw.grad.isfinite().all()


@pytest.mark.parametrize("device", DEVICES)
def test_mesa_scan_roles_matching_prepare_export_standalone_compile_and_empty_batch(device):
    src4 = (
        "q = l2_norm(linear(x, 16, bias=False))\nk = l2_norm(linear(x, 16, bias=False))\n"
        "v = linear(x, 16, bias=False)\nforget = sigmoid(linear(x, 2))\nbeta = sigmoid(linear(x, 2))\n"
        "mesa_scan(q, k, v, forget, beta, 2, cg_steps=4, chunk_size=5, name='mesa')"
    )
    src8 = src4.replace("cg_steps=4", "cg_steps=8")
    plan = resolve(src4, input_shape=("B", 12, 16), output_shape=("B", 12, 16))
    plan8 = resolve(src8, input_shape=("B", 12, 16), output_shape=("B", 12, 16))
    model = build(plan, device=device, initialization_seed=23).eval()

    roles = parameter_roles(model)
    assert roles["nodes.n_mesa.lambda_raw"] == "operator_state"

    # Weight alignment across different cg_steps preserves lambda_raw transfer.
    align = align_plans(plan, plan8)
    assert any(m.source_node == "mesa" and m.target_node == "mesa" for m in align.matches)

    x = torch.randn(2, 12, 16, device=device)
    with torch.no_grad():
        base = model(x)
        fast = model.prepare()
        torch.testing.assert_close(fast(x), base, atol=1e-5, rtol=1e-5)

        exported = model.prepare_for_export(x)
        assert "_frozen_strict_tril" in exported["mesa"]._buffers
        torch.testing.assert_close(exported(x), base, atol=1e-5, rtol=1e-5)

        ns = {}
        exec(plan.to_python_source(), ns)
        standalone = ns["Model"]().to(device).eval()
        standalone.load_state_dict(model.state_dict())
        torch.testing.assert_close(standalone(x), base, atol=1e-5, rtol=1e-5)

        compiled = torch.compile(model["mesa"], fullgraph=True)
        q = F.normalize(model["n0"](x), dim=-1)
        k = F.normalize(model["n2"](x), dim=-1)
        v = model["n4"](x)
        forget = torch.sigmoid(model["n5"](x))
        beta = torch.sigmoid(model["n7"](x))
        torch.testing.assert_close(
            compiled(q, k, v, forget, beta), model["mesa"](q, k, v, forget, beta), atol=1e-5, rtol=1e-5
        )

    # Empty batch gradient propagation (including lambda_raw) on operator module directly.
    q_e = torch.randn(0, 12, 16, device=device, requires_grad=True)
    k_e = torch.randn(0, 12, 16, device=device, requires_grad=True)
    v_e = torch.randn(0, 12, 16, device=device, requires_grad=True)
    f_e = torch.randn(0, 12, 2, device=device, requires_grad=True)
    b_e = torch.randn(0, 12, 2, device=device, requires_grad=True)
    y_empty = model["mesa"](q_e, k_e, v_e, f_e, b_e)
    assert y_empty.shape == (0, 12, 16)
    y_empty.sum().backward()
    for t_e in (q_e, k_e, v_e, f_e, b_e):
        assert t_e.grad is not None and t_e.grad.shape == t_e.shape
    assert model["mesa"].lambda_raw.grad is not None and model["mesa"].lambda_raw.grad.isfinite().all()


def test_mesa_scan_parameter_tying_profile_static():
    src = """
    q1 = l2_norm(linear(x, 16, bias=False))
    k1 = l2_norm(linear(x, 16, bias=False))
    v1 = linear(x, 16, bias=False)
    f1 = sigmoid(linear(x, 2))
    b1 = sigmoid(linear(x, 2))
    y1 = mesa_scan(q1, k1, v1, f1, b1, 2, name="m0")
    q2 = l2_norm(linear(y1, 16, bias=False))
    k2 = l2_norm(linear(y1, 16, bias=False))
    v2 = linear(y1, 16, bias=False)
    f2 = sigmoid(linear(y1, 2))
    b2 = sigmoid(linear(y1, 2))
    mesa_scan(q2, k2, v2, f2, b2, 2, name="m1", tie={"lambda_raw": "m0.lambda_raw"})
    """
    plan = resolve(src, input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    prof = plan.profile(batch_size=1)
    model = build(plan, device="cpu")
    assert model["m0"].lambda_raw is model["m1"].lambda_raw
    assert prof.total_parameters == sum(p.numel() for p in model.parameters())


def test_mesa_scan_configure_cg_steps_validation():
    mod = MesaScan(heads=2, head_dim=4, v_head_dim=4, cg_steps=4)
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        mod.configure_cg_steps(0)
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        mod.configure_cg_steps(200)
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        mod.configure_cg_steps(True)  # bool is not int
