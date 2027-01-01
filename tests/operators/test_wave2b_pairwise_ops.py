"""Comprehensive unit tests for Track 2B pairwise & relational primitives:
``einsum``, ``repeat``, ``broadcast_sub``, and ``broadcast_div``.
"""

import math

import pytest
import torch
from torch.autograd import forward_ad

from hndl import HNDLError, Registry, ResolvedPlan, resolve
from hndl.deployment import export_program
from hndl.export import prepare_for_export
from hndl.inference import InferenceCache
from hndl.matching import _is_stateful_node
from hndl.operators.broadcast_div import BroadcastDiv
from hndl.operators.broadcast_sub import BroadcastSub
from hndl.operators.einsum import Einsum
from hndl.operators.repeat import Repeat
from hndl.testing import check_operator
from hndl.torch import DTYPES, build

REGISTRY = Registry.builtins()
DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _compile_standalone(plan, model, device):
    src = plan.to_python_source()
    assert "import hndl" not in src
    ns = {}
    exec(src, ns)
    gen = ns["Model"]().to(device=device).eval()
    gen.load_state_dict(model.state_dict())
    return gen, src


def _tol(device):
    return {"atol": 2e-5, "rtol": 1e-4} if device == "cuda:0" else {"atol": 1e-5, "rtol": 1e-4}


# ---------------------------------------------------------------------------
# Standard HNDL operator harness checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alias", ["einsum", "repeat", "broadcast_sub", "broadcast_div"])
def test_passes_standard_operator_checks(alias):
    check_operator(REGISTRY, alias)


# ---------------------------------------------------------------------------
# 1. einsum@1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "equation,a_shape,b_shape,expected_out",
    [
        ("bi,bj->bij", (2, 4), (2, 5), (2, 4, 5)),
        ("bij,bj->bi", (2, 4, 6), (2, 6), (2, 4)),
        ("bij,bjk->bik", (2, 4, 5), (2, 5, 6), (2, 4, 6)),
        ("bikc,bjkc->bijc", (2, 5, 5, 8), (2, 5, 5, 8), (2, 5, 5, 8)),
        ("bkic,bkjc->bijc", (2, 5, 5, 8), (2, 5, 5, 8), (2, 5, 5, 8)),
        ("bsic,bsjd->bijcd", (2, 3, 4, 5), (2, 3, 4, 6), (2, 4, 4, 5, 6)),
        ("bhnm,bhnd->bhmd", (2, 4, 8, 6), (2, 4, 8, 7), (2, 4, 6, 7)),
        ("bhnm,bhmd->bhnd", (2, 4, 8, 6), (2, 4, 6, 7), (2, 4, 8, 7)),
        ("bii,bij->bij", (2, 4, 4), (2, 4, 6), (2, 4, 6)),
    ],
)
def test_einsum_parity_and_gradients(device, equation, a_shape, b_shape, expected_out):
    tol = _tol(device)
    plan = resolve(
        f'einsum(a, b, "{equation}", name="ec")',
        input_shape={"a": ("B", *a_shape[1:]), "b": ("B", *b_shape[1:])},
        output_shape=("B", *expected_out[1:]),
    )
    model = build(plan, device=device)
    torch.manual_seed(11)
    a0 = torch.randn(*a_shape, device=device)
    b0 = torch.randn(*b_shape, device=device)
    ah, bh = a0.clone().requires_grad_(), b0.clone().requires_grad_()
    ar, br = a0.clone().requires_grad_(), b0.clone().requires_grad_()
    w = torch.randn(*expected_out, device=device)

    yh = model(a=ah, b=bh)["output"]
    yr = torch.einsum(equation, ar, br)
    assert tuple(yh.shape) == expected_out
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).sum().backward()
    (yr * w).sum().backward()
    torch.testing.assert_close(ah.grad, ar.grad, **tol)
    torch.testing.assert_close(bh.grad, br.grad, **tol)

    # Analytical FLOPs = 2 * prod(all_unique_dims)
    lhs, _ = equation.split("->")
    a_sub, b_sub = lhs.split(",")
    unique_dims = {}
    for sym, ext in zip(a_sub, a_shape):
        unique_dims[sym] = ext
    for sym, ext in zip(b_sub, b_shape):
        unique_dims[sym] = ext
    prof = plan.profile(batch_size=a_shape[0])
    assert prof.total_parameters == 0
    assert prof.forward_flops == 2 * math.prod(unique_dims.values())
    assert not _is_stateful_node(plan.nodes[0])


def test_einsum_bidirectional_shape_inference():
    # Infer linear out_features from operand b's contracted symbol k=7
    plan1 = resolve(
        'a = linear(x, name="proj")\neinsum(a, y, "bik,bjk->bij")',
        input_shape={"x": ("B", 4, 5), "y": ("B", 6, 7)},
        output_shape=("B", 4, 6),
    )
    assert plan1.nodes[0].args["out_features"] == 7

    # Infer linear out_features backward from output symbol j=9
    plan2 = resolve(
        'b = linear(y, name="proj")\neinsum(x, b, "bik,bkj->bij")',
        input_shape={"x": ("B", 4, 5), "y": ("B", 5, 3)},
        output_shape=("B", 4, 9),
    )
    assert plan2.nodes[0].args["out_features"] == 9


@pytest.mark.parametrize(
    "equation,a_shape,b_shape,out_shape,code",
    [
        ("", ("B", 4), ("B", 4), ("B", 4), "E_ARGUMENT"),
        ("bi,bj", ("B", 4), ("B", 4), ("B", 4, 4), "E_ARGUMENT"),
        ("bi->bi", ("B", 4), ("B", 4), ("B", 4), "E_ARGUMENT"),
        ("bi,bj,bk->bijk", ("B", 4), ("B", 4), ("B", 4, 4), "E_ARGUMENT"),
        ("Bi,Bj->Bij", ("B", 4), ("B", 4), ("B", 4, 4), "E_ARGUMENT"),
        ("bi , bj -> bij", ("B", 4), ("B", 4), ("B", 4, 4), "E_ARGUMENT"),
        ("...i,...j->...ij", ("B", 4), ("B", 4), ("B", 4, 4), "E_ARGUMENT"),
        ("bi,bi->b", ("B", 4), ("B", 4), ("B", 4), "E_ARGUMENT"),
        ("bijk,blmn->bijklm", ("B", 2, 2, 2), ("B", 2, 2, 2), ("B", 2, 2, 2, 2), "E_ARGUMENT"),
        ("bi,cj->bij", ("B", 4), ("B", 4), ("B", 4, 4), "E_ARGUMENT"),
        ("bi,bj->cij", ("B", 4), ("B", 4), ("B", 4, 4), "E_ARGUMENT"),
        ("bbi,bj->bij", ("B", 4, 4), ("B", 4), ("B", 4, 4), "E_ARGUMENT"),
        ("bi,bj->bii", ("B", 4), ("B", 4), ("B", 4, 4), "E_ARGUMENT"),
        ("bi,bj->bix", ("B", 4), ("B", 4), ("B", 4, 4), "E_ARGUMENT"),
        ("bik,bjk->bij", ("B", 4, 5), ("B", 6, 7), ("B", 4, 6), "E_CONSTRAINT"),
        ("bik,bjk->bij", ("B", 4, 5), ("B", 6, 5), ("B", 4, 7), "E_CONSTRAINT"),
        ("bik,bjk->bij", ("B", 4), ("B", 6, 5), ("B", 4, 6), "E_CONSTRAINT"),
    ],
)
def test_einsum_validation_and_constraint_errors(equation, a_shape, b_shape, out_shape, code):
    with pytest.raises(HNDLError, match=code):
        resolve(
            f'einsum(a, b, "{equation}")',
            input_shape={"a": a_shape, "b": b_shape},
            output_shape=out_shape,
        )


def test_einsum_runtime_rank_error():
    mod = Einsum("bikc,bjkc->bijc")
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        mod(torch.randn(2, 4, 4), torch.randn(2, 4, 4, 4))


@pytest.mark.parametrize("device", DEVICES)
def test_einsum_fwad_gradcheck_compile_export_standalone(device):
    tol = _tol(device)
    plan = resolve(
        'einsum(a, b, "bikc,bjkc->bijc", name="tri")',
        input_shape={"a": ("B", 4, 4, 6), "b": ("B", 4, 4, 6)},
        output_shape=("B", 4, 4, 6),
    )
    model = build(plan, device=device).eval()
    a = torch.randn(2, 4, 4, 6, device=device)
    b = torch.randn(2, 4, 4, 6, device=device)

    with torch.no_grad():
        ref = model(a=a, b=b)["output"]
        torch.testing.assert_close(model.prepare()(a, b), ref, **tol)

        standalone, src = _compile_standalone(plan, model, device)
        assert "torch.einsum" in src
        torch.testing.assert_close(standalone(a, b), ref, **tol)

        exported = prepare_for_export(model, (a, b))
        torch.testing.assert_close(exported(a, b), ref, **tol)

        ep = export_program(model, (a, b), dynamic_batch=True)
        torch.testing.assert_close(ep.module()(a, b), ref, **tol)
        a5 = torch.randn(5, 4, 4, 6, device=device)
        b5 = torch.randn(5, 4, 4, 6, device=device)
        torch.testing.assert_close(ep.module()(a5, b5), model(a=a5, b=b5)["output"], **tol)

        compiled = torch.compile(exported, fullgraph=True)
        torch.testing.assert_close(compiled(a, b), ref, **tol)

    # Forward-mode AD (fwAD)
    ta, tb = torch.randn_like(a), torch.randn_like(b)
    with forward_ad.dual_level():
        da = forward_ad.make_dual(a, ta)
        db = forward_ad.make_dual(b, tb)
        dy = model["tri"](da, db)
        primal, tangent = forward_ad.unpack_dual(dy)
        expected_tangent = torch.einsum("bikc,bjkc->bijc", ta, b) + torch.einsum("bikc,bjkc->bijc", a, tb)
        torch.testing.assert_close(primal, ref, **tol)
        torch.testing.assert_close(tangent, expected_tangent, **tol)

    # Float64 gradcheck
    a64 = torch.randn(2, 3, 3, 4, device=device, dtype=torch.float64, requires_grad=True)
    b64 = torch.randn(2, 3, 3, 4, device=device, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(Einsum("bikc,bjkc->bijc"), (a64, b64), eps=1e-6, atol=1e-4)


def test_einsum_streaming_tokenwise_and_guards():
    # Tokenwise 2-input contraction preserving axis 1 ('t'): valid under InferenceCache
    src_ok = """
    h = attention(x, 2, causal=True, name="attn")
    a = linear(h, 4, name="pa")
    b = linear(h, 4, name="pb")
    op = einsum(a, b, "bti,btj->btij", name="outer")
    sum(op, 3)
    """
    plan_ok = resolve(src_ok, input_shape=("B", 6, 8), output_shape=("B", 6, 4))
    model_ok = build(plan_ok, device="cpu", initialization_seed=5).eval()
    x = torch.randn(2, 6, 8)
    with torch.no_grad():
        full = model_ok(x=x)["output"]
        cache = InferenceCache(max_seq_len=6)
        chunks = [model_ok(x=x[:, t : t + 1], cache=cache)["output"] for t in range(6)]
        torch.testing.assert_close(torch.cat(chunks, dim=1), full, atol=1e-5, rtol=1e-4)

    # Tokenwise 1-streaming + 1-static contraction ("btd,be->btde")
    src_one = """
    h = attention(x, 2, causal=True, name="attn")
    op = einsum(h, c, "btd,be->btde", name="outer")
    sum(op, 3)
    """
    plan_one = resolve(
        src_one,
        input_shape={"x": ("B", 6, 8), "c": ("B", 4)},
        output_shape=("B", 6, 8),
    )
    model_one = build(plan_one, device="cpu", initialization_seed=6).eval()
    c = torch.randn(2, 4)
    with torch.no_grad():
        full_one = model_one(x=x, c=c)["output"]
        cache1 = InferenceCache(max_seq_len=6)
        chunks1 = [model_one(x=x[:, t : t + 1], c=c, cache=cache1)["output"] for t in range(6)]
        torch.testing.assert_close(torch.cat(chunks1, dim=1), full_one, atol=1e-5, rtol=1e-4)

    # Cross-token contraction ("bid,bjd->bij") MUST be rejected
    src_bad = """
    h = attention(x, 2, causal=True, name="attn")
    einsum(h, h, "bid,bjd->bij")
    """
    plan_bad = resolve(src_bad, input_shape=("B", 6, 8), output_shape=("B", 6, 6))
    model_bad = build(plan_bad, device="cpu").eval()
    with torch.no_grad(), pytest.raises(HNDLError, match="E_UNSUPPORTED"):
        model_bad(x=x[:, :1], cache=InferenceCache(max_seq_len=6))

    # Sequence-axis reduction ("btd,btd->bd") MUST be rejected
    src_red = """
    h = attention(x, 2, causal=True, name="attn")
    einsum(h, h, "btd,btd->bd")
    """
    plan_red = resolve(src_red, input_shape=("B", 6, 8), output_shape=("B", 8))
    model_red = build(plan_red, device="cpu").eval()
    with torch.no_grad(), pytest.raises(HNDLError, match="E_UNSUPPORTED"):
        model_red(x=x[:, :1], cache=InferenceCache(max_seq_len=6))


# ---------------------------------------------------------------------------
# 2. repeat@1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("interleave", [False, True])
@pytest.mark.parametrize(
    "shape,repeats,dim",
    [
        ((2, 4), 3, 1),
        ((2, 4), 3, -1),
        ((2, 4), 1, 1),
        ((2, 3, 4), 2, 1),
        ((2, 3, 4), 3, 2),
        ((2, 3, 4), 2, -2),
        ((2, 2, 3, 4), 3, 2),
        ((2, 2, 3, 4, 5), 2, -1),
    ],
)
def test_repeat_non_batch_parity_and_gradients(device, interleave, shape, repeats, dim):
    rank = len(shape)
    resolved = dim + rank if dim < 0 else dim
    expected_shape = list(shape)
    expected_shape[resolved] *= repeats
    plan = resolve(
        f"repeat(x, {repeats}, dim={dim}, interleave={interleave}, name='rep')",
        input_shape=("B", *shape[1:]),
        output_shape=("B", *expected_shape[1:]),
    )
    model = build(plan, device=device)
    x0 = torch.randn(*shape, device=device)
    xh = x0.clone().requires_grad_()
    xr = x0.clone().requires_grad_()
    w = torch.randn(*expected_shape, device=device)

    yh = model(x=xh)["output"]
    if interleave:
        yr = xr.repeat_interleave(repeats, dim=resolved)
    else:
        sizes = [1] * rank
        sizes[resolved] = repeats
        yr = xr.repeat(*sizes)
    assert tuple(yh.shape) == tuple(expected_shape)
    torch.testing.assert_close(yh, yr)

    (yh * w).sum().backward()
    (yr * w).sum().backward()
    torch.testing.assert_close(xh.grad, xr.grad)

    prof = plan.profile(batch_size=shape[0])
    assert prof.total_parameters == 0
    assert prof.forward_flops == 0
    assert not _is_stateful_node(plan.nodes[0])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dim", [0, -4])
def test_repeat_dim0_symbolic_batch_aligns_with_fold_batch(device, dim):
    """Pairformer critical contract: repeat(bias, N, dim=0, interleave=True)
    maps [B, H, N, N] -> [N*B, H, N, N] aligned with fold_batch(z, 1) for B > 1.
    """
    n, h_heads, d = 5, 2, 8
    src = f"""
    z_row = fold_batch(z, 1, name="zf")
    b_tiled = repeat(bias, {n}, dim={dim}, interleave=True, name="bt")
    q = linear(z_row, {d}, bias=False, name="qp")
    k = linear(z_row, {d}, bias=False, name="kp")
    v = linear(z_row, {d}, bias=False, name="vp")
    y = sdpa(q, k, v, {h_heads}, attn_bias=b_tiled, name="attn")
    unfold_batch(y, {n}, 1, name="zu")
    """
    plan = resolve(
        src,
        input_shape={"z": ("B", n, n, d), "bias": ("B", h_heads, n, n)},
        output_shape=("B", n, n, d),
    )
    nodes = {node.id: node for node in plan.nodes}
    assert nodes["bt"].output_shapes["out"] == (f"{n}*B", h_heads, n, n)
    assert ResolvedPlan.from_json(plan.to_json()).semantic_digest == plan.semantic_digest

    model = build(plan, device=device, initialization_seed=17).eval()
    z = torch.randn(3, n, n, d, device=device)
    bias = torch.randn(3, h_heads, n, n, device=device)
    with torch.no_grad():
        out = model(z=z, bias=bias)["output"]
        # Verify exact sample-by-sample isolation (batch element 0 depends ONLY on bias[0], not bias[1])
        # Perturb a single key column (non-constant shift, since uniform shift is softmax-invariant).
        bias_mod = bias.clone()
        bias_mod[1, :, :, 0] += 10.0
        out_mod = model(z=z, bias=bias_mod)["output"]
        torch.testing.assert_close(out_mod[0], out[0], atol=0.0, rtol=0.0)
        torch.testing.assert_close(out_mod[2], out[2], atol=0.0, rtol=0.0)
        assert (out_mod[1] - out[1]).abs().max().item() > 1e-3

        # Also verify interleave=False tiles blockwise [b0, b1, b0, b1, ...]
        r_block = Repeat(repeats=2, dim=0, interleave=False)
        r_inter = Repeat(repeats=2, dim=0, interleave=True)
        torch.testing.assert_close(r_block(bias[:2]), torch.cat((bias[:2], bias[:2]), dim=0))
        torch.testing.assert_close(r_inter(bias[:2]), bias[:2].repeat_interleave(2, dim=0))


def test_repeat_bidirectional_shape_inference():
    # Non-batch backward inference
    plan1 = resolve(
        "linear(name='proj')\nrepeat(3, dim=2)",
        input_shape=("B", 4, 5),
        output_shape=("B", 4, 24),
    )
    assert plan1.nodes[0].args["out_features"] == 8

    # Batch axis 0 backward inference through unfold_batch
    plan2 = resolve(
        "r = repeat(x, 4, dim=0, interleave=True, name='rep')\n"
        "p = linear(r, name='proj')\n"
        "unfold_batch(p, 4, 1)",
        input_shape=("B", 6, 5),
        output_shape=("B", 4, 6, 12),
    )
    nodes = {n.id: n for n in plan2.nodes}
    assert nodes["rep"].output_shapes["out"] == ("4*B", 6, 5)
    assert nodes["proj"].args["out_features"] == 12


@pytest.mark.parametrize(
    "source,in_shape,out_shape,code",
    [
        ("repeat(0, dim=1)", ("B", 4), ("B", 4), "E_ARGUMENT"),
        ("repeat(-2, dim=1)", ("B", 4), ("B", 4), "E_ARGUMENT"),
        ("repeat(2, dim=2)", ("B", 4), ("B", 8), "E_ARGUMENT"),
        ("repeat(2, dim=-3)", ("B", 4), ("B", 8), "E_ARGUMENT"),
        ("repeat(3, dim=1)", ("B", 4), ("B", 10), "E_CONSTRAINT"),
        ("repeat(2048, dim=0)\nunfold_batch(2048, 1)", ("B", 4), ("B", 2048, 4), "E_RESOURCE"),
        ("repeat(3, dim=0)\nunfold_batch(2, 1)", ("B", 4), ("B", 2, 4), "E_CONSTRAINT"),
    ],
)
def test_repeat_validation_and_constraint_errors(source, in_shape, out_shape, code):
    with pytest.raises(HNDLError, match=code):
        resolve(source, input_shape=in_shape, output_shape=out_shape)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("interleave", [False, True])
def test_repeat_fwad_gradcheck_compile_export_standalone(device, interleave):
    src = f"r = repeat(x, 3, dim=0, interleave={interleave}, name='rep')\nunfold_batch(r, 3, 1, name='uf')"
    plan = resolve(src, input_shape=("B", 4, 6), output_shape=("B", 3, 4, 6))
    model = build(plan, device=device).eval()
    x = torch.randn(2, 4, 6, device=device)

    with torch.no_grad():
        ref = model(x=x)["output"]
        torch.testing.assert_close(model.prepare()(x), ref)

        standalone, code = _compile_standalone(plan, model, device)
        assert ("repeat_interleave" if interleave else ".repeat(") in code
        torch.testing.assert_close(standalone(x), ref)

        exported = prepare_for_export(model, x)
        torch.testing.assert_close(exported(x), ref)

        ep = export_program(model, x, dynamic_batch=True)
        torch.testing.assert_close(ep.module()(x), ref)
        x5 = torch.randn(5, 4, 6, device=device)
        torch.testing.assert_close(ep.module()(x5), model(x=x5)["output"])

        compiled = torch.compile(exported, fullgraph=True)
        torch.testing.assert_close(compiled(x), ref)

    # Forward-mode AD (fwAD)
    tx = torch.randn_like(x)
    with forward_ad.dual_level():
        dx = forward_ad.make_dual(x, tx)
        dy = model["rep"](dx)
        primal, tangent = forward_ad.unpack_dual(dy)
        expected_p = x.repeat_interleave(3, dim=0) if interleave else x.repeat(3, 1, 1)
        expected_t = tx.repeat_interleave(3, dim=0) if interleave else tx.repeat(3, 1, 1)
        torch.testing.assert_close(primal, expected_p)
        torch.testing.assert_close(tangent, expected_t)

    x64 = torch.randn(2, 3, 4, device=device, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(Repeat(3, dim=0, interleave=interleave), (x64,), eps=1e-6, atol=1e-4)


def test_repeat_streaming_and_guards():
    # Repeating feature axis (dim=2 / dim=-1) on a sequence is tokenwise valid
    src_ok = """
    h = attention(x, 2, causal=True, name="attn")
    r = repeat(h, 2, dim=-1, interleave=True, name="rep")
    linear(r, 8, name="out")
    """
    plan = resolve(src_ok, input_shape=("B", 6, 8), output_shape=("B", 6, 8))
    model = build(plan, device="cpu", initialization_seed=9).eval()
    x = torch.randn(2, 6, 8)
    with torch.no_grad():
        full = model(x=x)["output"]
        cache = InferenceCache(max_seq_len=6)
        chunks = [model(x=x[:, t : t + 1], cache=cache)["output"] for t in range(6)]
        torch.testing.assert_close(torch.cat(chunks, dim=1), full, atol=1e-5, rtol=1e-4)

    # Repeating sequence axis (dim=1) or batch axis (dim=0) MUST be rejected under InferenceCache
    for bad_dim, out_s in ((1, ("B", 12, 8)), (-2, ("B", 12, 8))):
        src_bad = f"h = attention(x, 2, causal=True)\nrepeat(h, 2, dim={bad_dim})"
        plan_bad = resolve(src_bad, input_shape=("B", 6, 8), output_shape=out_s)
        model_bad = build(plan_bad, device="cpu").eval()
        with torch.no_grad(), pytest.raises(HNDLError, match="E_UNSUPPORTED"):
            model_bad(x=x[:, :1], cache=InferenceCache(max_seq_len=6))

    src_bad0 = "h = attention(x, 2, causal=True)\nr = repeat(h, 2, dim=0)\nunfold_batch(r, 2, 1)"
    plan_bad0 = resolve(src_bad0, input_shape=("B", 6, 8), output_shape=("B", 2, 6, 8))
    model_bad0 = build(plan_bad0, device="cpu").eval()
    with torch.no_grad(), pytest.raises(HNDLError, match="E_UNSUPPORTED"):
        model_bad0(x=x[:, :1], cache=InferenceCache(max_seq_len=6))


# ---------------------------------------------------------------------------
# 3. broadcast_sub@1 and broadcast_div@1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "a_shape,b_shape",
    [
        ((2, 6), (2, 1)),
        ((2, 5, 8), (2, 1, 8)),
        ((2, 6, 1, 3), (2, 1, 6, 3)),
        ((2, 4, 8, 8), (2, 4, 8, 1)),
        ((2, 2, 3, 1, 4), (2, 2, 1, 5, 4)),
    ],
)
def test_broadcast_sub_and_div_parity_and_gradients(device, a_shape, b_shape):
    tol = _tol(device)
    out_shape = tuple(torch.broadcast_shapes(a_shape, b_shape))

    # broadcast_sub
    sub_mod = BroadcastSub().to(device)
    a = torch.randn(*a_shape, device=device, requires_grad=True)
    b = torch.randn(*b_shape, device=device, requires_grad=True)
    actual_sub = sub_mod(a, b)
    torch.testing.assert_close(actual_sub, a - b, **tol)
    g_out = torch.randn(*out_shape, device=device)
    ga, gb = torch.autograd.grad(actual_sub, (a, b), grad_outputs=g_out)
    torch.testing.assert_close(ga, g_out.sum_to_size(a.shape), **tol)
    torch.testing.assert_close(gb, (-g_out).sum_to_size(b.shape), **tol)

    # broadcast_div (eps=0.0 and eps=1e-5)
    for eps in (0.0, 1e-5):
        div_mod = BroadcastDiv(eps=eps).to(device)
        a_d = torch.randn(*a_shape, device=device, requires_grad=True)
        b_d = (torch.rand(*b_shape, device=device) + 0.5).requires_grad_()
        actual_div = div_mod(a_d, b_d)
        expected_div = a_d / (b_d + eps) if eps > 0.0 else a_d / b_d
        torch.testing.assert_close(actual_div, expected_div, **tol)
        ga_d, gb_d = torch.autograd.grad(actual_div, (a_d, b_d), grad_outputs=g_out)
        ga_r, gb_r = torch.autograd.grad(expected_div, (a_d, b_d), grad_outputs=g_out)
        torch.testing.assert_close(ga_d, ga_r, **tol)
        torch.testing.assert_close(gb_d, gb_r, **tol)


def test_broadcast_sub_and_div_bidirectional_profile_and_errors():
    # Backward inference through broadcast_sub and broadcast_div
    plan_sub = resolve(
        "m = mean(x, 2, keepdim=True)\nh = linear(x, name='proj')\nbroadcast_sub(h, m)",
        input_shape=("B", 6, 4),
        output_shape=("B", 6, 10),
    )
    assert plan_sub.nodes[1].args["out_features"] == 10

    plan_div = resolve(
        "m = softplus(mean(x, 2, keepdim=True))\nh = linear(x, name='proj')\nbroadcast_div(h, m, eps=1e-5)",
        input_shape=("B", 6, 4),
        output_shape=("B", 6, 10),
    )
    assert plan_div.nodes[2].args["out_features"] == 10

    # Profile & stateless matching checks
    p_sub = resolve(
        "broadcast_sub(a, b, name='s')",
        input_shape={"a": ("B", 4, 1, 3), "b": ("B", 1, 4, 3)},
        output_shape=("B", 4, 4, 3),
    )
    assert p_sub.profile(batch_size=2)["s"].forward_flops == 2 * 4 * 4 * 3
    assert not _is_stateful_node(p_sub.nodes[0])

    p_div0 = resolve(
        "broadcast_div(a, b, name='d0')",
        input_shape={"a": ("B", 4, 6), "b": ("B", 4, 1)},
        output_shape=("B", 4, 6),
    )
    assert p_div0.profile(batch_size=2)["d0"].forward_flops == 2 * 4 * 6
    assert not _is_stateful_node(p_div0.nodes[0])

    p_dive = resolve(
        "broadcast_div(a, b, eps=1e-5, name='de')",
        input_shape={"a": ("B", 4, 6), "b": ("B", 4, 1)},
        output_shape=("B", 4, 6),
    )
    assert p_dive.profile(batch_size=2)["de"].forward_flops == 2 * (2 * 4 * 6)

    # Error cases
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("broadcast_sub(a, b)", input_shape={"a": ("B", 4, 5), "b": ("B", 4, 6)}, output_shape=("B", 4, 5))
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("broadcast_div(a, b)", input_shape={"a": ("B", 4, 5), "b": ("B", 5)}, output_shape=("B", 4, 5))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("broadcast_div(a, b, eps=-1e-5)", input_shape={"a": ("B", 4, 5), "b": ("B", 4, 1)}, output_shape=("B", 4, 5))


@pytest.mark.parametrize("device", DEVICES)
def test_broadcast_sub_div_fwad_gradcheck_compile_export_standalone(device):
    tol = _tol(device)
    src = """
    d = broadcast_sub(a, b, name="sub")
    den = softplus(b)
    broadcast_div(d, den, eps=1e-5, name="div")
    """
    plan = resolve(
        src,
        input_shape={"a": ("B", 4, 6), "b": ("B", 4, 1)},
        output_shape=("B", 4, 6),
    )
    model = build(plan, device=device).eval()
    a = torch.randn(2, 4, 6, device=device)
    b = torch.randn(2, 4, 1, device=device)

    with torch.no_grad():
        ref = model(a=a, b=b)["output"]
        torch.testing.assert_close(model.prepare()(a, b), ref, **tol)

        standalone, _ = _compile_standalone(plan, model, device)
        torch.testing.assert_close(standalone(a, b), ref, **tol)

        exported = prepare_for_export(model, (a, b))
        torch.testing.assert_close(exported(a, b), ref, **tol)

        ep = export_program(model, (a, b), dynamic_batch=True)
        torch.testing.assert_close(ep.module()(a, b), ref, **tol)
        a5, b5 = torch.randn(5, 4, 6, device=device), torch.randn(5, 4, 1, device=device)
        torch.testing.assert_close(ep.module()(a5, b5), model(a=a5, b=b5)["output"], **tol)

        compiled = torch.compile(exported, fullgraph=True)
        torch.testing.assert_close(compiled(a, b), ref, **tol)

    # Forward-mode AD (fwAD)
    ta, tb = torch.randn_like(a), torch.randn_like(b)
    with forward_ad.dual_level():
        da = forward_ad.make_dual(a, ta)
        db = forward_ad.make_dual(b, tb)
        d_sub = model["sub"](da, db)
        d_div = model["div"](d_sub, torch.nn.functional.softplus(db))
        p_div, t_div = forward_ad.unpack_dual(d_div)
        torch.testing.assert_close(p_div, ref, **tol)
        assert t_div is not None and t_div.isfinite().all()

    # Float64 gradcheck
    a64 = torch.randn(2, 3, 4, device=device, dtype=torch.float64, requires_grad=True)
    b64 = (torch.rand(2, 3, 1, device=device, dtype=torch.float64) + 0.5).requires_grad_()
    assert torch.autograd.gradcheck(BroadcastSub(), (a64, b64), eps=1e-6, atol=1e-4)
    assert torch.autograd.gradcheck(BroadcastDiv(eps=1e-5), (a64, b64), eps=1e-6, atol=1e-4)


def test_broadcast_sub_and_div_streaming_and_guards():
    src = """
    h = attention(x, 2, causal=True, name="attn")
    mu = mean(h, 2, keepdim=True)
    s = broadcast_sub(h, mu, name="bsub")
    den = softplus(mu)
    broadcast_div(s, den, eps=1e-5, name="bdiv")
    """
    plan = resolve(src, input_shape=("B", 6, 8), output_shape=("B", 6, 8))
    model = build(plan, device="cpu", initialization_seed=13).eval()
    x = torch.randn(2, 6, 8)
    with torch.no_grad():
        full = model(x=x)["output"]
        cache = InferenceCache(max_seq_len=6)
        chunks = [model(x=x[:, t : t + 1], cache=cache)["output"] for t in range(6)]
        torch.testing.assert_close(torch.cat(chunks, dim=1), full, atol=1e-5, rtol=1e-4)

    # Static non-streaming operand with extent T > 1 on axis 1 MUST be rejected
    src_bad = """
    h = attention(x, 2, causal=True, name="attn")
    c = stack(cond, cond, axis=1)
    broadcast_div(h, softplus(c), eps=1e-5)
    """
    plan_bad = resolve(
        src_bad,
        input_shape={"x": ("B", 2, 8), "cond": ("B", 8)},
        output_shape=("B", 2, 8),
    )
    model_bad = build(plan_bad, device="cpu").eval()
    cond = torch.randn(2, 8)
    with torch.no_grad(), pytest.raises(HNDLError, match="E_UNSUPPORTED"):
        model_bad(x=x[:, :1], cond=cond, cache=InferenceCache(max_seq_len=2))


# ---------------------------------------------------------------------------
# 4. CUDA reduced precision (float16 / bfloat16) across all 4 ops
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision qualified on CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_wave2b_ops_reduced_precision_cuda(dtype):
    src = """
    x_i = reshape(x, 4, 1, 8)
    x_j = reshape(x, 1, 4, 8)
    dx = broadcast_sub(x_i, x_j)
    r = repeat(x_i, 4, dim=2)
    c = einsum(r, dx, "bikc,bjkc->bijc")
    den = softplus(mean(c, 3, keepdim=True))
    broadcast_div(c, den, eps=1e-3)
    """
    plan = resolve(src, input_shape=("B", 4, 8), output_shape=("B", 4, 4, 8), dtype=dtype)
    model = build(plan, device="cuda:0")
    x = torch.randn(2, 4, 8, device="cuda:0", dtype=DTYPES[dtype], requires_grad=True)
    out = model(x=x)["output"]
    assert out.dtype == DTYPES[dtype]
    assert out.isfinite().all()
    out.float().square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()
