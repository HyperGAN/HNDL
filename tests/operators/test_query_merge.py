"""Numerics, AttnRes invariants, fwAD, compile, matching, streaming, and errors for ``query_merge``."""

import pytest
import torch
import torch.autograd.forward_ad as fwAD
from torch.nn import functional as F

import hndl
from hndl import HNDLError, align_plans, resolve
from hndl.operators.query_merge import QueryMerge
from hndl.torch import DTYPES, InferenceCache, build, load_matched_state_dict, network, parameter_counts


def test_query_merge_zero_init_produces_exact_uniform_average(device):
    plan = resolve("query_merge(a, b, c)",
                   input_shape={"a": ("B", 6, 16), "b": ("B", 6, 16), "c": ("B", 6, 16)},
                   output_shape=("B", 6, 16))
    model = build(plan, device=device)
    torch.testing.assert_close(model["n0"].query, torch.zeros(16, device=device))
    a = torch.randn(2, 6, 16, device=device)
    b = torch.randn(2, 6, 16, device=device) * 3.0
    c = torch.randn(2, 6, 16, device=device) * 0.2
    out = model(a=a, b=b, c=c)["output"]
    torch.testing.assert_close(out, (a + b + c) / 3.0, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("norm", ["rms_norm", "none"])
@pytest.mark.parametrize("shape", [(2, 12), (2, 6, 12), (2, 3, 4, 12)])
def test_query_merge_content_dependent_parity_and_gradients(device, norm, shape):
    mod = QueryMerge(input_count=3, norm=norm, eps=1e-6, temperature=0.8,
                     input_shapes={"x0": ("B", *shape[1:])}).to(device)
    with torch.no_grad():
        mod.query.normal_(std=0.7)
    xs = [torch.randn(*shape, device=device, requires_grad=True) for _ in range(3)]
    mirrors = [t.detach().clone().requires_grad_() for t in xs]
    q_ref = mod.query.detach().clone().requires_grad_()

    actual = mod(*xs)
    stacked = torch.stack(mirrors, dim=-2)
    keys = F.rms_norm(stacked, (shape[-1],), None, 1e-6) if norm == "rms_norm" else stacked
    scores = torch.einsum("...kd,d->...k", keys, q_ref) / 0.8
    weights = F.softmax(scores, dim=-1)
    expected = torch.einsum("...k,...kd->...d", weights, stacked)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    grad_out = torch.randn_like(actual)
    actual.backward(grad_out)
    expected.backward(grad_out)
    torch.testing.assert_close(mod.query.grad, q_ref.grad, atol=1e-5, rtol=1e-5)
    for t, m in zip(xs, mirrors):
        torch.testing.assert_close(t.grad, m.grad, atol=1e-5, rtol=1e-5)


def test_query_merge_gradcheck_fwad_and_compile(device):
    mod64 = QueryMerge(input_count=2, norm="rms_norm", eps=1e-6, temperature=1.0,
                       input_shapes={"x0": ("B", 4, 6)}).double()
    with torch.no_grad():
        mod64.query.normal_(std=0.5)
    a64 = torch.randn(2, 4, 6, dtype=torch.float64, requires_grad=True)
    b64 = torch.randn(2, 4, 6, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(mod64, (a64, b64), eps=1e-6, atol=1e-4, rtol=1e-3)

    mod = QueryMerge(input_count=2, norm="rms_norm", eps=1e-6, temperature=1.0,
                     input_shapes={"x0": ("B", 4, 8)}).to(device)
    with torch.no_grad():
        mod.query.normal_(std=0.5)
    a = torch.randn(2, 4, 8, device=device)
    b = torch.randn(2, 4, 8, device=device)
    ta, tb = torch.randn_like(a), torch.randn_like(b)
    with fwAD.dual_level():
        dual_y = mod(fwAD.make_dual(a, ta), fwAD.make_dual(b, tb))
        y, dy = fwAD.unpack_dual(dual_y)
    eps_fd = 1e-4
    fd = (mod(a + eps_fd * ta, b + eps_fd * tb) - mod(a - eps_fd * ta, b - eps_fd * tb)) / (2 * eps_fd)
    torch.testing.assert_close(dy, fd, atol=2e-3, rtol=2e-3)

    compiled = torch.compile(mod, fullgraph=True)
    torch.testing.assert_close(compiled(a, b), y, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision is qualified on CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_query_merge_reduced_precision_on_cuda(dtype):
    plan = resolve("b0 = linear(16)\nb1 = linear(x, 16)\nquery_merge(b0, b1)",
                   input_shape=("B", 6, 12), output_shape=("B", 6, 16), dtype=dtype)
    model = build(plan, device="cuda:0")
    td = DTYPES[dtype]
    with torch.no_grad():
        model["n2"].query.normal_(std=0.5)
    x = torch.randn(2, 6, 12, device="cuda:0", dtype=td)
    out = model(x=x)["output"]
    assert out.dtype == td and out.isfinite().all()


def test_query_merge_param_roles_profile_matching_and_codegen():
    src2 = "b0 = linear(name='p0')\nb1 = linear(x, name='p1')\nquery_merge(b0, b1, name='qm')"
    src3 = "b0 = linear(name='p0')\nb1 = linear(x, name='p1')\nb2 = linear(x, name='p2')\nquery_merge(b0, b1, b2, name='qm')"
    p2 = resolve(src2, input_shape=("B", 6, 8), output_shape=("B", 6, 16))
    p3 = resolve(src3, input_shape=("B", 6, 8), output_shape=("B", 6, 16))
    assert p2.nodes[0].args["out_features"] == 16
    assert parameter_counts(p2)["qm"] == 16
    prof = p2.profile()
    assert prof["qm"].total_parameters == 16
    assert prof["qm"].forward_flops == 5 * 6 * 2 * 16 + 4 * 6 * 2 * 16 + 3 * 6 * 2

    m2 = build(p2, device="cpu", initialization_seed=3).eval()
    assert hndl.parameter_roles(m2["qm"]) == {"query": "residual_gate"}
    with torch.no_grad():
        m2["qm"].query.copy_(torch.linspace(-1.0, 1.0, 16))

    # Aligning a 2-branch query_merge to a 3-branch query_merge transfers query[D] cleanly.
    alignment = align_plans(p2, p3)
    assert any(m.source_node == "qm" and m.target_node == "qm" for m in alignment.matches)
    m3 = build(p3, device="cpu")
    load_matched_state_dict(m3, m2.state_dict(), source_plan=p2)
    torch.testing.assert_close(m3["qm"].query, m2["qm"].query)

    # Standalone export parity.
    ns = {}
    exec(p2.to_python_source(), ns)
    gen = ns["Model"]().eval()
    gen.load_state_dict(m2.state_dict())
    x = torch.randn(2, 6, 8)
    with torch.no_grad():
        torch.testing.assert_close(gen(x), m2(x), rtol=1e-5, atol=1e-5)


def test_query_merge_streaming_parity(device):
    src = (
        "a = attention(4, causal=True)\n"
        "f = swiglu(a, 32, bias=False)\n"
        "query_merge(x, a, f, init={'query': normal(std=0.5)})\n"
    )
    model = network(src, input_shape=("B", 8, 16), output_shape=("B", 8, 16), device=device).eval()
    x = torch.randn(2, 8, 16, device=device)
    with torch.no_grad():
        expected = model(x)
        cache = InferenceCache(max_seq_len=8)
        streamed = torch.cat([model(p, cache=cache) for p in x.split((3, 1, 4), dim=1)], dim=1)
        torch.testing.assert_close(streamed, expected, rtol=1e-4, atol=1e-4)


def test_query_merge_validation_errors():
    with pytest.raises(HNDLError, match="E_BINDING"):
        resolve("query_merge(x)", input_shape=("B", 8), output_shape=("B", 8))
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("query_merge(a, b)",
                input_shape={"a": ("B", 4, 8), "b": ("B", 4, 6)}, output_shape=("B", 4, 8))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("query_merge(a, b, norm='layer_norm')",
                input_shape={"a": ("B", 8), "b": ("B", 8)}, output_shape=("B", 8))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("query_merge(a, b, eps=0.0)",
                input_shape={"a": ("B", 8), "b": ("B", 8)}, output_shape=("B", 8))
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve("query_merge(a, b, temperature=-0.5)",
                input_shape={"a": ("B", 8), "b": ("B", 8)}, output_shape=("B", 8))
