"""Tests for the differentiable STE ``quantize`` operator (BSQ, LFQ, FSQ, VQ / RVQ)."""

import math

import pytest
import torch
from torch.autograd import forward_ad

from hndl import HNDLError, ResolvedPlan, align_plans, ops, parameter_roles, prepare_for_export, resolve, resolve_callable
from hndl.operators.quantize import Quantize, _reference
from hndl.torch import InferenceCache, build

from .conftest import DEVICES


def _tol(device):
    return {"atol": 1e-5, "rtol": 1e-4} if device == "cuda:0" else {"atol": 1e-6, "rtol": 1e-5}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(2, 8), (2, 6, 8), (2, 3, 4, 8), (2, 2, 2, 3, 8)])
def test_quantize_bsq_values_indices_and_ste_gradients(device, shape):
    tol = _tol(device)
    torch.manual_seed(11)
    d = shape[-1]
    mod = Quantize(mode="bsq", eps=1e-6, return_indices=True, D=d).to(device)
    assert sum(p.numel() for p in mod.parameters()) == 0

    x = torch.randn(shape, device=device, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()

    out, idx = mod(x)
    assert out.shape == shape
    assert idx.shape == shape and idx.dtype == torch.int64
    assert set(idx.unique().tolist()) <= {0, 1}

    # Unit hypersphere & exact sign >= 0 mapping
    inv_sqrt_d = 1.0 / math.sqrt(d)
    expected_q = torch.where(x.detach() >= 0, inv_sqrt_d, -inv_sqrt_d)
    torch.testing.assert_close(out.detach(), expected_q, **tol)
    torch.testing.assert_close(out.detach().norm(dim=-1), torch.ones(shape[:-1], device=device), **tol)
    assert torch.equal(idx, (x.detach() >= 0).to(torch.int64))

    # STE gradient matches exact L2-normalization Jacobian du/dx
    w = torch.randn_like(out)
    (out * w).sum().backward()
    u_ref = x_ref / (torch.linalg.vector_norm(x_ref, ord=2, dim=-1, keepdim=True) + 1e-6)
    (u_ref * w).sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad, **tol)

    # Zero input stays finite in both forward and backward
    xz = torch.zeros(shape, device=device, requires_grad=True)
    oz, iz = mod(xz)
    assert oz.isfinite().all()
    assert (iz == 1).all()
    torch.testing.assert_close(oz.detach(), torch.full(shape, inv_sqrt_d, device=device), **tol)
    oz.sum().backward()
    assert xz.grad.isfinite().all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", [(2, 8), (2, 5, 8), (2, 2, 3, 8), (2, 2, 2, 2, 8)])
def test_quantize_lfq_values_indices_and_ste_identity_grad(device, shape):
    tol = _tol(device)
    torch.manual_seed(17)
    mod = Quantize(mode="lfq", return_indices=True, D=shape[-1]).to(device)
    assert sum(p.numel() for p in mod.parameters()) == 0

    x = torch.randn(shape, device=device, requires_grad=True)
    out, idx = mod(x)
    assert out.shape == shape
    assert idx.shape == shape and idx.dtype == torch.int64
    expected_q = torch.where(x.detach() >= 0, 1.0, -1.0)
    torch.testing.assert_close(out.detach(), expected_q, **tol)
    assert torch.equal(idx, (x.detach() >= 0).to(torch.int64))

    w = torch.randn_like(out)
    (out * w).sum().backward()
    torch.testing.assert_close(x.grad, w, **tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("levels", [(5, 5, 5), (2, 3, 4, 5), (8, 6)])
def test_quantize_fsq_odd_and_even_levels_ste_and_indices(device, levels):
    tol = _tol(device)
    torch.manual_seed(23)
    d = len(levels)
    mod = Quantize(mode="fsq", levels=levels, return_indices=True, D=d).to(device)
    assert sum(p.numel() for p in mod.parameters()) == 0

    x = torch.randn(3, 12, d, device=device) * 2.0
    x.requires_grad_()
    x_ref = x.detach().clone().requires_grad_()

    out, idx = mod(x)
    assert out.shape == x.shape
    assert idx.shape == x.shape and idx.dtype == torch.int64
    assert (out.detach() >= -1.0 - 1e-6).all() and (out.detach() <= 1.0 + 1e-6).all()

    levels_t = torch.tensor(levels, device=device, dtype=torch.int64)
    assert (idx >= 0).all() and (idx < levels_t).all()

    # Exact reconstruction from integer bins
    half = (levels_t.float() - 1.0) * 0.5
    reconstructed = (idx.float() - half) / half
    torch.testing.assert_close(out.detach(), reconstructed, **tol)

    # Exact STE gradient matches d(tanh(x))/dx
    w = torch.randn_like(out)
    (out * w).sum().backward()
    (torch.tanh(x_ref) * w).sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad, **tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("stages", [1, 3])
def test_quantize_vq_and_rvq_nearest_codebooks_indices_and_ste(device, stages):
    tol = _tol(device)
    torch.manual_seed(31)
    num_codes, d = 16, 8
    mod = Quantize(mode="vq", num_codes=num_codes, stages=stages, return_indices=True, D=d).to(device)
    assert mod.codebooks.shape == (stages, num_codes, d)

    x = torch.randn(2, 6, d, device=device, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    ref = _reference(mod)

    out, idx = mod(x)
    ref_out, ref_idx = ref(x_ref)
    expected_idx_shape = (2, 6) if stages == 1 else (2, 6, stages)
    assert idx.shape == expected_idx_shape and idx.dtype == torch.int64
    assert torch.equal(idx, ref_idx)
    torch.testing.assert_close(out, ref_out, **tol)

    # Manual multi-stage codebook sum reconstruction
    reconstructed = torch.zeros_like(out)
    for s in range(stages):
        stage_ids = idx if stages == 1 else idx[..., s]
        reconstructed = reconstructed + mod.codebooks[s][stage_ids]
    torch.testing.assert_close(out.detach(), reconstructed.detach(), **tol)

    # Multi-stage residual error decreases (or never increases) vs single stage
    if stages > 1:
        stage0_err = (x.detach() - mod.codebooks[0][idx[..., 0]]).square().mean()
        full_err = (x.detach() - out.detach()).square().mean()
        assert full_err <= stage0_err + 1e-6

    # STE identity gradient to x
    w = torch.randn_like(out)
    (out * w).sum().backward()
    torch.testing.assert_close(x.grad, w, **tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode,kwargs", [
    ("bsq", {}),
    ("lfq", {}),
    ("fsq", {"levels": (2, 3, 4, 5)}),
    ("vq", {"num_codes": 16, "stages": 2}),
])
def test_quantize_fwad_reduced_precision_and_empty_batch(device, mode, kwargs):
    torch.manual_seed(41)
    mod = Quantize(mode=mode, D=4, **kwargs).to(device)
    x = torch.randn(2, 5, 4, device=device)
    dx = torch.randn_like(x)

    # fwAD tangent agrees with reverse-mode VJP dot product
    with forward_ad.dual_level():
        dual_y = mod(forward_ad.make_dual(x, dx))
        y_primal, y_tan = forward_ad.unpack_dual(dual_y)
    assert y_primal.isfinite().all() and y_tan.isfinite().all()
    w = torch.randn_like(y_primal)
    xr = x.clone().requires_grad_()
    (mod(xr) * w).sum().backward()
    torch.testing.assert_close((y_tan * w).sum(), (xr.grad * dx).sum(), atol=1e-5, rtol=1e-4)

    # Empty batch
    empty = torch.empty(0, 5, 4, device=device, requires_grad=True)
    out_empty = mod(empty)
    assert out_empty.shape == (0, 5, 4)

    # Reduced precision dtypes
    dtypes = (torch.bfloat16, torch.float16) if device == "cuda:0" else (torch.bfloat16,)
    for dtype in dtypes:
        m_dt = Quantize(mode=mode, D=4, return_indices=True, **kwargs).to(device=device, dtype=dtype)
        xd = torch.randn(2, 5, 4, device=device, dtype=dtype, requires_grad=True)
        od, idx_d = m_dt(xd)
        assert od.dtype == dtype and idx_d.dtype == torch.int64
        assert od.isfinite().all()
        od.float().square().mean().backward()
        assert xd.grad.isfinite().all()


def test_quantize_param_roles_profiling_matching_and_shape_inference():
    # Param roles + profiler
    plan_vq = resolve('quantize("vq", num_codes=32, stages=3, name="rvq")',
                      input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    model_vq = build(plan_vq, device="cpu", initialization_seed=5)
    roles = parameter_roles(model_vq)
    assert roles["nodes.n_rvq.codebooks"] == "embedding"
    assert {name: role for name, _, role in model_vq.named_parameter_roles()} == {
        "nodes.n_rvq.codebooks": "embedding"
    }
    prof_vq = plan_vq.profile(batch_size=2)
    assert prof_vq.total_parameters == 3 * 32 * 16
    assert prof_vq.active_parameters == 3 * 32 * 16
    assert prof_vq.total_parameters == sum(p.numel() for p in model_vq.parameters())
    assert prof_vq.forward_flops > 0
    assert prof_vq.kv_cache_bytes == 0

    for mode, extra in (("bsq", ""), ("lfq", ""), ("fsq", ", levels=(3, 5, 3, 5)")):
        d = 4 if mode == "fsq" else 16
        plan = resolve(f'quantize("{mode}"{extra})', input_shape=("B", 8, d), output_shape=("B", 8, d))
        prof = plan.profile(batch_size=2)
        assert prof.total_parameters == 0
        assert prof.forward_flops > 0

    # Bidirectional FSQ width inference
    plan_fsq = resolve('linear()\nquantize("fsq", levels=(3, 5, 3, 5))',
                       input_shape=("B", 6, 12), output_shape=("B", 6, 4))
    assert plan_fsq.nodes[0].args["out_features"] == 4

    # Bidirectional VQ return_indices shape inference (stages=1 and stages=3)
    plan_s1 = resolve(
        'out, ids = quantize("vq", num_codes=16, stages=1, return_indices=True)\n',
        input_shape=("B", 6, 8),
        output_shape={"out": ("B", 6, 8), "ids": ("B", 6)},
    )
    assert plan_s1.outputs["ids"]["shape"] == ("B", 6)
    assert build(plan_s1, device="cpu")(torch.randn(2, 6, 8))["ids"].dtype == torch.int64

    plan_s3 = resolve(
        'out, ids = quantize("vq", num_codes=16, stages=3, return_indices=True)\n',
        input_shape=("B", 8),
        output_shape={"out": ("B", 8), "ids": ("B", 3)},
    )
    assert plan_s3.outputs["ids"]["shape"] == ("B", 3)

    # Mode-aware IR weight alignment
    p_bsq = resolve('linear(8, name="l")\nquantize("bsq", name="q")',
                    input_shape=("B", 4, 8), output_shape=("B", 4, 8))
    p_lfq = resolve('linear(8, name="l")\nquantize("lfq", name="q")',
                    input_shape=("B", 4, 8), output_shape=("B", 4, 8))
    align_stateless = align_plans(p_bsq, p_lfq)
    # Only linear is stateful; stateless quantize nodes do not block alignment.
    assert [m.target_node for m in align_stateless.matches] == ["l"]
    assert align_stateless.unmatched_target == ()

    p_vq_a = resolve('quantize("vq", num_codes=16, stages=2, name="q")',
                     input_shape=("B", 4, 8), output_shape=("B", 4, 8))
    p_vq_same = resolve('quantize("vq", num_codes=16, stages=2, name="q")',
                        input_shape=("B", 6, 8), output_shape=("B", 6, 8))
    p_vq_diff = resolve('quantize("vq", num_codes=32, stages=2, name="q")',
                        input_shape=("B", 4, 8), output_shape=("B", 4, 8))
    assert [m.target_node for m in align_plans(p_vq_a, p_vq_same).matches] == ["q"]
    assert align_plans(p_vq_a, p_vq_diff).matches == ()


def test_quantize_validation_errors():
    with pytest.raises(HNDLError) as exc:
        resolve('quantize("fsq")', input_shape=("B", 4, 4), output_shape=("B", 4, 4))
    assert exc.value.code == "E_ARGUMENT"

    with pytest.raises(HNDLError) as exc:
        resolve('quantize("bsq", levels=(3, 3, 3, 3))', input_shape=("B", 4, 4), output_shape=("B", 4, 4))
    assert exc.value.code == "E_ARGUMENT"

    with pytest.raises(HNDLError) as exc:
        resolve('quantize("lfq", num_codes=16)', input_shape=("B", 4, 4), output_shape=("B", 4, 4))
    assert exc.value.code == "E_ARGUMENT"

    with pytest.raises(HNDLError) as exc:
        resolve('quantize("bsq", stages=2)', input_shape=("B", 4, 4), output_shape=("B", 4, 4))
    assert exc.value.code == "E_ARGUMENT"

    with pytest.raises(HNDLError) as exc:
        resolve('quantize("fsq", levels=(3, 5))', input_shape=("B", 4, 4), output_shape=("B", 4, 4))
    assert exc.value.code == "E_CONSTRAINT"

    # Rank-2 VQ stages=1 return_indices=True would produce unsupported rank-1 indices [B]
    with pytest.raises(HNDLError) as exc:
        resolve(
            'q, idx = quantize("vq", num_codes=16, stages=1, return_indices=True)\nidentity(q)',
            input_shape=("B", 8),
            output_shape=("B", 8),
        )
    assert exc.value.code == "E_CONSTRAINT"


@pytest.mark.parametrize("device", DEVICES)
def test_quantize_streaming_prepared_export_compile_and_codegen(device):
    tol = _tol(device)
    # Tokenwise streaming parity with causal attention + quantize(vq, stages=1, return_indices=True)
    src = """
    h = attention(2, causal=True, name="attn")
    q, idx = quantize(h, "vq", num_codes=16, stages=1, return_indices=True, name="vq")
    add(q, embedding(idx, 16, name="emb"))
    """
    plan = resolve(src, input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    # Native Python API round-trip check
    native = resolve_callable(
        lambda x: (
            lambda q_idx: ops.add(q_idx[0], ops.embedding(q_idx[1], 16, name="emb"))
        )(ops.quantize(ops.attention(x, 2, causal=True, name="attn"), "vq", num_codes=16, stages=1, return_indices=True, name="vq")),
        input_shape=("B", 8, 16),
        output_shape=("B", 8, 16),
    )
    assert native.semantic_digest == plan.semantic_digest
    assert ResolvedPlan.from_json(plan.to_json()).semantic_digest == plan.semantic_digest

    model = build(plan, device=device, initialization_seed=9).eval()
    x = torch.randn(2, 8, 16, device=device)

    with torch.no_grad():
        full = model(x)
        prepared = model.prepare()
        exported = prepare_for_export(model, example_inputs=x)
        compiled = torch.compile(exported, fullgraph=True)

        torch.testing.assert_close(prepared(x), full, **tol)
        torch.testing.assert_close(exported(x), full, **tol)
        torch.testing.assert_close(compiled(x), full, **tol)

        ns = {}
        exec(plan.to_python_source(), ns)
        standalone = ns["Model"]().to(device).eval()
        standalone.load_state_dict(model.state_dict())
        torch.testing.assert_close(standalone(x), full, **tol)

        # Incremental InferenceCache streaming parity
        for runner in (model, prepared):
            cache = InferenceCache(max_seq_len=12)
            chunks = [x[:, :4], x[:, 4:6], x[:, 6:7], x[:, 7:8]]
            streamed = torch.cat([runner(c, cache=cache) for c in chunks], dim=1)
            torch.testing.assert_close(streamed, full, atol=2e-4, rtol=2e-4)
