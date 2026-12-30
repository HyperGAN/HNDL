"""Numerics, inference and error codes for the ``rope`` operator."""

import pytest
import torch

from hndl import HNDLError, Registry, resolve
from hndl.operators.rope import _reference as rope_ref
from hndl.testing import check_operator
from hndl.torch import DTYPES, build

REGISTRY = Registry.builtins()


def test_passes_standard_operator_checks():
    check_operator(REGISTRY, "rope")


def test_position_zero_is_unrotated(device):
    plan = resolve("rope(heads=2)", input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    model = build(plan, device=device)
    x = torch.randn(2, 8, 16, device=device)
    out = model(x=x)["output"]
    # At t=0, angles are 0 so sin(0)=0 and cos(0)=1
    torch.testing.assert_close(out[:, 0], x[:, 0])


@pytest.mark.parametrize("heads", [1, 2, 4])
@pytest.mark.parametrize("theta", [10000.0, 500000.0])
def test_matches_handwritten_rotary_embeddings(device, heads, theta):
    plan = resolve(f"rope(heads={heads}, theta={theta})", input_shape=("B", 6, 24), output_shape=("B", 6, 24))
    model = build(plan, device=device)
    x = torch.randn(3, 6, 24, device=device)
    actual = model(x=x)["output"]

    # Manual computation
    b, t, d = x.shape
    dh = d // heads
    calc_dtype = torch.float32
    exponent = torch.arange(0, dh, 2, device=device, dtype=calc_dtype) / dh
    inv_freq = theta ** (-exponent)
    angles = torch.arange(t, device=device, dtype=calc_dtype)[:, None] * inv_freq[None, :]
    dup = torch.cat((angles, angles), dim=-1)
    cos = dup.cos().to(x.dtype)[None, :, None, :]
    sin = dup.sin().to(x.dtype)[None, :, None, :]
    xh = x.view(b, t, heads, dh)
    half = dh // 2
    rot = torch.cat((-xh[..., half:], xh[..., :half]), dim=-1)
    expected = (xh * cos + rot * sin).view(b, t, d)
    torch.testing.assert_close(actual, expected)


def test_length_and_width_flow_bidirectionally():
    forward = resolve("rope(2)\nlinear(10)", input_shape=("B", 12, 16), output_shape=("B", 12, 10))
    assert forward.nodes[0].output_shapes["out"] == ("B", 12, 16)
    assert forward.nodes[1].args["in_features"] == 16

    backward = resolve("linear()\nrope(4)", input_shape=("B", 10, 8), output_shape=("B", 10, 32))
    assert backward.nodes[0].args["out_features"] == 32


def test_odd_head_dimension_reports_e_constraint():
    with pytest.raises(HNDLError, match="E_CONSTRAINT.*even"):
        resolve("rope(heads=3)", input_shape=("B", 8, 9), output_shape=("B", 8, 9))


def test_heads_not_dividing_d_reports_e_constraint():
    with pytest.raises(HNDLError, match="E_CONSTRAINT.*divide"):
        resolve("rope(heads=5)", input_shape=("B", 8, 16), output_shape=("B", 8, 16))


def test_rejects_invalid_ranks():
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("rope()", input_shape=("B", 16), output_shape=("B", 16))
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve("rope()", input_shape=("B", 2, 4, 8, 8), output_shape=("B", 2, 4, 8, 8))


def test_rank_4_tensor_support(device):
    plan = resolve("rope(heads=4)", input_shape=("B", 4, 8, 8), output_shape=("B", 4, 8, 8))
    model = build(plan, device=device)
    module = model[plan.nodes[0].id]
    x = torch.randn(2, 4, 8, 8, device=device, requires_grad=True)
    res = model(x=x)
    out = res["output"]
    assert out.shape == (2, 4, 8, 8)
    assert out.isfinite().all()

    ref = rope_ref(module)
    out_ref = ref(x)
    torch.testing.assert_close(out, out_ref)

    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_gradcheck_double(device):
    plan = resolve("rope(heads=2)", input_shape=("B", 4, 8), output_shape=("B", 4, 8))
    model = build(plan, device=device)
    module = model[plan.nodes[0].id]
    x = torch.randn(2, 4, 8, dtype=torch.float64, device=device, requires_grad=True)
    assert torch.autograd.gradcheck(module, (x,), eps=1e-6, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision is qualified on CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_reduced_precision_on_cuda(dtype):
    plan = resolve("rope(heads=2)", input_shape=("B", 8, 16), output_shape=("B", 8, 16), dtype=dtype)
    model = build(plan, device="cuda:0")
    torch_dtype = DTYPES[dtype]
    x = torch.randn(2, 8, 16, device="cuda:0", dtype=torch_dtype)
    out = model(x=x)["output"]
    assert out.dtype == torch_dtype
    assert out.isfinite().all()


# ---------------------------------------------------------------------------
# N-D Axial, Dynamic Coords, RoPE-ViT Mixed, and ComRoPE Lie-Group Extensions
# ---------------------------------------------------------------------------


def _compile_standalone(plan, model, device):
    ns = {}
    exec(plan.to_python_source(), ns)
    gen = ns["Model"]().to(device=device).eval()
    gen.load_state_dict(model.state_dict())
    return gen


def test_legacy_plans_omit_new_since_args():
    """Existing 1D and 2D axial rope plans keep byte-identical args (omit post-0.20.0 defaults)."""
    p1 = resolve("rope(heads=4)", input_shape=("B", 8, 32), output_shape=("B", 8, 32))
    assert set(p1.nodes[0].args) == {"heads", "theta"}
    p2 = resolve("rope(heads=4, spatial_shape=(2, 4))", input_shape=("B", 8, 32), output_shape=("B", 8, 32))
    assert set(p2.nodes[0].args) == {"heads", "theta", "spatial_shape"}
    for key in ("grid_shape", "mode", "block_size"):
        assert key not in p1.to_json()
        assert key not in p2.to_json()


def test_grid_shape_2d_matches_spatial_shape_and_3d_axial_mrope(device):
    # 2D grid_shape matches spatial_shape bit-for-bit
    p_sp = resolve("rope(2, spatial_shape=(2, 4))", input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    p_gr = resolve("rope(2, grid_shape=(2, 4))", input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    x = torch.randn(2, 8, 16, device=device)
    torch.testing.assert_close(build(p_gr, device=device)(x), build(p_sp, device=device)(x))

    # 3D (F=2, H=2, W=3) -> T=12, head_dim=12 (divisible by 6 -> 4 dims / 2 pairs per axis)
    p_3d = resolve("rope(2, grid_shape=(2, 2, 3))", input_shape=("B", 12, 24), output_shape=("B", 12, 24))
    m_3d = build(p_3d, device=device)
    x3 = torch.randn(2, 12, 24, device=device)
    out_3d = m_3d(x3)
    torch.testing.assert_close(out_3d, rope_ref(m_3d[p_3d.nodes[0].id])(x3))

    # Dynamic int64 coords equal to the same 3D grid match static grid_shape identically
    p_dyn = resolve(
        "rope(x, 2, coords=coords)",
        input_shape={"x": ("B", 12, 24), "coords": ("B", 12, 3)},
        input_dtype={"x": "float32", "coords": "int64"},
        output_shape=("B", 12, 24),
    )
    m_dyn = build(p_dyn, device=device)
    axes = [torch.arange(g, device=device, dtype=torch.int64) for g in (2, 2, 3)]
    grid = torch.stack([t.reshape(-1) for t in torch.meshgrid(*axes, indexing="ij")], dim=-1)
    coords = grid.unsqueeze(0).expand(2, -1, -1).contiguous()
    torch.testing.assert_close(m_dyn(x=x3, coords=coords)["output"], out_3d)


def test_dynamic_coords_float_and_rank4_and_implicit_x(device):
    # Continuous float32 coords on rank-4 [B, H, T, D_h], plus gradient wrt coords
    plan = resolve(
        "rope(x, 2, coords=coords, mode='mixed', name='r')",
        input_shape={"x": ("B", 2, 6, 12), "coords": ("B", 6, 3)},
        output_shape=("B", 2, 6, 12),
    )
    model = build(plan, device=device, initialization_seed=7)
    x = torch.randn(2, 2, 6, 12, device=device, requires_grad=True)
    coords = torch.randn(2, 6, 3, device=device, requires_grad=True)
    out = model(x=x, coords=coords)["output"]
    ref = rope_ref(model["r"])(x, coords)
    torch.testing.assert_close(out, ref)
    out.square().sum().backward()
    assert x.grad is not None and x.grad.isfinite().all()
    assert coords.grad is not None and coords.grad.isfinite().all() and coords.grad.abs().sum() > 0

    # Implicit x from current with explicit coords= keyword
    plan_imp = resolve(
        "linear(x, 12)\nrope(2, coords=coords, mode='commuting_ld')",
        input_shape={"x": ("B", 6, 8), "coords": ("B", 6, 3)},
        output_shape=("B", 6, 12),
    )
    m_imp = build(plan_imp, device=device, initialization_seed=9)
    out_imp = m_imp(x=torch.randn(2, 6, 8, device=device), coords=coords.detach())["output"]
    assert out_imp.shape == (2, 6, 12) and out_imp.isfinite().all()


@pytest.mark.parametrize("mode", ["commuting_ap", "commuting_ld"])
@pytest.mark.parametrize("block_size", [2, 4])
def test_comrope_lie_group_orthogonality_and_relative_offset_invariance(device, mode, block_size):
    """Verify R(x)^T R(x) == I, [A_i, A_k] == 0, and R(x)^T R(y) == R(y - x) to machine precision."""
    heads, head_dim, coord_dim = 2, 12, 3  # m = 6 (b=2) or m = 3 (b=4), both >= coord_dim=3
    plan = resolve(
        f"rope(x, {heads}, coords=coords, mode='{mode}', block_size={block_size}, name='r')",
        input_shape={"x": ("B", 5, heads * head_dim), "coords": ("B", 5, coord_dim)},
        output_shape=("B", 5, heads * head_dim),
    )
    model = build(plan, device=device, initialization_seed=17).double()
    layer = model["r"]

    torch.manual_seed(23)
    cx = torch.randn(2, 5, coord_dim, device=device, dtype=torch.float64)
    cy = torch.randn(2, 5, coord_dim, device=device, dtype=torch.float64)

    rx = layer._commuting_matrices(cx)  # [B, H, T, m, b, b]
    ry = layer._commuting_matrices(cy)
    r_diff = layer._commuting_matrices(cy - cx)
    eye = torch.eye(block_size, device=device, dtype=torch.float64)

    # 1. Exact orthogonality: R(x)^T R(x) == I
    orth = rx.transpose(-1, -2) @ rx
    torch.testing.assert_close(orth, eye.expand_as(orth), atol=1e-12, rtol=1e-12)

    # 2. Exact relative-offset invariance: R(x)^T R(y) == R(y - x)
    rel = rx.transpose(-1, -2) @ ry
    torch.testing.assert_close(rel, r_diff, atol=1e-12, rtol=1e-12)

    # 3. End-to-end attention dot-product invariance: (R(x)q)^T (R(y)k) == q^T R(y - x) k
    q = torch.randn(2, 5, heads * head_dim, device=device, dtype=torch.float64)
    k = torch.randn(2, 5, heads * head_dim, device=device, dtype=torch.float64)
    rq = layer(q, cx).view(2, 5, heads, head_dim)
    rk = layer(k, cy).view(2, 5, heads, head_dim)
    lhs = (rq * rk).sum(dim=-1)
    k_rel = layer(k, cy - cx).view(2, 5, heads, head_dim)
    rhs = (q.view(2, 5, heads, head_dim) * k_rel).sum(dim=-1)
    torch.testing.assert_close(lhs, rhs, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize(
    "mode,block_size",
    [("mixed", 2), ("commuting_ap", 2), ("commuting_ap", 4), ("commuting_ld", 2), ("commuting_ld", 4)],
)
def test_learnable_rope_modes_gradcheck_profile_matching_and_export(device, mode, block_size):
    from hndl.deployment import export_program
    from hndl.export import prepare_for_export
    from hndl.matching import _is_stateful_node
    from hndl.torch import parameter_roles
    from torch.autograd import forward_ad

    heads, head_dim = 2, 12
    # Test both static grid_shape and dynamic coords
    p_static = resolve(
        f"rope({heads}, grid_shape=(2, 3), mode='{mode}', block_size={block_size}, name='r')",
        input_shape=("B", 6, heads * head_dim),
        output_shape=("B", 6, heads * head_dim),
    )
    assert _is_stateful_node(p_static.nodes[0])
    m_static = build(p_static, device=device, initialization_seed=31).eval()
    prof = p_static.profile(batch_size=2)
    actual_params = sum(p.numel() for p in m_static.parameters())
    assert prof.total_parameters == actual_params and actual_params > 0
    roles = parameter_roles(m_static["r"])
    assert roles and all(r == "operator_state" for r in roles.values())

    x = torch.randn(2, 6, heads * head_dim, device=device)
    with torch.no_grad():
        ref = m_static(x=x)["output"]
        torch.testing.assert_close(m_static.prepare()(x), ref, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(_compile_standalone(p_static, m_static, device)(x), ref, atol=1e-5, rtol=1e-4)
        exp_mod = prepare_for_export(m_static, x)
        torch.testing.assert_close(exp_mod(x), ref, atol=1e-5, rtol=1e-4)
        ep = export_program(m_static, x, dynamic_batch=True)
        torch.testing.assert_close(ep.module()(x), ref, atol=1e-5, rtol=1e-4)

    # fwAD check
    tx = torch.randn_like(x)
    with forward_ad.dual_level():
        dx = forward_ad.make_dual(x, tx)
        primal, tangent = forward_ad.unpack_dual(m_static["r"](dx))
        torch.testing.assert_close(primal, ref, atol=1e-5, rtol=1e-4)
        assert tangent is not None and tangent.isfinite().all()

    # Dynamic coords gradcheck wrt x, coords, and all learnable parameters
    p_dyn = resolve(
        f"rope(x, {heads}, coords=coords, mode='{mode}', block_size={block_size}, name='r')",
        input_shape={"x": ("B", 4, heads * head_dim), "coords": ("B", 4, 3)},
        output_shape=("B", 4, heads * head_dim),
    )
    m_dyn = build(p_dyn, device=device, initialization_seed=37).double()
    layer = m_dyn["r"]
    x64 = torch.randn(2, 4, heads * head_dim, device=device, dtype=torch.float64, requires_grad=True)
    c64 = torch.randn(2, 4, 3, device=device, dtype=torch.float64, requires_grad=True)
    params = tuple(layer.parameters())
    assert torch.autograd.gradcheck(
        lambda x_in, c_in, *_: layer(x_in, c_in), (x64, c64, *params), eps=1e-6, atol=1e-4
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision is qualified on CUDA")
@pytest.mark.parametrize("mode,block_size", [("mixed", 2), ("commuting_ap", 4), ("commuting_ld", 4)])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_nd_modes_reduced_precision_cuda(mode, block_size, dtype):
    plan = resolve(
        f"rope(x, 2, coords=coords, mode='{mode}', block_size={block_size})",
        input_shape={"x": ("B", 6, 24), "coords": ("B", 6, 3)},
        output_shape=("B", 6, 24),
        dtype=dtype,
    )
    model = build(plan, device="cuda:0", initialization_seed=41)
    dt = DTYPES[dtype]
    x = torch.randn(2, 6, 24, device="cuda:0", dtype=dt, requires_grad=True)
    coords = torch.randn(2, 6, 3, device="cuda:0", dtype=dt)
    out = model(x=x, coords=coords)["output"]
    assert out.dtype == dt and out.isfinite().all()
    out.float().square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()


@pytest.mark.parametrize(
    "source,in_shape,in_dtype,out_shape,code",
    [
        ("rope(2, spatial_shape=(2, 4), grid_shape=(2, 4))", ("B", 8, 16), None, ("B", 8, 16), "E_ARGUMENT"),
        ("rope(x, 2, coords=coords, grid_shape=(2, 4))", {"x": ("B", 8, 16), "coords": ("B", 8, 2)}, None, ("B", 8, 16), "E_ARGUMENT"),
        ("rope(x, 2, coords=coords, spatial_shape=(2, 4))", {"x": ("B", 8, 16), "coords": ("B", 8, 2)}, None, ("B", 8, 16), "E_ARGUMENT"),
        ("rope(2, grid_shape=(2, 2, 3))", ("B", 8, 24), None, ("B", 8, 24), "E_CONSTRAINT"),
        ("rope(2, grid_shape=(2, 2, 2))", ("B", 8, 16), None, ("B", 8, 16), "E_CONSTRAINT"),
        ("rope(x, 2, coords=coords)", {"x": ("B", 8, 24), "coords": ("B", 8, 3)}, {"x": "float32", "coords": "bool"}, ("B", 8, 24), "E_DTYPE"),
        ("rope(2, mode='commuting_ap', block_size=3)", ("B", 8, 12), None, ("B", 8, 12), "E_ARGUMENT"),
        ("rope(2, mode='axial', block_size=4)", ("B", 8, 16), None, ("B", 8, 16), "E_ARGUMENT"),
        ("rope(2, mode='commuting_ld', block_size=4)", ("B", 8, 12), None, ("B", 8, 12), "E_CONSTRAINT"),
        ("rope(x, 2, coords=coords, mode='commuting_ap', block_size=4)", {"x": ("B", 6, 16), "coords": ("B", 6, 3)}, None, ("B", 6, 16), "E_CONSTRAINT"),
        ("rope(2, mode='mixed', rope_scaling='linear', rope_scale=2.0)", ("B", 8, 16), None, ("B", 8, 16), "E_ARGUMENT"),
    ],
)
def test_nd_rope_error_codes(source, in_shape, in_dtype, out_shape, code):
    kwargs = {"input_shape": in_shape, "output_shape": out_shape}
    if in_dtype is not None:
        kwargs["input_dtype"] = in_dtype
    with pytest.raises(HNDLError, match=code):
        resolve(source, **kwargs)


@pytest.mark.parametrize(
    "source,in_shape",
    [
        ("rope(2, grid_shape=(2, 3))", ("B", 6, 16)),
        ("rope(2, mode='mixed')", ("B", 6, 16)),
        ("rope(2, mode='commuting_ap')", ("B", 6, 16)),
        ("rope(2, mode='commuting_ld')", ("B", 6, 16)),
        ("rope(x, 2, coords=coords)", {"x": ("B", 6, 16), "coords": ("B", 6, 2)}),
    ],
)
def test_streaming_guards_nd_and_learnable_rope(source, in_shape):
    from hndl.torch import InferenceCache

    plan = resolve(source, input_shape=in_shape, output_shape=("B", 6, 16))
    model = build(plan, device="cpu", initialization_seed=5).eval()
    if isinstance(in_shape, dict):
        inp = {"x": torch.randn(2, 2, 16), "coords": torch.randn(2, 2, 2)}
        with torch.no_grad(), pytest.raises(HNDLError, match="E_UNSUPPORTED"):
            model(**inp, cache=InferenceCache(max_seq_len=8))
    else:
        with torch.no_grad(), pytest.raises(HNDLError, match="E_UNSUPPORTED"):
            model(torch.randn(2, 2, 16), cache=InferenceCache(max_seq_len=8))
