"""Numerics, inference, streaming, export, and error codes for the ``mamba3`` operator."""

import pytest
import torch
from torch.autograd import forward_ad

from hndl import HNDLError, Registry, align_plans, resolve
from hndl.operators.mamba3 import Mamba3, _reference as mamba3_ref
from hndl.testing import available_devices, check_operator
from hndl.torch import DTYPES, InferenceCache, build, parameter_roles

REGISTRY = Registry.builtins()
DEVICES = available_devices()


def test_passes_standard_operator_checks():
    check_operator(REGISTRY, "mamba3")


def test_mamba3_infers_d_model_and_head_dim_bidirectionally():
    forward = resolve(
        "mamba3(d_state=16, expand=2, heads=4, mimo_rank=2)\nlinear(10)",
        input_shape=("B", 8, 32),
        output_shape=("B", 8, 10),
    )
    assert forward.nodes[0].args["d_model"] == 32
    assert forward.nodes[0].args["head_dim"] == 0
    assert forward.nodes[0].output_shapes["out"] == ("B", 8, 32)
    mod = build(forward, device="cpu")[0]
    assert mod.d_model == 32
    assert mod.head_dim == 16

    backward = resolve(
        "linear()\nmamba3(d_state=16, expand=2, heads=4)",
        input_shape=("B", 8, 16),
        output_shape=("B", 8, 32),
    )
    assert backward.nodes[0].args["out_features"] == 32
    assert backward.nodes[1].args["d_model"] == 32


def test_mamba3_constraint_errors():
    # Odd d_state rejected when rotary_state=True
    with pytest.raises(HNDLError, match="E_CONSTRAINT.*even"):
        resolve(
            "mamba3(d_model=32, d_state=15, heads=4, rotary_state=True)",
            input_shape=("B", 8, 32),
            output_shape=("B", 8, 32),
        )
    # Odd d_state is allowed when rotary_state=False
    plan_real = resolve(
        "mamba3(d_model=32, d_state=15, heads=4, rotary_state=False)",
        input_shape=("B", 8, 32),
        output_shape=("B", 8, 32),
    )
    assert plan_real.nodes[0].args["d_state"] == 15

    # heads must divide expand * d_model when head_dim=0
    with pytest.raises(HNDLError, match="E_CONSTRAINT.*divide"):
        resolve(
            "mamba3(d_model=32, expand=2, heads=5, head_dim=0)",
            input_shape=("B", 8, 32),
            output_shape=("B", 8, 32),
        )

    # Mismatched explicit d_model
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve(
            "mamba3(d_model=64, d_state=16, heads=4)",
            input_shape=("B", 8, 32),
            output_shape=("B", 8, 32),
        )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mimo_rank", [1, 2, 4])
@pytest.mark.parametrize("rotary_state", [True, False])
@pytest.mark.parametrize("seq_len,chunk_size", [(1, 8), (7, 8), (16, 8), (17, 8), (25, 8)])
def test_mamba3_chunked_vs_explicit_recurrence_forward_and_backward(
    device, mimo_rank, rotary_state, seq_len, chunk_size
):
    plan = resolve(
        f"mamba3(d_model=16, d_state=8, expand=2, heads=2, mimo_rank={mimo_rank}, "
        f"rotary_state={rotary_state}, chunk_size={chunk_size})",
        input_shape=("B", seq_len, 16),
        output_shape=("B", seq_len, 16),
    )
    model = build(plan, device=device, initialization_seed=11)
    mod_chunk = model[0]
    mod_ref = build(plan, device=device, initialization_seed=11)[0]
    mod_ref.load_state_dict(mod_chunk.state_dict())

    x_chunk = torch.randn(2, seq_len, 16, device=device, requires_grad=True)
    x_ref = x_chunk.detach().clone().requires_grad_()

    y_chunk = mod_chunk(x_chunk)
    y_ref = mamba3_ref(mod_ref)(x_ref)
    torch.testing.assert_close(y_chunk, y_ref, atol=1e-4, rtol=1e-4)

    grad_out = torch.randn_like(y_chunk)
    y_chunk.backward(grad_out)
    y_ref.backward(grad_out)

    torch.testing.assert_close(x_chunk.grad, x_ref.grad, atol=2e-4, rtol=2e-4)
    for (n1, p1), (n2, p2) in zip(mod_chunk.named_parameters(), mod_ref.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=2e-4, rtol=2e-4, msg=f"grad mismatch in {n1}")


@pytest.mark.parametrize("device", DEVICES)
def test_mamba3_exact_equivalence_to_complex_state_arithmetic(device):
    """Prove absorbed real 2x2 cumulative-phase forward matches explicit complex128 state recurrence."""
    mod = Mamba3(
        d_model=16, d_state=8, expand=2, heads=2, mimo_rank=2, rotary_state=True, chunk_size=5
    ).to(device=device, dtype=torch.float64)
    x = torch.randn(2, 13, 16, device=device, dtype=torch.float64)

    with torch.no_grad():
        actual = mod(x)

        b, t, _ = x.shape
        H, P, N, R = mod.heads, mod.head_dim, mod.d_state, mod.mimo_rank
        M = N // 2
        inner_dim = H * P
        x_dim = inner_dim * R
        bc_dim = H * N * R

        proj = mod.in_proj(x)
        off = 0
        z = proj[..., off : off + inner_dim]
        off += inner_dim
        x_h = proj[..., off : off + x_dim].view(b, t, H, P, R)
        off += x_dim
        b_h = proj[..., off : off + bc_dim].view(b, t, H, N, R)
        off += bc_dim
        c_h = proj[..., off : off + bc_dim].view(b, t, H, N, R)
        off += bc_dim
        dt_raw = proj[..., off : off + H]
        off += H
        lam_raw = proj[..., off : off + H]
        off += H
        theta_raw = proj[..., off : off + H * M].view(b, t, H, M)

        dt = torch.nn.functional.softplus(dt_raw + mod.dt_bias)
        a_scaled = -torch.exp(mod.A_log)
        alpha_real = torch.exp(dt * a_scaled)
        lam = torch.sigmoid(lam_raw + mod.lambda_bias)
        theta = theta_raw + mod.theta_bias
        dphi = dt.unsqueeze(-1) * theta

        # Complex transition alpha_c = exp(dt * A) * exp(i * dt * theta)
        rot_c = torch.complex(torch.cos(dphi), torch.sin(dphi))  # [B, T, H, M]
        alpha_c = alpha_real.unsqueeze(-1) * rot_c
        beta_c = ((1.0 - lam) * dt).unsqueeze(-1) * alpha_c
        gamma = lam * dt

        # View adjacent pairs (2m, 2m+1) as complex numbers
        b_c = torch.complex(b_h[..., 0::2, :], b_h[..., 1::2, :])  # [B, T, H, M, R]
        c_c = torch.complex(c_h[..., 0::2, :], c_h[..., 1::2, :])  # [B, T, H, M, R]
        x_c = x_h.to(torch.complex128)

        h_c = torch.zeros(b, H, P, M, device=device, dtype=torch.complex128)
        u_prev_c = torch.zeros(b, H, P, M, device=device, dtype=torch.complex128)
        y_steps = []
        for step in range(t):
            u_c = torch.matmul(x_c[:, step], b_c[:, step].transpose(-1, -2))
            h_c = (
                alpha_c[:, step, :, None, :] * h_c
                + beta_c[:, step, :, None, :] * u_prev_c
                + gamma[:, step, :, None, None] * u_c
            )
            u_prev_c = u_c
            # Real inner product Re(h * conj(c)) = h_re*c_re + h_im*c_im matches Euclidean dot product
            y_r = torch.matmul(h_c, c_c[:, step].conj()).real + x_h[:, step] * mod.D[None, :, None, None]
            y_steps.append((y_r * mod.mimo_out[None]).sum(dim=-1))

        y = torch.stack(y_steps, dim=1).reshape(b, t, inner_dim)
        expected = mod.out_proj(mod.norm(y) * torch.nn.functional.silu(z))

    torch.testing.assert_close(actual, expected, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rotary_state", [True, False])
@pytest.mark.parametrize("mimo_rank", [1, 2])
def test_mamba3_inference_cache_streaming_parity_and_profile_bytes(device, rotary_state, mimo_rank):
    T = 25
    plan = resolve(
        f"mamba3(d_model=32, d_state=16, expand=2, heads=4, mimo_rank={mimo_rank}, "
        f"rotary_state={rotary_state}, chunk_size=8)",
        input_shape=("B", T, 32),
        output_shape=("B", T, 32),
    )
    model = build(plan, device=device, initialization_seed=19).eval()
    x = torch.randn(2, T, 32, device=device)

    with torch.no_grad():
        expected = model(x)
        prof = plan.profile(batch_size=2, cache_capacity=32)
        assert prof.total_parameters == sum(p.numel() for p in model.parameters())

        for splits in ((1,) * T, (10, 1, 7, 1, 6), (8, 8, 9), (25,)):
            cache = InferenceCache(max_seq_len=32)
            streamed = torch.cat([model(chunk, cache=cache) for chunk in x.split(splits, dim=1)], dim=1)
            torch.testing.assert_close(streamed, expected, atol=1e-4, rtol=1e-4)
            assert cache.position("n0") == T
            assert prof.kv_cache_bytes == cache.allocated_bytes


@pytest.mark.parametrize("rotary_state", [True, False])
@pytest.mark.parametrize("mimo_rank", [1, 2])
def test_mamba3_gradcheck_double(rotary_state, mimo_rank):
    mod = Mamba3(
        d_model=8, d_state=4, expand=1, heads=2, mimo_rank=mimo_rank, rotary_state=rotary_state, chunk_size=3
    ).double()
    x = torch.randn(2, 5, 8, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(mod, (x,), eps=1e-6, atol=1e-4)


def test_mamba3_forward_ad_jvp():
    mod = Mamba3(d_model=16, d_state=8, expand=2, heads=2, mimo_rank=2, rotary_state=True, chunk_size=4).double()
    x = torch.randn(2, 7, 16, dtype=torch.float64)
    tangent = torch.randn_like(x)
    with forward_ad.dual_level():
        dual_x = forward_ad.make_dual(x, tangent)
        dual_out = mod(dual_x)
        jvp = forward_ad.unpack_dual(dual_out).tangent
    eps = 1e-6
    with torch.no_grad():
        fd = (mod(x + eps * tangent) - mod(x - eps * tangent)) / (2 * eps)
    torch.testing.assert_close(jvp, fd, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("a_val", [5.0, 20.0, 50.0])
def test_mamba3_extreme_decay_gradient_stability(device, a_val):
    mod = Mamba3(d_model=16, d_state=8, expand=2, heads=2, mimo_rank=2, rotary_state=True, chunk_size=8).to(device)
    with torch.no_grad():
        mod.A_log.fill_(a_val)
    x = torch.randn(2, 20, 16, device=device, requires_grad=True)
    out = mod(x)
    assert out.isfinite().all()
    out.sum().backward()
    assert x.grad is not None and x.grad.isfinite().all()
    for name, p in mod.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), f"Non-finite grad in {name}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="reduced precision is qualified on CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_mamba3_reduced_precision_on_cuda(dtype):
    plan = resolve(
        "mamba3(d_model=32, d_state=16, heads=4, mimo_rank=2, rotary_state=True, chunk_size=8)",
        input_shape=("B", 19, 32),
        output_shape=("B", 19, 32),
        dtype=dtype,
    )
    model = build(plan, device="cuda:0")
    torch_dtype = DTYPES[dtype]
    x = torch.randn(2, 19, 32, device="cuda:0", dtype=torch_dtype, requires_grad=True)
    out = model(x=x)["output"]
    assert out.dtype == torch_dtype
    assert out.isfinite().all()
    out.float().square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()


@pytest.mark.parametrize("device", DEVICES)
def test_mamba3_prepare_export_standalone_roles_matching_and_empty_batch(device):
    plan = resolve(
        "mamba3(d_state=8, expand=2, heads=2, mimo_rank=2, rotary_state=True, chunk_size=4, bias=True)",
        input_shape=("B", 10, 16),
        output_shape=("B", 10, 16),
    )
    model = build(plan, device=device, initialization_seed=29).eval()
    roles = parameter_roles(model)
    assert roles["nodes.n_n0.A_log"] == "operator_state"
    assert roles["nodes.n_n0.dt_bias"] == "operator_state"
    assert roles["nodes.n_n0.lambda_bias"] == "operator_state"
    assert roles["nodes.n_n0.theta_bias"] == "operator_state"
    assert roles["nodes.n_n0.D"] == "residual_gate"
    assert roles["nodes.n_n0.mimo_out"] == "projection_weight"

    x = torch.randn(2, 10, 16, device=device)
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

    # Empty batch gradient propagation
    x_empty = torch.randn(0, 10, 16, device=device, requires_grad=True)
    out_empty = model[0](x_empty)
    assert out_empty.shape == (0, 10, 16)
    out_empty.sum().backward()
    assert x_empty.grad is not None and x_empty.grad.shape == (0, 10, 16)

    # IR weight matching distinguishes incompatible mimo_rank / rotary_state
    other = resolve(
        "mamba3(d_state=8, expand=2, heads=2, mimo_rank=1, rotary_state=True, chunk_size=4, bias=True)",
        input_shape=("B", 10, 16),
        output_shape=("B", 10, 16),
    )
    same = resolve(
        "mamba3(d_state=8, expand=2, heads=2, mimo_rank=2, rotary_state=True, chunk_size=8, bias=True)",
        input_shape=("B", 10, 16),
        output_shape=("B", 10, 16),
    )
    assert len(align_plans(plan, same).matches) == 1
    assert len(align_plans(plan, other).matches) == 0
