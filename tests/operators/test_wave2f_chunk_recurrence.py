"""Comprehensive operator test suite for Track 2F primitives and extensions:

- ``ema_scan@1`` (1st-order causal data-dependent diagonal EMA scan)
- ``boundary_pack@1`` (boolean boundary compression under static capacity K)
- ``gather_axis@1`` (general non-batch axis index gather)
- ``delta_scan@1`` (composable pre-projected gated delta / Householder recurrence)
- ``gated_delta_attention@1`` (since="0.21.0" extensions: v_heads, output_gate_act, dt_bias)
"""

from __future__ import annotations

import pytest
import torch
from torch.autograd import forward_ad
from torch.nn import functional as F

from hndl import HNDLError, Registry, ResolvedPlan, align_plans, resolve
from hndl.operators.boundary_pack import BoundaryPack
from hndl.operators.delta_scan import DeltaScan, _reference as delta_scan_ref
from hndl.operators.ema_scan import EmaScan, _reference as ema_scan_ref
from hndl.operators.gated_delta_attention import (
    GatedDeltaAttention,
    _reference as gda_ref,
)
from hndl.operators.gather_axis import GatherAxis
from hndl.testing import available_devices, check_operator
from hndl.torch import DTYPES, InferenceCache, build, parameter_counts

REGISTRY = Registry.builtins()
DEVICES = available_devices()


# ---------------------------------------------------------------------------
# 0. Standard Catalog Harness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "alias",
    ["ema_scan", "boundary_pack", "gather_axis", "delta_scan", "gated_delta_attention"],
)
def test_passes_standard_operator_checks(alias):
    check_operator(REGISTRY, alias)


# ---------------------------------------------------------------------------
# 1. ema_scan@1
# ---------------------------------------------------------------------------


def test_ema_scan_bidirectional_shapes_and_errors():
    # Backward inference of x/out width from alpha when D_a > 1
    plan = resolve(
        "h = linear(x)\na = sigmoid(linear(x, 24, bias=False))\nema_scan(h, a)",
        input_shape=("B", 8, 12),
        output_shape=("B", 8, 24),
    )
    assert plan.nodes[0].args["out_features"] == 24
    assert plan.nodes[3].output_shapes["out"] == ("B", 8, 24)

    # Scalar alpha [B, T, 1] with backward D inference from output contract
    plan_scalar = resolve(
        "h = linear(x)\na = sigmoid(linear(x, 1, bias=False))\nema_scan(h, a)",
        input_shape=("B", 8, 12),
        output_shape=("B", 8, 20),
    )
    assert plan_scalar.nodes[0].args["out_features"] == 20

    # Invalid alpha trailing width
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve(
            "a = sigmoid(linear(x, 5, bias=False))\nema_scan(x, a)",
            input_shape=("B", 8, 16),
            output_shape=("B", 8, 16),
        )

    # Invalid alpha rank
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve(
            "a = mean(x, 2)\nema_scan(x, a)",
            input_shape=("B", 8, 16),
            output_shape=("B", 8, 16),
        )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("init_from_first", [True, False])
@pytest.mark.parametrize("alpha_dim", [1, 16])
@pytest.mark.parametrize("seq_len", [1, 2, 7, 16, 33])
def test_ema_scan_forward_backward_parity_and_boundary_alphas(device, init_from_first, alpha_dim, seq_len):
    torch.manual_seed(11 + seq_len)
    mod = EmaScan(init_from_first=init_from_first).to(device)
    ref = ema_scan_ref(mod)

    x1 = torch.randn(2, seq_len, 16, device=device, requires_grad=True)
    a_raw = torch.rand(2, seq_len, alpha_dim, device=device)
    # Explicitly inject exact boundary values 0.0 and 1.0 to confirm zero log/0-division NaNs
    if seq_len >= 2:
        a_raw[:, 0, :] = 1.0
        a_raw[:, -1, :] = 0.0
    a1 = a_raw.clone().requires_grad_(True)
    x2 = x1.detach().clone().requires_grad_(True)
    a2 = a1.detach().clone().requires_grad_(True)

    y1 = mod(x1, a1)
    y2 = ref(x2, a2)
    torch.testing.assert_close(y1, y2, atol=1e-5, rtol=1e-5)

    g = torch.randn_like(y1)
    y1.backward(g)
    y2.backward(g)
    torch.testing.assert_close(x1.grad, x2.grad, atol=1e-5, rtol=1e-5)
    if a1.grad is not None or a2.grad is not None:
        torch.testing.assert_close(a1.grad, a2.grad, atol=1e-5, rtol=1e-5)
        assert a1.grad.isfinite().all()
    assert x1.grad.isfinite().all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("init_from_first", [True, False])
def test_ema_scan_gradcheck_and_fwad(device, init_from_first):
    torch.manual_seed(29)
    mod = EmaScan(init_from_first=init_from_first).to(device)
    x = torch.randn(2, 6, 4, device=device, dtype=torch.float64, requires_grad=True)
    a = torch.rand(2, 6, 4, device=device, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(mod, (x, a), eps=1e-6, atol=1e-4)

    dx = torch.randn_like(x)
    da = torch.randn_like(a)
    with forward_ad.dual_level():
        out_dual = mod(forward_ad.make_dual(x.detach(), dx), forward_ad.make_dual(a.detach(), da))
        primal, tangent = forward_ad.unpack_dual(out_dual)
    eps = 1e-6
    fd = (mod(x.detach() + eps * dx, a.detach() + eps * da) - mod(x.detach() - eps * dx, a.detach() - eps * da)) / (
        2 * eps
    )
    torch.testing.assert_close(primal, mod(x.detach(), a.detach()), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(tangent, fd, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("init_from_first", [True, False])
def test_ema_scan_streaming_profile_export_and_compile(device, init_from_first):
    t = 17
    source = (
        'a = sigmoid(linear(x, 1, bias=False, name="gate"))\n'
        f'ema_scan(x, a, init_from_first={init_from_first}, name="ema")'
    )
    plan = resolve(source, input_shape=("B", t, 16), output_shape=("B", t, 16))
    prof = plan.profile(batch_size=2)
    assert prof["ema"].total_parameters == 0
    assert prof["ema"].forward_flops == 4 * 2 * t * 16
    assert prof["ema"].kv_cache_bytes == 2 * 16 * 4

    aligned = align_plans(plan, plan)
    matched = {m.target_node for m in aligned.matches}
    assert "ema" not in matched and "gate" in matched

    model = build(plan, device=device, initialization_seed=7).eval()
    x = torch.randn(2, t, 16, device=device)
    with torch.no_grad():
        full = model(x)
        for splits in ((1,) * t, (5, 1, 6, 5), (1, 16)):
            cache = InferenceCache(max_seq_len=32)
            streamed = torch.cat([model(chunk, cache=cache) for chunk in x.split(splits, dim=1)], dim=1)
            torch.testing.assert_close(streamed, full, atol=1e-5, rtol=1e-5)
            assert prof.kv_cache_bytes == cache.allocated_bytes

        torch.testing.assert_close(model.prepare()(x), full, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(model.prepare_for_export()(x), full, atol=1e-5, rtol=1e-5)

        ns = {}
        exec(plan.to_python_source("StandaloneEma"), ns)
        standalone = ns["StandaloneEma"]().to(device).eval()
        standalone.load_state_dict(model.state_dict())
        torch.testing.assert_close(standalone(x), full, atol=1e-5, rtol=1e-5)

        compiled = torch.compile(EmaScan(init_from_first=init_from_first).to(device), fullgraph=True)
        a = torch.rand(2, t, 16, device=device)
        torch.testing.assert_close(compiled(x, a), EmaScan(init_from_first=init_from_first).to(device)(x, a), atol=1e-5, rtol=1e-5)

    # Empty batch B = 0 + reduced precision on CUDA
    x0 = torch.empty(0, 8, 16, device=device, requires_grad=True)
    a0 = torch.empty(0, 8, 1, device=device, requires_grad=True)
    y0 = EmaScan(init_from_first=init_from_first).to(device)(x0, a0)
    assert y0.shape == (0, 8, 16)
    y0.sum().backward()
    assert x0.grad is not None and a0.grad is not None

    if str(device).startswith("cuda"):
        for dtype_name in ("float16", "bfloat16"):
            dt = DTYPES[dtype_name]
            xlp = torch.randn(2, 12, 16, device=device, dtype=dt, requires_grad=True)
            alp = torch.rand(2, 12, 1, device=device, dtype=dt, requires_grad=True)
            ylp = EmaScan(init_from_first=init_from_first).to(device)(xlp, alp)
            assert ylp.dtype == dt and ylp.isfinite().all()
            ylp.float().square().mean().backward()
            assert xlp.grad.isfinite().all() and alp.grad.isfinite().all()


# ---------------------------------------------------------------------------
# 2. boundary_pack@1 & gather_axis@1
# ---------------------------------------------------------------------------


def test_boundary_pack_and_gather_axis_bidirectional_shapes_and_errors():
    # Backward inference of probs width=1 into linear and D through packed -> gather_axis
    plan = resolve(
        "h = linear(x)\n"
        "p = sigmoid(linear(h, bias=False))\n"
        "packed, pp, seg, mask = boundary_pack(h, p, 6)\n"
        "gather_axis(packed, seg, dim=1)",
        input_shape=("B", 12, 10),
        output_shape=("B", 12, 24),
    )
    assert plan.nodes[0].args["out_features"] == 24
    assert plan.nodes[1].args["out_features"] == 1
    assert plan.nodes[3].output_shapes == {
        "packed": ("B", 6, 24),
        "packed_probs": ("B", 6, 1),
        "seg_ids": ("B", 12),
        "valid_mask": ("B", 6),
    }

    # max_chunks > T error
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve(
            "p = sigmoid(linear(x, 1, bias=False))\n"
            "pk, pp, seg, m = boundary_pack(x, p, 10)\n"
            "gather_axis(pk, seg, dim=1)",
            input_shape=("B", 8, 16),
            output_shape=("B", 8, 16),
        )

    # gather_axis dim=0 rejected
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve(
            "h = embedding(x, 16, 12)\ngather_axis(h, x, dim=0)",
            input_shape=("B", 10),
            output_shape=("B", 10, 12),
            input_dtype="int64",
        )

    # gather_axis non-int64 indices rejected
    with pytest.raises(HNDLError, match="E_DTYPE"):
        resolve(
            "gather_axis(x, x, dim=1)",
            input_shape=("B", 10, 12),
            output_shape=("B", 10, 12),
        )

    # Neither boundary_pack nor gather_axis is streaming-safe under InferenceCache
    stream_plan = resolve(
        "p = sigmoid(linear(x, 1, bias=False))\n"
        "pk, pp, seg, m = boundary_pack(x, p, 4)\n"
        "z = ema_scan(pk, pp)\n"
        "gather_axis(z, seg, dim=1)",
        input_shape=("B", 8, 16),
        output_shape=("B", 8, 16),
    )
    model = build(stream_plan, device="cpu", initialization_seed=1).eval()
    with pytest.raises(HNDLError, match="E_UNSUPPORTED"):
        with torch.no_grad():
            model(torch.randn(1, 4, 16), cache=InferenceCache(max_seq_len=8))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("force_first", [True, False])
def test_boundary_pack_semantics_overflow_underflow_zero_and_grads(device, force_first):
    b, t, k, d = 3, 10, 4, 8
    x = torch.randn(b, t, d, device=device, requires_grad=True)
    # Row 0: underflow (2 boundaries at 0, 5 when force_first; or 1 at 5 when force_first=False)
    # Row 1: overflow (6 boundaries > K=4)
    # Row 2: zero boundaries above threshold (tests force_first=True -> 1 chunk vs force_first=False -> 0 chunks)
    probs_vals = torch.full((b, t, 1), 0.1, device=device)
    probs_vals[0, 5, 0] = 0.8
    probs_vals[1, [0, 2, 4, 6, 7, 9], 0] = torch.tensor([0.9, 0.7, 0.6, 0.8, 0.55, 0.95], device=device)
    probs = probs_vals.clone().requires_grad_(True)

    pack = BoundaryPack(max_chunks=k, threshold=0.5, force_first=force_first).to(device)
    packed, p_probs, seg_ids, valid = pack(x, probs)

    assert packed.shape == (b, k, d)
    assert p_probs.shape == (b, k, 1)
    assert seg_ids.shape == (b, t) and seg_ids.dtype == torch.int64
    assert valid.shape == (b, k) and valid.dtype == torch.bool

    # Row 0 check
    if force_first:
        assert valid[0].tolist() == [True, True, False, False]
        torch.testing.assert_close(packed[0, 0], x[0, 0])
        torch.testing.assert_close(packed[0, 1], x[0, 5])
        assert seg_ids[0].tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    else:
        assert valid[0].tolist() == [True, False, False, False]
        torch.testing.assert_close(packed[0, 0], x[0, 5])
        assert seg_ids[0].tolist() == [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    assert (packed[0, ~valid[0]] == 0).all()
    assert (p_probs[0, ~valid[0]] == 0).all()

    # Row 1 overflow check: first 4 boundaries [0, 2, 4, 6] packed; seg_ids clamped to 3
    assert valid[1].tolist() == [True, True, True, True]
    for slot, pos in enumerate((0, 2, 4, 6)):
        torch.testing.assert_close(packed[1, slot], x[1, pos])
    assert seg_ids[1].tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 3, 3]

    # Row 2 zero-above-threshold check
    if force_first:
        assert valid[2].tolist() == [True, False, False, False]
    else:
        assert valid[2].tolist() == [False, False, False, False]
        assert (packed[2] == 0).all() and (p_probs[2] == 0).all()
    assert seg_ids[2].tolist() == [0] * t

    # Backward: non-selected tokens MUST receive strictly zero gradient
    loss = (packed * p_probs).sum() + packed.square().sum()
    loss.backward()
    assert x.grad is not None and probs.grad is not None
    assert x.grad.isfinite().all() and probs.grad.isfinite().all()
    # Non-boundary tokens in row 1 (positions 1, 3, 5, 7, 8, 9 — note 7, 9 overflowed past K=4!) have zero grad
    for pos in (1, 3, 5, 7, 8, 9):
        assert (x.grad[1, pos] == 0).all()
        assert probs.grad[1, pos, 0].item() == 0.0
    for pos in (0, 2, 4, 6):
        assert x.grad[1, pos].abs().sum().item() > 0.0
        assert probs.grad[1, pos, 0].item() != 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_gather_axis_nd_duplicate_scatter_fwad_and_compile(device):
    # 1. Rank-3 with rank-2 seg_ids containing duplicates -> exact scatter-add grad into x
    x = torch.randn(2, 5, 8, device=device, dtype=torch.float64, requires_grad=True)
    seg = torch.tensor([[0, 0, 0, 2, 2, 4], [1, 1, 3, 3, 3, 3]], device=device, dtype=torch.int64)
    g_op = GatherAxis(dim=1).to(device)
    y = g_op(x, seg)
    assert y.shape == (2, 6, 8)
    grad_out = torch.randn_like(y)
    y.backward(grad_out)
    # Chunk 0 in batch 0 was gathered at positions 0, 1, 2 -> grad is sum of grad_out[0, 0:3]
    torch.testing.assert_close(x.grad[0, 0], grad_out[0, 0:3].sum(dim=0))
    torch.testing.assert_close(x.grad[0, 1], torch.zeros(8, device=device, dtype=torch.float64))
    torch.testing.assert_close(x.grad[0, 2], grad_out[0, 3:5].sum(dim=0))

    # 2. Rank-4 axis-2 gather with rank-2 indices AND full-rank indices
    x4 = torch.randn(2, 3, 6, 4, device=device, requires_grad=True)
    idx2 = torch.randint(0, 6, (2, 9), device=device, dtype=torch.int64)
    y4_a = GatherAxis(dim=2)(x4, idx2)
    assert y4_a.shape == (2, 3, 9, 4)

    idx4 = torch.randint(0, 4, (2, 3, 6, 5), device=device, dtype=torch.int64)
    y4_b = GatherAxis(dim=-1)(x4, idx4)
    assert y4_b.shape == (2, 3, 6, 5)
    torch.testing.assert_close(y4_b, torch.gather(x4, dim=3, index=idx4))

    # 3. fwAD JVP on boundary_pack + gather_axis
    x64 = torch.randn(2, 10, 6, device=device, dtype=torch.float64)
    p64 = torch.rand(2, 10, 1, device=device, dtype=torch.float64)
    # Keep probs away from 0.5 threshold so finite differences don't flip boundaries
    p64 = torch.where(p64 >= 0.5, p64.clamp_min(0.6), p64.clamp_max(0.4))
    dx64 = torch.randn_like(x64)
    dp64 = torch.randn_like(p64)
    pack = BoundaryPack(max_chunks=5, threshold=0.5, force_first=True).to(device)

    def chain(xi, pi):
        pk, pp, s_ids, _ = pack(xi, pi)
        return g_op(pk * pp, s_ids)

    with forward_ad.dual_level():
        out_dual = chain(forward_ad.make_dual(x64, dx64), forward_ad.make_dual(p64, dp64))
        primal, tangent = forward_ad.unpack_dual(out_dual)
    eps = 1e-6
    fd = (chain(x64 + eps * dx64, p64 + eps * dp64) - chain(x64 - eps * dx64, p64 - eps * dp64)) / (2 * eps)
    torch.testing.assert_close(primal, chain(x64, p64), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(tangent, fd, atol=1e-5, rtol=1e-5)

    # 4. torch.compile(fullgraph=True), profile (zero FLOPs on gather_axis), prepare, export, codegen
    plan = resolve(
        'p = sigmoid(linear(x, 1, bias=False, name="router"))\n'
        'pk, pp, seg, m = boundary_pack(x, p, 4, name="pack")\n'
        'z = ema_scan(pk, pp, name="ema")\n'
        'gather_axis(z, seg, dim=1, name="unpack")',
        input_shape=("B", 8, 16),
        output_shape=("B", 8, 16),
    )
    prof = plan.profile(batch_size=2)
    assert prof["pack"].total_parameters == 0 and prof["pack"].forward_flops > 0
    assert prof["unpack"].total_parameters == 0 and prof["unpack"].forward_flops == 0
    aligned = align_plans(plan, plan)
    matched = {m.target_node for m in aligned.matches}
    assert "pack" not in matched and "unpack" not in matched and "router" in matched

    model = build(plan, device=device, initialization_seed=5).eval()
    xin = torch.randn(2, 8, 16, device=device)
    with torch.no_grad():
        eager = model(xin)
        torch.testing.assert_close(model.prepare()(xin), eager, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(model.prepare_for_export()(xin), eager, atol=1e-5, rtol=1e-5)
        ns = {}
        exec(plan.to_python_source("StandalonePackGather"), ns)
        standalone = ns["StandalonePackGather"]().to(device).eval()
        standalone.load_state_dict(model.state_dict())
        torch.testing.assert_close(standalone(xin), eager, atol=1e-5, rtol=1e-5)

        class PackGatherPair(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.pack = BoundaryPack(max_chunks=4, threshold=0.5, force_first=True)
                self.gather = GatherAxis(dim=1)

            def forward(self, xi, pi):
                pk, pp, s_ids, _ = self.pack(xi, pi)
                return self.gather(pk * pp, s_ids)

        pair = PackGatherPair().to(device)
        pin = torch.rand(2, 8, 1, device=device)
        compiled = torch.compile(pair, fullgraph=True)
        torch.testing.assert_close(compiled(xin, pin), pair(xin, pin), atol=1e-6, rtol=1e-6)

    # Empty batch B = 0 on boundary_pack and gather_axis
    x0 = torch.empty(0, 8, 16, device=device, requires_grad=True)
    p0 = torch.empty(0, 8, 1, device=device, requires_grad=True)
    pk0, pp0, seg0, m0 = BoundaryPack(max_chunks=4).to(device)(x0, p0)
    assert pk0.shape == (0, 4, 16) and pp0.shape == (0, 4, 1) and seg0.shape == (0, 8) and m0.shape == (0, 4)
    u0 = GatherAxis(dim=1).to(device)(pk0, seg0)
    assert u0.shape == (0, 8, 16)


# ---------------------------------------------------------------------------
# 3. delta_scan@1
# ---------------------------------------------------------------------------


def test_delta_scan_bidirectional_shapes_and_errors():
    # Decoupled head_dim=6, v_head_dim=10 inferred bidirectionally
    plan = resolve(
        "q = linear(x, 12, bias=False)\n"
        "k = linear(x, bias=False)\n"
        "v = linear(x, bias=False)\n"
        "beta = scale(sigmoid(linear(x, bias=False)), 2.0)\n"
        "delta_scan(q, k, v, beta, 2)",
        input_shape=("B", 8, 16),
        output_shape=("B", 8, 20),
    )
    assert plan.nodes[1].args["out_features"] == 12  # k inferred from q
    assert plan.nodes[2].args["out_features"] == 20  # v inferred from output
    assert plan.nodes[3].args["out_features"] == 2  # beta inferred from heads=2

    # Invalid log_decay width
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve(
            "q = linear(x, 16, bias=False)\n"
            "k = linear(x, 16, bias=False)\n"
            "v = linear(x, 16, bias=False)\n"
            "beta = sigmoid(linear(x, 2, bias=False))\n"
            "ld = linear(x, 5, bias=False)\n"
            "delta_scan(q, k, v, beta, 2, log_decay=ld)",
            input_shape=("B", 8, 16),
            output_shape=("B", 8, 16),
        )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("decay_mode", ["none", "head", "channel"])
@pytest.mark.parametrize("seq_len", [1, 7, 16, 25])
def test_delta_scan_forward_backward_parity_decoupled_dims_and_beta_0_2(device, decay_mode, seq_len):
    torch.manual_seed(41 + seq_len)
    b, h, d_k, d_v = 2, 2, 8, 12
    mod = DeltaScan(heads=h, head_dim=d_k, v_head_dim=d_v, chunk_size=8).to(device)
    ref = delta_scan_ref(mod)

    q_base = F.normalize(torch.randn(b, seq_len, h, d_k, device=device), p=2.0, dim=-1).reshape(b, seq_len, h * d_k)
    k_base = F.normalize(torch.randn(b, seq_len, h, d_k, device=device), p=2.0, dim=-1).reshape(b, seq_len, h * d_k)
    v_base = torch.randn(b, seq_len, h * d_v, device=device)
    # beta in (0, 2) covering negative eigenvalues!
    beta_base = 2.0 * torch.sigmoid(torch.randn(b, seq_len, h, device=device))
    if decay_mode == "head":
        ld_base = -F.softplus(torch.randn(b, seq_len, h, device=device))
    elif decay_mode == "channel":
        ld_base = -F.softplus(torch.randn(b, seq_len, h * d_k, device=device))
    else:
        ld_base = None

    q1, k1, v1, b1 = [t.clone().requires_grad_(True) for t in (q_base, k_base, v_base, beta_base)]
    q2, k2, v2, b2 = [t.clone().requires_grad_(True) for t in (q_base, k_base, v_base, beta_base)]
    ld1 = ld_base.clone().requires_grad_(True) if ld_base is not None else None
    ld2 = ld_base.clone().requires_grad_(True) if ld_base is not None else None

    y1 = mod(q1, k1, v1, b1, ld1)
    y2 = ref(q2, k2, v2, b2, ld2)
    torch.testing.assert_close(y1, y2, atol=1e-4, rtol=1e-4)

    g = torch.randn_like(y1) / (y1.numel() ** 0.5)
    y1.backward(g)
    y2.backward(g)
    for g1, g2 in ((q1.grad, q2.grad), (k1.grad, k2.grad), (v1.grad, v2.grad), (b1.grad, b2.grad)):
        torch.testing.assert_close(g1, g2, atol=2e-4, rtol=2e-4)
    if ld1 is not None:
        torch.testing.assert_close(ld1.grad, ld2.grad, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_delta_scan_householder_orthogonality_at_beta_2(device):
    """At beta=2, ||k||_2=1, v=0, log_decay=None, transition H = I - 2 k k^T is strictly orthogonal."""
    torch.manual_seed(77)
    b, h, d = 2, 2, 8
    t_steps = 12
    mod = DeltaScan(heads=h, head_dim=d, v_head_dim=d, chunk_size=4).to(device).eval()

    # Seed state S_0 using an initial write step (beta=1, k=e_i, v=row_i) -> arbitrary full-rank S_0,
    # then apply T orthogonal Householder reflections (beta=2, v=0) and verify exact Frobenius norm preservation
    # AND involution (applying the same k twice restores S exactly!).
    k_init = torch.eye(d, device=device, dtype=torch.float64).view(1, d, 1, d).expand(b, d, h, d).reshape(b, d, h * d)
    v_init = torch.randn(b, d, h * d, device=device, dtype=torch.float64)
    beta_init = torch.ones(b, d, h, device=device, dtype=torch.float64)

    k_ref = F.normalize(torch.randn(b, t_steps, h, d, device=device, dtype=torch.float64), p=2.0, dim=-1).reshape(
        b, t_steps, h * d
    )
    # Append reversed reflections so product of reflections == I!
    k_inv = torch.cat((k_ref, k_ref.flip(1)), dim=1)
    v_zero = torch.zeros(b, 2 * t_steps, h * d, device=device, dtype=torch.float64)
    beta_two = torch.full((b, 2 * t_steps, h), 2.0, device=device, dtype=torch.float64)

    q_probe = torch.eye(d, device=device, dtype=torch.float64).view(1, d, 1, d).expand(b, d, h, d).reshape(b, d, h * d)
    k_zero_probe = torch.zeros_like(q_probe)
    v_zero_probe = torch.zeros_like(q_probe)
    beta_zero_probe = torch.zeros(b, d, h, device=device, dtype=torch.float64)

    def _read_state(cache_obj):
        # Probing with q=I and beta=0 reads out S^T without mutating S.
        out_p = mod(q_probe, k_zero_probe, v_zero_probe, beta_zero_probe, cache=cache_obj, node_id="hh")
        return out_p.view(b, d, h, d).permute(0, 2, 1, 3).contiguous()

    cache = InferenceCache(max_seq_len=64)
    with torch.no_grad():
        mod(q_probe, k_init, v_init, beta_init, cache=cache, node_id="hh")
        s0 = _read_state(cache)
        # Apply first t_steps reflections (beta=2): norm and Gram matrix must be preserved!
        q_dummy = torch.zeros(b, t_steps, h * d, device=device, dtype=torch.float64)
        mod(q_dummy, k_ref, v_zero[:, :t_steps], beta_two[:, :t_steps], cache=cache, node_id="hh")
        s_mid = _read_state(cache)
        assert (s_mid - s0).abs().max().item() > 1e-2
        torch.testing.assert_close(s_mid.norm(dim=(-2, -1)), s0.norm(dim=(-2, -1)), atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(s_mid.transpose(-2, -1) @ s_mid, s0.transpose(-2, -1) @ s0, atol=1e-11, rtol=1e-11)

        # Apply the reversed reflections: H_1 ... H_T H_T ... H_1 = I => S_final == S_0!
        mod(q_dummy, k_inv[:, t_steps:], v_zero[:, t_steps:], beta_two[:, t_steps:], cache=cache, node_id="hh")
        s_final = _read_state(cache)
        torch.testing.assert_close(s_final, s0, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("decay_mode", ["none", "head", "channel"])
def test_delta_scan_streaming_fwad_gradcheck_extreme_decay_and_compile(device, decay_mode):
    t = 19
    if decay_mode == "none":
        decay_line = ""
        call = 'delta_scan(q, k, v, beta, 2, chunk_size=8, name="ds")'
    elif decay_mode == "head":
        decay_line = 'ld = scale(softplus(linear(x, 2, name="ld_proj")), -1.0)\n'
        call = 'delta_scan(q, k, v, beta, 2, log_decay=ld, chunk_size=8, name="ds")'
    else:
        decay_line = 'ld = scale(softplus(linear(x, 16, name="ld_proj")), -1.0)\n'
        call = 'delta_scan(q, k, v, beta, 2, log_decay=ld, chunk_size=8, name="ds")'

    source = (
        'q = l2_norm(linear(x, 16, bias=False, name="q_p"))\n'
        'k = l2_norm(linear(x, 16, bias=False, name="k_p"))\n'
        'v = linear(x, 24, bias=False, name="v_p")\n'
        'beta = scale(sigmoid(linear(x, 2, name="b_p")), 2.0)\n'
        + decay_line
        + call
    )
    plan = resolve(source, input_shape=("B", t, 16), output_shape=("B", t, 24))
    prof = plan.profile(batch_size=2)
    assert prof["ds"].total_parameters == 0
    assert prof["ds"].kv_cache_bytes == 2 * 2 * 8 * 12 * 4

    model = build(plan, device=device, initialization_seed=19).eval()
    x = torch.randn(2, t, 16, device=device)
    with torch.no_grad():
        full = model(x)
        for splits in ((1,) * t, (9, 1, 9), (8, 8, 3)):
            cache = InferenceCache(max_seq_len=32)
            streamed = torch.cat([model(chunk, cache=cache) for chunk in x.split(splits, dim=1)], dim=1)
            torch.testing.assert_close(streamed, full, atol=1e-4, rtol=1e-4)
            assert prof.kv_cache_bytes == cache.allocated_bytes

        torch.testing.assert_close(model.prepare()(x), full, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(model.prepare_for_export()(x), full, atol=1e-4, rtol=1e-4)

        ns = {}
        exec(plan.to_python_source("StandaloneDeltaScan"), ns)
        standalone = ns["StandaloneDeltaScan"]().to(device).eval()
        standalone.load_state_dict(model.state_dict())
        torch.testing.assert_close(standalone(x), full, atol=1e-4, rtol=1e-4)

    # Gradcheck + fwAD in float64
    ds_small = DeltaScan(heads=2, head_dim=4, v_head_dim=6, chunk_size=3).to(device)
    q64 = F.normalize(torch.randn(2, 5, 2, 4, device=device, dtype=torch.float64), dim=-1).reshape(2, 5, 8).requires_grad_(True)
    k64 = F.normalize(torch.randn(2, 5, 2, 4, device=device, dtype=torch.float64), dim=-1).reshape(2, 5, 8).requires_grad_(True)
    v64 = torch.randn(2, 5, 12, device=device, dtype=torch.float64, requires_grad=True)
    b64 = (2.0 * torch.sigmoid(torch.randn(2, 5, 2, device=device, dtype=torch.float64))).requires_grad_(True)
    if decay_mode == "none":
        inputs64 = (q64, k64, v64, b64)
    elif decay_mode == "head":
        inputs64 = (q64, k64, v64, b64, (-F.softplus(torch.randn(2, 5, 2, device=device, dtype=torch.float64))).requires_grad_(True))
    else:
        inputs64 = (q64, k64, v64, b64, (-F.softplus(torch.randn(2, 5, 8, device=device, dtype=torch.float64))).requires_grad_(True))

    assert torch.autograd.gradcheck(ds_small, inputs64, eps=1e-6, atol=1e-4)

    tangents = tuple(torch.randn_like(t_in) for t_in in inputs64)
    primals = tuple(t_in.detach() for t_in in inputs64)
    with forward_ad.dual_level():
        out_dual = ds_small(*(forward_ad.make_dual(p, dp) for p, dp in zip(primals, tangents)))
        primal, tangent = forward_ad.unpack_dual(out_dual)
    eps = 1e-6
    fd = (
        ds_small(*(p + eps * dp for p, dp in zip(primals, tangents)))
        - ds_small(*(p - eps * dp for p, dp in zip(primals, tangents)))
    ) / (2 * eps)
    torch.testing.assert_close(primal, ds_small(*primals), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(tangent, fd, atol=1e-5, rtol=1e-5)

    # Extreme negative decay stability
    if decay_mode != "none":
        ld_extreme = torch.full_like(inputs64[4], -50.0, dtype=torch.float32, requires_grad=True)
        q32, k32, v32, b32 = [t_in.detach().float().requires_grad_(True) for t_in in inputs64[:4]]
        y_ext = ds_small(q32, k32, v32, b32, ld_extreme)
        y_ext.square().mean().backward()
        assert all(t_in.grad is not None and t_in.grad.isfinite().all() for t_in in (q32, k32, v32, b32, ld_extreme))

    # torch.compile(fullgraph=True)
    compiled = torch.compile(ds_small, fullgraph=True)
    primals32 = tuple(p.float() for p in primals)
    torch.testing.assert_close(compiled(*primals32), ds_small(*primals32), atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 4. gated_delta_attention@1 (since="0.21.0" extensions + legacy compat)
# ---------------------------------------------------------------------------


def test_gated_delta_attention_since_0_21_0_backward_compat_and_errors():
    omitted = resolve(
        'gated_delta_attention(4, decay_kind="head", chunk_size=16)',
        input_shape=("B", 16, 64),
        output_shape=("B", 16, 64),
    )
    explicit_defaults = resolve(
        'gated_delta_attention(4, decay_kind="head", chunk_size=16, v_heads=0, output_gate_act="sigmoid", dt_bias=False)',
        input_shape=("B", 16, 64),
        output_shape=("B", 16, 64),
    )
    for key in ("v_heads", "output_gate_act", "dt_bias"):
        assert key not in omitted.nodes[0].args
        assert key not in omitted.nodes[0].provenance
    assert omitted.to_json() == explicit_defaults.to_json()
    assert omitted.semantic_digest == explicit_defaults.semantic_digest

    qwen_gdn = resolve(
        'gated_delta_attention(2, v_heads=4, head_dim=16, decay_kind="head", output_gate_act="silu", dt_bias=True, chunk_size=16)',
        input_shape=("B", 16, 64),
        output_shape=("B", 16, 64),
    )
    assert qwen_gdn.nodes[0].args["v_heads"] == 4
    assert qwen_gdn.nodes[0].args["output_gate_act"] == "silu"
    assert qwen_gdn.nodes[0].args["dt_bias"] is True
    assert qwen_gdn.semantic_digest != omitted.semantic_digest
    restored = ResolvedPlan.from_json(qwen_gdn.to_json())
    assert restored.semantic_digest == qwen_gdn.semantic_digest

    # Matching must reject mismatched v_heads or dt_bias
    assert len(align_plans(omitted, qwen_gdn).matches) == 0

    # Validation errors
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve(
            "gated_delta_attention(3, v_heads=5, head_dim=16)",
            input_shape=("B", 16, 64),
            output_shape=("B", 16, 64),
        )
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve(
            'gated_delta_attention(4, output_gate_act="gelu")',
            input_shape=("B", 16, 64),
            output_shape=("B", 16, 64),
        )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("decay_kind", ["head", "channel"])
@pytest.mark.parametrize("rule", ["delta", "dplr"])
def test_gated_delta_attention_asymmetric_v_heads_silu_dt_bias_parity_and_streaming(device, decay_kind, rule):
    t = 21
    source = (
        f'gated_delta_attention(2, v_heads=4, head_dim=8, decay_kind="{decay_kind}", '
        f'rule="{rule}", output_gate_act="silu", dt_bias=True, conv_size=4, chunk_size=8)'
    )
    plan = resolve(source, input_shape=("B", t, 32), output_shape=("B", t, 32))
    model = build(plan, device=device, initialization_seed=37)
    mod = model[0]
    assert hasattr(mod, "dt_bias")
    assert mod.v_heads == 4 and mod.heads == 2 and mod.output_gate_act == "silu"

    # Parameter count & profile parity
    prof = plan.profile(batch_size=2, cache_capacity=32)
    real_params = sum(p.numel() for p in model.parameters())
    assert prof.total_parameters == real_params
    assert parameter_counts(plan) == {"n0": real_params}

    # Forward & backward parity vs sequential reference
    mod_ref = GatedDeltaAttention(
        heads=2,
        v_heads=4,
        head_dim=8,
        decay_kind=decay_kind,
        rule=rule,
        output_gate_act="silu",
        dt_bias=True,
        conv_size=4,
        chunk_size=8,
        D=32,
    ).to(device)
    mod_ref.load_state_dict(mod.state_dict())
    ref_fn = gda_ref(mod_ref)

    x1 = torch.randn(2, t, 32, device=device, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1 = mod(x1)
    y2 = ref_fn(x2)
    torch.testing.assert_close(y1, y2, atol=1e-4, rtol=1e-4)

    g = torch.randn_like(y1) / (y1.numel() ** 0.5)
    y1.backward(g)
    y2.backward(g)
    torch.testing.assert_close(x1.grad, x2.grad, atol=2e-4, rtol=2e-4)
    for (n1, p1), (n2, p2) in zip(mod.named_parameters(), mod_ref.named_parameters()):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p1.grad, p2.grad, atol=2e-4, rtol=2e-4, msg=f"grad mismatch in {n1}")

    # Streaming parity + exact kv_cache_bytes + prepare/export/codegen
    model.eval()
    x_eval = torch.randn(2, t, 32, device=device)
    with torch.no_grad():
        full = model(x_eval)
        for splits in ((1,) * t, (9, 1, 11), (8, 8, 5)):
            cache = InferenceCache(max_seq_len=32)
            streamed = torch.cat([model(chunk, cache=cache) for chunk in x_eval.split(splits, dim=1)], dim=1)
            torch.testing.assert_close(streamed, full, atol=1e-4, rtol=1e-4)
            assert prof.kv_cache_bytes == cache.allocated_bytes

        torch.testing.assert_close(model.prepare()(x_eval), full, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(model.prepare_for_export()(x_eval), full, atol=1e-4, rtol=1e-4)
        ns = {}
        exec(plan.to_python_source("StandaloneQwenGDN"), ns)
        standalone = ns["StandaloneQwenGDN"]().to(device).eval()
        standalone.load_state_dict(model.state_dict())
        torch.testing.assert_close(standalone(x_eval), full, atol=1e-4, rtol=1e-4)
