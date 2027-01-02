"""Tests for zero-sync CUDA operators, training packing fixes, verify='epoch', and compile-path hardening."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.autograd import forward_ad
from torch.nn import functional as F

from hndl import HNDLError, resolve
from hndl.inference import InferenceCache
from hndl.operators._attention_backend import (
    custom_block_attention,
    prepare_attention,
    specialized_attention,
)
from hndl.operators._packing import clear_packed, prepare_packed
from hndl.operators.ark_attention import ArkAttention, _reference as ark_ref
from hndl.operators.boundary_pack import BoundaryPack, _reference as boundary_pack_ref
from hndl.operators.delta_scan import DeltaScan, _reference as delta_scan_ref
from hndl.operators.ema_scan import EmaScan, _reference as ema_scan_ref
from hndl.operators.gated_delta_attention import GatedDeltaAttention, _reference as gda_ref
from hndl.operators.int_remap import IntRemap
from hndl.operators.moe import MixtureOfExperts, _reference as moe_ref
from hndl.operators.swiglu import SwiGLU
from hndl.torch import build, network

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda:0"] if CUDA_AVAILABLE else [])


def _tolerances(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float64:
        return 1e-10, 1e-10
    if dtype == torch.float32:
        return 5e-4, 5e-4
    if dtype == torch.bfloat16:
        return 3e-2, 3e-2
    return 1.5e-2, 1.5e-2


def _assert_zero_cuda_sync(fn) -> None:
    """Warm up once, then verify ``fn()`` executes with zero CUDA host synchronizations."""
    fn()
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        fn()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# 1. Zero-Sync CUDA Execution & Training Parity Across All 7 Target Operators
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("decay_mode", ["none", "head", "channel"])
def test_delta_scan_zero_sync_and_training_parity(dtype, decay_mode):
    torch.manual_seed(11)
    b, t, h, d_k, d_v = 2, 19, 2, 8, 12
    mod = DeltaScan(heads=h, head_dim=d_k, v_head_dim=d_v, chunk_size=8).cuda()
    ref = delta_scan_ref(mod)

    q0 = F.normalize(torch.randn(b, t, h, d_k, device="cuda", dtype=dtype), p=2.0, dim=-1).reshape(b, t, h * d_k)
    k0 = F.normalize(torch.randn(b, t, h, d_k, device="cuda", dtype=dtype), p=2.0, dim=-1).reshape(b, t, h * d_k)
    v0 = torch.randn(b, t, h * d_v, device="cuda", dtype=dtype)
    beta0 = (2.0 * torch.sigmoid(torch.randn(b, t, h, device="cuda", dtype=dtype))).detach()
    if decay_mode == "head":
        ld0 = (-F.softplus(torch.randn(b, t, h, device="cuda", dtype=dtype))).detach()
    elif decay_mode == "channel":
        ld0 = (-F.softplus(torch.randn(b, t, h * d_k, device="cuda", dtype=dtype))).detach()
    else:
        ld0 = None

    def step_zero_sync():
        q = q0.clone().requires_grad_(True)
        k = k0.clone().requires_grad_(True)
        v = v0.clone().requires_grad_(True)
        beta = beta0.clone().requires_grad_(True)
        ld = None if ld0 is None else ld0.clone().requires_grad_(True)
        y = mod(q, k, v, beta, ld)
        y.float().square().mean().backward()

    _assert_zero_cuda_sync(step_zero_sync)

    # Forward + input gradient parity vs sequential reference
    q1, k1, v1, b1 = [t_in.clone().requires_grad_(True) for t_in in (q0, k0, v0, beta0)]
    q2, k2, v2, b2 = [t_in.clone().requires_grad_(True) for t_in in (q0, k0, v0, beta0)]
    ld1 = None if ld0 is None else ld0.clone().requires_grad_(True)
    ld2 = None if ld0 is None else ld0.clone().requires_grad_(True)
    y1 = mod(q1, k1, v1, b1, ld1)
    y2 = ref(q2, k2, v2, b2, ld2)
    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(y1, y2, rtol=rtol, atol=atol)
    g = torch.randn_like(y1) / (y1.numel() ** 0.5)
    y1.backward(g)
    y2.backward(g)
    for a, e in ((q1.grad, q2.grad), (k1.grad, k2.grad), (v1.grad, v2.grad), (b1.grad, b2.grad)):
        torch.testing.assert_close(a, e, rtol=rtol, atol=atol)
    if ld1 is not None:
        torch.testing.assert_close(ld1.grad, ld2.grad, rtol=rtol, atol=atol)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rule", ["delta", "dplr"])
@pytest.mark.parametrize("decay_kind", ["head", "channel"])
def test_gated_delta_attention_zero_sync_and_training_parity(dtype, rule, decay_kind):
    torch.manual_seed(23)
    mod = GatedDeltaAttention(
        heads=2, head_dim=8, decay_kind=decay_kind, rule=rule, chunk_size=16, conv_size=4, D=16
    ).cuda().to(dtype)
    mod_ref = copy.deepcopy(mod)
    ref = gda_ref(mod_ref)
    x0 = torch.randn(2, 23, 16, device="cuda", dtype=dtype)

    def step_zero_sync():
        mod.zero_grad(set_to_none=True)
        x = x0.clone().requires_grad_(True)
        y = mod(x)
        y.float().square().mean().backward()

    _assert_zero_cuda_sync(step_zero_sync)

    mod.zero_grad(set_to_none=True)
    mod_ref.zero_grad(set_to_none=True)
    x1 = x0.clone().requires_grad_(True)
    x2 = x0.clone().requires_grad_(True)
    y1 = mod(x1)
    y2 = ref(x2)
    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(y1, y2, rtol=rtol, atol=atol)
    g = torch.randn_like(y1) / (y1.numel() ** 0.5)
    y1.backward(g)
    y2.backward(g)
    torch.testing.assert_close(x1.grad, x2.grad, rtol=rtol, atol=atol)
    for (n1, p1), (_, p2) in zip(mod.named_parameters(), mod_ref.named_parameters(), strict=True):
        torch.testing.assert_close(p1.grad, p2.grad, rtol=rtol, atol=atol, msg=f"grad mismatch in {n1}")


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("rule", ["delta", "dplr"])
@pytest.mark.parametrize("a_val", [2.0, 5.0, 50.0])
def test_gated_delta_attention_extreme_channel_decay_zero_sync(rule, a_val):
    torch.manual_seed(31)
    mod = GatedDeltaAttention(
        heads=2, head_dim=8, decay_kind="channel", rule=rule, chunk_size=16, conv_size=0, D=16
    ).cuda()
    with torch.no_grad():
        mod.A_log.fill_(a_val)
    x0 = torch.randn(2, 35, 16, device="cuda")

    last_x = None

    def step():
        nonlocal last_x
        mod.zero_grad(set_to_none=True)
        x = x0.clone().requires_grad_(True)
        last_x = x
        y = mod(x)
        y.square().mean().backward()

    _assert_zero_cuda_sync(step)
    assert last_x.grad.isfinite().all()
    assert all(p.grad is None or p.grad.isfinite().all() for p in mod.parameters())


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_ema_scan_zero_sync_and_training_parity(dtype):
    torch.manual_seed(41)
    mod = EmaScan(init_from_first=True).cuda()
    ref = ema_scan_ref(mod)
    x0 = torch.randn(2, 23, 16, device="cuda", dtype=dtype)
    a0 = torch.sigmoid(torch.randn(2, 23, 16, device="cuda", dtype=dtype))

    def step_zero_sync():
        x = x0.clone().requires_grad_(True)
        a = a0.clone().requires_grad_(True)
        mod(x, a).float().square().mean().backward()

    _assert_zero_cuda_sync(step_zero_sync)

    x1, a1 = x0.clone().requires_grad_(True), a0.clone().requires_grad_(True)
    x2, a2 = x0.clone().requires_grad_(True), a0.clone().requires_grad_(True)
    y1, y2 = mod(x1, a1), ref(x2, a2)
    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(y1, y2, rtol=rtol, atol=atol)
    g = torch.randn_like(y1) / (y1.numel() ** 0.5)
    y1.backward(g)
    y2.backward(g)
    torch.testing.assert_close(x1.grad, x2.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(a1.grad, a2.grad, rtol=rtol, atol=atol)


def test_int_remap_cpu_bounds_and_cuda_zero_sync():
    cpu_layer = IntRemap(16, 8)
    with pytest.raises(HNDLError, match="E_RUNTIME.*outside"):
        cpu_layer(torch.tensor([[0, 16]], dtype=torch.int64))
    with pytest.raises(HNDLError, match="E_RUNTIME.*outside"):
        cpu_layer(torch.tensor([[-1, 3]], dtype=torch.int64))
    valid_cpu = torch.randint(0, 16, (2, 8), dtype=torch.int64)
    assert torch.equal(cpu_layer(valid_cpu), valid_cpu % 8)

    if CUDA_AVAILABLE:
        gpu_layer = IntRemap(64, 32).cuda()
        ids = torch.randint(0, 64, (4, 32), device="cuda", dtype=torch.int64)
        _assert_zero_cuda_sync(lambda: gpu_layer(ids))
        assert torch.equal(gpu_layer(ids), ids % 32)
        # Opt-in synchronous CUDA bounds checking still rejects invalid IDs cleanly.
        gpu_layer.configure_bounds_check(True)
        with pytest.raises(HNDLError, match="E_RUNTIME.*outside"):
            gpu_layer(torch.tensor([[0, 64]], device="cuda", dtype=torch.int64))
        gpu_layer.configure_bounds_check(False)
        _assert_zero_cuda_sync(lambda: gpu_layer(ids))


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("dispatch", ["auto", "padded", "sparse", "dense"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_moe_zero_sync_and_training_parity(dispatch, dtype):
    torch.manual_seed(53)
    mod = MixtureOfExperts(4, 32, 2, "silu", D=16, expert_kind="swiglu", bias=True).cuda().to(dtype)
    mod.configure_dispatch(dispatch)
    ref_mod = copy.deepcopy(mod)
    ref = moe_ref(ref_mod)
    x0 = torch.randn(2, 9, 16, device="cuda", dtype=dtype)

    def step_zero_sync():
        mod.zero_grad(set_to_none=True)
        x = x0.clone().requires_grad_(True)
        mod(x).float().square().mean().backward()

    _assert_zero_cuda_sync(step_zero_sync)

    mod.zero_grad(set_to_none=True)
    ref_mod.zero_grad(set_to_none=True)
    x1 = x0.clone().requires_grad_(True)
    x2 = x0.clone().requires_grad_(True)
    y1, y2 = mod(x1), ref(x2)
    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(y1, y2, rtol=rtol, atol=atol)
    g = torch.randn_like(y1) / (y1.numel() ** 0.5)
    y1.backward(g)
    y2.backward(g)
    torch.testing.assert_close(x1.grad, x2.grad, rtol=rtol, atol=atol)
    for (n1, p1), (_, p2) in zip(mod.named_parameters(), ref_mod.named_parameters(), strict=True):
        torch.testing.assert_close(p1.grad, p2.grad, rtol=rtol, atol=atol, msg=f"MoE {dispatch} grad mismatch in {n1}")


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_ark_attention_and_boundary_pack_zero_sync_and_parity(dtype):
    torch.manual_seed(61)
    ark = ArkAttention(heads=4, kv_heads=2, head_dim=8, lora_rank=8, chunk_size=8, D=32).cuda().to(dtype)
    ark_r = copy.deepcopy(ark)
    ref_a = ark_ref(ark_r)
    x0 = torch.randn(2, 19, 32, device="cuda", dtype=dtype)

    def step_ark():
        ark.zero_grad(set_to_none=True)
        x = x0.clone().requires_grad_(True)
        ark(x).float().square().mean().backward()

    _assert_zero_cuda_sync(step_ark)

    ark.zero_grad(set_to_none=True)
    x1, x2 = x0.clone().requires_grad_(True), x0.clone().requires_grad_(True)
    y1, y2 = ark(x1), ref_a(x2)
    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(y1, y2, rtol=rtol, atol=atol)
    g = torch.randn_like(y1) / (y1.numel() ** 0.5)
    y1.backward(g)
    y2.backward(g)
    torch.testing.assert_close(x1.grad, x2.grad, rtol=rtol, atol=atol)

    # Also verify Ark single-token cached decode runs zero-sync when capacity covers sequence.
    ark_eval = copy.deepcopy(ark).eval()
    cache = InferenceCache(max_seq_len=16)
    tok = torch.randn(2, 1, 32, device="cuda", dtype=dtype)
    with torch.no_grad():
        ark_eval(tok, cache=cache, node_id="ark0")  # init cache tensors
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            # target_kv_ratio=0.1 -> kv_cap=2 for max_seq=16; offset=1 < kv_cap=2 runs zero-sync
            ark_eval(tok, cache=cache, node_id="ark0")
        finally:
            torch.cuda.set_sync_debug_mode("default")

    # BoundaryPack forward AND vectorized _reference both run zero-sync with exact parity.
    bp = BoundaryPack(max_chunks=6, threshold=0.5, force_first=True).cuda()
    ref_bp = boundary_pack_ref(bp)
    bx0 = torch.randn(2, 16, 16, device="cuda", dtype=dtype)
    bp0 = torch.rand(2, 16, 1, device="cuda", dtype=dtype)

    def step_bp():
        bx = bx0.clone().requires_grad_(True)
        pr = bp0.clone().requires_grad_(True)
        pk, pp, _, _ = bp(bx, pr)
        (pk * pp).float().square().mean().backward()

    def step_bp_ref():
        bx = bx0.clone().requires_grad_(True)
        pr = bp0.clone().requires_grad_(True)
        pk, pp, _, _ = ref_bp(bx, pr)
        (pk * pp).float().square().mean().backward()

    _assert_zero_cuda_sync(step_bp)
    _assert_zero_cuda_sync(step_bp_ref)

    bx1, bp1 = bx0.clone().requires_grad_(True), bp0.clone().requires_grad_(True)
    bx2, bp2 = bx0.clone().requires_grad_(True), bp0.clone().requires_grad_(True)
    o1 = bp(bx1, bp1)
    o2 = ref_bp(bx2, bp2)
    for a, e in zip(o1[:2], o2[:2], strict=True):
        torch.testing.assert_close(a, e, rtol=rtol, atol=atol)
    assert torch.equal(o1[2], o2[2]) and torch.equal(o1[3], o2[3])
    ((o1[0] * o1[1]).float().square().mean()).backward()
    ((o2[0] * o2[1]).float().square().mean()).backward()
    torch.testing.assert_close(bx1.grad, bx2.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(bp1.grad, bp2.grad, rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# 2. Packing Training Parity, Double-Backward, fwAD, AMP, & Compile Reuse
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_packed_training_multi_step_adamw_parity_and_identity(device, dtype):
    if device == "cpu" and dtype == torch.float16:
        pytest.skip("float16 backward is qualified on CUDA")
    torch.manual_seed(71)
    src = """
    a = attention(rms_norm(x), 4, kv_heads=2, causal=True, rope=True, bias=True)
    x = add(x, a)
    f = swiglu(rms_norm(x), 64, bias=True)
    add(x, f)
    """
    dtype_name = {torch.float32: "float32", torch.bfloat16: "bfloat16", torch.float16: "float16"}[dtype]
    plan = resolve(src, input_shape=("B", 16, 32), output_shape=("B", 16, 32), dtype=dtype_name)
    model = build(plan, device=device, initialization_seed=9)
    ref = copy.deepcopy(model)
    param_ids = [id(p) for p in model.parameters()]
    state_keys = list(model.state_dict())

    prepared = model.prepare(pack=True, verify="epoch")
    assert [id(p) for p in prepared.parameters()] == param_ids
    assert list(prepared.state_dict()) == state_keys

    if dtype == torch.float16:
        # Pure-fp16 AdamW's second-moment buffer underflows to 0 for tiny grads,
        # amplifying 1-ULP diffs by lr/eps; use SGD for pure-fp16 multi-step parity.
        opt_p = torch.optim.SGD(model.parameters(), lr=5e-2)
        opt_r = torch.optim.SGD(ref.parameters(), lr=5e-2)
    else:
        opt_p = torch.optim.AdamW(model.parameters(), lr=1e-2)
        opt_r = torch.optim.AdamW(ref.parameters(), lr=1e-2)
    rtol, atol = _tolerances(dtype)

    for _ in range(3):
        x = torch.randn(2, 16, 32, device=device, dtype=dtype, requires_grad=True)
        xr = x.detach().clone().requires_grad_(True)
        yp = prepared(x)
        yr = ref(xr)
        torch.testing.assert_close(yp, yr, rtol=rtol, atol=atol)
        g = torch.randn_like(yp) / (yp.numel() ** 0.5)
        yp.backward(g)
        yr.backward(g)
        torch.testing.assert_close(x.grad, xr.grad, rtol=rtol, atol=atol)
        for (n, p), (_, pr) in zip(model.named_parameters(), ref.named_parameters(), strict=True):
            torch.testing.assert_close(p.grad, pr.grad, rtol=rtol, atol=atol, msg=f"param grad mismatch: {n}")
        opt_p.step()
        opt_r.step()
        opt_p.zero_grad(set_to_none=True)
        opt_r.zero_grad(set_to_none=True)


def test_packed_linear_double_backward_and_fwad():
    torch.manual_seed(79)
    mod = SwiGLU(hidden=6, bias=True, D=4).double()
    ref = copy.deepcopy(mod)
    prepare_packed(mod)

    # Second-order autograd (gradcheck + gradgradcheck)
    x = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(mod, (x,), eps=1e-6, atol=1e-4)
    assert torch.autograd.gradgradcheck(mod, (x,), eps=1e-6, atol=1e-4)

    # Higher-order outer parameter gradient through input gradient (input_grad pattern)
    x1 = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    gx1 = torch.autograd.grad(mod(x1).square().sum(), x1, create_graph=True)[0]
    gx2 = torch.autograd.grad(ref(x2).square().sum(), x2, create_graph=True)[0]
    gx1.square().sum().backward()
    gx2.square().sum().backward()
    for (n, p), (_, pr) in zip(mod.named_parameters(), ref.named_parameters(), strict=True):
        torch.testing.assert_close(p.grad, pr.grad, rtol=1e-8, atol=1e-8, msg=f"2nd-order grad mismatch: {n}")

    # Forward-mode AD (fwAD)
    xp = torch.randn(2, 4, dtype=torch.float64)
    dx = torch.randn_like(xp)
    with forward_ad.dual_level():
        p_actual, t_actual = forward_ad.unpack_dual(mod(forward_ad.make_dual(xp, dx)))
        p_ref, t_ref = forward_ad.unpack_dual(ref(forward_ad.make_dual(xp, dx)))
    torch.testing.assert_close(p_actual, p_ref, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(t_actual, t_ref, rtol=1e-10, atol=1e-10)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_packed_linear_amp_autocast_and_compile_no_fallback_cat(monkeypatch):
    from hndl.operators import _packing

    torch.manual_seed(83)
    src = """
    a = attention(rms_norm(x), 4, kv_heads=2, causal=True, rope=True, bias=False)
    x = add(x, a)
    f = swiglu(rms_norm(x), 64, bias=True)
    add(x, f)
    """
    model = network(src, input_shape=("B", 16, 32), output_shape=("B", 16, 32), device="cuda:0")
    ref = copy.deepcopy(model)
    prepared = model.prepare(pack=True)

    # AMP autocast fp32 weights + bf16 compute directly on packed SwiGLU/Attention layers
    layer_pack = SwiGLU(hidden=64, bias=True, D=32).cuda()
    layer_ref = copy.deepcopy(layer_pack)
    prepare_packed(layer_pack)
    x1 = torch.randn(2, 16, 32, device="cuda:0", requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        y1 = layer_pack(x1)
        y2 = layer_ref(x2)
    assert y1.dtype == torch.bfloat16
    torch.testing.assert_close(y1, y2, rtol=2e-2, atol=2e-2)
    g = torch.randn_like(y1)
    y1.backward(g)
    y2.backward(g)
    torch.testing.assert_close(x1.grad, x2.grad, rtol=3e-2, atol=3e-2)
    for (n, p), (_, pr) in zip(layer_pack.named_parameters(), layer_ref.named_parameters(), strict=True):
        assert p.grad.dtype == torch.float32
        torch.testing.assert_close(p.grad, pr.grad, rtol=3e-2, atol=3e-2, msg=f"AMP grad mismatch: {n}")

    # Verify torch.compile(prepared, fullgraph=True) reuses packed storage without calling _fallback_pack!
    torch.compiler.reset()
    model.zero_grad(set_to_none=True)
    ref.zero_grad(set_to_none=True)
    captured_graphs = []

    def forbid_fallback_pack(*args, **kwargs):
        raise AssertionError("_fallback_pack must not be called when packed storage is valid")

    def inspect_backend(gm, example_inputs):
        captured_graphs.append(gm.code)
        return gm.forward

    monkeypatch.setattr(_packing, "_fallback_pack", forbid_fallback_pack)
    compiled_inspect = torch.compile(prepared, backend=inspect_backend, fullgraph=True)
    xc = torch.randn(2, 16, 32, device="cuda:0", requires_grad=True)
    compiled_inspect(xc)
    assert len(captured_graphs) == 1
    assert "hndl_packed_layouts" in captured_graphs[0]

    # Verify Inductor compiled packed training matches reference across 2 AdamW steps!
    opt_c = torch.optim.AdamW(model.parameters(), lr=1e-2)
    opt_r = torch.optim.AdamW(ref.parameters(), lr=1e-2)
    compiled = torch.compile(prepared, backend="inductor", fullgraph=True)
    for _ in range(2):
        xa = torch.randn(2, 16, 32, device="cuda:0", requires_grad=True)
        xb = xa.detach().clone().requires_grad_(True)
        ya = compiled(xa)
        yb = ref(xb)
        torch.testing.assert_close(ya, yb, rtol=5e-4, atol=5e-4)
        ga = torch.randn_like(ya) / (ya.numel() ** 0.5)
        ya.backward(ga)
        yb.backward(ga)
        torch.testing.assert_close(xa.grad, xb.grad, rtol=1e-3, atol=1e-3)
        for p, pr in zip(model.parameters(), ref.parameters(), strict=True):
            torch.testing.assert_close(p.grad, pr.grad, rtol=1e-3, atol=1e-3)
        opt_c.step()
        opt_r.step()
        opt_c.zero_grad(set_to_none=True)
        opt_r.zero_grad(set_to_none=True)
    torch.compiler.reset()


# ---------------------------------------------------------------------------
# 3. PreparedNetwork Compile Path & verify="epoch" Safety
# ---------------------------------------------------------------------------


def test_compiled_prepared_network_bypasses_run_checked_while_preserving_contracts(monkeypatch):
    model = network("linear(16); silu(); linear(8)", input_shape=("B", 8), output_shape=("B", 8), device="cpu")
    ref = copy.deepcopy(model)
    prepared = model.prepare()

    def forbid_run_checked(*args, **kwargs):
        raise AssertionError("compiled PreparedNetwork must not re-enter _run_checked")

    monkeypatch.setattr(model, "_run_checked", forbid_run_checked)
    torch.compiler.reset()
    compiled = torch.compile(prepared, backend="eager", fullgraph=True)
    x = torch.randn(3, 8, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    actual = compiled(x)
    expected = ref(xr)
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(x.grad, xr.grad)

    # Public input contracts remain enforced under compilation!
    for invalid in (x[:, :-1], x.long(), x[:0]):
        with pytest.raises((AssertionError, RuntimeError), match="E_RUNTIME"):
            compiled(invalid)
    torch.compiler.reset()


@pytest.mark.parametrize("device", DEVICES)
def test_verify_epoch_safety_invalidation_hooks_and_copies(device):
    with pytest.raises(ValueError, match="verify"):
        network("linear(4)", input_shape=("B", 4), output_shape=("B", 4), device=device).prepare(verify="invalid")

    model = network("linear(16); silu(); linear(4)", input_shape=("B", 8), output_shape=("B", 4), device=device)
    ref = copy.deepcopy(model)
    prepared = model.prepare(verify="epoch")
    assert prepared.verify == "epoch"

    x = torch.randn(2, 8, device=device)
    # Cold call validates and warms _last_fast; subsequent calls use O(1) epoch+generation path.
    torch.testing.assert_close(prepared(x), ref(x))
    assert prepared._last_fast is not None
    torch.testing.assert_close(prepared(x + 1.0), ref(x + 1.0))

    # 1. Hook registration is still respected.
    calls = []
    handle = model[0].register_forward_hook(lambda *args: calls.append(1))
    try:
        torch.testing.assert_close(prepared(x), ref(x))
        assert calls == [1]
    finally:
        handle.remove()

    # 2. Parameter replacement via setattr bumps _watch_generation and refreshes automatically.
    new_weight = nn.Parameter(torch.zeros_like(model[0].weight))
    model[0].weight = new_weight
    torch.testing.assert_close(prepared(x), model(x))

    # 3. train/eval mode switch bumps _preparation_epoch and refreshes automatically.
    model.eval()
    assert prepared.training is False
    torch.testing.assert_close(prepared(x), model(x))
    model.train()
    assert prepared.training is True

    # 4. Cast (.double()) invalidates and refreshes automatically.
    prepared.double()
    torch.testing.assert_close(prepared(x.double()), model(x.double()))

    # 5. Submodule replacement + rebind_state() refreshes automatically.
    replacement = nn.Linear(8, 16, dtype=torch.float64, device=device)
    model.nodes._modules["n_n0"] = replacement
    model.rebind_state()
    torch.testing.assert_close(prepared(x.double()), model(x.double()))

    # 6. Shallow & deep copies preserve verify="epoch".
    shallow = copy.copy(prepared)
    deep = copy.deepcopy(prepared)
    assert shallow.verify == "epoch" and deep.verify == "epoch"
    torch.testing.assert_close(shallow(x.double()), prepared(x.double()))
    torch.testing.assert_close(deep(x.double()), prepared(x.double()))


# ---------------------------------------------------------------------------
# 4. Compiled FlexAttention Training Parity (PyTorch >= 2.7)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_compiled_flex_attention_training_parity(dtype):
    torch.manual_seed(97)
    dtype_name = {torch.float32: "float32", torch.bfloat16: "bfloat16", torch.float16: "float16"}[dtype]
    src = "attention(4, head_dim=16, kv_heads=2, causal=True, window_size=13, logit_softcap=2.5, bias=False)"
    plan = resolve(src, input_shape=("B", 29, 64), output_shape=("B", 29, 64), dtype=dtype_name)
    model = build(plan, device="cuda:0", initialization_seed=5)
    ref = copy.deepcopy(model)
    prepared = model.prepare(pack=True, attention_backend="flex", verify="epoch")

    # Confirm flex_attention is actually traced into the compiled graph (not fallen back to None)!
    torch.compiler.reset()
    traced_code = []

    def spy_backend(gm, example_inputs):
        traced_code.append(gm.code)
        return gm.forward

    spy_compiled = torch.compile(prepared, backend=spy_backend, fullgraph=True)
    x_probe = torch.randn(2, 29, 64, device="cuda:0", dtype=dtype, requires_grad=True)
    spy_compiled(x_probe)
    assert any("flex_attention" in code for code in traced_code), "FlexAttention was not traced under torch.compile"

    # Full Inductor forward + backward input & parameter gradient parity
    torch.compiler.reset()
    model.zero_grad(set_to_none=True)
    ref.zero_grad(set_to_none=True)
    compiled = torch.compile(prepared, backend="inductor", fullgraph=True)
    x1 = torch.randn(2, 29, 64, device="cuda:0", dtype=dtype, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1 = compiled(x1)
    y2 = ref(x2)
    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(y1, y2, rtol=rtol, atol=atol)
    g = torch.randn_like(y1) / (y1.numel() ** 0.5)
    y1.backward(g)
    y2.backward(g)
    torch.testing.assert_close(x1.grad, x2.grad, rtol=rtol, atol=atol)
    for (n, p), (_, pr) in zip(model.named_parameters(), ref.named_parameters(), strict=True):
        torch.testing.assert_close(p.grad, pr.grad, rtol=rtol, atol=atol, msg=f"Flex compiled grad mismatch: {n}")
    torch.compiler.reset()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_compiled_custom_block_attention_training_parity():
    torch.manual_seed(103)
    owner = prepare_attention(nn.Identity(), backend="flex")

    def mask_mod(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & ((q_idx - kv_idx) < 11)

    def run_compiled_target(q, k, v):
        out = custom_block_attention(
            q, k, v, mask_mod=mask_mod, mask_key="test_win11", softcap=3.0, owner=owner
        )
        assert out is not None
        return out

    torch.compiler.reset()
    compiled = torch.compile(run_compiled_target, backend="inductor", fullgraph=True)
    q1 = torch.randn(2, 4, 24, 16, device="cuda:0", dtype=torch.bfloat16, requires_grad=True)
    k1 = torch.randn(2, 2, 24, 16, device="cuda:0", dtype=torch.bfloat16, requires_grad=True)
    v1 = torch.randn(2, 2, 24, 16, device="cuda:0", dtype=torch.bfloat16, requires_grad=True)
    q2, k2, v2 = [t.detach().clone().requires_grad_(True) for t in (q1, k1, v1)]

    y1 = compiled(q1, k1, v1)
    y2 = specialized_attention(q2, k2, v2, causal=True, window_size=11, softcap=3.0, owner=owner)
    assert y2 is not None
    torch.testing.assert_close(y1, y2, rtol=2e-2, atol=2e-2)
    g = torch.randn_like(y1)
    y1.backward(g)
    y2.backward(g)
    for a, e in zip((q1.grad, k1.grad, v1.grad), (q2.grad, k2.grad, v2.grad), strict=True):
        torch.testing.assert_close(a, e, rtol=3e-2, atol=3e-2)
    torch.compiler.reset()


# ---------------------------------------------------------------------------
# 5. End-to-End Recipe Training Zero-Sync & Parity (qwen3_next, deepseek_moe)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("recipe", ["qwen3_next_tiny", "deepseek_moe_tiny"])
def test_sota_recipes_zero_sync_and_packed_training_parity(recipe):
    torch.manual_seed(109)
    src = Path(f"examples/networks/{recipe}.hndl").read_text()
    plan = resolve(src, input_shape=("B", 32), output_shape=("B", 32, 256), input_dtype="int64", dtype="bfloat16")
    model = build(plan, device="cuda:0", initialization_seed=3)
    ref = copy.deepcopy(model)
    clear_packed(ref)
    prepared = model.prepare(pack=True, verify="epoch")
    ids = torch.randint(0, 256, (2, 32), device="cuda:0", dtype=torch.int64)

    def step():
        model.zero_grad(set_to_none=True)
        prepared(ids).float().square().mean().backward()

    _assert_zero_cuda_sync(step)

    model.zero_grad(set_to_none=True)
    ref.zero_grad(set_to_none=True)
    y1 = prepared(ids)
    y2 = ref(ids)
    torch.testing.assert_close(y1, y2, rtol=3e-2, atol=3e-2)
    g = torch.randn_like(y1) / (y1.numel() ** 0.5)
    y1.backward(g)
    y2.backward(g)
    for (n, p), (_, pr) in zip(model.named_parameters(), ref.named_parameters(), strict=True):
        if p.grad is not None or pr.grad is not None:
            torch.testing.assert_close(p.grad, pr.grad, rtol=5e-2, atol=5e-2, msg=f"{recipe} grad mismatch: {n}")


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_packed_linear_preserves_float64_under_autocast_and_meta():
    torch.manual_seed(111)
    from hndl.operators._packing import prepare_packed
    from hndl.operators.swiglu import SwiGLU

    layer = SwiGLU(32, True, D=16).to(device="cuda:0", dtype=torch.float64)
    ref = copy.deepcopy(layer)
    prepare_packed(layer)
    x = torch.randn(2, 8, 16, device="cuda:0", dtype=torch.float64, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y1 = layer(x)
        y2 = ref(x_ref)
    assert y1.dtype == torch.float64
    torch.testing.assert_close(y1, y2, rtol=1e-10, atol=1e-10)
    y1.sum().backward()
    y2.sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-10, atol=1e-10)

    # Verify double backward under AMP autocast preserves 2nd-order grads on x and weights.
    layer32 = SwiGLU(32, True, D=16).to(device="cuda:0", dtype=torch.float32)
    ref32 = copy.deepcopy(layer32)
    prepare_packed(layer32)
    xa = torch.randn(2, 4, 16, device="cuda:0", dtype=torch.float32, requires_grad=True)
    xa_ref = xa.detach().clone().requires_grad_(True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ya = layer32(xa)
        ya_ref = ref32(xa_ref)
        w = torch.randn_like(ya)
        (gxa, gwa) = torch.autograd.grad((ya * w).sum(), (xa, layer32.up.weight), create_graph=True)
        (gxa_r, gwa_r) = torch.autograd.grad((ya_ref * w).sum(), (xa_ref, ref32.up.weight), create_graph=True)
        d2_x = torch.autograd.grad((gxa.square().sum() + gwa.square().sum()), xa)[0]
        d2_x_r = torch.autograd.grad((gxa_r.square().sum() + gwa_r.square().sum()), xa_ref)[0]
    torch.testing.assert_close(d2_x, d2_x_r, rtol=5e-2, atol=5e-2)

    # Verify meta-device packed execution does not crash on autocast check.
    meta_layer = SwiGLU(32, True, D=16).to(device="meta", dtype=torch.float32)
    prepare_packed(meta_layer)
    xm = torch.empty(2, 8, 16, device="meta", dtype=torch.float32, requires_grad=True)
    ym = meta_layer(xm)
    assert ym.shape == (2, 8, 16) and ym.device.type == "meta"


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_compiled_flex_attention_falls_back_cleanly_under_fwad():
    torch.compiler.reset()
    torch.manual_seed(112)
    from torch.autograd import forward_ad

    class _Owner:
        _hndl_flex_attention = True

    owner = _Owner()
    q = torch.randn(1, 4, 16, 32, device="cuda:0", dtype=torch.float32)
    k = torch.randn(1, 4, 16, 32, device="cuda:0", dtype=torch.float32)
    v = torch.randn(1, 4, 16, 32, device="cuda:0", dtype=torch.float32)
    dq = torch.randn_like(q)

    def fn(q_in, dq_in, k_in, v_in):
        with forward_ad.dual_level():
            qd = forward_ad.make_dual(q_in, dq_in)
            out = specialized_attention(qd, k_in, v_in, causal=True, window_size=8, softcap=30.0, owner=owner)
            return out

    compiled = torch.compile(fn, fullgraph=True)
    assert compiled(q, dq, k, v) is None
    torch.compiler.reset()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("expert_kind", ["swiglu", "mlp"])
def test_moe_sparse_cuda_fwad_and_autocast_double_backward(expert_kind):
    from torch.autograd import forward_ad

    torch.manual_seed(113)
    moe_sparse = MixtureOfExperts(
        4, 32, 2, "silu", D=16, expert_kind=expert_kind, bias=True
    ).cuda().configure_dispatch("sparse")
    moe_dense = copy.deepcopy(moe_sparse).configure_dispatch("dense")

    # 1a: Forward-mode AD (dual_level + torch.func.jvp outer bwd) parity on CUDA sparse _RoutedLinear
    x = torch.randn(2, 6, 16, device="cuda:0", dtype=torch.float32)
    dx = torch.randn_like(x)
    with forward_ad.dual_level():
        xd = forward_ad.make_dual(x, dx)
        p_s, t_s = forward_ad.unpack_dual(moe_sparse(xd))
        p_d, t_d = forward_ad.unpack_dual(moe_dense(xd))
    torch.testing.assert_close(p_s, p_d, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(t_s, t_d, rtol=1e-4, atol=1e-4)

    xj_s = x.detach().clone().requires_grad_(True)
    xj_d = x.detach().clone().requires_grad_(True)
    out_js, dout_js = torch.func.jvp(moe_sparse, (xj_s,), (dx,))
    out_jd, dout_jd = torch.func.jvp(moe_dense, (xj_d,), (dx,))
    torch.testing.assert_close(out_js, out_jd, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(dout_js, dout_jd, rtol=1e-4, atol=1e-4)
    dout_js.square().mean().backward()
    dout_jd.square().mean().backward()
    torch.testing.assert_close(xj_s.grad, xj_d.grad, rtol=1e-4, atol=1e-4)

    # 1c: torch.compile(fullgraph=True) on CUDA sparse MoE remains graph-break free
    torch.compiler.reset()
    try:
        cm = torch.compile(moe_sparse, fullgraph=True)
        xc = x.detach().clone().requires_grad_(True)
        xc_d = x.detach().clone().requires_grad_(True)
        yc = cm(xc)
        yd_c = moe_dense(xc_d)
        torch.testing.assert_close(yc, yd_c, rtol=1e-4, atol=1e-4)
        yc.sum().backward()
        yd_c.sum().backward()
        torch.testing.assert_close(xc.grad, xc_d.grad, rtol=1e-4, atol=1e-4)
    finally:
        torch.compiler.reset()

    # 1b: 2nd-order backward (create_graph=True) under bf16 autocast across x and ALL params
    xs = torch.randn(2, 6, 16, device="cuda:0", dtype=torch.float32, requires_grad=True)
    xd2 = xs.detach().clone().requires_grad_(True)
    w = torch.randn_like(xs)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ys = moe_sparse(xs)
        yd = moe_dense(xd2)
        (gxs,) = torch.autograd.grad((ys * w).sum(), xs, create_graph=True)
        (gxd,) = torch.autograd.grad((yd * w).sum(), xd2, create_graph=True)
        loss_s = gxs.square().mean()
        loss_d = gxd.square().mean()
    grads_s = torch.autograd.grad(loss_s, [xs, *moe_sparse.parameters()], allow_unused=True)
    grads_d = torch.autograd.grad(loss_d, [xd2, *moe_dense.parameters()], allow_unused=True)
    names = ["x", *(n for n, _ in moe_sparse.named_parameters())]
    for name, gs, gd in zip(names, grads_s, grads_d, strict=True):
        if gs is None and gd is None:
            continue
        assert gs is not None and gd is not None, f"missing 2nd-order grad for {name}"
        torch.testing.assert_close(gs, gd, rtol=5e-2, atol=5e-2, msg=f"2nd-order autocast mismatch on {name}")


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_compiled_packed_storage_reassignment_and_frozen_version_guard():
    torch.manual_seed(114)
    src = """
    x = swiglu(x, hidden=32, bias=True)
    """
    plan = resolve(src, input_shape=("B", 8, 16), output_shape=("B", 8, 16), dtype="float32")
    model = build(plan, device="cuda:0", initialization_seed=2)
    prep = model.prepare(pack=True)
    x = torch.randn(2, 8, 16, device="cuda:0", dtype=torch.float32)

    # Warm packed layout, then reassign .data before compiling -> must NOT use stale packed storage.
    _ = prep(x)
    model.nodes["n_n0"].gate.weight.data = torch.zeros_like(model.nodes["n_n0"].gate.weight)
    torch.compiler.reset()
    try:
        compiled = torch.compile(prep, fullgraph=True)
        y_compiled = compiled(x)
        y_eager = model(x)
        torch.testing.assert_close(y_compiled, y_eager, rtol=1e-5, atol=1e-5)
    finally:
        torch.compiler.reset()

    # Frozen weights + x.requires_grad=True under torch.compile must still catch in-place mutation.
    model2 = build(plan, device="cuda:0", initialization_seed=3)
    for p in model2.parameters():
        p.requires_grad_(False)
    prep2 = model2.prepare(pack=True)
    xg = torch.randn(2, 8, 16, device="cuda:0", dtype=torch.float32, requires_grad=True)
    torch.compiler.reset()
    try:
        compiled2 = torch.compile(prep2, fullgraph=True)
        y2 = compiled2(xg)
        model2.nodes["n_n0"].gate.weight.add_(1.0)
        with pytest.raises(RuntimeError, match="inplace operation"):
            y2.sum().backward()
    finally:
        torch.compiler.reset()


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_ark_attention_multi_step_cached_decode_past_kv_cap_zero_sync():
    torch.manual_seed(115)
    layer = ArkAttention(
        heads=4, kv_heads=2, head_dim=8, target_kv_ratio=0.1, chunk_size=8, D=32
    ).cuda().eval()
    x = torch.randn(2, 16, 32, device="cuda:0", dtype=torch.float32)
    with torch.no_grad():
        expected = layer(x)

    cache = InferenceCache(max_seq_len=16)

    def decode_all():
        outs = []
        with torch.no_grad():
            for t in range(16):
                outs.append(layer(x[:, t : t + 1], cache=cache, node_id="ark"))
        return torch.cat(outs, dim=1)

    # Warm initial cache allocation outside sync check? No — even the full 16-step decode
    # (starting at kv_cap=2 and growing past kv_cap=2, 4, 8 to 16) must have ZERO host syncs!
    torch.cuda.synchronize()
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        actual = decode_all()
    finally:
        torch.cuda.set_sync_debug_mode(prev)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_delta_scan_and_ema_scan_stay_fp32_on_cuda_training_shapes():
    from hndl.operators.delta_scan import _needs_fp64_delta
    from hndl.operators.ema_scan import _needs_fp64_ema

    q = torch.randn(4, 64, 128, device="cuda:0", dtype=torch.float32)
    k = torch.randn(4, 64, 128, device="cuda:0", dtype=torch.float32)
    beta = torch.sigmoid(torch.randn(4, 64, 4, device="cuda:0", dtype=torch.float32))
    assert not _needs_fp64_delta(q, k, beta, None, 4)

    x = torch.randn(4, 64, 128, device="cuda:0", dtype=torch.float32)
    alpha = torch.sigmoid(torch.randn(4, 64, 128, device="cuda:0", dtype=torch.float32))
    assert not _needs_fp64_ema(x, alpha)
