"""Exhaustive parity, zero-sync, compile, and edge-case tests for fused Triton MoE."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.autograd.forward_ad as fwAD
from torch.nn import functional as F

from hndl import resolve
from hndl.kernels import configure_kernels
from hndl.kernels._triton_moe import can_use_triton_moe, fused_moe_routing
from hndl.operators._packing import prepare_packed
from hndl.operators.moe import MixtureOfExperts, _reference
from hndl.torch import build

CUDA_AVAILABLE = torch.cuda.is_available()
pytestmark_cuda = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required for Triton MoE tests")


def _init_random_moe(
    *,
    experts=6,
    hidden=32,
    top_k=2,
    activation="gelu",
    d_model=16,
    expert_kind="swiglu",
    bias=True,
    scoring="softmax",
    routed_scaling_factor=1.0,
    weight_position="post",
    device="cuda:0",
    dtype=torch.float32,
    seed=123,
) -> MixtureOfExperts:
    torch.manual_seed(seed)
    mod = MixtureOfExperts(
        experts=experts,
        hidden=hidden,
        top_k=top_k,
        activation=activation,
        D=d_model,
        expert_kind=expert_kind,
        bias=bias,
        scoring=scoring,
        routed_scaling_factor=routed_scaling_factor,
        weight_position=weight_position,
    ).to(device=device, dtype=dtype)
    with torch.no_grad():
        init_std = min(0.2, 1.0 / (max(d_model, hidden) ** 0.5))
        for p in mod.parameters():
            p.normal_(std=init_std)
    return mod


def _tols(dtype: torch.dtype) -> tuple[dict, dict]:
    if dtype == torch.float32:
        return {"atol": 2e-4, "rtol": 2e-4}, {"atol": 5e-4, "rtol": 5e-4}
    if dtype == torch.float16:
        return {"atol": 2e-2, "rtol": 2e-2}, {"atol": 4e-2, "rtol": 4e-2}
    return {"atol": 4e-2, "rtol": 4e-2}, {"atol": 6e-2, "rtol": 6e-2}


def _assert_fwd_bwd_parity(mod: MixtureOfExperts, x: torch.Tensor, *, dtype: torch.dtype, non_contig_grad: bool = False):
    ref = copy.deepcopy(mod)
    x_ref = x.detach().clone().requires_grad_(x.requires_grad)

    out = mod(x)
    out_ref = _reference(ref)(x_ref)

    fwd_tol, grad_tol = _tols(dtype)
    torch.testing.assert_close(out, out_ref, **fwd_tol)

    if non_contig_grad:
        raw_g = torch.randn(*out.shape[:-1], out.shape[-1] * 2, device=out.device, dtype=out.dtype)
        grad_out = raw_g[..., ::2]
        out.backward(grad_out)
        out_ref.backward(grad_out)
    else:
        out.float().square().mean().backward()
        out_ref.float().square().mean().backward()

    if x.requires_grad:
        torch.testing.assert_close(x.grad, x_ref.grad, **grad_tol)
    else:
        assert x.grad is None

    for (name, p), (_, q) in zip(mod.named_parameters(), ref.named_parameters(), strict=True):
        if p.requires_grad:
            assert p.grad is not None and q.grad is not None, f"missing grad for {name}"
            torch.testing.assert_close(p.grad, q.grad, **grad_tol, msg=f"grad mismatch for {name}")
        else:
            assert p.grad is None, f"unexpected grad for frozen {name}"


# ==============================================================================
# 1. Exhaustive End-to-End Parity Against MixtureOfExperts._reference
# ==============================================================================


@pytestmark_cuda
@pytest.mark.parametrize("expert_kind", ["mlp", "swiglu"])
@pytest.mark.parametrize("scoring", ["softmax", "sigmoid"])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("weight_position", ["post", "pre"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_fused_moe_full_matrix_fwd_bwd_parity(expert_kind, scoring, bias, weight_position, dtype):
    mod = _init_random_moe(
        experts=6,
        hidden=48,
        top_k=2,
        activation="gelu",
        d_model=32,
        expert_kind=expert_kind,
        bias=bias,
        scoring=scoring,
        routed_scaling_factor=1.5 if weight_position == "pre" else 0.75,
        weight_position=weight_position,
        dtype=dtype,
        seed=11,
    )
    x = torch.randn(3, 11, 32, device="cuda:0", dtype=dtype, requires_grad=True)
    _assert_fwd_bwd_parity(mod, x, dtype=dtype)


@pytestmark_cuda
@pytest.mark.parametrize("activation", ["gelu", "gelu_tanh", "relu", "silu"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_moe_all_mlp_activations(activation, dtype):
    mod = _init_random_moe(
        experts=8, hidden=64, top_k=2, activation=activation, d_model=32,
        expert_kind="mlp", bias=True, dtype=dtype, seed=21,
    )
    x = torch.randn(4, 13, 32, device="cuda:0", dtype=dtype, requires_grad=True)
    _assert_fwd_bwd_parity(mod, x, dtype=dtype)


@pytestmark_cuda
@pytest.mark.parametrize("experts,top_k", [(1, 1), (4, 1), (6, 2), (6, 4), (4, 4), (16, 2)])
@pytest.mark.parametrize("expert_kind", ["mlp", "swiglu"])
def test_fused_moe_top_k_variants(experts, top_k, expert_kind):
    mod = _init_random_moe(
        experts=experts, hidden=32, top_k=top_k, d_model=24,
        expert_kind=expert_kind, bias=True, dtype=torch.float32, seed=31,
    )
    x = torch.randn(2, 17, 24, device="cuda:0", requires_grad=True)
    _assert_fwd_bwd_parity(mod, x, dtype=torch.float32)


@pytestmark_cuda
@pytest.mark.parametrize("shape_cfg", [
    (1, 1, 7, 13),       # single token, tiny prime dims
    (2, 7, 11, 17),      # odd prime dims, non-16-aligned
    (2, 33, 63, 130),    # odd sequence and non-power-of-2 widths
    (1, 130, 768, 512),  # realistic non-power-of-2 D=768
    (2, 5, 1536, 256),   # D > BLOCK_D=1024 (multi-block permute/unpermute D-loop)
    (2, 5, 64, 1536),    # H > BLOCK_H=1024 (multi-block SwiGLU H-loop)
])
@pytest.mark.parametrize("expert_kind", ["mlp", "swiglu"])
def test_fused_moe_odd_and_large_dims(shape_cfg, expert_kind):
    b, t, d, h = shape_cfg
    mod = _init_random_moe(
        experts=5, hidden=h, top_k=2, d_model=d,
        expert_kind=expert_kind, bias=True, dtype=torch.float32, seed=41,
    )
    x = torch.randn(b, t, d, device="cuda:0", requires_grad=True)
    _assert_fwd_bwd_parity(mod, x, dtype=torch.float32)


@pytestmark_cuda
@pytest.mark.parametrize("expert_kind", ["mlp", "swiglu"])
@pytest.mark.parametrize("pattern", ["middle_only", "edges_only", "single_expert", "skewed"])
def test_fused_moe_empty_experts_and_unbalanced_routing(expert_kind, pattern):
    top_k = 1 if pattern in ("middle_only", "single_expert") else 2
    mod = _init_random_moe(
        experts=8, hidden=48, top_k=top_k, d_model=24,
        expert_kind=expert_kind, bias=True, dtype=torch.float32, seed=51,
    )
    with torch.no_grad():
        mod.router.weight.zero_()
        if pattern == "middle_only":
            mod.router.weight[4].fill_(10.0)
            active = {4}
        elif pattern == "single_expert":
            mod.router.weight[0].fill_(10.0)
            active = {0}
        elif pattern == "edges_only":
            mod.router.weight[0].fill_(10.0)
            mod.router.weight[7].fill_(8.0)
            active = {0, 7}
        else:
            mod.router.weight[1, 0] = 20.0
            mod.router.weight[5, 1] = 10.0
            mod.router.weight[3, 1] = -10.0
            active = {1, 3, 5}

    x = torch.rand(32, 24, device="cuda:0") + 0.5
    if pattern == "skewed":
        x[:26, 1] = 2.0
        x[26:, 1] = -2.0
    x.requires_grad_(True)

    _assert_fwd_bwd_parity(mod, x, dtype=torch.float32)
    for idx, expert in enumerate(mod.experts):
        if idx not in active:
            for p in expert.parameters():
                assert p.grad is None or p.grad.abs().max().item() == 0.0


@pytestmark_cuda
@pytest.mark.parametrize("shape", [(0, 16), (0, 4, 16), (2, 0, 16)])
def test_fused_moe_empty_batch(shape):
    mod = _init_random_moe(experts=4, hidden=32, top_k=2, d_model=16, expert_kind="swiglu", bias=True)
    x = torch.randn(shape, device="cuda:0", requires_grad=True)
    out = mod(x)
    assert out.shape == shape
    out.sum().backward()
    assert x.grad is not None and x.grad.shape == shape


@pytestmark_cuda
def test_fused_moe_non_contiguous_inputs_and_grads():
    mod = _init_random_moe(experts=6, hidden=48, top_k=2, d_model=24, expert_kind="swiglu", bias=True, seed=61)
    raw_x = torch.randn(3, 9, 48, device="cuda:0")
    x = raw_x[:, :, ::2].detach().requires_grad_(True)
    assert not x.is_contiguous()
    _assert_fwd_bwd_parity(mod, x, dtype=torch.float32, non_contig_grad=True)


@pytestmark_cuda
@pytest.mark.parametrize("weight_position", ["post", "pre"])
def test_fused_moe_mixed_frozen_parameters(weight_position):
    # Case 1: frozen gate.weight, up.bias, down.weight; unfrozen gate.bias, up.weight, down.bias, router, x
    mod = _init_random_moe(
        experts=6, hidden=32, top_k=2, d_model=16,
        expert_kind="swiglu", bias=True, weight_position=weight_position, seed=71,
    )
    for e in mod.experts:
        e.gate.weight.requires_grad_(False)
        e.up.bias.requires_grad_(False)
        e.down.weight.requires_grad_(False)
    x = torch.randn(3, 7, 16, device="cuda:0", requires_grad=True)
    _assert_fwd_bwd_parity(mod, x, dtype=torch.float32)

    # Case 2: frozen x and router; only experts train
    mod2 = _init_random_moe(
        experts=6, hidden=32, top_k=2, d_model=16,
        expert_kind="swiglu", bias=True, weight_position=weight_position, seed=72,
    )
    mod2.router.weight.requires_grad_(False)
    x2 = torch.randn(3, 7, 16, device="cuda:0", requires_grad=False)
    _assert_fwd_bwd_parity(mod2, x2, dtype=torch.float32)

    # Case 3: all experts frozen; only router and x train
    mod3 = _init_random_moe(
        experts=6, hidden=32, top_k=2, d_model=16,
        expert_kind="mlp", bias=True, weight_position=weight_position, seed=73,
    )
    for e in mod3.experts:
        for p in e.parameters():
            p.requires_grad_(False)
    x3 = torch.randn(3, 7, 16, device="cuda:0", requires_grad=True)
    _assert_fwd_bwd_parity(mod3, x3, dtype=torch.float32)


@pytestmark_cuda
@pytest.mark.parametrize("amp_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("weight_position", ["post", "pre"])
def test_fused_moe_autocast_parity(amp_dtype, weight_position):
    mod = _init_random_moe(
        experts=6, hidden=48, top_k=2, d_model=32,
        expert_kind="swiglu", bias=True, weight_position=weight_position,
        dtype=torch.float32, seed=81,
    )
    ref = copy.deepcopy(mod)
    configure_kernels(ref, "reference")
    x = torch.randn(3, 9, 32, device="cuda:0", dtype=torch.float32, requires_grad=True)
    xr = x.detach().clone().requires_grad_()

    with torch.amp.autocast("cuda", dtype=amp_dtype):
        out = mod(x)
        out_ref = ref(xr)
    assert out.dtype == amp_dtype
    torch.testing.assert_close(out, out_ref, atol=4e-2, rtol=4e-2)

    out.float().square().mean().backward()
    out_ref.float().square().mean().backward()
    torch.testing.assert_close(x.grad, xr.grad, atol=6e-2, rtol=6e-2)
    for (name, p), (_, q) in zip(mod.named_parameters(), ref.named_parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, atol=6e-2, rtol=6e-2, msg=name)


@pytestmark_cuda
def test_fused_moe_multistep_adamw_and_packed_state_dict_parity():
    mod = _init_random_moe(experts=8, hidden=48, top_k=2, d_model=32, expert_kind="swiglu", bias=True, seed=91)
    ref = copy.deepcopy(mod)
    keys_before = tuple(mod.state_dict().keys())
    prepare_packed(mod)
    assert tuple(mod.state_dict().keys()) == keys_before

    opt = torch.optim.AdamW(mod.parameters(), lr=1e-2)
    opt_ref = torch.optim.AdamW(ref.parameters(), lr=1e-2)

    for step in range(5):
        torch.manual_seed(1000 + step)
        x = torch.randn(4, 10, 32, device="cuda:0", requires_grad=True)
        xr = x.detach().clone().requires_grad_()
        opt.zero_grad(set_to_none=True)
        opt_ref.zero_grad(set_to_none=True)
        y = mod(x)
        yr = _reference(ref)(xr)
        torch.testing.assert_close(y, yr, atol=5e-4, rtol=5e-4)
        y.square().mean().backward()
        yr.square().mean().backward()
        opt.step()
        opt_ref.step()

    for (name, p), (_, q) in zip(mod.named_parameters(), ref.named_parameters(), strict=True):
        torch.testing.assert_close(p, q, atol=1e-3, rtol=1e-3, msg=f"weight drift for {name}")


# ==============================================================================
# 2. Standalone torch.library.custom_op Unit Tests
# ==============================================================================


@pytestmark_cuda
@pytest.mark.parametrize("scale_by_weight", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_custom_op_permute_and_unpermute_exact_autograd(scale_by_weight, dtype):
    torch.manual_seed(101)
    n, d, num_experts, top_k = 37, 63, 7, 3
    x = torch.randn(n, d, device="cuda:0", dtype=dtype, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    logits = torch.randn(n, num_experts, device="cuda:0", dtype=dtype)
    vals, indices = torch.topk(logits, top_k, dim=-1)
    weights = torch.softmax(vals, dim=-1).detach().requires_grad_(True)
    weights_ref = weights.detach().clone().requires_grad_()

    offsets, inv_order, sort_order = fused_moe_routing(indices, num_experts)
    # Verify routing_meta against torch.sort + searchsorted
    flat_ids = indices.reshape(-1)
    s_ids, s_ord = torch.sort(flat_ids)
    expected_offs = torch.searchsorted(s_ids, torch.arange(num_experts, device="cuda:0"), right=True, out_int32=True)
    torch.testing.assert_close(offsets, expected_offs)
    assert torch.equal(inv_order[sort_order.long()], torch.arange(n * top_k, device="cuda:0", dtype=torch.int32))

    # Forward + backward via custom_ops
    routed = torch.ops.hndl.moe_permute(
        x, sort_order, inv_order, weights.reshape(-1) if scale_by_weight else None, top_k
    )
    out = torch.ops.hndl.moe_unpermute(
        routed * 0.5 + 0.1,
        sort_order,
        inv_order,
        None if scale_by_weight else weights.reshape(-1),
        top_k,
        1.75,
    )

    # Exact PyTorch reference
    tok_ids = torch.div(sort_order.long(), top_k, rounding_mode="floor")
    w_sorted = weights_ref.reshape(-1)[sort_order.long()]
    routed_ref = x_ref[tok_ids]
    if scale_by_weight:
        routed_ref = routed_ref * w_sorted.to(routed_ref.dtype).unsqueeze(-1)
    y_ref = routed_ref * 0.5 + 0.1
    if not scale_by_weight:
        y_ref = y_ref * w_sorted.to(y_ref.dtype).unsqueeze(-1)
    out_ref = x_ref.new_zeros((n, d)).index_add(0, tok_ids, y_ref) * 1.75

    fwd_tol, grad_tol = _tols(dtype)
    torch.testing.assert_close(out, out_ref, **fwd_tol)

    g = torch.randn_like(out)
    out.backward(g)
    out_ref.backward(g)
    torch.testing.assert_close(x.grad, x_ref.grad, **grad_tol)
    torch.testing.assert_close(weights.grad, weights_ref.grad, **grad_tol)


@pytestmark_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_custom_op_grouped_gate_up_swiglu_and_gemm(dtype):
    torch.manual_seed(102)
    m, d, h, e = 128, 37, 53, 6
    x = torch.randn(m, d, device="cuda:0", dtype=dtype, requires_grad=True)
    wg = torch.randn(e, h, d, device="cuda:0", dtype=dtype) * 0.2
    wu = torch.randn(e, h, d, device="cuda:0", dtype=dtype) * 0.2
    wd = torch.randn(e, d, h, device="cuda:0", dtype=dtype) * 0.2
    bg = torch.randn(e, h, device="cuda:0", dtype=dtype) * 0.1
    bu = torch.randn(e, h, device="cuda:0", dtype=dtype) * 0.1
    bd = torch.randn(e, d, device="cuda:0", dtype=dtype) * 0.1
    for t in (wg, wu, wd, bg, bu, bd):
        t.requires_grad_(True)

    xr = x.detach().clone().requires_grad_()
    wgr, wur, wdr = [t.detach().clone().requires_grad_() for t in (wg, wu, wd)]
    bgr, bur, bdr = [t.detach().clone().requires_grad_() for t in (bg, bu, bd)]

    eids = torch.randint(0, e, (m,), device="cuda:0").sort().values
    eids[eids == 2] = 3  # guarantee empty expert 2
    offs = torch.searchsorted(eids, torch.arange(e, device="cuda:0"), right=True, out_int32=True)

    gu = torch.ops.hndl.moe_grouped_gate_up(x, wg, wu, bg, bu, offs)
    hid = torch.ops.hndl.moe_fused_swiglu(gu)
    out = torch.ops.hndl.moe_grouped_gemm(hid, wd, bd, offs)

    # Exact per-expert reference
    parts = []
    offs_cpu = offs.tolist()
    prev = 0
    for idx in range(e):
        end = offs_cpu[idx]
        if end > prev:
            xe = xr[prev:end]
            ge = F.linear(xe, wgr[idx], bgr[idx])
            ue = F.linear(xe, wur[idx], bur[idx])
            parts.append(F.linear(F.silu(ge) * ue, wdr[idx], bdr[idx]))
        prev = end
    out_ref = torch.cat(parts, dim=0)

    fwd_tol, grad_tol = _tols(dtype)
    torch.testing.assert_close(out, out_ref, **fwd_tol)

    g = torch.randn_like(out)
    out.backward(g)
    out_ref.backward(g)
    torch.testing.assert_close(x.grad, xr.grad, **grad_tol)
    for t, tr in ((wg, wgr), (wu, wur), (wd, wdr), (bg, bgr), (bu, bur), (bd, bdr)):
        torch.testing.assert_close(t.grad, tr.grad, **grad_tol)
        assert t.grad[2].abs().max().item() == 0.0


# ==============================================================================
# 3. Zero-Sync Enforcement & CUDA Graph Capture
# ==============================================================================


@pytestmark_cuda
@pytest.mark.parametrize("expert_kind", ["mlp", "swiglu"])
@pytest.mark.parametrize("dispatch", ["auto", "sparse"])
@pytest.mark.parametrize("weight_position", ["post", "pre"])
def test_fused_moe_zero_host_sync_fwd_and_bwd(expert_kind, dispatch, weight_position):
    mod = _init_random_moe(
        experts=8, hidden=64, top_k=2, d_model=32,
        expert_kind=expert_kind, bias=True, weight_position=weight_position,
        dtype=torch.bfloat16, seed=111,
    )
    mod.configure_dispatch(dispatch)
    x = torch.randn(4, 16, 32, device="cuda:0", dtype=torch.bfloat16, requires_grad=True)

    # Warmup Triton compilation outside strict sync check
    for _ in range(2):
        mod.zero_grad(set_to_none=True)
        x.grad = None
        mod(x).float().square().mean().backward()
    torch.cuda.synchronize()

    torch.cuda.set_sync_debug_mode("error")
    try:
        mod.zero_grad(set_to_none=True)
        x.grad = None
        out = mod(x)
        out.float().square().mean().backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    assert x.grad is not None and x.grad.isfinite().all()


@pytestmark_cuda
def test_fused_moe_cuda_graph_capture_training():
    mod = _init_random_moe(
        experts=8, hidden=64, top_k=2, d_model=32,
        expert_kind="swiglu", bias=True, dtype=torch.bfloat16, seed=121,
    )
    static_x = torch.randn(4, 16, 32, device="cuda:0", dtype=torch.bfloat16, requires_grad=True)

    # Warmup on side stream before capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            mod.zero_grad(set_to_none=True)
            static_x.grad = None
            mod(static_x).float().square().mean().backward()
    torch.cuda.current_stream().wait_stream(s)

    # Reference eager step on cloned input
    ref_mod = copy.deepcopy(mod)
    ref_x = static_x.detach().clone().requires_grad_(True)
    ref_out = ref_mod(ref_x)
    ref_out.float().square().mean().backward()

    # Capture forward + backward in a CUDA Graph
    mod.zero_grad(set_to_none=True)
    static_x.grad = None
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_out = mod(static_x)
        static_out.float().square().mean().backward()

    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(static_out, ref_out, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(static_x.grad, ref_x.grad, atol=1e-3, rtol=1e-3)


# ==============================================================================
# 4. torch.compile(fullgraph=True), Hooks, Export, Higher-Order AD, CPU & MoEBlock
# ==============================================================================


@pytestmark_cuda
@pytest.mark.parametrize("expert_kind", ["mlp", "swiglu"])
@pytest.mark.parametrize("weight_position", ["post", "pre"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backend", ["eager", "inductor"])
def test_fused_moe_torch_compile_fullgraph_training(expert_kind, weight_position, dtype, backend):
    torch._dynamo.reset()
    mod = _init_random_moe(
        experts=6, hidden=48, top_k=2, d_model=32,
        expert_kind=expert_kind, bias=True, weight_position=weight_position,
        dtype=dtype, seed=131,
    )
    ref = copy.deepcopy(mod)
    x = torch.randn(3, 10, 32, device="cuda:0", dtype=dtype, requires_grad=True)
    xr = x.detach().clone().requires_grad_()

    compiled = torch.compile(mod, backend=backend, fullgraph=True)
    out = compiled(x)
    out_ref = _reference(ref)(xr)

    fwd_tol, grad_tol = _tols(dtype)
    torch.testing.assert_close(out, out_ref, **fwd_tol)

    out.float().square().mean().backward()
    out_ref.float().square().mean().backward()
    torch.testing.assert_close(x.grad, xr.grad, **grad_tol)
    for (name, p), (_, q) in zip(mod.named_parameters(), ref.named_parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, **grad_tol, msg=name)


@pytestmark_cuda
def test_fused_moe_torch_compile_dynamic_shapes_fullgraph():
    torch._dynamo.reset()
    mod = _init_random_moe(
        experts=6, hidden=48, top_k=2, d_model=32,
        expert_kind="swiglu", bias=True, dtype=torch.bfloat16, seed=141,
    )
    compiled = torch.compile(mod, fullgraph=True, dynamic=True)
    for b, t in [(2, 7), (4, 15), (3, 11)]:
        mod.zero_grad(set_to_none=True)
        x = torch.randn(b, t, 32, device="cuda:0", dtype=torch.bfloat16, requires_grad=True)
        out = compiled(x)
        ref = _reference(mod)(x.detach())
        torch.testing.assert_close(out, ref, atol=4e-2, rtol=4e-2)
        out.float().square().mean().backward()
        assert x.grad is not None and x.grad.isfinite().all()


@pytestmark_cuda
@pytest.mark.parametrize("dispatch", ["auto", "sparse", "padded", "dense"])
def test_fused_moe_all_dispatch_modes_and_hooks(dispatch):
    mod = _init_random_moe(experts=4, hidden=32, top_k=2, d_model=16, expert_kind="swiglu", bias=True, seed=151)
    mod.configure_dispatch(dispatch)
    x = torch.randn(3, 8, 16, device="cuda:0", requires_grad=True)
    _assert_fwd_bwd_parity(mod, x, dtype=torch.float32)

    # Hook fallback must trigger on forward hook even in auto/sparse dispatch
    calls = []
    h = mod.experts[0].down.register_forward_hook(lambda m, args, out: (calls.append(1), out)[1])
    try:
        mod.zero_grad(set_to_none=True)
        x.grad = None
        with torch.no_grad():
            mod.router.weight.zero_()
            mod.router.weight[0].fill_(10.0)
        y = mod(x)
        assert len(calls) == 1
        torch.testing.assert_close(y, _reference(mod)(x.detach()), atol=2e-4, rtol=2e-4)
    finally:
        h.remove()


@pytestmark_cuda
@pytest.mark.parametrize("expert_kind,activation", [
    ("swiglu", "silu"),
    ("mlp", "gelu"),
    ("mlp", "gelu_tanh"),
    ("mlp", "relu"),
    ("mlp", "silu"),
])
@pytest.mark.parametrize("weight_position", ["post", "pre"])
@pytest.mark.parametrize("bias", [True, False])
def test_fused_moe_double_backward_raw_create_graph_exact_parity(expert_kind, activation, weight_position, bias):
    """Verify exact 2nd-order gradients on x, router, and all expert weights & biases."""
    mod = _init_random_moe(
        experts=4,
        hidden=24,
        top_k=2,
        activation=activation,
        d_model=16,
        expert_kind=expert_kind,
        bias=bias,
        routed_scaling_factor=1.5,
        weight_position=weight_position,
        dtype=torch.float32,
        seed=155,
    )
    ref = copy.deepcopy(mod)
    x = torch.randn(2, 5, 16, device="cuda:0", requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    w_loss = torch.randn_like(x)

    y = mod(x)
    yr = _reference(ref)(xr)
    gx = torch.autograd.grad((y * w_loss).sum(), x, create_graph=True)[0]
    gxr = torch.autograd.grad((yr * w_loss).sum(), xr, create_graph=True)[0]
    torch.testing.assert_close(gx, gxr, atol=1e-4, rtol=1e-4)

    grads = torch.autograd.grad(gx.square().mean(), [x, *mod.parameters()], allow_unused=True)
    grads_ref = torch.autograd.grad(gxr.square().mean(), [xr, *ref.parameters()], allow_unused=True)
    names = ["x"] + [n for n, _ in mod.named_parameters()]
    for name, g, gr in zip(names, grads, grads_ref, strict=True):
        g_val = torch.zeros_like(gr) if (g is None and gr is not None) else g
        gr_val = torch.zeros_like(g) if (gr is None and g is not None) else gr
        if g_val is not None:
            torch.testing.assert_close(
                g_val,
                gr_val,
                atol=1e-4,
                rtol=2e-4,
                msg=f"2nd-order grad mismatch for {name} ({expert_kind}/{activation}/{weight_position}/bias={bias})",
            )


@pytestmark_cuda
def test_fused_moe_higher_order_ad_grad_block_jvp_block_and_fp64_fallback():
    # 1. Double backward via input_grad (grad_block) — verify x AND all parameters (router + expert weights & biases)
    for kind in ("swiglu", "mlp"):
        for wp in ("post", "pre"):
            src_g = f"""
            def energy(h):
                h = moe(h, 4, 24, top_k=2, expert_kind="{kind}", bias=True, weight_position="{wp}")
                return mean(mul(h, h), dim=2, keepdim=True)

            e, gx = input_grad(energy, x)
            out = gx
            """
            plan_g = resolve(src_g, input_shape=("B", 6, 16), output_shape=("B", 6, 16))
            mg = build(plan_g, device="cuda:0", initialization_seed=5)
            mg_ref = copy.deepcopy(mg)
            configure_kernels(mg_ref, "reference")
            for m in mg_ref.modules():
                if isinstance(m, MixtureOfExperts):
                    m.configure_dispatch("dense")
            xg = torch.randn(2, 6, 16, device="cuda:0", requires_grad=True)
            xgr = xg.detach().clone().requires_grad_()
            yg = mg(x=xg)["output"]
            ygr = mg_ref(x=xgr)["output"]
            torch.testing.assert_close(yg, ygr, atol=1e-4, rtol=1e-4)
            yg.square().mean().backward()
            ygr.square().mean().backward()
            torch.testing.assert_close(xg.grad, xgr.grad, atol=1e-4, rtol=2e-4, msg=f"grad_block x {kind}/{wp}")
            for (name, p), (_, q) in zip(mg.named_parameters(), mg_ref.named_parameters(), strict=True):
                assert (p.grad is None) == (q.grad is None), f"grad_block {kind}/{wp} {name}"
                if p.grad is not None:
                    torch.testing.assert_close(p.grad, q.grad, atol=1e-4, rtol=2e-4, msg=f"grad_block {kind}/{wp} {name}")

    # 2. Forward-mode AD via jvp_block
    src_j = """
    def fn(h):
        return moe(h, 4, 32, top_k=2, expert_kind="swiglu", bias=True)

    y, dy = jvp(fn, x, v)
    out = add(y, dy)
    """
    plan_j = resolve(src_j, input_shape={"x": ("B", 6, 16), "v": ("B", 6, 16)}, output_shape=("B", 6, 16))
    mj = build(plan_j, device="cuda:0", initialization_seed=5)
    mj_ref = copy.deepcopy(mj)
    configure_kernels(mj_ref, "reference")
    for m in mj_ref.modules():
        if isinstance(m, MixtureOfExperts):
            m.configure_dispatch("dense")
    xj = torch.randn(2, 6, 16, device="cuda:0", requires_grad=True)
    vj = torch.randn(2, 6, 16, device="cuda:0", requires_grad=True)
    xjr = xj.detach().clone().requires_grad_()
    vjr = vj.detach().clone().requires_grad_()
    yj = mj(x=xj, v=vj)["output"]
    yjr = mj_ref(x=xjr, v=vjr)["output"]
    torch.testing.assert_close(yj, yjr, atol=2e-4, rtol=2e-4)
    yj.square().mean().backward()
    yjr.square().mean().backward()
    torch.testing.assert_close(xj.grad, xjr.grad, atol=5e-4, rtol=5e-4)
    torch.testing.assert_close(vj.grad, vjr.grad, atol=5e-4, rtol=5e-4)

    # 3. Direct fwAD.dual_level() and float64 fallback
    m64 = _init_random_moe(experts=3, hidden=12, top_k=2, d_model=8, dtype=torch.float64, seed=6)
    assert not can_use_triton_moe(torch.device("cuda:0"), torch.float64)
    x64 = torch.randn(2, 4, 8, device="cuda:0", dtype=torch.float64, requires_grad=True)
    v64 = torch.randn_like(x64)
    with fwAD.dual_level():
        out_d = m64(fwAD.make_dual(x64, v64))
        p, t = fwAD.unpack_dual(out_d)
    assert p.isfinite().all() and t is not None and t.isfinite().all()


@pytestmark_cuda
def test_fused_moe_export_and_standalone_codegen_parity():
    src = 'moe(4, 32, top_k=2, expert_kind="swiglu", bias=True, scoring="sigmoid", weight_position="post", name="m")'
    plan = resolve(src, input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    model = build(plan, device="cuda:0", initialization_seed=9)
    exported = model.prepare_for_export(fold_weights=True)
    source = plan.to_python_source(class_name="StandaloneMoE")
    assert "import hndl" not in source and "from hndl" not in source
    assert "import triton" not in source and "from triton" not in source
    ns: dict = {}
    exec(compile(source, "<standalone>", "exec"), ns)
    standalone = ns["StandaloneMoE"]().to("cuda:0")
    standalone.load_state_dict(model.state_dict(), strict=True)

    x = torch.randn(2, 8, 16, device="cuda:0")
    y_live = model(x=x)["output"]
    y_exp = exported(x=x)
    y_sa = standalone(x)
    torch.testing.assert_close(y_live, y_exp, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(y_live, y_sa, atol=2e-4, rtol=2e-4)


def test_cpu_fallback_parity():
    assert not can_use_triton_moe(torch.device("cpu"), torch.float32)
    for kind in ("mlp", "swiglu"):
        for wp in ("post", "pre"):
            mod = _init_random_moe(
                experts=4, hidden=24, top_k=2, d_model=12,
                expert_kind=kind, bias=True, weight_position=wp,
                device="cpu", dtype=torch.float32, seed=161,
            )
            x = torch.randn(2, 5, 12, requires_grad=True)
            _assert_fwd_bwd_parity(mod, x, dtype=torch.float32)


@pytestmark_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_moe_block_cuda_fused_permute_unpermute_parity_and_sparse_skip(dtype):
    src = """
    def expert(h):
        h = linear(h, 32)
        h = silu(h)
        return linear(h, 24)

    out = moe(expert, x, experts=6, top_k=2, granularity="token", scoring="softmax",
              routed_scaling_factor=1.5, router_bias=True, name="mb")
    """
    plan = resolve(src, input_shape=("B", 9, 16), output_shape=("B", 9, 24), dtype="bfloat16" if dtype == torch.bfloat16 else "float32")
    model = build(plan, device="cuda:0", initialization_seed=171)
    layer = model["mb"]
    # Force experts 2 and 5 to receive zero tokens to verify sparse skipping
    with torch.no_grad():
        layer.router.bias.copy_(torch.tensor([2.0, 2.0, -50.0, 2.0, 2.0, -50.0], device="cuda:0", dtype=dtype))
    ref_model = copy.deepcopy(model)
    ref_model["mb"].configure_dispatch("dense")

    calls = [0] * 6
    handles = []
    for idx, exp in enumerate(layer.experts):
        def _mk(i):
            return lambda _m, _inp, _out: calls.__setitem__(i, calls[i] + 1)
        handles.append(exp.nodes["n_n0"].register_forward_hook(_mk(idx)))
    try:
        x = torch.randn(3, 9, 16, device="cuda:0", dtype=dtype, requires_grad=True)
        xr = x.detach().clone().requires_grad_()
        y = model(x=x)["output"]
        yr = ref_model(x=xr)["output"]
        fwd_tol, grad_tol = _tols(dtype)
        torch.testing.assert_close(y, yr, **fwd_tol)
        y.float().square().mean().backward()
        yr.float().square().mean().backward()
    finally:
        for h in handles:
            h.remove()

    assert calls[2] == 0 and calls[5] == 0
    for skipped in (2, 5):
        assert all(p.grad is None for p in layer.experts[skipped].parameters())
    torch.testing.assert_close(x.grad, xr.grad, **grad_tol)
    torch.testing.assert_close(layer.router.weight.grad, ref_model["mb"].router.weight.grad, **grad_tol)
    for idx in (0, 1, 3, 4):
        for p, q in zip(layer.experts[idx].parameters(), ref_model["mb"].experts[idx].parameters(), strict=True):
            torch.testing.assert_close(p.grad, q.grad, **grad_tol)


@pytestmark_cuda
def test_deepseek_moe_tiny_training_parity_and_zero_sync():
    with open("examples/networks/deepseek_moe_tiny.hndl") as f:
        src = f.read()
    plan = resolve(src, input_shape=("B", 32), output_shape=("B", 32, 256), input_dtype="int64", dtype="bfloat16")
    model = build(plan, device="cuda:0", initialization_seed=181)
    ref = copy.deepcopy(model)
    configure_kernels(ref, "reference")

    tokens = torch.randint(0, 256, (2, 32), device="cuda:0")
    out = model(x=tokens)["output"]
    out_ref = ref(x=tokens)["output"]
    for m in model.modules():
        if isinstance(m, MixtureOfExperts):
            assert m._hndl_kernel_provider == "triton_moe"
    for m in ref.modules():
        if isinstance(m, MixtureOfExperts):
            assert m._hndl_kernel_provider == "reference"
    torch.testing.assert_close(out, out_ref, atol=5e-2, rtol=5e-2)

    out.float().square().mean().backward()
    out_ref.float().square().mean().backward()
    for (name, p), (_, q) in zip(model.named_parameters(), ref.named_parameters(), strict=True):
        assert p.grad is not None and q.grad is not None, f"missing grad for {name}"
        torch.testing.assert_close(p.grad, q.grad, atol=8e-2, rtol=8e-2, msg=name)

    # Strict zero-sync check across full deepseek_moe_tiny forward + backward
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        model(x=tokens)["output"].float().square().mean().backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
