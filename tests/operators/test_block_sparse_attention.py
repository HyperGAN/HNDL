"""Tests for the unified composable ``block_sparse_attention`` operator."""

import pytest
import torch
from torch.autograd import forward_ad
from torch.nn import functional as F

from hndl import HNDLError, ResolvedPlan, align_plans, ops, prepare_for_export, resolve, resolve_callable
from hndl.operators.block_sparse_attention import (
    BlockSparseAttention,
    _block_causal_allowed,
    _radial_allowed,
    _reference,
)
from hndl.torch import InferenceCache, build

from .conftest import DEVICES


def _precision(device):
    if device == "cpu":
        return torch.float64, {}
    return torch.float32, {"atol": 1e-5, "rtol": 1e-4}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("seq_len,block_size,top_k", [
    (16, 4, 2),
    (13, 4, 2),  # non-divisible trailing block
    (7, 4, 1),   # 2 blocks, non-divisible
    (4, 4, 2),   # single block
    (1, 4, 2),   # T=1 edge case
])
@pytest.mark.parametrize("heads,kv_heads", [(4, 4), (4, 2), (4, 1)])
def test_topk_moba_centroids_matches_dense_reference_fwd_and_bwd(
    device, causal, seq_len, block_size, top_k, heads, kv_heads
):
    dtype, tol = _precision(device)
    torch.manual_seed(11)
    head_dim = 8
    mod = BlockSparseAttention(
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        pattern="topk",
        block_size=block_size,
        top_k=top_k,
        causal=causal,
    ).to(device=device, dtype=dtype).eval()
    ref = _reference(mod)

    q = torch.randn(2, seq_len, heads * head_dim, device=device, dtype=dtype)
    k = torch.randn(2, seq_len, kv_heads * head_dim, device=device, dtype=dtype)
    v = torch.randn(2, seq_len, kv_heads * head_dim, device=device, dtype=dtype)

    qa, ka, va = (t.clone().requires_grad_() for t in (q, k, v))
    qr, kr, vr = (t.clone().requires_grad_() for t in (q, k, v))

    out_a = mod(qa, ka, va)
    out_r = ref(qr, kr, vr)
    torch.testing.assert_close(out_a, out_r, **tol)

    w = torch.randn_like(out_a)
    (out_a * w).sum().backward()
    (out_r * w).sum().backward()
    for a, r in ((qa, qr), (ka, kr), (va, vr)):
        torch.testing.assert_close(a.grad, r.grad, **tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("score_heads", ["kv_heads", "heads"])
@pytest.mark.parametrize("causal", [True, False])
def test_topk_external_block_scores_matches_reference(device, score_heads, causal):
    dtype, tol = _precision(device)
    torch.manual_seed(19)
    batch, seq_len, heads, kv_heads, head_dim = 2, 13, 4, 2, 8
    block_size, top_k = 4, 2
    n_blk = (seq_len + block_size - 1) // block_size
    s_heads = kv_heads if score_heads == "kv_heads" else heads

    mod = BlockSparseAttention(
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        pattern="topk",
        block_size=block_size,
        top_k=top_k,
        causal=causal,
    ).to(device=device, dtype=dtype).eval()
    ref = _reference(mod)

    q = torch.randn(batch, seq_len, heads * head_dim, device=device, dtype=dtype)
    k = torch.randn(batch, seq_len, kv_heads * head_dim, device=device, dtype=dtype)
    v = torch.randn(batch, seq_len, kv_heads * head_dim, device=device, dtype=dtype)
    scores = torch.randn(batch, s_heads, seq_len, n_blk, device=device, dtype=dtype)

    qa, ka, va = (t.clone().requires_grad_() for t in (q, k, v))
    qr, kr, vr = (t.clone().requires_grad_() for t in (q, k, v))

    out_a = mod(qa, ka, va, scores)
    out_r = ref(qr, kr, vr, scores)
    torch.testing.assert_close(out_a, out_r, **tol)

    w = torch.randn_like(out_a)
    (out_a * w).sum().backward()
    (out_r * w).sum().backward()
    for a, r in ((qa, qr), (ka, kr), (va, vr)):
        torch.testing.assert_close(a.grad, r.grad, **tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("use_external_scores", [False, True])
def test_topk_strict_causality_zero_future_leakage(device, use_external_scores):
    torch.manual_seed(29)
    batch, seq_len, heads, kv_heads, head_dim = 2, 13, 4, 2, 8
    block_size, top_k = 4, 2
    n_blk = (seq_len + block_size - 1) // block_size
    mod = BlockSparseAttention(
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        pattern="topk",
        block_size=block_size,
        top_k=top_k,
        causal=True,
    ).to(device).eval()

    q = torch.randn(batch, seq_len, heads * head_dim, device=device)
    k = torch.randn(batch, seq_len, kv_heads * head_dim, device=device)
    v = torch.randn(batch, seq_len, kv_heads * head_dim, device=device)
    scores = torch.randn(batch, kv_heads, seq_len, n_blk, device=device) if use_external_scores else None

    base = mod(q, k, v, scores)
    for t_cut in (1, 3, 4, 7, 8, 12):
        q2, k2, v2 = q.clone(), k.clone(), v.clone()
        q2[:, t_cut:] = torch.randn_like(q2[:, t_cut:]) * 5.0
        k2[:, t_cut:] = torch.randn_like(k2[:, t_cut:]) * 5.0
        v2[:, t_cut:] = torch.randn_like(v2[:, t_cut:]) * 5.0
        s2 = scores.clone() if scores is not None else None
        if s2 is not None:
            # Perturb future block scores b >= cut_block and future query rows t >= t_cut
            cut_blk = t_cut // block_size
            s2[:, :, t_cut:, :] = torch.randn_like(s2[:, :, t_cut:, :]) * 10.0
            s2[:, :, :, cut_blk:] = torch.randn_like(s2[:, :, :, cut_blk:]) * 10.0
        perturbed = mod(q2, k2, v2, s2)
        assert torch.equal(perturbed[:, :t_cut], base[:, :t_cut])


@pytest.mark.parametrize("device", DEVICES)
def test_topk_full_budget_equals_dense_causal_sdpa_and_gqa_group_sharing(device):
    dtype, tol = _precision(device)
    torch.manual_seed(37)
    batch, seq_len, heads, kv_heads, head_dim = 2, 13, 4, 2, 8
    # top_k=10 >= N_blk-1 selects all past blocks + current block => exact dense causal SDPA
    mod = BlockSparseAttention(
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        pattern="topk",
        block_size=4,
        top_k=10,
        causal=True,
    ).to(device=device, dtype=dtype).eval()

    q = torch.randn(batch, seq_len, heads * head_dim, device=device, dtype=dtype)
    k = torch.randn(batch, seq_len, kv_heads * head_dim, device=device, dtype=dtype)
    v = torch.randn(batch, seq_len, kv_heads * head_dim, device=device, dtype=dtype)

    out = mod(q, k, v)
    qh = q.view(batch, seq_len, heads, head_dim).transpose(1, 2)
    kh = k.view(batch, seq_len, kv_heads, head_dim).transpose(1, 2)
    vh = v.view(batch, seq_len, kv_heads, head_dim).transpose(1, 2)
    dense = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, enable_gqa=True)
    dense = dense.transpose(1, 2).reshape(batch, seq_len, heads * head_dim)
    torch.testing.assert_close(out, dense, **tol)

    # GQA group sharing: queries in the same KV group receive the exact same selected block set
    mod_gqa = BlockSparseAttention(
        heads=4, kv_heads=2, head_dim=head_dim, pattern="topk", block_size=4, top_k=1, causal=True
    ).to(device=device, dtype=dtype).eval()
    # Set queries inside group 0 to identical vectors -> outputs for head 0 and head 1 must match identically
    q_dup = q.clone()
    q_dup_h = q_dup.view(batch, seq_len, 4, head_dim)
    q_dup_h[:, :, 1, :] = q_dup_h[:, :, 0, :]
    out_dup = mod_gqa(q_dup, k, v).view(batch, seq_len, 4, head_dim)
    torch.testing.assert_close(out_dup[:, :, 0, :], out_dup[:, :, 1, :], **tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("block_sizes", [(1, 4, 9, 16), (4, 4, 4), (1, 1, 1, 1, 1, 1), (8,)])
@pytest.mark.parametrize("heads,kv_heads", [(4, 4), (4, 2)])
def test_block_causal_matches_reference_and_respects_block_boundaries(device, block_sizes, heads, kv_heads):
    dtype, tol = _precision(device)
    torch.manual_seed(43)
    seq_len = sum(block_sizes)
    head_dim = 8
    mod = BlockSparseAttention(
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        pattern="block_causal",
        block_sizes=block_sizes,
        causal=True,
    ).to(device=device, dtype=dtype).eval()
    ref = _reference(mod)

    q = torch.randn(2, seq_len, heads * head_dim, device=device, dtype=dtype)
    k = torch.randn(2, seq_len, kv_heads * head_dim, device=device, dtype=dtype)
    v = torch.randn(2, seq_len, kv_heads * head_dim, device=device, dtype=dtype)

    qa, ka, va = (t.clone().requires_grad_() for t in (q, k, v))
    qr, kr, vr = (t.clone().requires_grad_() for t in (q, k, v))
    out_a = mod(qa, ka, va)
    out_r = ref(qr, kr, vr)
    torch.testing.assert_close(out_a, out_r, **tol)

    w = torch.randn_like(out_a)
    (out_a * w).sum().backward()
    (out_r * w).sum().backward()
    for a, r in ((qa, qr), (ka, kr), (va, vr)):
        torch.testing.assert_close(a.grad, r.grad, **tol)

    # Causality across scales & bidirectionality within each scale
    if len(block_sizes) > 1:
        cut = block_sizes[0]
        k2, v2 = k.clone(), v.clone()
        k2[:, cut:] = torch.randn_like(k2[:, cut:]) * 5.0
        v2[:, cut:] = torch.randn_like(v2[:, cut:]) * 5.0
        out2 = mod(q, k2, v2)
        torch.testing.assert_close(out2[:, :cut], out_a.detach()[:, :cut], **tol)
    if block_sizes[-1] > 1:
        # Perturbing the last token in the final block changes earlier tokens in that same block
        start_last = seq_len - block_sizes[-1]
        k3, v3 = k.clone(), v.clone()
        v3[:, -1] = v3[:, -1] + 10.0
        out3 = mod(q, k3, v3)
        assert not torch.allclose(out3[:, start_last], out_a.detach()[:, start_last])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("sink_frames", [0, 1, 2])
@pytest.mark.parametrize("heads,kv_heads", [(4, 4), (4, 2)])
def test_radial_3d_matches_reference_and_energy_decay_density(device, causal, sink_frames, heads, kv_heads):
    dtype, tol = _precision(device)
    torch.manual_seed(53)
    grid = (6, 4, 4)
    seq_len = 6 * 4 * 4
    head_dim = 8
    mod = BlockSparseAttention(
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        pattern="radial",
        grid_shape=grid,
        sink_frames=sink_frames,
        causal=causal,
    ).to(device=device, dtype=dtype).eval()
    ref = _reference(mod)

    q = torch.randn(1, seq_len, heads * head_dim, device=device, dtype=dtype)
    k = torch.randn(1, seq_len, kv_heads * head_dim, device=device, dtype=dtype)
    v = torch.randn(1, seq_len, kv_heads * head_dim, device=device, dtype=dtype)

    qa, ka, va = (t.clone().requires_grad_() for t in (q, k, v))
    qr, kr, vr = (t.clone().requires_grad_() for t in (q, k, v))
    out_a = mod(qa, ka, va)
    out_r = ref(qr, kr, vr)
    torch.testing.assert_close(out_a, out_r, **tol)

    w = torch.randn_like(out_a)
    (out_a * w).sum().backward()
    (out_r * w).sum().backward()
    for a, r in ((qa, qr), (ka, kr), (va, vr)):
        torch.testing.assert_close(a.grad, r.grad, **tol)

    # Verify exact band energy-decay densities and non-empty rows
    allowed = _radial_allowed(grid, sink_frames, causal, device)
    assert allowed.any(dim=-1).all()
    if not causal:
        # Check exact 2^-b density per frame pair for non-sink target frames
        spatial = 16
        f5_to_f4 = allowed[5 * spatial : 6 * spatial, 4 * spatial : 5 * spatial].float().mean().item()  # df=1 -> b=0 -> 1.0
        f5_to_f3 = allowed[5 * spatial : 6 * spatial, 3 * spatial : 4 * spatial].float().mean().item()  # df=2 -> b=1 -> 0.5
        f5_to_f1 = allowed[5 * spatial : 6 * spatial, 1 * spatial : 2 * spatial].float().mean().item()  # df=4 -> b=2 -> 0.25
        assert f5_to_f4 == pytest.approx(1.0)
        assert f5_to_f3 == pytest.approx(0.5)
        if sink_frames <= 1:
            assert f5_to_f1 == pytest.approx(0.25)
        else:
            # frame 1 is a sink frame when sink_frames == 2
            assert f5_to_f1 == pytest.approx(1.0)
        if sink_frames >= 1:
            f5_to_f0 = allowed[5 * spatial : 6 * spatial, 0:spatial].float().mean().item()
            assert f5_to_f0 == pytest.approx(1.0)
    else:
        # Strict causal zero-future-leakage check
        upper = torch.ones(seq_len, seq_len, device=device, dtype=torch.bool).triu(1)
        assert not allowed[upper].any()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pattern,extra,seq_len", [
    ("topk", {"block_size": 4, "top_k": 2, "causal": True}, 12),
    ("block_causal", {"block_sizes": (2, 4, 6), "causal": True}, 12),
    ("radial", {"grid_shape": (3, 2, 2), "sink_frames": 1, "causal": False}, 12),
])
@pytest.mark.parametrize("qk_scale,logit_softcap", [(0.0, 0.0), (1.0, 0.0), (0.25, 15.0)])
def test_scale_softcap_dropout_and_fwad(device, pattern, extra, seq_len, qk_scale, logit_softcap):
    dtype, tol = _precision(device)
    torch.manual_seed(61)
    heads, kv_heads, hd = 4, 2, 8
    mod = BlockSparseAttention(
        heads=heads,
        kv_heads=kv_heads,
        head_dim=hd,
        pattern=pattern,
        qk_scale=qk_scale,
        logit_softcap=logit_softcap,
        **extra,
    ).to(device=device, dtype=dtype).eval()
    ref = _reference(mod)

    q = torch.randn(2, seq_len, heads * hd, device=device, dtype=dtype)
    k = torch.randn(2, seq_len, kv_heads * hd, device=device, dtype=dtype)
    v = torch.randn(2, seq_len, kv_heads * hd, device=device, dtype=dtype)

    qa, ka, va = (t.clone().requires_grad_() for t in (q, k, v))
    qr, kr, vr = (t.clone().requires_grad_() for t in (q, k, v))
    out_a = mod(qa, ka, va)
    out_r = ref(qr, kr, vr)
    torch.testing.assert_close(out_a, out_r, **tol)

    w = torch.randn_like(out_a)
    (out_a * w).sum().backward()
    (out_r * w).sum().backward()
    for a, r in ((qa, qr), (ka, kr), (va, vr)):
        torch.testing.assert_close(a.grad, r.grad, **tol)

    # fwAD check
    dq, dk, dv = torch.randn_like(q), torch.randn_like(k), torch.randn_like(v)
    with forward_ad.dual_level():
        dy = mod(forward_ad.make_dual(q, dq), forward_ad.make_dual(k, dk), forward_ad.make_dual(v, dv))
        yp, yt = forward_ad.unpack_dual(dy)
    assert yp.isfinite().all() and yt.isfinite().all()
    lhs = (yt * w).sum()
    rhs = (qa.grad * dq).sum() + (ka.grad * dk).sum() + (va.grad * dv).sum()
    torch.testing.assert_close(lhs, rhs, **tol)

    # Dropout train vs eval + empty batch
    mod_drop = BlockSparseAttention(
        heads=heads, kv_heads=kv_heads, head_dim=hd, pattern=pattern, dropout=0.5, **extra
    ).to(device=device, dtype=dtype)
    mod_drop.eval()
    torch.testing.assert_close(mod_drop(q, k, v), mod_drop(q, k, v))
    mod_drop.train()
    torch.manual_seed(0)
    first = mod_drop(q, k, v)
    torch.manual_seed(1)
    assert not torch.allclose(first, mod_drop(q, k, v))
    assert mod(q[:0], k[:0], v[:0]).shape == (0, seq_len, heads * hd)


def test_block_sparse_profiler_matching_streaming_guard_and_errors():
    # Analytical sparse FLOPs are strictly below dense SDPA for all 3 sparse patterns
    dense_plan = resolve(
        "q = linear(x, 32, bias=False)\nk = linear(x, 32, bias=False)\nv = linear(x, 32, bias=False)\nsdpa(q, k, v, 4, causal=True, name='a')",
        input_shape=("B", 64, 32),
        output_shape=("B", 64, 32),
    )
    dense_flops = dense_plan.profile()["a"].forward_flops

    topk_plan = resolve(
        'q = linear(x, 32, bias=False)\nk = linear(x, 32, bias=False)\nv = linear(x, 32, bias=False)\n'
        'block_sparse_attention(q, k, v, 4, pattern="topk", block_size=8, top_k=1, causal=True, name="a")',
        input_shape=("B", 64, 32),
        output_shape=("B", 64, 32),
    )
    assert topk_plan.profile()["a"].total_parameters == 0
    assert topk_plan.profile()["a"].kv_cache_bytes == 0
    assert topk_plan.profile()["a"].forward_flops < dense_flops

    bc_plan = resolve(
        'q = linear(x, 32, bias=False)\nk = linear(x, 32, bias=False)\nv = linear(x, 32, bias=False)\n'
        'block_sparse_attention(q, k, v, 4, pattern="block_causal", block_sizes=(1, 4, 9, 16, 34), name="a")',
        input_shape=("B", 64, 32),
        output_shape=("B", 64, 32),
    )
    bc_active = int(_block_causal_allowed((1, 4, 9, 16, 34), "cpu").sum().item())
    assert bc_plan.profile()["a"].forward_flops == 1 * 4 * bc_active * (4 * 8 + 3)
    assert bc_plan.profile()["a"].forward_flops < dense_flops

    rad_plan = resolve(
        'q = linear(x, 32, bias=False)\nk = linear(x, 32, bias=False)\nv = linear(x, 32, bias=False)\n'
        'block_sparse_attention(q, k, v, 4, pattern="radial", grid_shape=(8, 4, 2), sink_frames=1, causal=False, name="a")',
        input_shape=("B", 64, 32),
        output_shape=("B", 64, 32),
    )
    rad_active = int(_radial_allowed((8, 4, 2), 1, False, "cpu").sum().item())
    assert rad_plan.profile()["a"].forward_flops == 1 * 4 * rad_active * (4 * 8 + 3)
    assert rad_plan.profile()["a"].forward_flops < dense_flops

    # Stateless alignment in matching.py
    aligned = align_plans(topk_plan, bc_plan)
    assert len(aligned.matches) == 3  # q, k, v linears only

    # Streaming InferenceCache must raise E_UNSUPPORTED cleanly
    model = build(topk_plan, device="cpu", initialization_seed=1).eval()
    with torch.no_grad(), pytest.raises(HNDLError) as exc:
        model(torch.randn(1, 4, 32), cache=InferenceCache(max_seq_len=16))
    assert exc.value.code == "E_UNSUPPORTED"

    # Validation errors
    with pytest.raises(HNDLError) as exc:
        resolve(
            'block_sparse_attention(x, x, x, 4, kv_heads=3)',
            input_shape=("B", 16, 32),
            output_shape=("B", 16, 32),
        )
    assert exc.value.code == "E_CONSTRAINT"

    with pytest.raises(HNDLError) as exc:
        resolve(
            'block_sparse_attention(x, x, x, 4, pattern="block_causal", block_sizes=(4, 4))',
            input_shape=("B", 12, 32),
            output_shape=("B", 12, 32),
        )
    assert exc.value.code == "E_CONSTRAINT"

    with pytest.raises(HNDLError) as exc:
        resolve(
            'block_sparse_attention(x, x, x, 4, pattern="block_causal", block_sizes=(6, 6), causal=False)',
            input_shape=("B", 12, 32),
            output_shape=("B", 12, 32),
        )
    assert exc.value.code == "E_ARGUMENT"

    with pytest.raises(HNDLError) as exc:
        resolve(
            'block_sparse_attention(x, x, x, 4, pattern="radial", grid_shape=(2, 2))',
            input_shape=("B", 4, 32),
            output_shape=("B", 4, 32),
        )
    assert exc.value.code == "E_ARGUMENT"

    with pytest.raises(HNDLError) as exc:
        resolve(
            'block_sparse_attention(x, x, x, 4, pattern="radial", grid_shape=(2, 2, 2), sink_frames=3)',
            input_shape=("B", 8, 32),
            output_shape=("B", 8, 32),
        )
    assert exc.value.code == "E_ARGUMENT"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["topk", "block_causal", "radial"])
def test_block_sparse_prepare_flex_export_compile_and_codegen(device, kind):
    tol = {"atol": 1e-4, "rtol": 1e-4} if device == "cuda:0" else {"atol": 1e-5, "rtol": 1e-5}
    if kind == "topk":
        src = (
            'q = linear(x, 32, bias=False, name="q")\n'
            'k = linear(x, 16, bias=False, name="k")\n'
            'v = linear(x, 16, bias=False, name="v")\n'
            'block_sparse_attention(q, k, v, 2, kv_heads=1, pattern="topk", block_size=4, top_k=2, causal=True, name="bsa")'
        )
        shape = ("B", 13, 32)
    elif kind == "block_causal":
        src = (
            'q = linear(x, 32, bias=False, name="q")\n'
            'k = linear(x, 32, bias=False, name="k")\n'
            'v = linear(x, 32, bias=False, name="v")\n'
            'block_sparse_attention(q, k, v, 2, pattern="block_causal", block_sizes=(1, 4, 9, 16), name="bsa")'
        )
        shape = ("B", 30, 32)
    else:
        src = (
            'q = linear(x, 32, bias=False, name="q")\n'
            'k = linear(x, 32, bias=False, name="k")\n'
            'v = linear(x, 32, bias=False, name="v")\n'
            'block_sparse_attention(q, k, v, 2, pattern="radial", grid_shape=(4, 2, 2), sink_frames=1, causal=False, name="bsa")'
        )
        shape = ("B", 16, 32)

    plan = resolve(src, input_shape=shape, output_shape=shape)
    assert ResolvedPlan.from_json(plan.to_json()).semantic_digest == plan.semantic_digest

    # Native Python callable check for topk
    if kind == "topk":
        native = resolve_callable(
            lambda x: ops.block_sparse_attention(
                ops.linear(x, 32, bias=False, name="q"),
                ops.linear(x, 16, bias=False, name="k"),
                ops.linear(x, 16, bias=False, name="v"),
                2,
                kv_heads=1,
                pattern="topk",
                block_size=4,
                top_k=2,
                causal=True,
                name="bsa",
            ),
            input_shape=shape,
            output_shape=shape,
        )
        assert native.semantic_digest == plan.semantic_digest

    model = build(plan, device=device, initialization_seed=7).eval()
    x = torch.randn(2, *shape[1:], device=device)
    with torch.no_grad():
        eager = model(x)
        prepared = model.prepare()
        exported = prepare_for_export(model, example_inputs=x)
        compiled = torch.compile(exported, fullgraph=True)

        if kind in ("block_causal", "radial"):
            assert "_frozen_attn_mask" in exported["bsa"]._buffers

        torch.testing.assert_close(prepared(x), eager, **tol)
        torch.testing.assert_close(exported(x), eager, **tol)
        torch.testing.assert_close(compiled(x), eager, **tol)

        ns = {}
        exec(plan.to_python_source(), ns)
        standalone = ns["Model"]().to(device).eval()
        standalone.load_state_dict(model.state_dict())
        torch.testing.assert_close(standalone(x), eager, **tol)

        if device == "cuda:0" and kind in ("block_causal", "radial"):
            flex_prep = model.prepare(attention_backend="flex")
            torch.testing.assert_close(flex_prep(x), eager, atol=2e-4, rtol=2e-4)
            assert model["bsa"]._hndl_attention_backend == "flex"
