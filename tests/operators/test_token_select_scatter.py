"""Numerics, causal order preservation, gradient flow, export, and error codes for ``token_select`` and ``token_scatter``."""

import pytest
import torch
from torch.autograd import forward_ad

from hndl import HNDLError, Registry, align_plans, resolve
from hndl.operators.token_scatter import TokenScatter
from hndl.operators.token_select import TokenSelect
from hndl.testing import available_devices, check_operator
from hndl.torch import DTYPES, InferenceCache, build

REGISTRY = Registry.builtins()
DEVICES = available_devices()


def test_passes_standard_operator_checks():
    check_operator(REGISTRY, "token_select")
    check_operator(REGISTRY, "token_scatter")


def test_bidirectional_shape_inference_and_rank_flexibility():
    # Forward inference + backward inference of scores width=1 into linear(x)
    plan = resolve(
        "scores = linear(x, bias=False)\n"
        "packed, idx, w = token_select(x, scores, 4)\n"
        "y = linear(packed, 16)\n"
        "token_scatter(x, y, idx, weights=w)",
        input_shape=("B", 10, 16),
        output_shape=("B", 10, 16),
    )
    assert plan.nodes[0].args["out_features"] == 1
    assert plan.nodes[0].output_shapes["out"] == ("B", 10, 1)
    assert plan.nodes[1].output_shapes == {
        "packed": ("B", 4, 16),
        "indices": ("B", 4),
        "weights": ("B", 4, 1),
    }

    # Backward D inference from output contract through token_select into upstream linear
    backward = resolve(
        "h = linear(x)\n"
        "s = linear(h, 1, bias=False)\n"
        "packed, idx, w = token_select(h, s, 3)\n"
        "broadcast_mul(packed, w)",
        input_shape=("B", 8, 12),
        output_shape=("B", 3, 24),
    )
    assert backward.nodes[0].args["out_features"] == 24
    assert backward.nodes[2].output_shapes["packed"] == ("B", 3, 24)

    # Rank-2 scores [B, T] and rank-2 weights [B, K]
    rank2 = resolve(
        "s = mean(x, dim=2)\n"
        "packed, idx, w3 = token_select(x, s, 4)\n"
        "w2 = mean(w3, dim=2)\n"
        "token_scatter(x, packed, idx, weights=w2)",
        input_shape=("B", 8, 16),
        output_shape=("B", 8, 16),
    )
    assert rank2.nodes[1].input_shapes["scores"] == ("B", 8)
    assert rank2.nodes[3].input_shapes["weights"] == ("B", 4)


def test_validation_and_constraint_errors():
    # k > T on token_select
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve(
            "s = linear(x, 1, bias=False)\n"
            "p, i, w = token_select(x, s, 9)\n"
            "broadcast_mul(p, w)",
            input_shape=("B", 8, 16),
            output_shape=("B", 9, 16),
        )

    # scores with wrong trailing width
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve(
            "s = linear(x, 2, bias=False)\n"
            "p, i, w = token_select(x, s, 4)\n"
            "broadcast_mul(p, w)",
            input_shape=("B", 8, 16),
            output_shape=("B", 4, 16),
        )

    # scores with invalid rank 4
    with pytest.raises(HNDLError, match="E_RANK"):
        resolve(
            "s = reshape(x, (8, 4, 4))\n"
            "p, i, w = token_select(x, s, 4)\n"
            "broadcast_mul(p, w)",
            input_shape=("B", 8, 16),
            output_shape=("B", 4, 16),
        )

    # Invalid gate / mode choices
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve(
            "s = linear(x, 1, bias=False)\n"
            "p, i, w = token_select(x, s, 4, gate=\"tanh\")\n"
            "broadcast_mul(p, w)",
            input_shape=("B", 8, 16),
            output_shape=("B", 4, 16),
        )
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        resolve(
            "s = linear(x, 1, bias=False)\n"
            "p, i, w = token_select(x, s, 4)\n"
            "token_scatter(x, p, i, mode=\"mul\")",
            input_shape=("B", 8, 16),
            output_shape=("B", 8, 16),
        )

    # weights trailing width mismatch on token_scatter
    with pytest.raises(HNDLError, match="E_CONSTRAINT"):
        resolve(
            "s = linear(x, 1, bias=False)\n"
            "p, i, w = token_select(x, s, 4)\n"
            "bad_w = linear(p, 2, bias=False)\n"
            "token_scatter(x, p, i, weights=bad_w)",
            input_shape=("B", 8, 16),
            output_shape=("B", 8, 16),
        )

    # Token routing is not tokenwise streaming-safe
    plan = resolve(
        "s = linear(x, 1, bias=False)\n"
        "p, i, w = token_select(x, s, 4)\n"
        "y = attention(p, 2, causal=True)\n"
        "token_scatter(x, y, i, weights=w)",
        input_shape=("B", 8, 16),
        output_shape=("B", 8, 16),
    )
    model = build(plan, device="cpu", initialization_seed=1).eval()
    with pytest.raises(HNDLError, match="E_UNSUPPORTED"):
        with torch.no_grad():
            model(torch.randn(1, 4, 16), cache=InferenceCache(max_seq_len=8))


@pytest.mark.parametrize("device", DEVICES)
def test_causal_order_preservation_prevents_future_leakage(device):
    """preserve_order=True sorts indices strictly ascending so causal attention never leaks future tokens."""
    torch.manual_seed(17)
    b, t, k, d = 2, 10, 5, 16
    x = torch.randn(b, t, d, device=device)
    # Give later tokens strictly higher scores so top-k descending order reverses time!
    scores = torch.linspace(0.0, 5.0, t, device=device).view(1, t, 1).expand(b, t, 1).contiguous()

    sel_ordered = TokenSelect(k=k, preserve_order=True, gate="sigmoid").to(device)
    sel_unordered = TokenSelect(k=k, preserve_order=False, gate="sigmoid").to(device)

    packed_ord, idx_ord, w_ord = sel_ordered(x, scores)
    packed_unord, idx_unord, w_unord = sel_unordered(x, scores)

    assert (idx_ord[:, 1:] > idx_ord[:, :-1]).all(), "preserve_order=True must yield strictly ascending positions"
    assert torch.equal(idx_ord[0], torch.tensor([5, 6, 7, 8, 9], device=device))
    assert torch.equal(idx_unord[0], torch.tensor([9, 8, 7, 6, 5], device=device))

    # Prove strict causal non-leakage through causal self-attention when preserve_order=True
    plan = resolve(
        "s = linear(x, 1, bias=False, name=\"router\")\n"
        "p, i, w = token_select(x, s, 5, preserve_order=True, gate=\"sigmoid\", name=\"sel\")\n"
        "y = attention(p, 2, causal=True, name=\"attn\")\n"
        "token_scatter(x, y, i, weights=w, mode=\"add\", name=\"scat\")",
        input_shape=("B", t, d),
        output_shape=("B", t, d),
    )
    model = build(plan, device=device, initialization_seed=23).eval()
    # Fix router to choose deterministic high-scoring positions independent of token content at pos 9
    # by checking tokens directly with controlled scores on the modules:
    attn = model["attn"]
    with torch.no_grad():
        x1 = x.clone()
        x2 = x.clone()
        x2[:, 9, :] += 10.0  # Perturb future active token at t=9

        p1, i1, _ = sel_ordered(x1, scores)
        p2, i2, _ = sel_ordered(x2, scores)
        y1 = attn(p1)
        y2 = attn(p2)
        # Earlier active positions (indices 5,6,7,8 -> slots 0..3) must be bit-identical
        torch.testing.assert_close(y1[:, :4, :], y2[:, :4, :], atol=0.0, rtol=0.0)
        # Future slot (index 9 -> slot 4) changes
        assert (y1[:, 4, :] - y2[:, 4, :]).abs().max().item() > 1e-3

        # By contrast, preserve_order=False places t=9 at slot 0, leaking into earlier tokens!
        pu1, _, _ = sel_unordered(x1, scores)
        pu2, _, _ = sel_unordered(x2, scores)
        yu1 = attn(pu1)
        yu2 = attn(pu2)
        assert (yu1[:, 1:, :] - yu2[:, 1:, :]).abs().max().item() > 1e-3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("gate", ["sigmoid", "softmax", "none"])
@pytest.mark.parametrize("mode", ["add", "replace"])
@pytest.mark.parametrize("use_weights", [True, False])
def test_exact_gradient_flow_all_modes(device, gate, mode, use_weights):
    torch.manual_seed(31)
    b, t, k, d = 2, 8, 4, 12
    x = torch.randn(b, t, d, device=device, requires_grad=True)
    scores = torch.randn(b, t, 1, device=device, requires_grad=True)
    lin = torch.nn.Linear(d, d).to(device)

    sel = TokenSelect(k=k, preserve_order=True, gate=gate).to(device)
    scat = TokenScatter(mode=mode).to(device)

    packed, idx, w = sel(x, scores)
    upd = lin(packed)
    out = scat(x, upd, idx, weights=w if use_weights else None)

    grad_out = torch.randn_like(out)
    out.backward(grad_out)

    assert x.grad is not None and x.grad.isfinite().all()
    assert lin.weight.grad is not None and lin.weight.grad.isfinite().all()

    # Verify unselected base positions receive exact identity gradient grad_out
    for bi in range(b):
        chosen = set(idx[bi].tolist())
        for ti in range(t):
            if ti not in chosen:
                torch.testing.assert_close(x.grad[bi, ti], grad_out[bi, ti], atol=1e-6, rtol=1e-6)

    # Verify router score gradients
    if use_weights and gate != "none":
        assert scores.grad is not None and scores.grad.isfinite().all()
        assert scores.grad.abs().sum().item() > 0.0
        # For sigmoid, unselected tokens have strictly zero score gradient
        if gate == "sigmoid":
            for bi in range(b):
                chosen = set(idx[bi].tolist())
                for ti in range(t):
                    if ti not in chosen:
                        assert scores.grad[bi, ti, 0].item() == 0.0
    else:
        assert scores.grad is None


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["add", "replace"])
def test_replace_and_add_base_update_weight_grads_separately(device, mode):
    """Explicitly check base, update, and weights grads on TokenScatter with unique indices."""
    torch.manual_seed(42)
    b, t, k, d = 2, 8, 4, 10
    base = torch.randn(b, t, d, device=device, requires_grad=True)
    update = torch.randn(b, k, d, device=device, requires_grad=True)
    weights = torch.randn(b, k, 1, device=device, requires_grad=True)
    indices = torch.stack([torch.randperm(t, device=device)[:k].sort().values for _ in range(b)], dim=0)

    scat = TokenScatter(mode=mode).to(device)
    out = scat(base, update, indices, weights=weights)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)

    assert base.grad is not None and update.grad is not None and weights.grad is not None
    rows = torch.arange(b, device=device).unsqueeze(1)
    expected_upd_grad = grad_out[rows, indices] * weights.detach()
    expected_w_grad = (grad_out[rows, indices] * update.detach()).sum(dim=-1, keepdim=True)
    torch.testing.assert_close(update.grad, expected_upd_grad, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(weights.grad, expected_w_grad, atol=1e-6, rtol=1e-6)

    expected_base_grad = grad_out.clone()
    if mode == "replace":
        expected_base_grad[rows, indices] = 0.0
    torch.testing.assert_close(base.grad, expected_base_grad, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["add", "replace"])
def test_fwad_jvp_parity(device, mode):
    torch.manual_seed(51)
    b, t, k, d = 2, 8, 4, 8
    x = torch.randn(b, t, d, device=device, dtype=torch.float64)
    scores = torch.randn(b, t, 1, device=device, dtype=torch.float64)
    dx = torch.randn_like(x)
    ds = torch.randn_like(scores)
    sel = TokenSelect(k=k, preserve_order=True, gate="sigmoid").to(device)
    scat = TokenScatter(mode=mode).to(device)

    def fn(x_in, s_in):
        p, idx, w = sel(x_in, s_in)
        return scat(x_in, p * 2.0, idx, weights=w)

    with forward_ad.dual_level():
        out_dual = fn(forward_ad.make_dual(x, dx), forward_ad.make_dual(scores, ds))
        primal, tangent = forward_ad.unpack_dual(out_dual)

    eps = 1e-6
    fd = (fn(x + eps * dx, scores + eps * ds) - fn(x - eps * dx, scores - eps * ds)) / (2 * eps)
    torch.testing.assert_close(primal, fn(x, scores), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(tangent, fd, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_edge_cases_k1_kT_empty_batch_and_dtypes(device):
    for k in (1, 6):
        sel = TokenSelect(k=k, preserve_order=True, gate="softmax").to(device)
        scat = TokenScatter(mode="add").to(device)
        x = torch.randn(2, 6, 8, device=device, requires_grad=True)
        s = torch.randn(2, 6, 1, device=device, requires_grad=True)
        p, idx, w = sel(x, s)
        out = scat(x, p, idx, weights=w)
        out.square().mean().backward()
        assert x.grad is not None and s.grad is not None
        assert s.grad.abs().sum().item() > 0.0  # Softmax over sequence gives non-zero grad even at k=1!

    # Empty batch B=0
    sel0 = TokenSelect(k=3, preserve_order=True, gate="sigmoid").to(device)
    scat0 = TokenScatter(mode="add").to(device)
    x0 = torch.empty(0, 6, 8, device=device)
    s0 = torch.empty(0, 6, 1, device=device)
    p0, i0, w0 = sel0(x0, s0)
    assert p0.shape == (0, 3, 8) and i0.shape == (0, 3) and w0.shape == (0, 3, 1)
    assert scat0(x0, p0, i0, weights=w0).shape == (0, 6, 8)

    # Reduced precision on CUDA
    if str(device).startswith("cuda"):
        for dtype_name in ("float16", "bfloat16"):
            dt = DTYPES[dtype_name]
            x_lp = torch.randn(2, 8, 16, device=device, dtype=dt, requires_grad=True)
            s_lp = torch.randn(2, 8, 1, device=device, dtype=dt, requires_grad=True)
            p, idx, w = TokenSelect(k=4)(x_lp, s_lp)
            y = TokenScatter(mode="add")(x_lp, p, idx, weights=w)
            assert p.dtype == dt and w.dtype == dt and y.dtype == dt and idx.dtype == torch.int64
            y.float().square().mean().backward()
            assert x_lp.grad.isfinite().all() and s_lp.grad.isfinite().all()


@pytest.mark.parametrize("device", DEVICES)
def test_prepare_export_codegen_profile_matching_and_compile(device):
    source = (
        "s = linear(x, 1, bias=False, name=\"router\")\n"
        "p, idx, w = token_select(x, s, 4, preserve_order=True, gate=\"sigmoid\", name=\"sel\")\n"
        "y = transformer_block(p, 2, hidden=32, ffn_kind=\"swiglu\", norm=\"rms_norm\", causal=True, rope=True, bias=False, name=\"blk\")\n"
        "d = sub(y, p, name=\"delta\")\n"
        "token_scatter(x, d, idx, weights=w, mode=\"add\", name=\"scat\")"
    )
    plan = resolve(source, input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    prof = plan.profile(batch_size=2)
    assert prof["sel"].total_parameters == 0 and prof["sel"].active_parameters == 0
    assert prof["scat"].total_parameters == 0 and prof["scat"].active_parameters == 0
    assert prof["sel"].forward_flops > 0 and prof["scat"].forward_flops > 0

    # Stateless IR weight alignment
    aligned = align_plans(plan, plan)
    matched_targets = {m.target_node for m in aligned.matches}
    assert "sel" not in matched_targets and "scat" not in matched_targets
    assert "router" in matched_targets and "blk" in matched_targets

    model = build(plan, device=device, initialization_seed=9).eval()
    x = torch.randn(2, 8, 16, device=device)
    with torch.no_grad():
        eager = model(x)
        prep = model.prepare()
        torch.testing.assert_close(prep(x), eager, atol=1e-5, rtol=1e-5)
        exp = model.prepare_for_export()
        torch.testing.assert_close(exp(x), eager, atol=1e-5, rtol=1e-5)

        ns = {}
        exec(plan.to_python_source("StandaloneMoD"), ns)
        standalone = ns["StandaloneMoD"]().to(device).eval()
        standalone.load_state_dict(model.state_dict())
        torch.testing.assert_close(standalone(x), eager, atol=1e-5, rtol=1e-5)

        # torch.compile(fullgraph=True) on token_select + token_scatter pair
        class Pair(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.sel = TokenSelect(k=4, preserve_order=True, gate="sigmoid")
                self.scat = TokenScatter(mode="add")

            def forward(self, inp, sc):
                p, idx, w = self.sel(inp, sc)
                return self.scat(inp, p, idx, weights=w)

        pair = Pair().to(device)
        sc = torch.randn(2, 8, 1, device=device)
        compiled = torch.compile(pair, fullgraph=True)
        torch.testing.assert_close(compiled(x, sc), pair(x, sc), atol=1e-6, rtol=1e-6)
