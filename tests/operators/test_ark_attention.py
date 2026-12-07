"""Numerics, routing, memory and training checks for the ``ark_attention`` operator.

The operator implements Attention Routing Kernels (Ark) from Bick et al.,
"Not Every Token Deserves Softmax" (arXiv:2612.06276): a learned router sends
each token, per KV group, to exactly one of two memories -- the KV cache
(exponential kernel) or a fixed-size recurrent state (linear kernel) -- and
every query reads both under a shared denominator (paper Eq. 4-7).
"""

import math

import pytest
import torch
from torch.nn import functional as F

from hndl import HNDLError, Registry, resolve
from hndl.operators.ark_attention import ArkAttention
from hndl.testing import check_operator
from hndl.torch import build, network, parameter_counts

REGISTRY = Registry.builtins()


def _module(device, **kwargs):
    kwargs.setdefault("heads", 4)
    kwargs.setdefault("D", 32)
    return ArkAttention(**kwargs).to(device)


def _finish_expected(module, per_head, x):
    """Apply the module's output RMSNorm, swish gate and output projection."""
    b, t, _ = x.shape
    out = per_head.transpose(1, 2)
    out = F.rms_norm(out, (module.head_dim,), None, module.eps) * module.out_norm_weight
    gate = F.silu(module.gate_proj(x)).view(b, t, module.heads, module.head_dim)
    out = (out * gate).reshape(b, t, module.heads * module.head_dim)
    return module.o_proj(out)


def _qkv(module, x):
    """The module's per-branch Q/K/V after its own projections and QK norms."""
    b, t, _ = x.shape
    heads, kv_heads, dh = module.heads, module.kv_heads, module.head_dim
    q = module.q_proj(x).view(b, t, heads, dh).transpose(1, 2)
    k = module.k_proj(x).view(b, t, kv_heads, dh).transpose(1, 2)
    v = module.v_proj(x).view(b, t, kv_heads, dh).transpose(1, 2)
    q_exp = F.rms_norm(q, (dh,), module.exp_q_norm, module.eps) / math.sqrt(dh)
    k_exp = F.rms_norm(k, (dh,), module.exp_k_norm, module.eps)
    phi_q = (F.elu(F.rms_norm(q, (dh,), module.lin_q_norm, module.eps)) + 1.0) / math.sqrt(dh)
    phi_k = F.elu(F.rms_norm(k, (dh,), module.lin_k_norm, module.eps)) + 1.0
    return q_exp, k_exp, v, phi_q, phi_k


def test_passes_standard_operator_checks():
    check_operator(REGISTRY, "ark_attention")


def test_runs_and_preserves_shape(device):
    plan = resolve(
        "ark_attention(4, kv_heads=2)",
        input_shape=("B", 16, 64),
        output_shape=("B", 16, 64),
    )
    model = build(plan, device=device)
    x = torch.randn(2, 16, 64, device=device)
    out = model(x=x)["output"]
    assert out.shape == (2, 16, 64)
    assert out.isfinite().all()


def test_parameter_counts():
    plan = resolve("ark_attention(4)", input_shape=("B", 16, 64), output_shape=("B", 16, 64))
    assert parameter_counts(plan) == {"n0": 23172}
    plan = resolve(
        "ark_attention(4, kv_heads=2, bias=False)",
        input_shape=("B", 16, 64),
        output_shape=("B", 16, 64),
    )
    assert parameter_counts(plan) == {"n0": 18306}


def test_heads_not_dividing_d_reports_e_constraint():
    with pytest.raises(HNDLError, match="E_CONSTRAINT.*divide"):
        resolve("ark_attention(5)", input_shape=("B", 16, 64), output_shape=("B", 16, 64))


def test_kv_heads_not_dividing_heads_reports_e_constraint():
    with pytest.raises(HNDLError, match="E_CONSTRAINT.*divisible"):
        resolve(
            "ark_attention(4, kv_heads=3)",
            input_shape=("B", 16, 64),
            output_shape=("B", 16, 64),
        )


@pytest.mark.parametrize("seq_len", [1, 5, 16, 33])
@pytest.mark.parametrize(
    "config",
    [
        "ark_attention(2)",
        "ark_attention(4, kv_heads=2)",
        "ark_attention(2, feature_map=\"relu\", lora_rank=0)",
        "ark_attention(2, feature_map=\"exp\", decay=False)",
        "ark_attention(4, kv_heads=1, routing=\"all_kv\")",
        "ark_attention(4, kv_heads=4, routing=\"all_recurrent\")",
    ],
)
def test_reference_parity(device, seq_len, config):
    plan = resolve(config, input_shape=("B", seq_len, 32), output_shape=("B", seq_len, 32))
    model = build(plan, device=device)
    module = model[plan.nodes[0].id]
    ref_fn = REGISTRY.get("ark_attention").reference(module)
    x = torch.randn(2, seq_len, 32, device=device)
    torch.testing.assert_close(module(x), ref_fn(x), atol=1e-5, rtol=1e-5)


# -- routing (paper Section 3.1/3.2, Eq. 7) -----------------------------------


def test_router_scores_and_mask_follow_eq7(device):
    torch.manual_seed(0)
    module = _module(device, kv_heads=2)
    x = torch.randn(2, 9, 32, device=device)
    scores = module.router_scores(x)
    assert scores.shape == (2, 2, 9)
    assert (scores > 0).all() and (scores < 1).all()
    expected = torch.sigmoid(F.linear(x, module.router_proj.weight)).transpose(1, 2)
    torch.testing.assert_close(scores, expected)
    mask = module.routing_mask(x)
    assert mask.dtype == torch.bool
    assert mask.shape == scores.shape
    # Exactly one memory per entry: retained (mask) XOR recurrent (~mask).
    assert (mask | ~mask).all()
    assert not (mask & ~mask).any()
    torch.testing.assert_close(mask, scores > module.router_threshold)


def test_threshold_equality_routes_to_recurrent(device):
    module = _module(device)
    with torch.no_grad():
        module.router_proj.weight.zero_()
    x = torch.randn(2, 7, 32, device=device)
    # Scores are exactly sigmoid(0) = 0.5 == tau, and Eq. 7 sends equality
    # to the linear kernel.
    assert not module.routing_mask(x).any()
    module.router_threshold = 0.4
    assert module.routing_mask(x).all()


def test_routing_overrides_force_one_memory(device):
    x = torch.randn(2, 7, 32, device=device)
    all_kv = _module(device, routing="all_kv")
    all_rec = _module(device, routing="all_recurrent")
    assert all_kv.routing_mask(x).all()
    assert not all_rec.routing_mask(x).any()


def test_router_is_per_kv_group_not_per_query_head(device):
    module = _module(device, heads=4, kv_heads=2)
    x = torch.randn(1, 6, 32, device=device)
    mask = module.routing_mask(x)
    assert mask.shape == (1, 2, 6)


# -- limit cases (paper Sections 2.1 and 7.1) ----------------------------------


def test_all_kv_limit_is_standard_softmax_attention(device):
    """With every entry retained and decay off, Ark is causal softmax attention."""
    torch.manual_seed(1)
    module = _module(device, routing="all_kv", decay=False, lora_rank=0)
    x = torch.randn(2, 11, 32, device=device)
    b, t, _ = x.shape
    group = module.heads // module.kv_heads
    q_exp, k_exp, v, _, _ = _qkv(module, x)
    k_h = k_exp.repeat_interleave(group, dim=1)
    v_h = v.repeat_interleave(group, dim=1)
    scores = torch.matmul(q_exp, k_h.transpose(-2, -1))
    causal = torch.tril(torch.ones(t, t, dtype=torch.bool, device=device))
    scores = scores.masked_fill(~causal, float("-inf"))
    attended = torch.softmax(scores, dim=-1) @ v_h
    expected = _finish_expected(module, attended, x)
    torch.testing.assert_close(module(x), expected, atol=1e-5, rtol=1e-5)


def test_all_recurrent_limit_is_normalized_linear_attention(device):
    """With every entry compressed and decay off, Ark is Eq. 2 linear attention."""
    torch.manual_seed(2)
    module = _module(device, routing="all_recurrent", decay=False, lora_rank=0)
    x = torch.randn(2, 11, 32, device=device)
    b, t, _ = x.shape
    group = module.heads // module.kv_heads
    _, _, v, phi_q, phi_k = _qkv(module, x)
    phi_k_h = phi_k.repeat_interleave(group, dim=1)
    v_h = v.repeat_interleave(group, dim=1)
    weights = torch.matmul(phi_q, phi_k_h.transpose(-2, -1))
    causal = torch.tril(torch.ones(t, t, dtype=torch.bool, device=device))
    weights = weights * causal
    attended = torch.matmul(weights, v_h) / weights.sum(dim=-1, keepdim=True).clamp(min=1e-20)
    expected = _finish_expected(module, attended, x)
    torch.testing.assert_close(module(x), expected, atol=1e-5, rtol=1e-5)


# -- state, decode and memory (paper Sections 4.4/4.5) --------------------------


def test_recurrent_state_shapes_are_fixed(device):
    module = _module(device, kv_heads=2)
    state = module.initial_state(3, device=device)
    dh = module.head_dim
    assert state["S"].shape == (3, 2, dh, dh)
    assert state["z"].shape == (3, 2, dh)
    x = torch.randn(3, 5, 32, device=device)
    for step in range(5):
        _, state = module.step(x[:, step : step + 1], state)
        assert state["S"].shape == (3, 2, dh, dh)
        assert state["z"].shape == (3, 2, dh)
        assert state["position"] == step + 1


def test_decode_step_parity_and_cache_holds_only_retained(device):
    torch.manual_seed(3)
    module = _module(device, kv_heads=2)
    x = torch.randn(2, 13, 32, device=device)
    expected = module(x)
    state = module.initial_state(2, device=device)
    outs = []
    for step in range(13):
        out, state = module.step(x[:, step : step + 1], state)
        outs.append(out)
    torch.testing.assert_close(torch.cat(outs, dim=1), expected, atol=1e-5, rtol=1e-5)
    mask = module.routing_mask(x)
    assert module.cached_entry_count(state) == int(mask.sum())


def test_memory_accounting_counts_only_retained_kv(device):
    torch.manual_seed(4)
    module = _module(device, kv_heads=2)
    dh = module.head_dim
    x = torch.randn(2, 20, 32, device=device)
    mask = module.routing_mask(x)
    acct = module.memory_accounting(mask)
    assert acct["kv_cache_elements"] == int(mask.sum()) * 2 * dh
    assert acct["recurrent_state_elements"] == 2 * 2 * (dh * dh + dh)
    assert acct["total_elements"] == acct["recurrent_state_elements"] + acct["kv_cache_elements"]
    assert acct["full_softmax_kv_elements"] == 2 * 2 * 20 * 2 * dh

    all_rec = _module(device, kv_heads=2, routing="all_recurrent")
    acct_rec = all_rec.memory_accounting(all_rec.routing_mask(x))
    assert acct_rec["kv_cache_elements"] == 0
    # The recurrent state does not grow with sequence length.
    longer = torch.randn(2, 40, 32, device=device)
    acct_long = all_rec.memory_accounting(all_rec.routing_mask(longer))
    assert acct_long["recurrent_state_elements"] == acct_rec["recurrent_state_elements"]

    all_kv = _module(device, kv_heads=2, routing="all_kv")
    acct_kv = all_kv.memory_accounting(all_kv.routing_mask(x))
    assert acct_kv["kv_fraction_of_full"] == 1.0


# -- router training (paper Section 3.2) ---------------------------------------


def test_router_losses_train_only_the_router(device):
    torch.manual_seed(5)
    module = _module(device, kv_heads=2)
    x = torch.randn(2, 10, 32, device=device, requires_grad=True)
    losses = module.router_losses(x, sampled_queries=4)
    assert torch.isfinite(losses["loss"])
    assert losses["approx_loss"] >= 0
    assert 0 <= float(losses["retained_fraction"]) <= 1
    losses["loss"].backward()
    assert module.router_proj.weight.grad is not None
    assert module.router_proj.weight.grad.abs().sum() > 0
    for name in ("q_proj", "k_proj", "v_proj", "gate_proj", "decay_proj", "o_proj"):
        grad = getattr(module, name).weight.grad
        assert grad is None, f"{name} received a router-loss gradient"
    assert x.grad is None


def test_budget_loss_is_zero_when_compression_target_met(device):
    module = _module(device)
    with torch.no_grad():
        module.router_proj.weight.zero_()
    # Scores are 0.5 <= tau, so every entry compresses: c_lin = 1 >= 0.9.
    x = torch.randn(2, 8, 32, device=device)
    losses = module.router_losses(x, sampled_queries=2)
    assert float(losses["budget_loss"]) == 0.0
    assert float(losses["retained_fraction"]) == 0.0


def test_forward_gives_router_no_gradient(device):
    torch.manual_seed(6)
    module = _module(device)
    x = torch.randn(2, 8, 32, device=device)
    module(x).sum().backward()
    assert module.router_proj.weight.grad is None
    assert module.q_proj.weight.grad is not None


def test_update_lambda_budget_follows_eq9():
    update = ArkAttention.update_lambda_budget
    assert update(0.5, -0.2, eta=1.0, lambda_max=2.0) == pytest.approx(0.3)
    assert update(0.1, -0.5, eta=1.0, lambda_max=2.0) == 0.0
    assert update(1.9, 0.5, eta=1.0, lambda_max=2.0) == 2.0


# -- generic numerics ------------------------------------------------------------


@pytest.mark.parametrize("routing", ["all_kv", "all_recurrent"])
def test_gradcheck_double(device, routing):
    plan = resolve(
        f"ark_attention(2, head_dim=4, lora_rank=0, routing=\"{routing}\")",
        input_shape=("B", 5, 8),
        output_shape=("B", 5, 8),
    )
    model = build(plan, device=device)
    module = model[plan.nodes[0].id].double()
    x = torch.randn(1, 5, 8, dtype=torch.float64, device=device, requires_grad=True)
    assert torch.autograd.gradcheck(module, (x,), eps=1e-6, atol=1e-4)


def test_empty_batch(device):
    module = _module(device)
    x = torch.randn(0, 6, 32, device=device, requires_grad=True)
    out = module(x)
    assert out.shape == (0, 6, 32)
    out.sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape


def test_tiny_network_trains_and_loss_goes_down(device):
    """A small Ark decoder overfits a fixed batch; the loss must drop."""
    torch.manual_seed(7)
    model = network(
        """
        h = embedding(32, 32, name="emb")
        for _ in range(2):
            h = add(h, ark_attention(rms_norm(h, name="n"), 4, kv_heads=2, name="ark"))
            h = add(h, swiglu(rms_norm(h, name="fn"), 64, bias=False, name="ffn"))
        rms_norm(h, name="final")
        linear(32, bias=False, name="head")
        """,
        input_shape=("B", 16),
        input_dtype="int64",
        output_shape=("B", 16, 32),
        device=device,
    )
    tokens = torch.randint(0, 32, (4, 16), device=device)
    targets = tokens[:, 1:]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    for _ in range(40):
        optimizer.zero_grad()
        logits = model(tokens)[:, :-1]
        loss = F.cross_entropy(logits.reshape(-1, 32), targets.reshape(-1))
        loss.backward()
        optimizer.step()
        losses.append(float(loss))
    assert losses[-1] < losses[0]
    assert losses[-1] < 0.7 * losses[0]
