"""Comprehensive CPU tests for higher-order block-level MoE (moe_block@1) and loop() composition."""

from __future__ import annotations

import copy
import json

import pytest
import torch
import torch.autograd.forward_ad as fwAD
from torch.nn.attention import SDPBackend, sdpa_kernel

from hndl import (
    HNDLError,
    ResolvedPlan,
    align_plans,
    ops,
    resolve,
    resolve_callable,
)
from hndl.inference import InferenceCache
from hndl.torch import (
    LoopModule,
    MoEBlockModule,
    build,
    load_matched_state_dict,
    network,
    network_from_callable,
    parameter_counts,
)


def _exec_standalone(plan: ResolvedPlan, class_name: str = "Model"):
    source = plan.to_python_source(class_name=class_name)
    assert "import hndl" not in source and "from hndl" not in source
    namespace: dict = {}
    exec(compile(source, "<standalone>", "exec"), namespace)
    return source, namespace[class_name]()


def _dense_sample_oracle(module: MoEBlockModule, x: torch.Tensor, *consts: torch.Tensor) -> torch.Tensor:
    if x.ndim == 2:
        feat = x
    elif x.ndim == 3:
        feat = x.mean(dim=1)
    elif x.ndim == 4:
        feat = x.mean(dim=(2, 3))
    else:
        feat = x.mean(dim=tuple(range(2, x.ndim)))
    logits = module.router(feat)
    top_vals, top_idx = torch.topk(logits, module.top_k, dim=-1)
    if module.scoring == "sigmoid":
        s = torch.sigmoid(top_vals)
        weights = s / s.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    else:
        weights = torch.softmax(top_vals, dim=-1)
    if module.routed_scaling_factor != 1.0:
        weights = weights * module.routed_scaling_factor
    gates = torch.zeros_like(logits).scatter(1, top_idx, weights)
    outs = [expert._execute((x, *consts), single=True) for expert in module.experts]
    stacked = torch.stack(outs, dim=1)  # [B, E, ...]
    shape = (x.shape[0], module.num_experts) + (1,) * (stacked.ndim - 2)
    return (stacked * gates.reshape(shape).to(stacked.dtype)).sum(dim=1)


def _dense_token_oracle(module: MoEBlockModule, x: torch.Tensor, *consts: torch.Tensor) -> torch.Tensor:
    is_3d = x.ndim == 3
    if is_3d:
        b, t, d = x.shape
        flat_x = x.reshape(b * t, d)
        flat_consts = tuple(
            c.reshape(b * t, c.shape[-1])
            if per_tok
            else c.unsqueeze(1).expand(b, t, c.shape[-1]).reshape(b * t, c.shape[-1])
            for c, per_tok in zip(consts, module._const_per_token)
        )
    else:
        flat_x = x
        flat_consts = consts
    logits = module.router(flat_x)
    top_vals, top_idx = torch.topk(logits, module.top_k, dim=-1)
    if module.scoring == "sigmoid":
        s = torch.sigmoid(top_vals)
        weights = s / s.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    else:
        weights = torch.softmax(top_vals, dim=-1)
    if module.routed_scaling_factor != 1.0:
        weights = weights * module.routed_scaling_factor
    gates = torch.zeros_like(logits).scatter(1, top_idx, weights)
    outs = [expert._execute((flat_x, *flat_consts), single=True) for expert in module.experts]
    stacked = torch.stack(outs, dim=1)  # [N, E, out_D]
    res = (stacked * gates.unsqueeze(-1).to(stacked.dtype)).sum(dim=1)
    if is_3d:
        return res.reshape(b, t, *res.shape[1:])
    return res


@pytest.mark.parametrize("top_k", [2, 3])
@pytest.mark.parametrize("granularity,shape", [
    ("token", (0, 16)),
    ("token", (0, 4, 16)),
    ("token", (2, 0, 16)),
    ("sample", (0, 4, 16)),
])
def test_empty_moe_uses_expert_output_shape(granularity, shape, top_k):
    src = f"""
    def expert(h):
        return relu(linear(h, 12))

    out = moe(expert, x, experts=3, top_k={top_k}, granularity="{granularity}", name="m")
    """
    # The public graph keeps its declared sequence length. Exercise the layer
    # directly with no rows to route, including an empty time dimension.
    prefix = ("B", 4) if len(shape) == 3 else ("B",)
    plan = resolve(src, input_shape=(*prefix, 16), output_shape=(*prefix, 12))
    layer = build(plan, device="cpu")["m"]
    _, standalone = _exec_standalone(plan)
    for module in (layer, standalone):
        x = torch.randn(shape, requires_grad=True)
        y = module(x)
        assert y.shape == (*shape[:-1], 12)
        assert y.dtype == x.dtype and y.device == x.device
        y.sum().backward()
        assert x.grad.shape == x.shape
        assert all(p.grad is None for p in module.parameters())


# ==============================================================================
# Sample-Level Block MoE (2D-RoPE Attention, Conv/Image, Rank-2, Sparse Skip)
# ==============================================================================


class TestSampleLevelBlockMoE:
    def test_sample_moe_rope_attention_64x384_shape_grad_and_oracle(self):
        src = """
        def attn_expert(h):
            return attention(h, 6, rope=True, spatial_shape=(8, 8), name="attn")

        out = moe(attn_expert, x, experts=4, top_k=2, granularity="sample", scoring="softmax", name="moe_attn")
        """
        plan = resolve(src, input_shape=("B", 64, 384), output_shape=("B", 64, 384))
        assert plan.schema_version == 2
        assert plan.nodes[0].op == "moe_block@1"
        assert plan.nodes[0].body is not None
        assert plan.nodes[0].body.schema_version == 1

        model = network(src, input_shape=("B", 64, 384), output_shape=("B", 64, 384), device="cpu", initialization_seed=17)
        layer = model["moe_attn"]
        assert isinstance(layer, MoEBlockModule)
        assert layer.router.weight.shape == (4, 384)
        assert layer.router.bias is None
        assert len(layer.experts) == 4

        x = torch.randn(3, 64, 384, requires_grad=True)
        y = model(x)
        assert y.shape == (3, 64, 384)

        with torch.no_grad():
            expected = _dense_sample_oracle(layer, x.detach())
            torch.testing.assert_close(y.detach(), expected, rtol=1e-5, atol=1e-5)

        y.square().mean().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
        assert layer.router.weight.grad is not None and layer.router.weight.grad.abs().sum() > 0

    @pytest.mark.parametrize("scoring", ["softmax", "sigmoid"])
    @pytest.mark.parametrize("scaling", [1.0, 2.5])
    @pytest.mark.parametrize("router_bias", [False, True])
    def test_sample_scoring_scaling_bias_and_b1_edge_case(self, scoring, scaling, router_bias):
        src = f"""
        def expert(h):
            h = rms_norm(h)
            return linear(h, 16)

        out = moe(
            expert, x, experts=4, top_k=2,
            granularity="sample", scoring="{scoring}",
            routed_scaling_factor={scaling}, router_bias={router_bias},
            name="m",
        )
        """
        model = network(src, input_shape=("B", 8, 16), output_shape=("B", 8, 16), device="cpu", initialization_seed=3)
        layer = model["m"]
        assert (layer.router.bias is not None) == router_bias

        for batch in (1, 5):
            x = torch.randn(batch, 8, 16, requires_grad=True)
            y = model(x)
            assert y.shape == (batch, 8, 16)
            with torch.no_grad():
                ref = _dense_sample_oracle(layer, x.detach())
                torch.testing.assert_close(y.detach(), ref, rtol=1e-5, atol=1e-5)
            model.zero_grad()
            y.square().mean().backward()
            assert x.grad is not None and torch.isfinite(x.grad).all()
            assert layer.router.weight.grad is not None and torch.isfinite(layer.router.weight.grad).all()
            if router_bias:
                assert layer.router.bias.grad is not None and torch.isfinite(layer.router.bias.grad).all()

    def test_sparse_skipping_of_unselected_experts(self):
        src = """
        def expert(h):
            h = linear(h, 24)
            h = silu(h)
            return linear(h, 16)

        out = moe(expert, x, experts=4, top_k=2, granularity="sample", router_bias=True, name="m")
        """
        model = network(src, input_shape=("B", 4, 16), output_shape=("B", 4, 16), device="cpu", initialization_seed=9)
        layer = model["m"]
        # Force router to ALWAYS select experts 0 and 2 (never 1 or 3).
        with torch.no_grad():
            layer.router.weight.zero_()
            layer.router.bias.copy_(torch.tensor([10.0, -10.0, 8.0, -12.0]))

        calls = [0, 0, 0, 0]
        handles = []
        for idx, exp in enumerate(layer.experts):
            def _make_hook(i):
                def _hook(_mod, _inp, _out):
                    calls[i] += 1
                return _hook
            handles.append(exp.nodes["n_n0"].register_forward_hook(_make_hook(idx)))
        try:
            x = torch.randn(3, 4, 16, requires_grad=True)
            y = model(x)
            y.square().mean().backward()
        finally:
            for h in handles:
                h.remove()

        assert calls == [1, 0, 1, 0]
        # Selected experts received gradients; skipped experts received None!
        for idx in (0, 2):
            assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in layer.experts[idx].parameters())
        for idx in (1, 3):
            assert all(p.grad is None for p in layer.experts[idx].parameters())

    def test_sample_4d_image_tensors_and_shape_changing_experts(self):
        src = """
        def conv_expert(h):
            h = conv(h, 12, kernel_size=3, stride=2, padding=1)
            return silu(h)

        out = moe(conv_expert, x, experts=4, top_k=2, granularity="sample", name="conv_moe")
        """
        plan = resolve(src, input_shape=("B", 8, 8, 8), output_shape=("B", 12, 4, 4))
        model = build(plan, device="cpu", initialization_seed=5)
        layer = model["conv_moe"]
        assert layer.router.weight.shape == (4, 8)  # C = 8 after spatial mean over (2, 3)
        assert layer(torch.empty(0, 8, 8, 8)).shape == (0, 12, 4, 4)

        x = torch.randn(3, 8, 8, 8, requires_grad=True)
        y = model(x=x)["output"]
        assert y.shape == (3, 12, 4, 4)
        with torch.no_grad():
            torch.testing.assert_close(y.detach(), _dense_sample_oracle(layer, x.detach()), rtol=1e-5, atol=1e-5)
        y.square().mean().backward()
        assert x.grad is not None and x.grad.abs().sum() > 0

    def test_fixed_batch_contract_with_sparse_routing(self):
        # Even when outer plan declares fixed batch size 4, sparse experts receive N_e <= 4!
        src = """
        def expert(h):
            return linear(h, 16)

        out = moe(expert, x, experts=4, top_k=1, granularity="sample", name="m")
        """
        model = network(src, input_shape=(4, 8, 16), output_shape=(4, 8, 16), device="cpu", initialization_seed=1)
        x = torch.randn(4, 8, 16)
        y = model(x)
        assert y.shape == (4, 8, 16)
        with torch.no_grad():
            torch.testing.assert_close(y, _dense_sample_oracle(model["m"], x), rtol=1e-5, atol=1e-5)

    def test_piped_form_positional_args_defaults_and_const_conditioning(self):
        src_piped = """
        def expert(h, width=24):
            h = linear(h, width)
            h = silu(h)
            return linear(h, 16)

        linear(16)
        moe(expert, experts=4, top_k=2, name="m")
        """
        plan_piped = resolve(src_piped, input_shape=("B", 12), output_shape=("B", 16))
        m_piped = build(plan_piped, device="cpu", initialization_seed=2)
        assert m_piped(x=torch.randn(3, 12))["output"].shape == (3, 16)

        # Positional experts/top_k and keyword x=
        src_pos = """
        def expert(h):
            return linear(h, 16)

        h = linear(x, 16)
        out = moe(expert, h, 4, 2, name="m")
        """
        src_kw = """
        def expert(h):
            return linear(h, 16)

        h = linear(x, 16)
        out = moe(expert, x=h, experts=4, top_k=2, name="m")
        """
        assert resolve(src_pos, input_shape=("B", 16), output_shape=("B", 16)).semantic_digest == (
            resolve(src_kw, input_shape=("B", 16), output_shape=("B", 16)).semantic_digest
        )

        # Sample-level const conditioning (e.g. cross-attention context)
        src_const = """
        def cond_expert(h, c):
            return cross_attention(h, c, 4)

        out = moe(cond_expert, x, const={"c": cond}, experts=4, top_k=2, granularity="sample", name="cond_moe")
        """
        plan_c = resolve(
            src_const,
            input_shape={"x": ("B", 8, 16), "cond": ("B", 4, 16)},
            output_shape=("B", 8, 16),
        )
        m_c = build(plan_c, device="cpu", initialization_seed=4)
        x = torch.randn(3, 8, 16, requires_grad=True)
        cond = torch.randn(3, 4, 16, requires_grad=True)
        y = m_c(x=x, cond=cond)["output"]
        assert y.shape == (3, 8, 16)
        with torch.no_grad():
            torch.testing.assert_close(y.detach(), _dense_sample_oracle(m_c["cond_moe"], x.detach(), cond.detach()), rtol=1e-5, atol=1e-5)
        y.square().mean().backward()
        assert x.grad is not None and cond.grad is not None and cond.grad.abs().sum() > 0


# ==============================================================================
# Token-Level Block MoE
# ==============================================================================


class TestTokenLevelBlockMoE:
    def test_token_moe_swiglu_3d_oracle_sparse_skip_and_inference(self):
        src = """
        def swiglu_expert(h):
            return swiglu(h, 32)

        out = moe(swiglu_expert, x, experts=4, top_k=2, granularity="token", scoring="softmax", name="tok_moe")
        """
        plan = resolve(src, input_shape=("B", 6, 16), output_shape=("B", 6, 16))
        assert plan.nodes[0].body.input_shape == ("B", 16)
        assert plan.nodes[0].body.output_shape == ("B", 16)

        model = build(plan, device="cpu", initialization_seed=12)
        layer = model["tok_moe"]
        x = torch.randn(3, 6, 16, requires_grad=True)
        y = model(x=x)["output"]
        assert y.shape == (3, 6, 16)
        with torch.no_grad():
            torch.testing.assert_close(y.detach(), _dense_token_oracle(layer, x.detach()), rtol=1e-5, atol=1e-5)
        y.square().mean().backward()
        assert x.grad is not None and layer.router.weight.grad is not None

    def test_token_moe_bidirectional_dim_inference_and_const_modes(self):
        # Omitted linear() output dim inferred backward from outer [B, 5, 24]!
        src = """
        def proj_expert(h, c):
            h = add(h, linear(c, 16))
            return linear(h)

        out = moe(proj_expert, x, const={"c": cond}, experts=3, top_k=2, granularity="token", name="tok_c")
        """
        # Case 1: per-sample conditioning cond=[B, 10]
        plan_s = resolve(
            src,
            input_shape={"x": ("B", 5, 16), "cond": ("B", 10)},
            output_shape=("B", 5, 24),
        )
        assert plan_s.nodes[0].body.output_shape == ("B", 24)
        m_s = build(plan_s, device="cpu", initialization_seed=6)
        x = torch.randn(2, 5, 16, requires_grad=True)
        cond_s = torch.randn(2, 10, requires_grad=True)
        y_s = m_s(x=x, cond=cond_s)["output"]
        assert y_s.shape == (2, 5, 24)
        with torch.no_grad():
            torch.testing.assert_close(y_s.detach(), _dense_token_oracle(m_s["tok_c"], x.detach(), cond_s.detach()), rtol=1e-5, atol=1e-5)
        y_s.square().mean().backward()
        assert x.grad is not None and cond_s.grad is not None

        # Case 2: per-token conditioning cond=[B, 5, 10]
        plan_t = resolve(
            src,
            input_shape={"x": ("B", 5, 16), "cond": ("B", 5, 10)},
            output_shape=("B", 5, 24),
        )
        m_t = build(plan_t, device="cpu", initialization_seed=7)
        x2 = torch.randn(2, 5, 16)
        cond_t = torch.randn(2, 5, 10)
        y_t = m_t(x=x2, cond=cond_t)["output"]
        assert y_t.shape == (2, 5, 24)
        with torch.no_grad():
            torch.testing.assert_close(y_t, _dense_token_oracle(m_t["tok_c"], x2, cond_t), rtol=1e-5, atol=1e-5)

        # Case 3: codegen parity for both per-sample and per-token const!
        for pl, mod, c_in in ((plan_s, m_s, cond_s.detach()), (plan_t, m_t, cond_t)):
            _, sa = _exec_standalone(pl)
            sa.load_state_dict(mod.state_dict(), strict=True)
            with torch.no_grad():
                torch.testing.assert_close(sa(x2, c_in), mod(x=x2, cond=c_in)["output"], rtol=1e-5, atol=1e-5)

    def test_token_moe_rank2_and_dense_parity(self):
        src_dense = """
        def expert(h):
            return swiglu(h, 24)

        out = moe(expert, x, experts=3, top_k=3, granularity="token", scoring="sigmoid", name="m")
        """
        model = network(src_dense, input_shape=("B", 16), output_shape=("B", 16), device="cpu", initialization_seed=3)
        x = torch.randn(4, 16)
        with torch.no_grad():
            torch.testing.assert_close(model(x), _dense_token_oracle(model["m"], x), rtol=1e-5, atol=1e-5)


# ==============================================================================
# Composition with loop() (Both Directions!) & for _ in range(N)
# ==============================================================================


class TestLoopComposition:
    def test_moe_inside_loop_shared_params_dynamic_routing_grads_and_step_override(self):
        src = """
        def attn_expert(h):
            return attention(h, 6, rope=True, spatial_shape=(8, 8), name="attn")

        def step_block(h):
            b = moe(attn_expert, h, experts=8, top_k=2, granularity="sample", scoring="sigmoid", name="moe_attn")
            return add(h, b)

        out = loop(step_block, x, steps=4, name="g_s8")
        """
        plan = resolve(src, input_shape=("B", 64, 48), output_shape=("B", 64, 48))
        assert plan.schema_version == 2
        assert plan.nodes[0].op == "loop@1"
        assert plan.nodes[0].body.schema_version == 2
        assert plan.nodes[0].body.nodes[0].op == "moe_block@1"

        model = network(src, input_shape=("B", 64, 48), output_shape=("B", 64, 48), device="cpu", initialization_seed=21)
        loop_mod = model["g_s8"]
        assert isinstance(loop_mod, LoopModule)
        moe_mod = loop_mod.body["moe_attn"]
        assert isinstance(moe_mod, MoEBlockModule)

        # Verify parameters are SHARED across all 4 loop iterations (NOT 4x duplicated!)
        single_expert_params = sum(p.numel() for p in moe_mod.experts[0].parameters())
        router_params = sum(p.numel() for p in moe_mod.router.parameters())
        expected_total = router_params + 8 * single_expert_params
        actual_total = sum(p.numel() for p in model.parameters())
        assert actual_total == expected_total

        # Profile matches exact parameter count and scales FLOPs / applied_parameters by steps
        prof4 = plan.profile(batch_size=2)
        prof6 = plan.profile(batch_size=2, loop_steps=6)
        assert prof4.total_parameters == actual_total
        assert prof6.total_parameters == actual_total
        assert prof4.active_parameters == router_params + 2 * single_expert_params
        assert prof4.applied_parameters == 4 * prof4.active_parameters
        assert prof6.applied_parameters == 6 * prof4.active_parameters
        assert prof6.forward_flops > prof4.forward_flops

        # Verify dynamic routing can change across iterations!
        routed_per_step: list[tuple[int, ...]] = []
        def _record_router(_mod, _inp, logits):
            _, idx = torch.topk(logits, 2, dim=-1)
            routed_per_step.append(tuple(idx[0].tolist()))

        # Amplify expert weights so residual update shifts sample mean across router decision boundaries.
        with torch.no_grad():
            for p in moe_mod.experts.parameters():
                p.mul_(5.0)
            moe_mod.router.weight.mul_(5.0)
        handle = moe_mod.router.register_forward_hook(_record_router)
        try:
            x = torch.randn(2, 64, 48, requires_grad=True)
            trace: dict = {}
            y4 = model(x, loop_trace=trace)
        finally:
            handle.remove()

        assert len(routed_per_step) == 4
        assert len(set(routed_per_step)) >= 2, f"Expected routing to adapt across loop iterations, got {routed_per_step}"
        assert len(trace["g_s8"]) == 4

        # Gradients flow through both loop and moe!
        y4.square().mean().backward()
        assert x.grad is not None and x.grad.abs().sum() > 0
        assert moe_mod.router.weight.grad is not None and moe_mod.router.weight.grad.abs().sum() > 0

        # Runtime loop_steps override works!
        with torch.no_grad():
            y2 = model(x.detach(), loop_steps=2)
            y6 = model(x.detach(), loop_steps=6)
            assert not torch.allclose(y2, y4.detach())
            assert not torch.allclose(y4.detach(), y6)

        # Standalone codegen parity (including loop_steps override!)
        _, sa = _exec_standalone(plan)
        sa.load_state_dict(model.state_dict(), strict=True)
        with torch.no_grad():
            torch.testing.assert_close(sa(x.detach()), model(x.detach()), rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(sa(x.detach(), loop_steps=2), y2, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(sa(x.detach(), loop_steps=6), y6, rtol=1e-5, atol=1e-5)

    def test_reverse_composition_loop_inside_moe_expert(self):
        src = """
        def inner_step(h):
            return add(h, tanh(linear(h, 16)))

        def looped_expert(h):
            return loop(inner_step, h, steps=3, name="inner_loop")

        out = moe(looped_expert, x, experts=4, top_k=2, granularity="sample", name="routed_loops")
        """
        plan = resolve(src, input_shape=("B", 16), output_shape=("B", 16))
        assert plan.schema_version == 2
        assert plan.nodes[0].op == "moe_block@1"
        assert plan.nodes[0].body.schema_version == 2
        assert plan.nodes[0].body.nodes[0].op == "loop@1"

        # JSON round-trip preserves nested schema_version=2 byte-identically
        saved = plan.to_json()
        restored = ResolvedPlan.from_json(saved)
        assert restored.to_json() == saved

        model = network(src, input_shape=("B", 16), output_shape=("B", 16), device="cpu", initialization_seed=14)
        prof3 = plan.profile(batch_size=2)
        prof5 = plan.profile(batch_size=2, loop_steps=5)
        assert prof3.total_parameters == sum(p.numel() for p in model.parameters())
        assert prof5.total_parameters == prof3.total_parameters
        assert prof5.forward_flops > prof3.forward_flops

        x = torch.randn(3, 16, requires_grad=True)
        y3 = model(x)
        y3.square().mean().backward()
        assert x.grad is not None and x.grad.abs().sum() > 0

        with torch.no_grad():
            y5 = model(x.detach(), loop_steps=5)
            y5_dict = model(x.detach(), loop_steps={"inner_loop": 5})
            torch.testing.assert_close(y5, y5_dict)
            assert not torch.allclose(y3.detach(), y5)

        # Standalone codegen parity including scalar & dict loop_steps override!
        _, sa = _exec_standalone(restored)
        sa.load_state_dict(model.state_dict(), strict=True)
        with torch.no_grad():
            torch.testing.assert_close(sa(x.detach()), model(x.detach()), rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(sa(x.detach(), loop_steps=5), y5, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(sa(x.detach(), loop_steps={"inner_loop": 5}), y5, rtol=1e-5, atol=1e-5)

    def test_moe_inside_unrolled_for_loop(self):
        src = """
        def expert(h):
            return linear(h, 16)

        h = x
        for _ in range(3):
            h = add(h, moe(expert, h, experts=3, top_k=2, name="stage"))
        out = h
        """
        plan = resolve(src, input_shape=("B", 16), output_shape=("B", 16))
        moe_ids = [n.id for n in plan.nodes if n.op == "moe_block@1"]
        assert moe_ids == ["stage0", "stage1", "stage2"]
        model = build(plan, device="cpu", initialization_seed=8)
        assert model["stage0"].router.weight.data_ptr() != model["stage1"].router.weight.data_ptr()
        assert model(x=torch.randn(2, 16))["output"].shape == (2, 16)


# ==============================================================================
# Exact fwAD (torch.autograd.forward_ad) & R1 Double-Backward on Dense Routing
# ==============================================================================


class TestForwardADAndR1:
    @pytest.mark.parametrize("scoring", ["softmax", "sigmoid"])
    @pytest.mark.parametrize("granularity", ["sample", "token"])
    def test_dense_routing_exact_fwad_and_r1_backward(self, scoring, granularity):
        src = f"""
        def expert(h):
            h = linear(h, 24)
            h = silu(h)
            return linear(h, 12)

        out = moe(
            expert, x, experts=3, top_k=3,
            granularity="{granularity}", scoring="{scoring}",
            routed_scaling_factor=1.5, router_bias=True, name="dense_moe",
        )
        """
        shape = ("B", 4, 12)
        model = network(src, input_shape=shape, output_shape=shape, device="cpu", initialization_seed=19).double()
        x = torch.randn(2, 4, 12, dtype=torch.float64)
        v = torch.randn_like(x)
        u = torch.randn_like(x)

        # 1. Exact fwAD JVP
        with fwAD.dual_level():
            dual_y = model(fwAD.make_dual(x, v))
            y_primal, y_tangent = fwAD.unpack_dual(dual_y)

        # 2. Central finite difference check
        eps = 1e-6
        with torch.no_grad():
            fd = (model(x + eps * v) - model(x - eps * v)) / (2 * eps)
        torch.testing.assert_close(y_tangent, fd, rtol=1e-6, atol=1e-7)

        # 3. Reverse-mode VJP inner-product identity <u, J v> == <J^T u, v>
        x_req = x.clone().requires_grad_(True)
        y_rev = model(x_req)
        (jtu,) = torch.autograd.grad((y_rev * u).sum(), x_req, create_graph=True)
        torch.testing.assert_close((u * y_tangent).sum(), (jtu * v).sum(), rtol=1e-10, atol=1e-10)

        # 4. Exact fwAD R1 parameter gradient parity vs reverse-over-reverse!
        model.zero_grad()
        r1_fwad = y_tangent.square().mean()
        r1_fwad.backward()
        fwad_param_grads = [p.grad.clone() for p in model.parameters()]
        assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in fwad_param_grads)

        # Reference R1 gradient via reverse-over-reverse on <v, J^T u_i> -> directional deriv
        # Compute Jv via autograd on scalarized output with dummy vector w: d/dw <w, Jv> = Jv
        model.zero_grad()
        x_req2 = x.clone().requires_grad_(True)
        y_rev2 = model(x_req2)
        w = torch.zeros_like(y_rev2, requires_grad=True)
        (g_x2,) = torch.autograd.grad((y_rev2 * w).sum(), x_req2, create_graph=True)
        (jv_ref,) = torch.autograd.grad((g_x2 * v).sum(), w, create_graph=True)
        r1_ref = jv_ref.square().mean()
        r1_ref.backward()
        ref_param_grads = [p.grad.clone() for p in model.parameters()]

        for g_fw, g_ref in zip(fwad_param_grads, ref_param_grads):
            torch.testing.assert_close(g_fw, g_ref, rtol=1e-9, atol=1e-9)

    def test_dense_looped_rope_attention_fwad_and_codegen_parity(self):
        src = """
        def attn_expert(h):
            h = layer_norm(h)
            return attention(h, 4, rope=True, spatial_shape=(4, 4), name="attn")

        def step(h):
            b = moe(attn_expert, h, experts=3, top_k=3, granularity="sample", scoring="sigmoid", name="moe_attn")
            return add(h, b)

        out = loop(step, x, steps=2, name="core")
        """
        plan = resolve(src, input_shape=("B", 16, 32), output_shape=("B", 16, 32))
        model = build(plan, device="cpu", initialization_seed=23).double()
        _, sa = _exec_standalone(plan)
        sa.load_state_dict(model.state_dict(), strict=True)
        sa = sa.double()

        x = torch.randn(2, 16, 32, dtype=torch.float64)
        v = torch.randn_like(x)
        with sdpa_kernel(SDPBackend.MATH), fwAD.dual_level():
            y_p, y_t = fwAD.unpack_dual(model(x=fwAD.make_dual(x, v))["output"])
            sa_p, sa_t = fwAD.unpack_dual(sa(fwAD.make_dual(x, v)))

        torch.testing.assert_close(sa_p, y_p, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(sa_t, y_t, rtol=1e-10, atol=1e-10)

        # Also verify exact fwAD + R1 parameter backward on a looped dense conv critic!
        src_critic = """
        def conv_expert(h):
            h = conv(h, 8, kernel_size=3, padding=1)
            h = silu(h)
            return conv(h, 8, kernel_size=3, padding=1)

        def step(h):
            b = moe(conv_expert, h, experts=3, top_k=3, granularity="sample", scoring="softmax", name="moe_conv")
            return add(h, b)

        out = loop(step, x, steps=2, name="critic_core")
        """
        critic = network(src_critic, input_shape=("B", 8, 4, 4), output_shape=("B", 8, 4, 4), device="cpu", initialization_seed=29)
        img = torch.randn(2, 8, 4, 4)
        dv = torch.randn_like(img)
        with fwAD.dual_level():
            _, img_t = fwAD.unpack_dual(critic(fwAD.make_dual(img, dv)))
        r1 = img_t.square().mean()
        r1.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in critic.parameters())


# ==============================================================================
# Frontend Parity, Tooling (Prepared, Profile, Matching, Ties, Init, Diff, Mermaid)
# ==============================================================================


class TestToolingAndIntegration:
    def test_hndl_ops_moe_and_ops_moe_block_identical_semantic_digest(self):
        hndl_src = """
        def attn_expert(h):
            return attention(h, 4, rope=True, spatial_shape=(4, 4), name="attn")

        out = moe(attn_expert, x, experts=4, top_k=2, granularity="sample", scoring="sigmoid", name="m")
        """

        def py_overloaded(x):
            def attn_expert(h):
                return ops.attention(h, 4, rope=True, spatial_shape=(4, 4), name="attn")
            return ops.moe(attn_expert, x, experts=4, top_k=2, granularity="sample", scoring="sigmoid", name="m")

        def py_explicit(x):
            def attn_expert(z):
                return ops.attention(z, 4, rope=True, spatial_shape=(4, 4), name="attn")
            return ops.moe_block(attn_expert, x, experts=4, top_k=2, granularity="sample", scoring="sigmoid", name="m")

        p_hndl = resolve(hndl_src, input_shape=("B", 16, 32), output_shape=("B", 16, 32))
        p_over = resolve_callable(py_overloaded, input_shape=("B", 16, 32), output_shape=("B", 16, 32))
        p_expl = resolve_callable(py_explicit, input_shape=("B", 16, 32), output_shape=("B", 16, 32))
        assert p_hndl.semantic_digest == p_over.semantic_digest == p_expl.semantic_digest

        # Also test network_from_callable end-to-end
        m = network_from_callable(py_overloaded, input_shape=("B", 16, 32), output_shape=("B", 16, 32), device="cpu", initialization_seed=1)
        assert m(torch.randn(2, 16, 32)).shape == (2, 16, 32)

    def test_prepared_network_codegen_deepcopy_param_groups_and_depth_scaled(self):
        src = """
        def expert(h):
            h = layer_norm(h)
            return linear(h, 16)

        def step(h):
            b = moe(expert, h, experts=4, top_k=2, name="m")
            return add(h, b)

        out = loop(step, x, steps=3, name="core")
        """
        plan = resolve(src, input_shape=("B", 4, 16), output_shape=("B", 4, 16))
        model = network(
            src,
            input_shape=("B", 4, 16),
            output_shape=("B", 4, 16),
            device="cpu",
            initialization_seed=31,
            init_policy="depth_scaled",
        )
        prepared = model.prepare()
        cloned = copy.deepcopy(model)
        _, sa = _exec_standalone(plan)
        sa.load_state_dict(model.state_dict(), strict=True)

        x = torch.randn(3, 4, 16)
        with torch.no_grad():
            ref = model(x)
            torch.testing.assert_close(prepared(x), ref, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(cloned(x), ref, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(sa(x), ref, rtol=1e-5, atol=1e-5)

        # param_groups partitions 2D weights vs 1D norm/bias params cleanly
        groups = model.param_groups(weight_decay=0.05)
        assert len(groups) == 2
        total_grouped = sum(len(g["params"]) for g in groups)
        assert total_grouped == len(list(model.parameters()))

        # describe / repr / mermaid / diff
        assert "moe_block" in plan.describe()
        assert "moe_block" in plan.nodes[0].body.to_mermaid()
        assert "moe_block(4x, top_k=2)" in repr(plan.nodes[0].body)
        plan2 = resolve(src.replace("experts=4", "experts=6"), input_shape=("B", 4, 16), output_shape=("B", 4, 16))
        diff = plan.diff(plan2)
        assert not diff.same_digest
        assert diff.param_delta > 0

    def test_align_plans_and_load_matched_state_dict(self):
        src_template = """
        def expert(h):
            return attention(h, 4, rope=True, spatial_shape=(4, 4), name="attn")

        h = linear(x, 32, name="in_proj")
        h = moe(expert, h, experts=4, top_k=TOPK, scoring=SCORING, router_bias=RBIAS, name="moe_attn")
        out = linear(h, 32, name="out_proj")
        """
        plan_a = resolve(
            src_template.replace("TOPK", "2").replace("SCORING", '"softmax"').replace("RBIAS", "False"),
            input_shape=("B", 16, 32),
            output_shape=("B", 16, 32),
        )
        plan_b = resolve(
            src_template.replace("TOPK", "4").replace("SCORING", '"sigmoid"').replace("RBIAS", "True"),
            input_shape=("B", 16, 32),
            output_shape=("B", 16, 32),
        )
        alignment = align_plans(plan_a, plan_b)
        matched = {(m.source_node, m.target_node) for m in alignment.matches}
        assert ("moe_attn", "moe_attn") in matched

        model_a = build(plan_a, device="cpu", initialization_seed=11)
        model_b = build(plan_b, device="cpu", initialization_seed=22)
        router_id_before = id(model_b["moe_attn"].router.weight)
        receipt = load_matched_state_dict(model_b, model_a.state_dict(), source_plan=plan_a)
        # In-place identity preserved; only router.bias is new!
        assert id(model_b["moe_attn"].router.weight) == router_id_before
        assert receipt.unmatched_target == ("nodes.n_moe_attn.router.bias",)
        torch.testing.assert_close(model_b["moe_attn"].router.weight, model_a["moe_attn"].router.weight)
        for e in range(4):
            torch.testing.assert_close(
                model_b["moe_attn"].experts[e]["attn"].q_proj.weight,
                model_a["moe_attn"].experts[e]["attn"].q_proj.weight,
            )

    def test_wildcard_tie_init_and_trainable_on_moe_block(self):
        src = """
        def expert(h):
            return linear(h, 16)

        h = moe(
            expert, x, experts=3, top_k=2,
            init={"router.weight": 0},
            trainable={"router.weight": False},
            name="m0",
        )
        out = moe(expert, h, experts=3, top_k=2, name="m1", tie="m0")
        """
        plan = resolve(src, input_shape=("B", 16), output_shape=("B", 16))
        model = build(plan, device="cpu", initialization_seed=7)
        m0, m1 = model["m0"], model["m1"]
        assert torch.all(m0.router.weight == 0)
        assert not m0.router.weight.requires_grad
        assert m0.router.weight is m1.router.weight
        for name, p in m0.named_parameters():
            assert m1.get_parameter(name) is p

        # Unique parameter counts charge tied copy 0
        counts = parameter_counts(plan, unique=True)
        assert counts["m0"] > 0 and counts["m1"] == 0
        prof = plan.profile(batch_size=2)
        assert prof.total_parameters == sum(p.numel() for p in set(model.parameters()))

        # Codegen parity with ties + init + trainable
        _, sa = _exec_standalone(plan)
        sa.load_state_dict(model.state_dict(), strict=True)
        assert sa.nodes["n_m0"].router.weight.data_ptr() == sa.nodes["n_m1"].router.weight.data_ptr()
        x = torch.randn(2, 16)
        with torch.no_grad():
            torch.testing.assert_close(sa(x), model(x=x)["output"], rtol=1e-5, atol=1e-5)

    def test_json_corruption_and_streaming_contract(self):
        src = """
        def expert(h):
            return linear(h, 16)

        out = moe(expert, x, experts=3, top_k=2, granularity="sample", name="m")
        """
        plan = resolve(src, input_shape=("B", 4, 16), output_shape=("B", 4, 16))
        raw = json.loads(plan.to_json())
        raw["schema_version"] = 1
        with pytest.raises(HNDLError, match="E_STATE_VERSION"):
            ResolvedPlan.from_json(json.dumps(raw))

        # Sample-level moe_block inside causal streaming model cleanly reports E_UNSUPPORTED
        src_stream = """
        h = attention(x, 4, causal=True, name="attn")
        def expert(t):
            return linear(t, 16)
        out = moe(expert, h, experts=3, top_k=2, granularity="sample", name="m")
        """
        m_stream = network(src_stream, input_shape=("B", 4, 16), output_shape=("B", 4, 16), device="cpu").eval()
        cache = InferenceCache(max_seq_len=8)
        with torch.no_grad(), pytest.raises(HNDLError, match="E_UNSUPPORTED"):
            m_stream(torch.randn(1, 2, 16), cache=cache)

        # Token-level stateless moe_block DOES stream cleanly with InferenceCache!
        src_tok_stream = src_stream.replace('granularity="sample"', 'granularity="token"')
        m_tok = network(src_tok_stream, input_shape=("B", 4, 16), output_shape=("B", 4, 16), device="cpu", initialization_seed=5).eval()
        x_seq = torch.randn(1, 4, 16)
        with torch.no_grad():
            full = m_tok(x_seq)
            cache2 = InferenceCache(max_seq_len=8)
            chunks = [m_tok(x_seq[:, t:t + 1], cache=cache2) for t in range(4)]
            torch.testing.assert_close(torch.cat(chunks, dim=1), full, rtol=1e-5, atol=1e-5)


# ==============================================================================
# Backward Compatibility & Validation Error Paths
# ==============================================================================


class TestBackwardCompatibilityAndValidation:
    def test_legacy_ffn_moe_operator_untouched_and_coexists(self):
        # Pure legacy FFN moe keeps schema_version == 1 and op == "moe@1"
        legacy_src = """
        h = moe(x, experts=4, hidden=32, top_k=2, expert_kind="swiglu", scoring="sigmoid", name="ffn_moe")
        out = moe(2, 16, top_k=1)
        """
        plan = resolve(legacy_src, input_shape=("B", 4, 16), output_shape=("B", 4, 16))
        assert plan.schema_version == 1
        assert [n.op for n in plan.nodes] == ["moe@1", "moe@1"]
        m = build(plan, device="cpu", initialization_seed=4)
        assert m(x=torch.randn(2, 4, 16))["output"].shape == (2, 4, 16)

        # Python ops.moe legacy form untouched (3-arg order is experts, top_k, hidden)
        def py_legacy(x):
            h = ops.moe(x, 4, 2, 32, expert_kind="swiglu", scoring="sigmoid", name="ffn_moe")
            return ops.moe(h, 2, 1, 16)

        plan_py = resolve_callable(py_legacy, input_shape=("B", 4, 16), output_shape=("B", 4, 16))
        assert plan_py.semantic_digest == plan.semantic_digest

        # Both block-level moe(macro, ...) and legacy FFN moe(...) coexist in one config!
        mixed_src = """
        def attn_expert(h):
            return attention(h, 4, name="attn")

        h = moe(attn_expert, x, experts=3, top_k=2, granularity="sample", name="block_moe")
        out = moe(h, experts=4, hidden=32, top_k=2, name="ffn_moe")
        """
        mixed_plan = resolve(mixed_src, input_shape=("B", 4, 16), output_shape=("B", 4, 16))
        assert mixed_plan.schema_version == 2
        assert [n.op for n in mixed_plan.nodes] == ["moe_block@1", "moe@1"]
        m_mix = build(mixed_plan, device="cpu", initialization_seed=5)
        assert m_mix(x=torch.randn(2, 4, 16))["output"].shape == (2, 4, 16)

    def test_validation_and_error_paths(self):
        shapes = {"input_shape": ("B", 4, 16), "output_shape": ("B", 4, 16)}

        # Self-recursion forbidden
        with pytest.raises(HNDLError, match="E_SYNTAX"):
            resolve("def f(h):\n    return moe(f, h, experts=2)\nmoe(f, x, experts=2)", **shapes)

        # Missing experts
        with pytest.raises(HNDLError, match="E_ARGUMENT"):
            resolve("def f(h):\n    return linear(h, 16)\nmoe(f, x)", **shapes)

        # top_k > experts and top_k < 1
        with pytest.raises(HNDLError, match="E_ARGUMENT"):
            resolve("def f(h):\n    return linear(h, 16)\nmoe(f, x, experts=2, top_k=3)", **shapes)
        with pytest.raises(HNDLError, match="E_ARGUMENT"):
            resolve("def f(h):\n    return linear(h, 16)\nmoe(f, x, experts=2, top_k=0)", **shapes)

        # Invalid granularity / scoring / scaling / router_bias / unknown kwarg
        with pytest.raises(HNDLError, match="E_ARGUMENT"):
            resolve("def f(h):\n    return linear(h, 16)\nmoe(f, x, experts=2, granularity='patch')", **shapes)
        with pytest.raises(HNDLError, match="E_ARGUMENT"):
            resolve("def f(h):\n    return linear(h, 16)\nmoe(f, x, experts=2, scoring='relu')", **shapes)
        with pytest.raises(HNDLError, match="E_ARGUMENT"):
            resolve("def f(h):\n    return linear(h, 16)\nmoe(f, x, experts=2, routed_scaling_factor=0.0)", **shapes)
        with pytest.raises(HNDLError, match="E_ARGUMENT"):
            resolve("def f(h):\n    return linear(h, 16)\nmoe(f, x, experts=2, router_bias=1)", **shapes)
        with pytest.raises(HNDLError, match="E_ARGUMENT"):
            resolve("def f(h):\n    return linear(h, 16)\nmoe(f, x, experts=2, hidden=32)", **shapes)

        # Token granularity rejects rank-4 image tensors
        with pytest.raises(HNDLError, match="E_CONSTRAINT"):
            resolve(
                'def f(h):\n    return conv(h, 8, kernel_size=1)\nmoe(f, x, experts=2, granularity="token")',
                input_shape=("B", 8, 4, 4),
                output_shape=("B", 8, 4, 4),
            )

        # Integer input dtype rejected for router
        with pytest.raises(HNDLError, match="E_DTYPE"):
            resolve(
                "def f(h):\n    return embedding(h, 32, 16)\nmoe(f, x, experts=2)",
                input_shape=("B", 4),
                output_shape=("B", 4, 16),
                input_dtype="int64",
            )

        # Multi-output expert rejected
        with pytest.raises(HNDLError, match="E_OUTPUT"):
            resolve("def f(h):\n    return split(h, 8, dim=2)\nmoe(f, x, experts=2)", **shapes)

        # Capturing an outer Symbol inside ops.moe fails with E_CAPTURE
        def leaky(x):
            e = ops.linear(x, 16)
            return ops.moe(lambda h: ops.add(h, e), e, experts=2)

        with pytest.raises(HNDLError, match="E_CAPTURE"):
            resolve_callable(leaky, **shapes)
