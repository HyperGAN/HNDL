"""Tests for Looped Transformers: wildcard/scoped ties, tie hygiene, subgraph hardening, and structured loop()."""

from __future__ import annotations

import copy
import json
import subprocess
import sys

import pytest
import torch

from hndl import (
    HNDLError,
    Registry,
    ResolvedPlan,
    ops,
    resolve,
    resolve_callable,
)
from hndl.inference import InferenceCache
from hndl.operators._packing import prepare_packed
from hndl.torch import (
    LoopModule,
    build,
    construct,
    network,
    parameter_counts,
)
from hndl.types import digest


def _exec_standalone(plan: ResolvedPlan, class_name: str = "Model"):
    source = plan.to_python_source(class_name=class_name)
    assert "import hndl" not in source and "from hndl" not in source
    namespace: dict = {}
    exec(compile(source, "<standalone>", "exec"), namespace)
    return source, namespace[class_name]()


# ==============================================================================
# Part A1: Whole-Node & Wildcard Weight Tying
# ==============================================================================


class TestWildcardWeightTying:
    def test_shorthand_and_wildcard_tie_hndl_and_ops(self):
        hndl_src = """
        h = transformer_block(x, 4, causal=True, name="core0")
        h = transformer_block(h, 4, causal=True, name="core1", tie="core0")
        out = transformer_block(h, 4, causal=True, name="core2", tie={"*": "core0.*"})
        """
        plan_hndl = resolve(hndl_src, input_shape=("B", 6, 16), output_shape=("B", 6, 16))
        assert plan_hndl.schema_version == 1
        assert plan_hndl.nodes[1].parameter_ties == {"*": "core0.*"}
        assert plan_hndl.nodes[2].parameter_ties == {"*": "core0.*"}

        def py_fn(x):
            h = ops.transformer_block(x, 4, causal=True, name="core0")
            h = ops.transformer_block(h, 4, causal=True, name="core1", tie="core0")
            return ops.transformer_block(h, 4, causal=True, name="core2", tie={"*": "core0.*"})

        plan_ops = resolve_callable(py_fn, input_shape=("B", 6, 16), output_shape=("B", 6, 16))
        assert plan_hndl.semantic_digest == plan_ops.semantic_digest

        # Untied plan has a distinct semantic digest
        untied_src = """
        h = transformer_block(x, 4, causal=True, name="core0")
        h = transformer_block(h, 4, causal=True, name="core1")
        out = transformer_block(h, 4, causal=True, name="core2")
        """
        untied_plan = resolve(untied_src, input_shape=("B", 6, 16), output_shape=("B", 6, 16))
        assert untied_plan.semantic_digest != plan_hndl.semantic_digest

        # JSON round-trip is byte-identical
        saved = plan_hndl.to_json()
        restored = ResolvedPlan.from_json(saved)
        assert restored.to_json() == saved
        assert restored.semantic_digest == plan_hndl.semantic_digest

        model = build(restored, device="cpu", initialization_seed=7)
        c0, c1, c2 = model["core0"], model["core1"], model["core2"]
        p0 = dict(c0.named_parameters())
        p1 = dict(c1.named_parameters())
        p2 = dict(c2.named_parameters())
        assert set(p0) == set(p1) == set(p2) and len(p0) > 0
        for name in p0:
            assert p0[name] is p1[name] is p2[name]
            assert p0[name].data_ptr() == p1[name].data_ptr() == p2[name].data_ptr()

        # Unique parameter counts charge tied copies 0
        counts = parameter_counts(plan_hndl, unique=True)
        assert counts["core0"] > 0
        assert counts["core1"] == 0 and counts["core2"] == 0

        # Gradient accumulation across all 3 passes
        x = torch.randn(2, 6, 16, requires_grad=True)
        y = model(x=x)["output"]
        y.square().mean().backward()
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in c0.parameters())

        # Standalone codegen parity + pointer equality
        _, standalone = _exec_standalone(plan_hndl)
        standalone.load_state_dict(model.state_dict(), strict=True)
        sc0, sc1, sc2 = standalone.nodes["n_core0"], standalone.nodes["n_core1"], standalone.nodes["n_core2"]
        for name, param in sc0.named_parameters():
            assert sc1.get_parameter(name).data_ptr() == param.data_ptr()
            assert sc2.get_parameter(name).data_ptr() == param.data_ptr()
        with torch.no_grad():
            torch.testing.assert_close(standalone(x.detach()), model(x=x.detach())["output"])

    def test_prefix_wildcard_tie_attn_only(self):
        src = """
        h = transformer_block(x, 4, causal=True, name="core0")
        out = transformer_block(h, 4, causal=True, name="core1", tie={"attn.*": "core0.attn.*"})
        """
        plan = resolve(src, input_shape=("B", 4, 16), output_shape=("B", 4, 16))
        model = build(plan, device="cpu", initialization_seed=3)
        c0, c1 = model["core0"], model["core1"]
        for name, p0 in c0.attn.named_parameters():
            assert c1.attn.get_parameter(name).data_ptr() == p0.data_ptr()
        # FFN weights stay independent
        assert c0.ffn.up.weight.data_ptr() != c1.ffn.up.weight.data_ptr()
        assert c0.norm1.weight.data_ptr() != c1.norm1.weight.data_ptr()

        # Standalone codegen parity and partial tying preserved
        _, standalone = _exec_standalone(plan)
        standalone.load_state_dict(model.state_dict(), strict=True)
        assert standalone.nodes["n_core0"].attn.q_proj.weight.data_ptr() == standalone.nodes["n_core1"].attn.q_proj.weight.data_ptr()
        assert standalone.nodes["n_core0"].ffn.up.weight.data_ptr() != standalone.nodes["n_core1"].ffn.up.weight.data_ptr()
        x = torch.randn(2, 4, 16)
        with torch.no_grad():
            torch.testing.assert_close(standalone(x), model(x=x)["output"])

    def test_wildcard_tie_persistent_buffers_and_moe(self):
        src = """
        h = batch_norm(x, name="bn0")
        out = batch_norm(h, name="bn1", tie="bn0")
        """
        plan = resolve(src, input_shape=("B", 8, 4, 4), output_shape=("B", 8, 4, 4))
        model = build(plan, device="cpu", initialization_seed=1)
        assert model["bn0"].weight is model["bn1"].weight
        assert model["bn0"].running_mean is model["bn1"].running_mean
        assert model["bn0"].running_var is model["bn1"].running_var

        # MoE whole-node tie produces compact standalone codegen (loop, not per-expert enumeration)
        moe_src = """
        h = moe(x, experts=8, top_k=2, hidden=16, name="m0")
        out = moe(h, experts=8, top_k=2, hidden=16, name="m1", tie="m0")
        """
        moe_plan = resolve(moe_src, input_shape=("B", 4, 8), output_shape=("B", 4, 8))
        moe_model = build(moe_plan, device="cpu", initialization_seed=2)
        for name, p in moe_model["m0"].named_parameters():
            assert moe_model["m1"].get_parameter(name).data_ptr() == p.data_ptr()
        code, standalone = _exec_standalone(moe_plan)
        assert "named_parameters" in code
        assert code.count("setattr") <= 2
        standalone.load_state_dict(moe_model.state_dict(), strict=True)
        x = torch.randn(2, 4, 8)
        with torch.no_grad():
            torch.testing.assert_close(standalone(x), moe_model(x=x)["output"])

    @pytest.mark.parametrize("source_bias,target_bias,detail", [
        (False, True, "source a.bias does not exist"),
        (True, False, "target bias does not exist on b"),
    ])
    def test_exact_tie_requires_an_enabled_parameter(self, source_bias, target_bias, detail):
        plan = resolve(
            f'h = linear(x, 16, bias={source_bias}, name="a")\n'
            f'out = linear(h, 16, bias={target_bias}, name="b", tie={{"bias": "a.bias"}})',
            input_shape=("B", 4, 16), output_shape=("B", 4, 16),
        )
        with pytest.raises(HNDLError, match=f"E_SCHEMA.*{detail}"):
            build(plan, device="cpu")

    def test_invalid_wildcard_ties_rejected(self):
        shapes = {"input_shape": ("B", 4, 16), "output_shape": ("B", 4, 16)}
        with pytest.raises(HNDLError, match="E_SCHEMA"):
            resolve('h = linear(16, name="a")\nlinear(16, tie={"*": "a.weight"})', **shapes)
        with pytest.raises(HNDLError, match="E_SCHEMA"):
            resolve('h = linear(16, name="a")\nlinear(16, tie={"a.*.b": "a.a.*.b"})', **shapes)
        with pytest.raises(HNDLError, match="E_SCHEMA"):
            resolve('h = linear(16, name="a")\nlinear(16, tie="")', **shapes)
        # Nonexistent prefix fails at build
        plan = resolve(
            'h = transformer_block(x, 4, name="a")\ntransformer_block(h, 4, name="b", tie={"missing.*": "a.missing.*"})',
            **shapes,
        )
        with pytest.raises(HNDLError, match="E_SCHEMA"):
            build(plan, device="cpu")
        # Incompatible parameter sets fail at build
        plan_mismatch = resolve(
            'h = transformer_block(x, 4, bias=True, name="a")\ntransformer_block(h, 4, bias=False, name="b", tie="a")',
            **shapes,
        )
        with pytest.raises(HNDLError, match="E_SCHEMA"):
            build(plan_mismatch, device="cpu")


# ==============================================================================
# Part A1b: Macro-Scoped Tie Resolution Bug Fix
# ==============================================================================


class TestMacroScopedTie:
    def test_macro_internal_tie_by_name_and_binding_called_twice(self):
        src = """
        def tied_pair(h):
            a = linear(h, 8, name="first")
            b = linear(a, 8, name="second", tie={"weight": "first.weight"})
            return b

        h = tied_pair(x)
        out = tied_pair(h)
        """
        plan = resolve(src, input_shape=("B", 8), output_shape=("B", 8))
        # Each macro instance ties to its OWN internal 'first', not call 0's!
        ties = {n.id: dict(n.parameter_ties) for n in plan.nodes if n.parameter_ties}
        assert ties == {
            "tied_pair_0_second": {"weight": "tied_pair_0_first.weight"},
            "tied_pair_1_second": {"weight": "tied_pair_1_first.weight"},
        }
        # tie_scope is cleaned out after normalization
        for n in plan.nodes:
            assert "tie_scope" not in (n.source or {})

        model = build(plan, device="cpu", initialization_seed=5)
        assert model["tied_pair_0_first"].weight is model["tied_pair_0_second"].weight
        assert model["tied_pair_1_first"].weight is model["tied_pair_1_second"].weight
        assert model["tied_pair_0_first"].weight is not model["tied_pair_1_first"].weight

        # Also test binding-name ties inside a macro called twice
        src_bind = """
        def tied_bind(h):
            first = linear(h, 8)
            second = linear(first, 8, tie="first")
            return second

        h = tied_bind(x)
        out = tied_bind(h)
        """
        plan_bind = resolve(src_bind, input_shape=("B", 8), output_shape=("B", 8))
        model_bind = build(plan_bind, device="cpu", initialization_seed=5)
        n0, n1, n2, n3 = [model_bind[n.id] for n in plan_bind.nodes]
        assert n0.weight is n1.weight
        assert n2.weight is n3.weight
        assert n0.weight is not n2.weight

        # Round-trip JSON clean
        assert ResolvedPlan.from_json(plan.to_json()).to_json() == plan.to_json()

    def test_nested_macro_scope_tie_innermost_and_outer_fallback(self):
        src = """
        def inner(h):
            a = linear(h, 8, name="p")
            b = linear(a, 8, name="q", tie="p")
            return b

        def outer(h):
            s = linear(h, 8, name="shared")
            h = inner(s)
            return linear(h, 8, name="tail", tie={"weight": "shared.weight"})

        h = outer(x)
        out = outer(h)
        """
        plan = resolve(src, input_shape=("B", 8), output_shape=("B", 8))
        model = build(plan, device="cpu", initialization_seed=9)
        assert model["outer_0_shared"].weight is model["outer_0_tail"].weight
        assert model["outer_1_shared"].weight is model["outer_1_tail"].weight
        assert model["outer_0_shared"].weight is not model["outer_1_shared"].weight
        assert model["outer_0_inner_0_p"].weight is model["outer_0_inner_0_q"].weight
        assert model["outer_1_inner_1_p"].weight is model["outer_1_inner_1_q"].weight
        assert model["outer_0_inner_0_p"].weight is not model["outer_1_inner_1_p"].weight


# ==============================================================================
# Part A2: Cross-Node Init / Trainable Conflict Checks on Tied Weights
# ==============================================================================


class TestTieHygieneConflicts:
    def test_conflicting_trainable_on_tied_weight_raises(self):
        src = """
        a = linear(x, 8, name="a", trainable=False)
        out = linear(a, 8, name="b", tie={"weight": "a.weight"}, trainable=True)
        """
        plan = resolve(src, input_shape=("B", 8), output_shape=("B", 8))
        with pytest.raises(HNDLError, match="E_TRAINABILITY"):
            build(plan, device="cpu")

        src_ov = """
        a = linear(x, 8, name="a", trainable={"weight": False})
        out = linear(a, 8, name="b", tie={"weight": "a.weight"}, trainable={"weight": True})
        """
        plan_ov = resolve(src_ov, input_shape=("B", 8), output_shape=("B", 8))
        with pytest.raises(HNDLError, match="E_TRAINABILITY"):
            build(plan_ov, device="cpu")

    def test_conflicting_init_on_tied_weight_raises(self):
        src = """
        a = linear(x, 8, name="a", init={"weight": 0.1})
        out = linear(a, 8, name="b", tie={"weight": "a.weight"}, init={"weight": 0.2})
        """
        plan = resolve(src, input_shape=("B", 8), output_shape=("B", 8))
        with pytest.raises(HNDLError, match="E_INITIALIZATION"):
            build(plan, device="cpu")

        src_scheme = """
        a = linear(x, 8, name="a", init={"weight": normal(std=0.01)})
        out = linear(a, 8, name="b", tie={"weight": "a.weight"}, init={"weight": normal(std=0.05)})
        """
        plan_scheme = resolve(src_scheme, input_shape=("B", 8), output_shape=("B", 8))
        with pytest.raises(HNDLError, match="E_INITIALIZATION"):
            build(plan_scheme, device="cpu")

    def test_non_conflicting_tied_init_and_trainable_succeed(self):
        # Node 'a' configures init/trainable, tied 'b' leaves defaults -> no conflict, preserves 'a' settings
        src = """
        a = linear(x, 8, name="a", init={"weight": 0.25}, trainable={"weight": False})
        out = linear(a, 8, name="b", tie={"weight": "a.weight"})
        """
        plan = resolve(src, input_shape=("B", 8), output_shape=("B", 8))
        model = build(plan, device="cpu")
        assert model["a"].weight is model["b"].weight
        assert not model["a"].weight.requires_grad
        torch.testing.assert_close(model["a"].weight, torch.full_like(model["a"].weight, 0.25))

        # Matching explicit init + trainable on both nodes also succeeds without conflict
        src_same = """
        a = linear(x, 8, name="a", init={"weight": 0.5}, trainable={"weight": False})
        out = linear(a, 8, name="b", tie={"weight": "a.weight"}, init={"weight": 0.5}, trainable={"weight": False})
        """
        model_same = build(resolve(src_same, input_shape=("B", 8), output_shape=("B", 8)), device="cpu")
        assert not model_same["a"].weight.requires_grad
        torch.testing.assert_close(model_same["a"].weight, torch.full_like(model_same["a"].weight, 0.5))


# ==============================================================================
# Part A3: Group-Aware GEMM Packing for Tied Blocks
# ==============================================================================


class TestGroupAwareTiedPacking:
    def test_tied_transformer_blocks_pack_qkv_and_share_layout(self):
        src = """
        h = transformer_block(x, 4, causal=True, ffn_kind="swiglu", name="core0")
        h = transformer_block(h, 4, causal=True, ffn_kind="swiglu", name="core1", tie="core0")
        out = transformer_block(h, 4, causal=True, ffn_kind="swiglu", name="core2", tie="core0")
        """
        model = network(src, input_shape=("B", 5, 16), output_shape=("B", 5, 16), device="cpu", initialization_seed=11)
        reference = copy.deepcopy(model)
        prepared = model.prepare(pack=True)

        # Verify QKV and SwiGLU layouts were actually created and SHARED across tied blocks!
        qkv_key = (("q_proj", "k_proj", "v_proj"), "weight")
        glu_key = (("gate", "up"), "weight")
        l0_qkv = model["core0"].attn._hndl_packed_layouts[qkv_key]
        l1_qkv = model["core1"].attn._hndl_packed_layouts[qkv_key]
        l2_qkv = model["core2"].attn._hndl_packed_layouts[qkv_key]
        assert l0_qkv is l1_qkv is l2_qkv
        assert model["core0"].ffn._hndl_packed_layouts[glu_key] is model["core1"].ffn._hndl_packed_layouts[glu_key]
        assert model["core0"].attn.q_proj.weight is model["core1"].attn.q_proj.weight

        # Forward + backward + optimizer parity
        opt_p = torch.optim.AdamW(model.parameters(), lr=1e-2)
        opt_r = torch.optim.AdamW(reference.parameters(), lr=1e-2)
        for _ in range(3):
            x = torch.randn(2, 5, 16)
            y_p = prepared(x)
            y_r = reference(x)
            torch.testing.assert_close(y_p, y_r, rtol=2e-5, atol=2e-5)
            y_p.square().mean().backward()
            y_r.square().mean().backward()
            for p, q in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(p.grad, q.grad, rtol=3e-5, atol=3e-5)
            opt_p.step()
            opt_r.step()
            opt_p.zero_grad(set_to_none=True)
            opt_r.zero_grad(set_to_none=True)

        # Re-packing reuses storage without reallocating
        ptrs = tuple(p.data_ptr() for p in model.parameters())
        prepare_packed(model)
        assert tuple(p.data_ptr() for p in model.parameters()) == ptrs

    def test_partial_overlap_tie_stays_blocked(self):
        # Only q_proj.weight is tied between attn0 and attn1 (k_proj/v_proj are distinct) -> must stay blocked!
        src = """
        h = attention(x, 4, causal=True, name="a0")
        out = attention(h, 4, causal=True, name="a1", tie={"q_proj.weight": "a0.q_proj.weight"})
        """
        model = network(src, input_shape=("B", 4, 16), output_shape=("B", 4, 16), device="cpu", initialization_seed=1)
        q_ptr = model["a0"].q_proj.weight.data_ptr()
        prepare_packed(model)
        assert model["a0"].q_proj.weight.data_ptr() == q_ptr == model["a1"].q_proj.weight.data_ptr()
        assert id(model["a0"].q_proj.weight) in model["a0"]._hndl_packing_blocked


# ==============================================================================
# Part A4: Registry.subgraph Hardening (Meta Device + InferenceCache)
# ==============================================================================


class TestSubgraphHardening:
    def test_subgraph_meta_construction_and_parameter_counts(self):
        reg = Registry.builtins()
        inner_plan = resolve(
            "transformer_block(x, 4, causal=True, rope=True)",
            input_shape=("B", 8, 16),
            output_shape=("B", 8, 16),
        )
        reg.subgraph("my_block", inner_plan)
        outer_plan = resolve(
            "my_block(x)\nmy_block()",
            input_shape=("B", 8, 16),
            output_shape=("B", 8, 16),
            registry=reg,
        )
        # Meta probe allocates ZERO CPU memory: every parameter lives on meta!
        spec = reg.by_identity(outer_plan.nodes[0].op)
        meta_layer = construct(spec, outer_plan.nodes[0], "meta", torch.float32)
        params = list(meta_layer.parameters())
        assert len(params) > 0
        assert all(p.device.type == "meta" for p in params)

        counts = parameter_counts(outer_plan, registry=reg)
        expected_inner = sum(parameter_counts(inner_plan).values())
        assert counts["n0"] == expected_inner and counts["n1"] == expected_inner

    def test_subgraph_incremental_decoding_with_inference_cache(self):
        reg = Registry.builtins()
        inner_plan = resolve(
            "transformer_block(x, 4, causal=True, rope=True)",
            input_shape=("B", 8, 16),
            output_shape=("B", 8, 16),
        )
        reg.subgraph("causal_blk", inner_plan)
        model = network(
            "embedding(64, 16)\ncausal_blk()\ncausal_blk()\nlinear(64)",
            input_shape=("B", 8),
            output_shape=("B", 8, 64),
            input_dtype="int64",
            registry=reg,
            device="cpu",
            initialization_seed=42,
        )
        model.eval()
        ids = torch.randint(0, 64, (2, 8))
        with torch.no_grad():
            full = model(ids)
            cache = InferenceCache(max_seq_len=32)
            # Token-by-token decode
            pieces = [model(ids[:, t:t + 1], cache=cache) for t in range(8)]
            torch.testing.assert_close(torch.cat(pieces, dim=1), full, rtol=1e-5, atol=1e-5)
            # Chunked decode after reset
            cache.reset()
            c0 = model(ids[:, :3], cache=cache)
            c1 = model(ids[:, 3:6], cache=cache)
            c2 = model(ids[:, 6:], cache=cache)
            torch.testing.assert_close(torch.cat([c0, c1, c2], dim=1), full, rtol=1e-5, atol=1e-5)


# ==============================================================================
# Part B: Structured loop(...) Construct
# ==============================================================================


class TestLoopedTransformersCore:
    def test_prelude_loop_coda_three_carry_modes_hndl_and_ops(self):
        # 1. Plain carry: h_{t+1} = core(h_t)
        plain_src = """
        def core(h):
            return transformer_block(h, 4, causal=True, rope=True)

        e = embedding(x, 64, 16)
        h = loop(core, e, steps=3, name="core")
        out = linear(h, 64)
        """
        plain_plan = resolve(plain_src, input_shape=("B", 6), output_shape=("B", 6, 64), input_dtype="int64")
        assert plain_plan.schema_version == 2
        assert plain_plan.nodes[1].op == "loop@1"
        assert plain_plan.nodes[1].body.schema_version == 1

        # 2. Input-injection carry: h_{t+1} = core(h_t + e)
        inject_src = """
        def core(h, e):
            return transformer_block(add(h, e), 4, causal=True, rope=True)

        e = embedding(x, 64, 16)
        h = loop(core, e, const={"e": e}, steps=3, name="core")
        out = linear(h, 64)
        """
        inject_plan = resolve(inject_src, input_shape=("B", 6), output_shape=("B", 6, 64), input_dtype="int64")

        # 3. Gated carry: g = sigmoid(linear(concat(h, e, axis=2), 16)); h_{t+1} = core(add(h, mul(g, e)))
        gated_src = """
        def core(h, e):
            g = sigmoid(linear(concat(h, e, axis=2), 16))
            mixed = add(h, mul(g, e))
            return transformer_block(mixed, 4, causal=True, rope=True)

        e = embedding(x, 64, 16)
        h = loop(core, e, const={"e": e}, steps=3, name="core")
        out = linear(h, 64)
        """
        gated_plan = resolve(gated_src, input_shape=("B", 6), output_shape=("B", 6, 64), input_dtype="int64")

        # Python ops.loop matches .hndl semantic digest identically!
        def py_inject(x):
            e = ops.embedding(x, 64, 16)

            def core(h, e):
                return ops.transformer_block(ops.add(h, e), 4, causal=True, rope=True)

            h = ops.loop(core, e, const={"e": e}, steps=3, name="core")
            return ops.linear(h, 64)

        py_inject_plan = resolve_callable(py_inject, input_shape=("B", 6), output_shape=("B", 6, 64), input_dtype="int64")
        assert py_inject_plan.semantic_digest == inject_plan.semantic_digest

        ids = torch.randint(0, 64, (2, 6))
        for plan in (plain_plan, inject_plan, gated_plan):
            m = build(plan, device="cpu", initialization_seed=1)
            assert isinstance(m["core"], LoopModule)
            y = m(x=ids)["output"]
            assert y.shape == (2, 6, 64)
            y.square().mean().backward()
            assert all(p.grad is not None for p in m.parameters())

    def test_exact_equivalence_loop_vs_unrolled_tied_graph(self):
        loop_src = """
        def core(h, e):
            return transformer_block(add(h, e), 4, causal=True, rope=True, name="blk")

        e = linear(x, 16, name="pre")
        h = loop(core, e, const={"e": e}, steps=3, name="core")
        out = linear(h, 8, name="coda")
        """
        unrolled_src = """
        e = linear(x, 16, name="pre")
        h = transformer_block(add(e, e), 4, causal=True, rope=True, name="blk0")
        h = transformer_block(add(h, e), 4, causal=True, rope=True, name="blk1", tie="blk0")
        h = transformer_block(add(h, e), 4, causal=True, rope=True, name="blk2", tie="blk0")
        out = linear(h, 8, name="coda")
        """
        loop_model = network(loop_src, input_shape=("B", 5, 12), output_shape=("B", 5, 8), device="cpu", initialization_seed=13)
        unrolled_model = network(unrolled_src, input_shape=("B", 5, 12), output_shape=("B", 5, 8), device="cpu", initialization_seed=13)

        # Copy exact weights from loop_model to unrolled_model
        with torch.no_grad():
            unrolled_model["pre"].load_state_dict(loop_model["pre"].state_dict())
            unrolled_model["blk0"].load_state_dict(loop_model["core"].body["blk"].state_dict())
            unrolled_model["coda"].load_state_dict(loop_model["coda"].state_dict())

        x1 = torch.randn(2, 5, 12, requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        y1 = loop_model(x1)
        y2 = unrolled_model(x2)
        torch.testing.assert_close(y1, y2, rtol=1e-6, atol=1e-6)

        y1.square().mean().backward()
        y2.square().mean().backward()
        torch.testing.assert_close(x1.grad, x2.grad, rtol=1e-5, atol=1e-5)
        for name, p in loop_model["core"].body["blk"].named_parameters():
            torch.testing.assert_close(p.grad, unrolled_model["blk0"].get_parameter(name).grad, rtol=1e-5, atol=1e-5)

    def test_bidirectional_shape_inference_across_loop_boundary(self):
        # Prelude linear() infers out_features=24 from loop body; coda linear() infers in_features=24 from loop body!
        src = """
        def core(h):
            return linear(h, 24)

        e = linear(x)
        h = loop(core, e, steps=3, name="core")
        out = linear(h)
        """
        plan = resolve(src, input_shape=("B", 10), output_shape=("B", 6))
        assert plan.nodes[0].output_shapes["out"] == ("B", 24)
        assert plan.nodes[1].input_shapes["h"] == ("B", 24)
        assert plan.nodes[1].output_shapes["h"] == ("B", 24)
        assert plan.nodes[2].input_shapes["x"] == ("B", 24)
        m = build(plan, device="cpu", initialization_seed=0)
        assert m(x=torch.randn(3, 10))["output"].shape == (3, 6)

    def test_variable_runtime_loop_steps_and_random_pass_training(self):
        src = """
        def core(h):
            return transformer_block(h, 4, causal=True)

        e = linear(x, 16)
        h = loop(core, e, steps=3, name="core")
        out = linear(h, 16)
        """
        model = network(src, input_shape=("B", 4, 16), output_shape=("B", 4, 16), device="cpu", initialization_seed=21)
        x = torch.randn(2, 4, 16)

        # Test-time compute scaling across loop_steps=1, 2, 4, 8
        model.eval()
        with torch.no_grad():
            outputs = {r: model(x, loop_steps=r) for r in (1, 2, 4, 8)}
            torch.testing.assert_close(model(x), model(x, loop_steps=3))
            torch.testing.assert_close(model(x, loop_steps={"core": 4}), outputs[4])
            # Different pass counts give distinct outputs
            assert not torch.allclose(outputs[1], outputs[2])
            assert not torch.allclose(outputs[2], outputs[4])
            assert not torch.allclose(outputs[4], outputs[8])

        # Random-pass training step
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        for r in (2, 5, 1):
            opt.zero_grad()
            loss = model(x, loop_steps=r).square().mean()
            loss.backward()
            opt.step()

        # Validation errors on loop_steps
        with pytest.raises(HNDLError, match="E_ARGUMENT"):
            model(x, loop_steps=0)
        with pytest.raises(HNDLError, match="E_ARGUMENT"):
            model(x, loop_steps=True)
        with pytest.raises(HNDLError, match="E_ARGUMENT"):
            model(x, loop_steps={"missing": 2})

        # Scalar loop_steps rejected on 0-loop and 2-loop graphs
        no_loop = network("linear(16)", input_shape=("B", 16), output_shape=("B", 16), device="cpu")
        with pytest.raises(HNDLError, match="E_ARGUMENT"):
            no_loop(torch.randn(2, 16), loop_steps=2)

        two_loop_src = """
        def step(h):
            return relu(linear(h, 8))
        h = loop(step, x, steps=2, name="l1")
        out = loop(step, h, steps=2, name="l2")
        """
        two_loop = network(two_loop_src, input_shape=("B", 8), output_shape=("B", 8), device="cpu")
        with pytest.raises(HNDLError, match="E_ARGUMENT"):
            two_loop(torch.randn(2, 8), loop_steps=3)
        y = two_loop(torch.randn(2, 8), loop_steps={"l1": 3, "l2": 1})
        assert y.shape == (2, 8)

    def test_loop_trace_matches_manual_pass_by_pass(self):
        src = """
        def core(h, e):
            return relu(linear(add(h, e), 16, name="fc"))

        e = linear(x, 16, name="pre")
        h = loop(core, e, const={"e": e}, steps=4, name="core")
        out = linear(h, 8, name="coda")
        """
        model = network(src, input_shape=("B", 16), output_shape=("B", 8), device="cpu", initialization_seed=5)
        model.eval()
        x = torch.randn(3, 16)
        trace = {}
        with torch.no_grad():
            y = model(x, loop_steps=4, loop_trace=trace)
            assert "core" in trace and len(trace["core"]) == 4
            e = model["pre"](x)
            h_manual = e
            for step_idx in range(4):
                h_manual = model["core"].body(h=h_manual, e=e)["h"]
                torch.testing.assert_close(trace["core"][step_idx], h_manual)
            torch.testing.assert_close(model["coda"](h_manual), y)

    def test_multi_state_loop_and_const_hndl_and_ops(self):
        hndl_src = """
        def dual_step(h, m, e):
            nh = relu(linear(add(h, m), 12))
            nm = tanh(linear(add(m, e), 12))
            return {"h": nh, "m": nm}

        e = linear(x, 12)
        m0 = linear(x, 12)
        h, m = loop(dual_step, {"h": e, "m": m0}, const={"e": e}, steps=3, name="dual")
        out = add(h, m)
        """
        plan_hndl = resolve(hndl_src, input_shape=("B", 12), output_shape=("B", 12))

        def py_fn(x):
            e = ops.linear(x, 12)
            m0 = ops.linear(x, 12)

            def dual_step(h, m, e):
                nh = ops.relu(ops.linear(ops.add(h, m), 12))
                nm = ops.tanh(ops.linear(ops.add(m, e), 12))
                return (nh, nm)

            h, m = ops.loop(dual_step, {"h": e, "m": m0}, const={"e": e}, steps=3, name="dual")
            return ops.add(h, m)

        plan_py = resolve_callable(py_fn, input_shape=("B", 12), output_shape=("B", 12))
        assert plan_hndl.semantic_digest == plan_py.semantic_digest

        model = build(plan_hndl, device="cpu", initialization_seed=9)
        x = torch.randn(2, 12)
        trace = {}
        y = model(x=x, loop_trace=trace)["output"]
        assert y.shape == (2, 12)
        assert len(trace["dual"]) == 3
        assert all(isinstance(entry, dict) and set(entry) == {"h", "m"} for entry in trace["dual"])

        # Tuple return in .hndl macro also works for multi-state loop
        tuple_src = """
        def dual_tuple(h, m):
            nh = relu(linear(add(h, m), 12))
            nm = tanh(linear(m, 12))
            return (nh, nm)

        h0 = linear(x, 12)
        m0 = linear(x, 12)
        h, m = loop(dual_tuple, {"h": h0, "m": m0}, steps=2, name="dual")
        out = add(h, m)
        """
        model_t = network(tuple_src, input_shape=("B", 12), output_shape=("B", 12), device="cpu")
        assert model_t(x).shape == (2, 12)

    def test_step_input_int64_and_compute_dtype(self):
        # 1. int64 step embedding
        src_int = """
        def core(h, step):
            se = embedding(step, 16, 16, name="step_emb")
            h = broadcast_add(h, se)
            return transformer_block(h, 4, causal=True)

        e = linear(x, 16)
        out = loop(core, e, steps=4, step_input="step", step_dtype="int64", name="core")
        """
        m_int = network(src_int, input_shape=("B", 5, 16), output_shape=("B", 5, 16), device="cpu", initialization_seed=3)
        x = torch.randn(2, 5, 16)
        # Verify step embeddings genuinely receive gradients for steps 0..3 ONLY
        y = m_int(x, loop_steps=3)
        y.square().mean().backward()
        emb_grad = m_int["core"].body["step_emb"].weight.grad
        assert emb_grad[:3].abs().sum() > 0
        assert emb_grad[3:].abs().sum() == 0

        # 2. compute dtype sinusoidal step conditioning
        src_flt = """
        def core(h, step):
            se = sinusoidal_embed(step, 16)
            se = reshape(se, 1, 16)
            return broadcast_add(transformer_block(h, 4, causal=True), se)

        e = linear(x, 16)
        out = loop(core, e, steps=3, step_input="step", step_dtype="compute", name="core")
        """
        m_flt = network(src_flt, input_shape=("B", 5, 16), output_shape=("B", 5, 16), device="cpu", initialization_seed=4)
        y_flt = m_flt(x)
        assert y_flt.shape == (2, 5, 16)
        # Verify step 0 and step 1 receive different sinusoidal encodings
        tr = {}
        with torch.no_grad():
            m_flt.eval()
            m_flt(x, loop_trace=tr)
            assert not torch.allclose(tr["core"][0], tr["core"][1])

    def test_truncated_bptt_backprop_steps(self):
        # Plain carry with backprop_steps=2, steps=4: input x enters only at step 0 -> x.grad is None!
        src_plain = """
        def core(h):
            return tanh(linear(h, 8, name="fc"))

        out = loop(core, x, steps=4, backprop_steps=2, name="core")
        """
        m_trunc = network(src_plain, input_shape=("B", 8), output_shape=("B", 8), device="cpu", initialization_seed=7)
        x = torch.randn(3, 8, requires_grad=True)
        m_trunc(x).square().sum().backward()
        assert x.grad is None
        assert m_trunc["core"].body["fc"].weight.grad is not None

        # Compare exact gradient against manual 2-no-grad + detach + 2-grad reference!
        m_ref = copy.deepcopy(m_trunc)
        m_ref.zero_grad(set_to_none=True)
        h = x.detach()
        with torch.no_grad():
            for _ in range(2):
                h = m_ref["core"].body(h=h)["h"]
        h = h.detach()
        for _ in range(2):
            h = m_ref["core"].body(h=h)["h"]
        h.square().sum().backward()
        torch.testing.assert_close(
            m_trunc["core"].body["fc"].weight.grad,
            m_ref["core"].body["fc"].weight.grad,
            rtol=1e-6,
            atol=1e-6,
        )

        # Full BPTT (backprop_steps=None) produces different gradients AND gives x.grad != None
        src_full = """
        def core(h):
            return tanh(linear(h, 8, name="fc"))

        out = loop(core, x, steps=4, name="core")
        """
        m_full = network(src_full, input_shape=("B", 8), output_shape=("B", 8), device="cpu", initialization_seed=7)
        x_f = x.detach().clone().requires_grad_(True)
        m_full(x_f).square().sum().backward()
        assert x_f.grad is not None
        assert not torch.allclose(
            m_trunc["core"].body["fc"].weight.grad,
            m_full["core"].body["fc"].weight.grad,
        )

    def test_adaptive_halting_ponder_and_early_exit(self):
        # 1. Ponder mode (per-token [B, T, 1] halt probabilities): exact analytical check + grad flow
        src_ponder = """
        def core(h):
            nh = tanh(linear(h, 8, name="fc"))
            halt = sigmoid(linear(nh, 1, name="halt_head"))
            return {"h": nh, "halt": halt}

        out = loop(core, x, steps=4, halt_port="halt", halt_mode="ponder", name="core")
        """
        model = network(src_ponder, input_shape=("B", 5, 8), output_shape=("B", 5, 8), device="cpu", initialization_seed=19)
        x = torch.randn(2, 5, 8, requires_grad=True)
        trace = {}
        y = model(x, loop_trace=trace)
        assert len(trace["core"]) == 4 and len(trace["core:halt"]) == 4

        # Analytical survival-weighted expectation check
        rem = torch.ones_like(trace["core:halt"][0])
        expected = torch.zeros_like(y)
        for t in range(4):
            h_prob = trace["core:halt"][t].clamp(0.0, 1.0)
            p_t = rem * h_prob if t < 3 else rem
            rem = rem - p_t if t < 3 else rem
            expected = expected + p_t * trace["core"][t]
        torch.testing.assert_close(y, expected, rtol=1e-6, atol=1e-6)

        # End-to-end differentiability into BOTH fc and halt_head
        y.square().mean().backward()
        assert model["core"].body["fc"].weight.grad is not None
        assert model["core"].body["halt_head"].weight.grad is not None
        assert model["core"].body["halt_head"].weight.grad.abs().sum() > 0

        # 2. Early-exit mode ([B, 1] halt probabilities) in eval: early stopping & heterogeneous batch freezing
        src_early = """
        def core(h):
            nh = tanh(linear(h, 8, name="fc"))
            halt = sigmoid(linear(nh, 1, name="halt_head"))
            return (nh, halt)

        out = loop(core, x, steps=6, halt_port="halt", halt_mode="early_exit", halt_threshold=0.95, name="core")
        """
        m_early = network(src_early, input_shape=("B", 8), output_shape=("B", 8), device="cpu", initialization_seed=2)
        m_early.eval()
        # Force halt_head to always output ~0.999 (sigmoid(+10)) -> should stop after 1 step!
        with torch.no_grad():
            m_early["core"].body["halt_head"].weight.zero_()
            m_early["core"].body["halt_head"].bias.fill_(10.0)
            tr_fast = {}
            x_e = torch.randn(3, 8)
            y_fast = m_early(x_e, loop_trace=tr_fast)
            assert len(tr_fast["core"]) == 1
            torch.testing.assert_close(y_fast, tr_fast["core"][0])

            # Heterogeneous batch: sample 0 has large positive feature 0 -> halts at step 0;
            # sample 1 has large negative feature 0 -> never halts, runs all 6 steps;
            # sample 0 must remain FROZEN at its step-0 state across steps 1..5!
            m_early["core"].body["fc"].weight.copy_(torch.eye(8))
            m_early["core"].body["fc"].bias.zero_()
            m_early["core"].body["halt_head"].weight.zero_()
            m_early["core"].body["halt_head"].weight[0, 0] = 20.0
            m_early["core"].body["halt_head"].bias.zero_()
            x_het = torch.tensor([
                [2.0, 0.5, -0.3, 0.1, 0.2, -0.1, 0.4, 0.0],
                [-2.0, 0.5, -0.3, 0.1, 0.2, -0.1, 0.4, 0.0],
            ])
            tr_het = {}
            y_het = m_early(x_het, loop_trace=tr_het)
            assert len(tr_het["core"]) == 6
            # Sample 0 halted on step 0 and stayed frozen at step-0 output!
            torch.testing.assert_close(y_het[0], tr_het["core"][0][0])
            # Sample 1 kept updating (tanh^6(-2) != tanh(-2))!
            assert not torch.allclose(y_het[1], tr_het["core"][0][1])

        # In train() mode, early_exit uses differentiable ponder weighting
        m_early.train()
        x_tr = torch.randn(2, 8, requires_grad=True)
        m_early(x_tr).square().mean().backward()
        assert m_early["core"].body["halt_head"].weight.grad is not None


# ==============================================================================
# Part B2: Incremental Decoding (InferenceCache: per_iteration & reuse_first)
# ==============================================================================


class TestLoopedIncrementalDecoding:
    def test_per_iteration_kv_cache_single_chunked_reset_and_mismatch(self):
        src = """
        def core(h, e, step):
            se = embedding(step, 16, 16)
            h = broadcast_add(add(h, e), se)
            return transformer_block(h, 4, causal=True, rope=True)

        e = embedding(x, 64, 16)
        h = loop(core, e, const={"e": e}, steps=3, step_input="step", kv_mode="per_iteration", name="core")
        out = linear(h, 64)
        """
        model = network(
            src,
            input_shape=("B", 8),
            output_shape=("B", 8, 64),
            input_dtype="int64",
            device="cpu",
            initialization_seed=42,
        )
        model.eval()
        ids = torch.randint(0, 64, (2, 8))
        cache = InferenceCache(max_seq_len=32)

        with torch.no_grad():
            full_3 = model(ids, loop_steps=3)
            # Token-by-token decode at loop_steps=3
            step_outs = [model(ids[:, t:t + 1], cache=cache, loop_steps=3) for t in range(8)]
            torch.testing.assert_close(torch.cat(step_outs, dim=1), full_3, rtol=1e-5, atol=1e-5)
            bytes_3 = cache.allocated_bytes

            # Changing loop_steps mid-session MUST raise E_RUNTIME!
            with pytest.raises(HNDLError, match="E_RUNTIME"):
                model(ids[:, :1], cache=cache, loop_steps=5)

            # Reset and decode with loop_steps=5 (chunked + single token)
            cache.reset()
            full_5 = model(ids, loop_steps=5)
            c0 = model(ids[:, :3], cache=cache, loop_steps=5)
            c1 = model(ids[:, 3:6], cache=cache, loop_steps=5)
            c2 = model(ids[:, 6:7], cache=cache, loop_steps=5)
            c3 = model(ids[:, 7:8], cache=cache, loop_steps=5)
            torch.testing.assert_close(torch.cat([c0, c1, c2, c3], dim=1), full_5, rtol=1e-5, atol=1e-5)
            bytes_5 = cache.allocated_bytes
            # per_iteration allocates R x KV memory
            assert bytes_5 * 3 == bytes_3 * 5

    def test_reuse_first_kv_cache_parity_and_constant_memory(self):
        src = """
        def core(h, e):
            h = add(h, e)
            return transformer_block(h, 4, causal=True, rope=True)

        e = embedding(x, 64, 16)
        h = loop(core, e, const={"e": e}, steps=3, kv_mode="reuse_first", name="core")
        out = linear(h, 64)
        """
        model = network(
            src,
            input_shape=("B", 8),
            output_shape=("B", 8, 64),
            input_dtype="int64",
            device="cpu",
            initialization_seed=99,
        )
        model.eval()
        ids = torch.randint(0, 64, (2, 8))

        allocated_by_steps = {}
        with torch.no_grad():
            for r in (1, 3, 5):
                full = model(ids, loop_steps=r)
                cache = InferenceCache(max_seq_len=32)
                # Token-by-token decode
                tok_outs = [model(ids[:, t:t + 1], cache=cache, loop_steps=r) for t in range(8)]
                torch.testing.assert_close(torch.cat(tok_outs, dim=1), full, rtol=1e-5, atol=1e-5)
                allocated_by_steps[r] = cache.allocated_bytes

                # Chunked decode
                cache.reset()
                p0 = model(ids[:, :4], cache=cache, loop_steps=r)
                p1 = model(ids[:, 4:7], cache=cache, loop_steps=r)
                p2 = model(ids[:, 7:8], cache=cache, loop_steps=r)
                torch.testing.assert_close(torch.cat([p0, p1, p2], dim=1), full, rtol=1e-5, atol=1e-5)

        # Constant 1x KV cache memory regardless of loop_steps!
        assert allocated_by_steps[1] > 0
        assert allocated_by_steps[1] == allocated_by_steps[3] == allocated_by_steps[5]


# ==============================================================================
# Part B3: Schema 2 JSON Round-Trip, Plan Utilities, Prepared & Standalone Codegen
# ==============================================================================


class TestLoopedSerializationPreparedCodegen:
    def test_schema2_json_roundtrip_and_corruption_detection(self):
        src = """
        def core(h, e):
            return transformer_block(add(h, e), 4, causal=True, rope=True)

        e = embedding(x, 32, 16)
        h = loop(core, e, const={"e": e}, steps=4, backprop_steps=2, kv_mode="reuse_first", name="core")
        out = linear(h, 32)
        """
        plan = resolve(src, input_shape=("B", 6), output_shape=("B", 6, 32), input_dtype="int64")
        assert plan.schema_version == 2
        raw = plan.to_json()
        restored = ResolvedPlan.from_json(raw)
        assert restored.to_json() == raw
        assert restored.semantic_digest == plan.semantic_digest
        assert restored.schema_version == 2

        # Plan utilities work cleanly without crashing on loop@1
        assert "loop(x4)" in repr(plan)
        assert "loop body (steps=4)" in plan.describe()
        mermaid = plan.to_mermaid()
        assert "loop(x4)" in mermaid
        plan_5 = resolve(src.replace("steps=4", "steps=5"), input_shape=("B", 6), output_shape=("B", 6, 32), input_dtype="int64")
        diff = plan.diff(plan_5)
        assert not diff.identical
        assert "core" in diff.modified_nodes
        assert diff.modified_nodes["core"]["args"][0]["steps"] == 4
        assert diff.modified_nodes["core"]["args"][1]["steps"] == 5

        # param_groups and initialize_weights work on looped models
        m = build(restored, device="cpu", initialization_seed=1)
        groups = m.param_groups(weight_decay=0.01)
        assert len(groups) == 2
        m.initialize_weights(weight=0.02, seed=0)

        # Corruption detection: wrong schema_version for looped plan -> E_STATE_VERSION
        bad_schema = json.loads(raw)
        bad_schema["schema_version"] = 1
        with pytest.raises(HNDLError, match="E_STATE_VERSION"):
            ResolvedPlan.from_json(json.dumps(bad_schema))

        # Corruption detection: tampered body without updating digest -> E_INTEGRITY
        bad_body = json.loads(raw)
        bad_body["nodes"][1]["args"]["steps"] = 99
        with pytest.raises(HNDLError, match="E_INTEGRITY"):
            ResolvedPlan.from_json(json.dumps(bad_body))

        # Corruption detection: tampered body with rehashed artifact_digest but wrong equations -> E_INTEGRITY
        bad_eq = json.loads(raw)
        bad_eq.pop("artifact_digest")
        bad_eq["nodes"][1]["body"]["nodes"][1]["args"]["heads"] = 3  # 3 does not divide D=16
        bad_eq["artifact_digest"] = digest(bad_eq)
        with pytest.raises(HNDLError, match="E_INTEGRITY|E_CONSTRAINT"):
            ResolvedPlan.from_json(json.dumps(bad_eq))

        # Non-looped plan keeps schema_version == 1
        plain_plan = resolve("linear(8)", input_shape=("B", 8), output_shape=("B", 8))
        assert plain_plan.schema_version == 1

    def test_prepared_network_cpu_and_pack(self):
        src = """
        def core(h):
            return transformer_block(h, 4, causal=True, ffn_kind="swiglu")

        e = linear(x, 16)
        h = loop(core, e, steps=3, name="core")
        out = linear(h, 16)
        """
        model = network(src, input_shape=("B", 5, 16), output_shape=("B", 5, 16), device="cpu", initialization_seed=8)
        model.eval()
        prepared = model.prepare(backend="generated", pack=True)
        x = torch.randn(2, 5, 16)
        with torch.no_grad():
            torch.testing.assert_close(prepared(x), model(x), rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(prepared(x, loop_steps=5), model(x, loop_steps=5), rtol=1e-5, atol=1e-5)
            trace = {}
            y_tr = prepared(x, loop_steps=4, loop_trace=trace)
            torch.testing.assert_close(y_tr, model(x, loop_steps=4), rtol=1e-5, atol=1e-5)
            assert len(trace["core"]) == 4

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_prepared_network_cuda_graph_keyed_by_loop_steps(self):
        src = """
        def core(h, e):
            return transformer_block(add(h, e), 4, causal=True, rope=True)

        e = linear(x, 16)
        h = loop(core, e, const={"e": e}, steps=3, name="core")
        out = linear(h, 16)
        """
        model = network(src, input_shape=("B", 6, 16), output_shape=("B", 6, 16), device="cuda", initialization_seed=17)
        model.eval()
        prepared = model.prepare(backend="cuda_graph", pack=True)
        x = torch.randn(2, 6, 16, device="cuda")

        with torch.no_grad():
            y2_ref = model(x, loop_steps=2)
            y4_ref = model(x, loop_steps=4)
            y2_cg = prepared(x, loop_steps=2)
            y4_cg = prepared(x, loop_steps=4)
            torch.testing.assert_close(y2_cg, y2_ref, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(y4_cg, y4_ref, rtol=1e-4, atol=1e-4)
            # Two distinct CUDA graphs cached — one per loop_steps value!
            assert prepared.cache_info["graphs"] == 2
            # Replay with fresh tensor
            x2 = torch.randn(2, 6, 16, device="cuda")
            torch.testing.assert_close(prepared(x2, loop_steps=2), model(x2, loop_steps=2), rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(prepared(x2, loop_steps=4), model(x2, loop_steps=4), rtol=1e-4, atol=1e-4)
            assert prepared.cache_info["graphs"] == 2

            # Passing loop_trace skips CUDA graph capture cleanly and records trace
            tr = {}
            y3 = prepared(x2, loop_steps=3, loop_trace=tr)
            torch.testing.assert_close(y3, model(x2, loop_steps=3), rtol=1e-4, atol=1e-4)
            assert len(tr["core"]) == 3
            assert prepared.cache_info["graphs"] == 2

        # early_exit loop skips CUDA graph cleanly instead of crashing
        early_src = """
        def core(h):
            nh = tanh(linear(h, 16))
            halt = sigmoid(linear(nh, 1))
            return {"h": nh, "halt": halt}

        out = loop(core, x, steps=4, halt_port="halt", halt_mode="early_exit", name="core")
        """
        m_ee = network(early_src, input_shape=("B", 16), output_shape=("B", 16), device="cuda", initialization_seed=5)
        m_ee.eval()
        p_ee = m_ee.prepare(backend="cuda_graph")
        x_ee = torch.randn(2, 16, device="cuda")
        with torch.no_grad():
            torch.testing.assert_close(p_ee(x_ee), m_ee(x_ee), rtol=1e-4, atol=1e-4)
            assert p_ee.cache_info["graphs"] == 0

    def test_standalone_codegen_parity_all_loop_features(self):
        # 1. Standard + const + step_input + default & runtime loop_steps
        src_std = """
        def core(h, e, step):
            se = embedding(step, 16, 16)
            return transformer_block(broadcast_add(add(h, e), se), 4, causal=True, rope=True)

        e = embedding(x, 64, 16)
        h = loop(core, e, const={"e": e}, steps=3, step_input="step", name="core")
        out = linear(h, 64)
        """
        plan = resolve(src_std, input_shape=("B", 6), output_shape=("B", 6, 64), input_dtype="int64")
        model = build(plan, device="cpu", initialization_seed=31)
        model.eval()
        code, standalone = _exec_standalone(plan)
        assert "class Submodel_core" in code
        assert "for _step in range(_steps):" in code
        standalone.load_state_dict(model.state_dict(), strict=True)
        standalone.eval()

        ids = torch.randint(0, 64, (2, 6))
        with torch.no_grad():
            torch.testing.assert_close(standalone(ids), model(x=ids)["output"], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(standalone(ids, loop_steps=1), model(x=ids, loop_steps=1)["output"], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(standalone(ids, loop_steps=5), model(x=ids, loop_steps=5)["output"], rtol=1e-5, atol=1e-5)

        # 2. Halt port (ponder + early_exit) & backprop_steps parity
        src_halt = """
        def core(h):
            nh = tanh(linear(h, 8))
            halt = sigmoid(linear(nh, 1))
            return {"h": nh, "halt": halt}

        out = loop(core, x, steps=4, backprop_steps=2, halt_port="halt", halt_mode="ponder", name="core")
        """
        plan_h = resolve(src_halt, input_shape=("B", 8), output_shape=("B", 8))
        m_h = build(plan_h, device="cpu", initialization_seed=32)
        _, sa_h = _exec_standalone(plan_h)
        sa_h.load_state_dict(m_h.state_dict(), strict=True)
        x = torch.randn(3, 8)
        m_h.train()
        sa_h.train()
        y_m = m_h(x=x)["output"]
        y_s = sa_h(x)
        torch.testing.assert_close(y_s, y_m, rtol=1e-6, atol=1e-6)
        y_m.square().mean().backward()
        y_s.square().mean().backward()
        for (n1, p1), (n2, p2) in zip(m_h.named_parameters(), sa_h.named_parameters()):
            assert n1 == n2
            torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-5, atol=1e-5)

        # 3. kv_mode="reuse_first" standalone parity
        src_reuse = """
        def core(h, e):
            return transformer_block(add(h, e), 4, causal=True, rope=True)

        e = linear(x, 16)
        out = loop(core, e, const={"e": e}, steps=4, kv_mode="reuse_first", name="core")
        """
        plan_r = resolve(src_reuse, input_shape=("B", 5, 16), output_shape=("B", 5, 16))
        m_r = build(plan_r, device="cpu", initialization_seed=33)
        m_r.eval()
        _, sa_r = _exec_standalone(plan_r)
        sa_r.load_state_dict(m_r.state_dict(), strict=True)
        sa_r.eval()
        xr = torch.randn(2, 5, 16)
        with torch.no_grad():
            torch.testing.assert_close(sa_r(xr), m_r(x=xr)["output"], rtol=1e-5, atol=1e-5)

        # 4. Early-exit eval standalone parity
        src_ee = """
        def core(h):
            nh = tanh(linear(h, 8))
            halt = sigmoid(linear(nh, 1))
            return {"h": nh, "halt": halt}

        out = loop(core, x, steps=5, halt_port="halt", halt_mode="early_exit", halt_threshold=0.9, name="core")
        """
        plan_ee = resolve(src_ee, input_shape=("B", 8), output_shape=("B", 8))
        m_ee = build(plan_ee, device="cpu", initialization_seed=34)
        m_ee.eval()
        _, sa_ee = _exec_standalone(plan_ee)
        sa_ee.load_state_dict(m_ee.state_dict(), strict=True)
        sa_ee.eval()
        x_ee = torch.randn(3, 8)
        with torch.no_grad():
            torch.testing.assert_close(sa_ee(x_ee), m_ee(x=x_ee)["output"], rtol=1e-6, atol=1e-6)

    def test_multi_layer_core_and_nested_loops(self):
        # Multi-layer recurrent core (2 layers per pass x 3 passes = 6 effective layers)
        src_multi = """
        def core_2layer(h, e):
            h = add(h, e)
            for _ in range(2):
                h = transformer_block(h, 4, causal=True, rope=True)
            return h

        e = embedding(x, 64, 16)
        h = loop(core_2layer, e, const={"e": e}, steps=3, name="core")
        out = linear(h, 64)
        """
        m_multi = network(
            src_multi,
            input_shape=("B", 6),
            output_shape=("B", 6, 64),
            input_dtype="int64",
            device="cpu",
            initialization_seed=40,
        )
        m_multi.eval()
        ids = torch.randint(0, 64, (2, 6))
        with torch.no_grad():
            full = m_multi(ids)
            cache = InferenceCache(max_seq_len=16)
            outs = [m_multi(ids[:, t:t + 1], cache=cache) for t in range(6)]
            torch.testing.assert_close(torch.cat(outs, dim=1), full, rtol=1e-5, atol=1e-5)

        # Nested loop inside loop: schema_version=2 on both outer and inner body, JSON round-trip + standalone parity
        src_nested = """
        def inner(h):
            return tanh(linear(h, 8))

        def outer(h):
            h = loop(inner, h, steps=2, name="inner_loop")
            return relu(linear(h, 8))

        out = loop(outer, x, steps=3, name="outer_loop")
        """
        plan_n = resolve(src_nested, input_shape=("B", 8), output_shape=("B", 8))
        assert plan_n.schema_version == 2
        assert plan_n.nodes[0].body.schema_version == 2
        restored = ResolvedPlan.from_json(plan_n.to_json())
        assert restored.to_json() == plan_n.to_json()
        m_n = build(restored, device="cpu", initialization_seed=41)
        _, sa_n = _exec_standalone(restored)
        sa_n.load_state_dict(m_n.state_dict(), strict=True)
        xn = torch.randn(2, 8)
        with torch.no_grad():
            torch.testing.assert_close(sa_n(xn), m_n(x=xn)["output"], rtol=1e-5, atol=1e-5)

    def test_tied_moe_blocks_pack_and_share_layout(self):
        src = """
        h = moe(x, experts=4, top_k=2, hidden=12, expert_kind="swiglu", name="m0")
        out = moe(h, experts=4, top_k=2, hidden=12, expert_kind="swiglu", name="m1", tie="m0")
        """
        model = network(src, input_shape=("B", 4, 8), output_shape=("B", 4, 8), device="cpu", initialization_seed=51)
        ref = copy.deepcopy(model)
        prepared = model.prepare(pack=True)
        assert model["m0"]._hndl_packed_layouts[("experts", "up", "weight")] is model["m1"]._hndl_packed_layouts[("experts", "up", "weight")]
        x = torch.randn(2, 4, 8)
        torch.testing.assert_close(prepared(x), ref(x), rtol=2e-5, atol=2e-5)


class TestLoopValidationAndInvariants:
    def test_import_hndl_does_not_import_torch(self):
        proc = subprocess.run(
            [sys.executable, "-c", "import hndl, sys; assert 'torch' not in sys.modules"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    def test_reserved_loop_and_invalid_loop_definitions(self):
        shapes = {"input_shape": ("B", 8), "output_shape": ("B", 8)}
        with pytest.raises(HNDLError, match="E_SYNTAX"):
            resolve("loop = linear(x, 8)", **shapes)
        with pytest.raises(HNDLError, match="E_SYNTAX"):
            resolve("def loop(h):\n    return linear(h, 8)\nloop(x)", **shapes)
        with pytest.raises(HNDLError, match="E_NAME"):
            resolve("linear(8)", input_shape={"loop": ("B", 8)}, output_shape=("B", 8))
        with pytest.raises(HNDLError, match="E_SYNTAX"):
            resolve("def f(h):\n    return loop(f, h, steps=2)\nloop(f, x, steps=2)", **shapes)
        with pytest.raises(HNDLError, match="E_ARGUMENT"):
            resolve("def f(h):\n    return linear(h, 8)\nloop(f, x, steps=0)", **shapes)
        with pytest.raises(HNDLError, match="E_ARGUMENT"):
            resolve("def f(h):\n    return linear(h, 8)\nloop(f, x, steps=2, kv_mode='bad')", **shapes)
        with pytest.raises(HNDLError, match="E_CONSTRAINT"):
            resolve("def f(h):\n    return linear(h, 12)\nloop(f, x, steps=2)", **shapes)
        with pytest.raises(HNDLError, match="E_CONSTRAINT"):
            resolve(
                'def f(h):\n    return {"h": linear(h, 8), "halt": linear(h, 2)}\n'
                'loop(f, x, steps=2, halt_port="halt")',
                **shapes,
            )

        # Capturing an outer Symbol inside ops.loop fails cleanly with E_CAPTURE
        def leaky(x):
            e = ops.linear(x, 8)
            return ops.loop(lambda h: ops.add(h, e), e, steps=2)

        with pytest.raises(HNDLError, match="E_CAPTURE"):
            resolve_callable(leaky, **shapes)


class TestLoopProfilingMatchingAndSubgraph:
    def test_loop_profile_scaling_and_kv_parity(self):
        src_per_iter = """
        def step(h):
            return transformer_block(h, 4, causal=True, name="blk")

        h = loop(step, x, steps=3, kv_mode="per_iteration", name="core")
        linear(h, 16, name="head")
        """
        src_reuse = src_per_iter.replace('kv_mode="per_iteration"', 'kv_mode="reuse_first"')

        plan_pi = resolve(src_per_iter, input_shape=("B", 8, 16), output_shape=("B", 8, 16))
        plan_rf = resolve(src_reuse, input_shape=("B", 8, 16), output_shape=("B", 8, 16))

        prof_3 = plan_pi.profile(batch_size=1, cache_capacity=16)
        prof_6 = plan_pi.profile(batch_size=1, cache_capacity=16, loop_steps=6)
        assert prof_3.total_parameters == prof_6.total_parameters
        assert prof_6.applied_parameters > prof_3.applied_parameters > prof_3.total_parameters
        assert prof_6.forward_flops > prof_3.forward_flops
        assert prof_6.kv_cache_bytes == 2 * prof_3.kv_cache_bytes

        # Live InferenceCache byte parity for per_iteration and reuse_first
        for plan, steps in ((plan_pi, 3), (plan_pi, 5), (plan_rf, 4)):
            model = build(plan, device="cpu", initialization_seed=3).eval()
            prof = plan.profile(batch_size=1, cache_capacity=16, loop_steps=steps)
            cache = InferenceCache(max_seq_len=16)
            with torch.no_grad():
                _ = model(torch.randn(1, 2, 16), cache=cache, loop_steps=steps)
            assert prof.kv_cache_bytes == cache.allocated_bytes

    def test_loop_weight_matching_across_step_counts(self):
        from hndl import align_plans
        from hndl.torch import load_matched_state_dict

        src = """
        def step(h, e):
            return transformer_block(add(h, e), 4, causal=True, name="blk")

        e = linear(x, 16, name="pre")
        h = loop(step, e, const={"e": e}, steps=STEPS, name="core")
        linear(h, 16, name="post")
        """
        plan_a = resolve(src.replace("STEPS", "2"), input_shape=("B", 4, 16), output_shape=("B", 4, 16))
        plan_b = resolve(src.replace("STEPS", "6"), input_shape=("B", 4, 16), output_shape=("B", 4, 16))

        alignment = align_plans(plan_a, plan_b)
        matched_ids = {(m.source_node, m.target_node) for m in alignment.matches}
        assert ("pre", "pre") in matched_ids
        assert ("core", "core") in matched_ids
        assert ("post", "post") in matched_ids

        model_a = build(plan_a, device="cpu", initialization_seed=11).eval()
        model_b = build(plan_b, device="cpu", initialization_seed=22).eval()
        receipt = load_matched_state_dict(model_b, model_a.state_dict(), source_plan=plan_a)
        assert not receipt.unmatched_target
        x = torch.randn(2, 4, 16)
        with torch.no_grad():
            torch.testing.assert_close(model_a(x, loop_steps=4), model_b(x, loop_steps=4))

    def test_subgraph_profiling_matches_built_parameters_and_kv(self):
        sub_plan = resolve(
            "transformer_block(4, causal=True, name='tb')",
            input_shape=("B", 8, 16),
            output_shape=("B", 8, 16),
        )
        reg = Registry.builtins()
        reg.subgraph("my_tb", sub_plan)
        outer = resolve(
            "my_tb(name='s0')\nlinear(16, name='out')",
            input_shape=("B", 8, 16),
            output_shape=("B", 8, 16),
            registry=reg,
        )
        model = build(outer, device="cpu", initialization_seed=1).eval()
        prof = outer.profile(batch_size=1, cache_capacity=16)
        assert prof.total_parameters == sum(p.numel() for p in model.parameters())
        cache = InferenceCache(max_seq_len=16)
        with torch.no_grad():
            _ = model(torch.randn(1, 2, 16), cache=cache)
        assert prof.kv_cache_bytes == cache.allocated_bytes

    def test_ark_profile_kv_bytes_match_live_cache(self):
        plan = resolve(
            "ark_attention(4, kv_heads=2, lora_rank=8, target_kv_ratio=0.1, name='ark')",
            input_shape=("B", 16, 32),
            output_shape=("B", 16, 32),
        )
        model = build(plan, device="cpu", initialization_seed=2).eval()
        model["ark"].configure_routing("all_recurrent")
        prof = plan.profile(batch_size=2, cache_capacity=32)
        cache = InferenceCache(max_seq_len=32)
        with torch.no_grad():
            _ = model(torch.randn(2, 4, 32), cache=cache)
        assert prof.kv_cache_bytes == cache.allocated_bytes
        assert prof.total_parameters == sum(p.numel() for p in model.parameters())

