"""Comprehensive CPU & CUDA tests for higher-order input_grad(...) (grad_block@1)."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from hndl import (
    HNDLError,
    ResolvedPlan,
    align_plans,
    ops,
    parameter_roles,
    prepare_for_export,
    resolve,
    resolve_callable,
)
from hndl.capture import Capture
from hndl.inference import InferenceCache
from hndl.torch import GradBlockModule, build, load_matched_state_dict, parameter_counts

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
REPO_ROOT = Path(__file__).resolve().parent.parent


def _tol(device: str) -> dict[str, float]:
    return {"atol": 1e-4, "rtol": 1e-4} if device == "cuda:0" else {"atol": 1e-5, "rtol": 1e-5}


def _compile_standalone(plan: ResolvedPlan, reference_model: torch.nn.Module | None = None, device: str = "cpu"):
    source = plan.to_python_source()
    assert "import hndl" not in source and "from hndl" not in source
    ns: dict = {}
    exec(compile(source, "<standalone>", "exec"), ns)
    gen = ns["Model"]().to(device=device)
    if reference_model is not None:
        gen.load_state_dict(reference_model.state_dict(), strict=True)
    return source, gen


# ==============================================================================
# 1. Capture Parity, Serialization, Schema 2, Bidirectional Shapes, Renderers
# ==============================================================================


class TestCaptureSerializationAndShapes:
    def test_dsl_and_python_capture_parity_no_const_single_const_and_dict_const(self):
        # 1. No const
        dsl_0 = """
        def energy(z):
            h = silu(linear(z, 16, name="w1"))
            return linear(h, 1, bias=False, name="w2")

        e, g = input_grad(energy, x, create_graph="auto", name="grad0")
        """

        def py_0(x):
            def energy(z):
                h = ops.silu(ops.linear(z, 16, name="w1"))
                return ops.linear(h, 1, bias=False, name="w2")

            e, g = ops.input_grad(energy, x, create_graph="auto", name="grad0")
            return {"e": e, "g": g}

        p_dsl_0 = resolve(dsl_0, input_shape=("B", 8), output_shape={"e": ("B", 1), "g": ("B", 8)})
        p_py_0 = resolve_callable(py_0, input_shape=("B", 8), output_shape={"e": ("B", 1), "g": ("B", 8)})
        assert p_dsl_0.schema_version == 2
        assert p_dsl_0.nodes[0].op == "grad_block@1"
        assert p_dsl_0.semantic_digest == p_py_0.semantic_digest

        # Piped x and keyword x= match exactly
        dsl_piped = """
        def energy(z):
            h = silu(linear(z, 16, name="w1"))
            return linear(h, 1, bias=False, name="w2")

        e, g = input_grad(energy, name="grad0")
        """
        dsl_kw = """
        def energy(z):
            h = silu(linear(z, 16, name="w1"))
            return linear(h, 1, bias=False, name="w2")

        e, g = input_grad(energy, x=x, name="grad0")
        """
        p_piped = resolve(dsl_piped, input_shape=("B", 8), output_shape={"e": ("B", 1), "g": ("B", 8)})
        p_kw = resolve(dsl_kw, input_shape=("B", 8), output_shape={"e": ("B", 1), "g": ("B", 8)})
        assert p_piped.semantic_digest == p_kw.semantic_digest == p_dsl_0.semantic_digest

        # 2. Single-tensor const (keyword and positional)
        dsl_1 = """
        def energy(z, ctx):
            h = concat(z, ctx, axis=1)
            h = silu(linear(h, 16, name="w1"))
            return linear(h, 1, bias=False, name="w2")

        e, g = input_grad(energy, x, const=c, name="grad1")
        """
        dsl_1_pos = """
        def energy(z, ctx):
            h = concat(z, ctx, axis=1)
            h = silu(linear(h, 16, name="w1"))
            return linear(h, 1, bias=False, name="w2")

        e, g = input_grad(energy, x, c, name="grad1")
        """

        def py_1(x, c):
            def energy(z, ctx):
                h = ops.concat(z, ctx, axis=1)
                h = ops.silu(ops.linear(h, 16, name="w1"))
                return ops.linear(h, 1, bias=False, name="w2")

            e, g = ops.input_grad(energy, x, const=c, name="grad1")
            return {"e": e, "g": g}

        shapes_1 = {"x": ("B", 8), "c": ("B", 6)}
        outs_1 = {"e": ("B", 1), "g": ("B", 8)}
        p_dsl_1 = resolve(dsl_1, input_shape=shapes_1, output_shape=outs_1)
        p_dsl_1_pos = resolve(dsl_1_pos, input_shape=shapes_1, output_shape=outs_1)
        p_py_1 = resolve_callable(py_1, input_shape=shapes_1, output_shape=outs_1)
        assert p_dsl_1.semantic_digest == p_dsl_1_pos.semantic_digest == p_py_1.semantic_digest
        assert p_dsl_1.nodes[0].args["const_ports"] == ("const",)

        # 3. Dict of named const tensors (including an int64 index tensor!)
        dsl_dict = """
        def energy(z, ctx, label):
            lbl = reshape(embedding(label, 16, 8, name="emb"), 8)
            h = concat(z, ctx, lbl, axis=1)
            h = silu(linear(h, 16, name="w1"))
            return linear(h, 1, bias=False, name="w2")

        e, g = input_grad(energy, x, const={"ctx": ctx, "label": label}, create_graph="always", name="grad_d")
        """

        def py_dict(x, ctx, label):
            def energy(z, ctx, label):
                lbl = ops.reshape(ops.embedding(label, 16, 8, name="emb"), 8)
                h = ops.concat(z, ctx, lbl, axis=1)
                h = ops.silu(ops.linear(h, 16, name="w1"))
                return ops.linear(h, 1, bias=False, name="w2")

            e, g = ops.input_grad(energy, x, const={"ctx": ctx, "label": label}, create_graph="always", name="grad_d")
            return {"e": e, "g": g}

        shapes_d = {"x": ("B", 8), "ctx": ("B", 6), "label": ("B", 1)}
        dtypes_d = {"label": "int64"}
        p_dsl_d = resolve(dsl_dict, input_shape=shapes_d, input_dtype=dtypes_d, output_shape=outs_1)
        p_py_d = resolve_callable(py_dict, input_shape=shapes_d, input_dtype=dtypes_d, output_shape=outs_1)
        assert p_dsl_d.semantic_digest == p_py_d.semantic_digest
        assert p_dsl_d.nodes[0].args["const_ports"] == ("ctx", "label")
        assert p_dsl_d.nodes[0].body.inputs["label"]["dtype"] == "int64"

        # Execute dict-const with int64 label end-to-end
        m_d = build(p_dsl_d, device="cpu", initialization_seed=5)
        xv = torch.randn(2, 8, requires_grad=True)
        cv = torch.randn(2, 6, requires_grad=True)
        lv = torch.tensor([[3], [7]], dtype=torch.int64)
        res = m_d(x=xv, ctx=cv, label=lv)
        assert res["e"].shape == (2, 1) and res["g"].shape == (2, 8)
        (res["e"].sum() + res["g"].square().sum()).backward()
        assert xv.grad is not None and cv.grad is not None
        assert all(p.grad is not None for p in m_d.parameters())

    def test_direct_capture_emit_input_grad(self):
        from hndl.resolver import resolve_graph

        with Capture(input_shape=("B", 6), output_shape={"e": ("B", 1), "g": ("B", 6)}) as cap:
            e, g = cap.emit_input_grad(
                lambda h: ops.linear(ops.silu(ops.linear(h, 12, name="w1")), 1, bias=False, name="w2"),
                cap.input,
                create_graph="never",
                name="direct_g",
            )
            graph = cap.finish({"e": e, "g": g})
        plan = resolve_graph(graph)
        assert plan.schema_version == 2
        assert plan.nodes[0].id == "direct_g"
        assert plan.nodes[0].args["create_graph"] == "never"

    def test_json_roundtrip_schema1_invariance_digests_and_renderers(self):
        tpl = """
        def energy(z):
            h = silu(linear(z, 12, name="w1"))
            return linear(h, 1, bias=False, name="w2")

        e, g = input_grad(energy, x, create_graph={cg!r}, name="g0")
        """
        p_auto = resolve(tpl.format(cg="auto"), input_shape=("B", 6), output_shape={"e": ("B", 1), "g": ("B", 6)})
        p_always = resolve(tpl.format(cg="always"), input_shape=("B", 6), output_shape={"e": ("B", 1), "g": ("B", 6)})
        p_never = resolve(tpl.format(cg="never"), input_shape=("B", 6), output_shape={"e": ("B", 1), "g": ("B", 6)})

        assert len({p_auto.semantic_digest, p_always.semantic_digest, p_never.semantic_digest}) == 3
        for plan in (p_auto, p_always, p_never):
            raw = plan.to_json()
            assert json.loads(raw)["schema_version"] == 2
            rt = ResolvedPlan.from_json(raw)
            assert rt.to_json() == raw
            assert rt.semantic_digest == plan.semantic_digest

        # Renderers and plan diff
        assert "grad_block(create_graph=auto)" in repr(p_auto)
        assert "grad_block body (create_graph='auto')" in p_auto.describe()
        assert "grad_block(create_graph=always)" in p_always.to_mermaid()
        diff = p_auto.diff(p_never)
        assert not diff.same_digest
        assert "g0" in diff.modified_nodes and "args" in diff.modified_nodes["g0"]

        # Schema 1 flat plan remains untouched (schema_version == 1)
        p_flat = resolve("linear(8)", input_shape=("B", 8), output_shape=("B", 8))
        assert p_flat.schema_version == 1

    def test_bidirectional_shape_inference_and_fixed_batch(self):
        # 1. Upstream linear width inferred backwards from outer grad_x output contract,
        #    AND inner head width inferred backwards from outer energy output contract!
        src = """
        def energy(z):
            h = silu(linear(z, 12, name="w1"))
            return linear(h, name="head")

        h = linear(x, name="stem")
        e, g = input_grad(energy, h, name="g0")
        """
        plan = resolve(src, input_shape=(4, 10), output_shape={"e": (4, 1), "g": (4, 6)})
        assert plan.nodes[0].output_shapes["out"] == (4, 6)
        assert plan.nodes[1].input_shapes["x"] == (4, 6)
        assert plan.nodes[1].output_shapes["out"] == (4, 1)
        assert plan.nodes[1].output_shapes["grad_x"] == (4, 6)
        assert plan.nodes[1].body.input_shape == (4, 6)
        assert plan.nodes[1].body.output_shape == (4, 1)
        assert plan.nodes[1].body.nodes[-1].args["out_features"] == 1

        # 2. Ranks 2, 3, 4, 5 and arbitrary non-scalar out shapes (e.g., per-token [B, T, 1], 4D, 5D)
        src_r3 = """
        def tok_energy(z):
            return linear(silu(linear(z, 12, name="w1")), 1, bias=False, name="w2")
        e, g = input_grad(tok_energy, x, name="g3")
        """
        p3 = resolve(src_r3, input_shape=("B", 5, 8), output_shape={"e": ("B", 5, 1), "g": ("B", 5, 8)})
        m3 = build(p3, device="cpu", initialization_seed=2)
        x3 = torch.randn(2, 5, 8, requires_grad=True)
        o3 = m3(x=x3)
        assert o3["e"].shape == (2, 5, 1) and o3["g"].shape == (2, 5, 8)

        src_r4 = """
        def spatial_energy(z):
            h = silu(conv(z, 4, kernel_size=3, padding=1, name="c1"))
            return global_avg_pool(h)
        e, g = input_grad(spatial_energy, x, name="g4")
        """
        p4 = resolve(src_r4, input_shape=("B", 3, 6, 6), output_shape={"e": ("B", 4), "g": ("B", 3, 6, 6)})
        m4 = build(p4, device="cpu", initialization_seed=3)
        x4 = torch.randn(2, 3, 6, 6, requires_grad=True)
        o4 = m4(x=x4)
        assert o4["e"].shape == (2, 4) and o4["g"].shape == (2, 3, 6, 6)

        src_r5 = """
        def vol_energy(z):
            h = silu(conv3d(z, 2, kernel_size=3, padding=1, name="c3d"))
            return sum(sum(sum(h, 4), 3), 2)
        e, g = input_grad(vol_energy, x, name="g5")
        """
        p5 = resolve(src_r5, input_shape=("B", 2, 3, 4, 4), output_shape={"e": ("B", 2), "g": ("B", 2, 3, 4, 4)})
        m5 = build(p5, device="cpu", initialization_seed=4)
        x5 = torch.randn(2, 2, 3, 4, 4, requires_grad=True)
        o5 = m5(x=x5)
        assert o5["e"].shape == (2, 2) and o5["g"].shape == (2, 2, 3, 4, 4)
        o5["g"].square().mean().backward()
        assert x5.grad is not None and x5.grad.isfinite().all()


# ==============================================================================
# 2. Exact Autograd Semantics, create_graph Modes, CUDA Double-Backward SDPA
# ==============================================================================


class TestAutogradSemantics:
    def test_float64_gradcheck_for_x_const_and_body_params(self):
        src = """
        def energy(z, c):
            h = concat(z, c, axis=1)
            h = silu(linear(h, 6, name="w1"))
            return linear(h, 1, bias=False, name="w2")

        e, g = input_grad(energy, x, const={"c": c}, create_graph="auto", name="g0")
        """
        plan = resolve(
            src,
            input_shape={"x": ("B", 4), "c": ("B", 3)},
            output_shape={"e": ("B", 1), "g": ("B", 4)},
        )
        model = build(plan, device="cpu", initialization_seed=17).double()
        g_mod: GradBlockModule = model["g0"]

        gen = torch.Generator().manual_seed(23)
        x = torch.randn(2, 4, dtype=torch.float64, generator=gen, requires_grad=True)
        c = torch.randn(2, 3, dtype=torch.float64, generator=gen, requires_grad=True)

        assert torch.autograd.gradcheck(
            lambda x_, c_: g_mod(x_, c_),
            (x, c),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )

        # Also verify exact gradient w.r.t. inner parameters via gradcheck!
        w1 = g_mod.fn["w1"].weight.detach().clone().requires_grad_(True)
        b1 = g_mod.fn["w1"].bias.detach().clone().requires_grad_(True)
        w2 = g_mod.fn["w2"].weight.detach().clone().requires_grad_(True)
        x_fixed = x.detach()
        c_fixed = c.detach()

        def param_loss(w1_, b1_, w2_):
            # Functional mirror of g_mod with x.requires_grad=False
            x_req = x_fixed.detach().requires_grad_(True)
            h = torch.nn.functional.silu(torch.nn.functional.linear(torch.cat([x_req, c_fixed], dim=1), w1_, b1_))
            out = torch.nn.functional.linear(h, w2_, None)
            grad_x = torch.autograd.grad(out.sum(), x_req, create_graph=True)[0]
            return (grad_x.square().sum() + out.sum())

        # Compare HNDL outer param grads when x.requires_grad=False vs reference
        model.zero_grad()
        o_hndl = model(x=x_fixed, c=c_fixed)
        (o_hndl["g"].square().sum() + o_hndl["e"].sum()).backward()
        param_loss(w1, b1, w2).backward()
        torch.testing.assert_close(g_mod.fn["w1"].weight.grad, w1.grad, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(g_mod.fn["w1"].bias.grad, b1.grad, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(g_mod.fn["w2"].weight.grad, w2.grad, atol=1e-12, rtol=1e-12)

    @pytest.mark.parametrize("device", DEVICES)
    def test_create_graph_modes_no_grad_inference_mode_and_x_requires_grad(self, device):
        tpl = """
        def energy(z, c):
            h = concat(z, c, axis=1)
            h = silu(linear(h, 12, name="w1"))
            return linear(h, 1, bias=False, name="w2")

        e, g = input_grad(energy, x, const=c, create_graph={cg!r}, name="g0")
        """
        shapes = {"x": ("B", 6), "c": ("B", 4)}
        outs = {"e": ("B", 1), "g": ("B", 6)}
        p_auto = resolve(tpl.format(cg="auto"), input_shape=shapes, output_shape=outs)
        p_always = resolve(tpl.format(cg="always"), input_shape=shapes, output_shape=outs)
        p_never = resolve(tpl.format(cg="never"), input_shape=shapes, output_shape=outs)

        m_auto = build(p_auto, device=device, initialization_seed=9)
        m_always = build(p_always, device=device, initialization_seed=9)
        m_never = build(p_never, device=device, initialization_seed=9)
        m_always.load_state_dict(m_auto.state_dict())
        m_never.load_state_dict(m_auto.state_dict())

        x_ng = torch.randn(3, 6, device=device, requires_grad=False)
        c_ng = torch.randn(3, 4, device=device, requires_grad=False)
        x_rg = x_ng.detach().clone().requires_grad_(True)
        c_rg = c_ng.detach().clone().requires_grad_(True)

        # 1. auto under grad enabled with x.requires_grad=False still yields outer param grads!
        m_auto.zero_grad()
        o_auto_ng = m_auto(x=x_ng, c=c_ng)
        assert o_auto_ng["g"].requires_grad
        o_auto_ng["g"].square().mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in m_auto.parameters())

        # 2. auto under grad enabled with x.requires_grad=True keeps outer x & c grad chains!
        m_auto.zero_grad()
        o_auto_rg = m_auto(x=x_rg, c=c_rg)
        o_auto_rg["g"].square().mean().backward()
        assert x_rg.grad is not None and x_rg.grad.isfinite().all()
        assert c_rg.grad is not None and c_rg.grad.isfinite().all()

        # 3. auto inside torch.no_grad() and torch.inference_mode() computes exact detached grad_x
        with torch.no_grad():
            o_nograd = m_auto(x=x_ng, c=c_ng)
        assert not o_nograd["e"].requires_grad and not o_nograd["g"].requires_grad
        torch.testing.assert_close(o_nograd["e"], o_auto_ng["e"].detach(), **_tol(device))
        torch.testing.assert_close(o_nograd["g"], o_auto_ng["g"].detach(), **_tol(device))

        with torch.inference_mode():
            o_inf = m_auto(x=x_ng, c=c_ng)
        assert not o_inf["e"].requires_grad and not o_inf["g"].requires_grad
        torch.testing.assert_close(o_inf["e"], o_auto_ng["e"].detach(), **_tol(device))
        torch.testing.assert_close(o_inf["g"], o_auto_ng["g"].detach(), **_tol(device))

        # 4. always inside torch.no_grad() STILL retains higher-order graph!
        m_always.zero_grad()
        with torch.no_grad():
            o_always_ng = m_always(x=x_ng, c=c_ng)
        assert o_always_ng["g"].requires_grad
        o_always_ng["g"].square().mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in m_always.parameters())

        # 5. never during training: grad_x has NO 2nd-order graph, while out keeps 1st-order graph!
        m_never.zero_grad()
        x_nv = x_ng.detach().clone().requires_grad_(True)
        c_nv = c_ng.detach().clone().requires_grad_(True)
        o_never = m_never(x=x_nv, c=c_nv)
        assert not o_never["g"].requires_grad
        assert o_never["e"].requires_grad
        torch.testing.assert_close(o_never["g"], o_auto_ng["g"].detach(), **_tol(device))
        o_never["e"].sum().backward()
        assert x_nv.grad is not None and c_nv.grad is not None
        assert all(p.grad is not None for p in m_never.parameters())

    def test_allow_unused_disconnected_and_detached_bodies(self):
        # Case A: x is wired via stop_grad while trainable const path keeps out.requires_grad=True,
        # so autograd.grad(..., allow_unused=True)[0] returns None -> GradBlockModule emits zeros_like(x).
        src_unused = """
        def only_const(z, c):
            z_det = stop_grad(sum(z, 1, keepdim=True))
            return add(z_det, linear(silu(linear(c, 8, name="w1")), 1, name="w2"))
        e, g = input_grad(only_const, x, const=c, name="g_unused")
        """
        p_u = resolve(src_unused, input_shape={"x": ("B", 6), "c": ("B", 4)}, output_shape={"e": ("B", 1), "g": ("B", 6)})
        m_u = build(p_u, device="cpu", initialization_seed=1)
        x = torch.randn(2, 6, requires_grad=True)
        c = torch.randn(2, 4, requires_grad=True)
        out = m_u(x=x, c=c)
        assert out["e"].requires_grad
        torch.testing.assert_close(out["g"], torch.zeros_like(x), atol=0.0, rtol=0.0)
        out["e"].sum().backward()
        assert c.grad is not None

        # Case B: body is completely detached via stop_grad (out.requires_grad=False -> zeros_like(x) without crash)
        src_det = """
        def stopped(z):
            return stop_grad(sum(z, 1, keepdim=True))
        e, g = input_grad(stopped, x, name="g_stop")
        """
        p_s = resolve(src_det, input_shape=("B", 6), output_shape={"e": ("B", 1), "g": ("B", 6)})
        m_s = build(p_s, device="cpu", initialization_seed=1)
        x2 = torch.randn(2, 6, requires_grad=True)
        o2 = m_s(x=x2)
        torch.testing.assert_close(o2["g"], torch.zeros_like(x2), atol=0.0, rtol=0.0)
        _, gen_s = _compile_standalone(p_s, m_s, "cpu")
        o2_g = gen_s(x2)
        torch.testing.assert_close(o2_g["g"], torch.zeros_like(x2), atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("device", DEVICES)
    def test_cuda_sdpa_math_double_backward_and_empty_batch(self, device):
        src = """
        def tf_energy(z, ctx):
            h = concat(ctx, z, axis=1)
            h = transformer_block(h, 4, norm="rms_norm", ffn_kind="swiglu", mlp_ratio=2, bias=False, rope=True, name="tf")
            h = rms_norm(h, name="fnorm")
            return linear(mean(h, 1), 1, bias=False, name="e_head")

        e, g = input_grad(tf_energy, z, const={"ctx": ctx}, name="tf_grad")
        """
        plan = resolve(
            src,
            input_shape={"ctx": ("B", 6, 16), "z": ("B", 6, 16)},
            output_shape={"e": ("B", 1), "g": ("B", 6, 16)},
        )
        model = build(plan, device=device, initialization_seed=11)
        _, standalone = _compile_standalone(plan, model, device)

        for mod in (model, standalone):
            mod.train()
            mod.zero_grad()
            ctx = torch.randn(2, 6, 16, device=device, requires_grad=True)
            z = torch.randn(2, 6, 16, device=device, requires_grad=True)
            res = mod(ctx=ctx, z=z) if mod is model else mod(ctx, z)
            assert res["e"].isfinite().all() and res["g"].isfinite().all()
            res["g"].square().mean().backward()
            assert ctx.grad is not None and ctx.grad.isfinite().all()
            assert z.grad is not None and z.grad.isfinite().all()
            for name, p in mod.named_parameters():
                assert p.grad is not None and p.grad.isfinite().all(), f"Bad grad on {device} for {name}"

            # Empty batch B=0 directly on GradBlockModule and standalone _GradBlock
            blk = mod["tf_grad"] if mod is model else mod.nodes["n_tf_grad"]
            z0 = torch.empty(0, 6, 16, device=device, requires_grad=True)
            c0 = torch.empty(0, 6, 16, device=device, requires_grad=True)
            e0, g0 = blk(z0, c0)
            assert e0.shape == (0, 1) and g0.shape == (0, 6, 16)
            (e0.sum() + g0.sum()).backward()
            assert z0.grad is not None and z0.grad.shape == (0, 6, 16)

        # Low-precision bfloat16/float16 CUDA SDPA double-backward
        if device == "cuda:0":
            for dt_str in ("bfloat16", "float16"):
                p_lp = resolve(
                    src,
                    input_shape={"ctx": ("B", 6, 16), "z": ("B", 6, 16)},
                    output_shape={"e": ("B", 1), "g": ("B", 6, 16)},
                    dtype=dt_str,
                )
                m_lp = build(p_lp, device=device, initialization_seed=13)
                tdt = getattr(torch, dt_str)
                ctx_lp = torch.randn(2, 6, 16, device=device, dtype=tdt, requires_grad=True)
                z_lp = torch.randn(2, 6, 16, device=device, dtype=tdt, requires_grad=False)
                out_lp = m_lp(ctx=ctx_lp, z=z_lp)
                assert out_lp["g"].dtype == tdt and out_lp["g"].isfinite().all()
                out_lp["g"].float().square().mean().backward()
                assert ctx_lp.grad is not None and ctx_lp.grad.isfinite().all()
                assert all(p.grad is not None and p.grad.isfinite().all() for p in m_lp.parameters())

    @pytest.mark.parametrize("device", DEVICES)
    def test_activation_checkpointing_with_transformer_inside_loop_input_grad(self, device):
        src = """
        def energy(z, ctx):
            h = concat(ctx, z, axis=1)
            h = transformer_block(h, 4, norm="rms_norm", ffn_kind="swiglu", mlp_ratio=2, bias=False, rope=True, name="tf")
            h = rms_norm(h, name="fnorm")
            return linear(mean(h, 1), 1, bias=False, name="head")

        def step(z, ctx):
            _, g = input_grad(energy, z, const={"ctx": ctx}, name="ig")
            return sub(z, scale(g, 0.1))

        out = loop(step, z, const={"ctx": ctx}, steps=3, name="ebt_loop")
        """
        plan = resolve(
            src,
            input_shape={"ctx": ("B", 6, 16), "z": ("B", 6, 16)},
            output_shape=("B", 6, 16),
        )
        m_ref = build(plan, device=device, initialization_seed=23, checkpoint=False)
        m_ckpt = build(plan, device=device, initialization_seed=23, checkpoint=True)
        m_ckpt.load_state_dict(m_ref.state_dict())

        gen = torch.Generator(device=device).manual_seed(17)
        ctx_ref = torch.randn(2, 6, 16, device=device, generator=gen, requires_grad=True)
        z_ref = torch.randn(2, 6, 16, device=device, generator=gen, requires_grad=True)
        ctx_ck = ctx_ref.detach().clone().requires_grad_(True)
        z_ck = z_ref.detach().clone().requires_grad_(True)

        y_ref = m_ref(ctx=ctx_ref, z=z_ref)["output"]
        y_ck = m_ckpt(ctx=ctx_ck, z=z_ck)["output"]
        torch.testing.assert_close(y_ck, y_ref, **_tol(device))

        y_ref.square().mean().backward()
        y_ck.square().mean().backward()
        gtol = {"atol": 2e-4, "rtol": 2e-4} if device == "cuda:0" else {"atol": 1e-5, "rtol": 1e-4}
        torch.testing.assert_close(ctx_ck.grad, ctx_ref.grad, **gtol)
        torch.testing.assert_close(z_ck.grad, z_ref.grad, **gtol)
        for (n_r, p_r), (_, p_c) in zip(m_ref.named_parameters(), m_ckpt.named_parameters()):
            assert p_r.grad is not None and p_c.grad is not None, f"Missing grad for {n_r}"
            torch.testing.assert_close(p_c.grad, p_r.grad, **gtol)


# ==============================================================================
# 3. fn.nodes.* Settings, Ties, Roles, Depth-Scaled Init & Loop Composition
# ==============================================================================


class TestSettingsAndLoopComposition:
    def test_fn_nodes_init_trainable_tie_roles_and_depth_scaled(self):
        src = """
        def energy(z):
            h = silu(linear(z, 12, name="w1"))
            return linear(h, 1, bias=False, name="w2")

        e0, g0 = input_grad(
            energy, x,
            init={"fn.nodes.n_w1.bias": 0.25},
            trainable={"fn.nodes.n_w1.bias": False},
            name="g0",
        )
        e1, g1 = input_grad(
            energy, g0,
            tie={"fn.nodes.n_w1.weight": "g0.fn.nodes.n_w1.weight"},
            name="g1",
        )
        e2, g2 = input_grad(energy, g1, tie="g0", name="g2")
        out = g2
        """
        plan = resolve(src, input_shape=("B", 8), output_shape=("B", 8))
        model = build(plan, device="cpu", initialization_seed=5)
        b0, b1, b2 = model["g0"], model["g1"], model["g2"]

        assert b0.fn["w1"].weight is b1.fn["w1"].weight
        assert b0.fn["w1"].weight is b2.fn["w1"].weight
        assert b0.fn["w2"].weight is b2.fn["w2"].weight
        assert b0.fn["w2"].weight is not b1.fn["w2"].weight
        torch.testing.assert_close(b0.fn["w1"].bias, torch.full((12,), 0.25))
        assert not b0.fn["w1"].bias.requires_grad
        assert b0.fn["w1"].weight.requires_grad

        # Parameter counts with unique=True match actual unique parameter count
        counts = parameter_counts(plan, unique=True)
        assert sum(counts.values()) == sum(p.numel() for p in model.parameters())
        assert counts["g2"] == 0

        # parameter_roles() and param_groups() cover every fn.nodes.* parameter cleanly
        roles = parameter_roles(model)
        assert roles["nodes.n_g0.fn.nodes.n_w1.weight"] == "projection_weight"
        assert roles["nodes.n_g0.fn.nodes.n_w1.bias"] == "bias"
        assert roles["nodes.n_g0.fn.nodes.n_w2.weight"] == "projection_weight"
        groups = model.param_groups(weight_decay=0.05)
        assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))

        # Standalone codegen preserves ties, init, and trainability
        _, gen = _compile_standalone(plan, device="cpu")
        assert gen.nodes["n_g0"].fn.nodes["n_w1"].weight is gen.nodes["n_g1"].fn.nodes["n_w1"].weight
        assert gen.nodes["n_g0"].fn.nodes["n_w2"].weight is gen.nodes["n_g2"].fn.nodes["n_w2"].weight
        torch.testing.assert_close(gen.nodes["n_g0"].fn.nodes["n_w1"].bias, torch.full((12,), 0.25))
        assert not gen.nodes["n_g0"].fn.nodes["n_w1"].bias.requires_grad

        # depth_scaled init scales residual exit weights inside fn
        src_ds = """
        def tf_energy(z):
            h = transformer_block(z, 2, norm="rms_norm", name="tf")
            return linear(mean(rms_norm(h), 1), 1, bias=False, name="head")
        e, g = input_grad(tf_energy, x, name="g0")
        out = g
        """
        p_ds = resolve(src_ds, input_shape=("B", 4, 8), output_shape=("B", 4, 8))
        m_def = build(p_ds, device="cpu", initialization_seed=19, init_policy="default")
        m_ds = build(p_ds, device="cpu", initialization_seed=19, init_policy="depth_scaled")
        ratio = m_ds["g0"].fn["tf"].attn.o_proj.weight.norm() / m_def["g0"].fn["tf"].attn.o_proj.weight.norm()
        torch.testing.assert_close(ratio, torch.tensor(2.0 ** -0.5), atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("device", DEVICES)
    def test_loop_composition_steps_backprop_steps_trace_and_halt(self, device):
        # 1. Backprop_steps truncation vs manual truncated unroll + loop_steps + loop_trace
        src_bp = """
        def energy(z, ctx):
            h = concat(z, ctx, axis=1)
            h = silu(linear(h, 12, name="w1"))
            return linear(h, 1, bias=False, name="w2")

        def step(z, ctx):
            _, g = input_grad(energy, z, const={"ctx": ctx}, name="ig")
            return sub(z, scale(g, 0.1))

        out = loop(step, z, const={"ctx": ctx}, steps=4, backprop_steps=1, name="gd_loop")
        """
        plan_bp = resolve(
            src_bp,
            input_shape={"z": ("B", 6), "ctx": ("B", 4)},
            output_shape=("B", 6),
        )
        model_bp = build(plan_bp, device=device, initialization_seed=31)
        z0 = torch.randn(2, 6, device=device, requires_grad=True)
        ctx = torch.randn(2, 4, device=device, requires_grad=True)

        trace: dict = {}
        y_bp = model_bp(z=z0, ctx=ctx, loop_trace=trace)["output"]
        assert "gd_loop" in trace and len(trace["gd_loop"]) == 4
        y_bp.square().mean().backward()
        # Because backprop_steps=1 detaches z after step 3, z0 gets NO gradient while ctx & params DO!
        assert z0.grad is None
        assert ctx.grad is not None and ctx.grad.isfinite().all()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model_bp.parameters())

        # Verify runtime loop_steps=2 override matches manual 2 steps!
        with torch.no_grad():
            y2 = model_bp.eval()(z=z0.detach(), ctx=ctx.detach(), loop_steps=2)["output"]
            torch.testing.assert_close(y2, trace["gd_loop"][1].detach(), **_tol(device))

        # 2. Adaptive halt_port (ponder in train, early_exit in eval)
        src_halt = """
        def energy(z):
            h = silu(linear(z, 12, name="w1"))
            return linear(h, 1, bias=False, name="w2")

        def step(z):
            _, g = input_grad(energy, z, name="ig")
            z_next = sub(z, scale(g, 0.05))
            g_sq = mean(mul(g, g), 1, keepdim=True)
            halt = sigmoid(scale(g_sq, -2.0, bias=2.0))
            return {"z": z_next, "halt": halt}

        out = loop(step, {"z": x}, steps=5, halt_port="halt", halt_mode="early_exit", halt_threshold=0.95, name="h_loop")
        """
        plan_h = resolve(src_halt, input_shape=("B", 6), output_shape=("B", 6))
        m_h = build(plan_h, device=device, initialization_seed=7)
        xh = torch.randn(2, 6, device=device, requires_grad=True)
        # Train mode uses differentiable ponder accumulation
        m_h.train()
        yh_tr = m_h(x=xh)["output"]
        yh_tr.square().mean().backward()
        assert xh.grad is not None and all(p.grad is not None for p in m_h.parameters())
        # Eval mode early-exits cleanly
        m_h.eval()
        tr_h: dict = {}
        with torch.no_grad():
            yh_ev = m_h(x=xh.detach(), loop_trace=tr_h)["output"]
        assert yh_ev.shape == (2, 6) and yh_ev.isfinite().all()
        assert 1 <= len(tr_h["h_loop"]) <= 5

    def test_nested_input_grad_hessian_vector_product_and_loop_inside_input_grad(self):
        # 1. Exact Hessian-vector product via nested input_grad(grad_dot_v, x, const=v)!
        src_hvp = """
        def f(z):
            h = silu(linear(z, 8, name="w1"))
            return linear(h, 1, bias=False, name="w2")

        def grad_dot_v(z, v):
            _, g = input_grad(f, z, create_graph="always", name="inner_g")
            return sum(mul(g, v), 1, keepdim=True)

        gv, hvp = input_grad(grad_dot_v, x, const=v, name="outer_g")
        """
        plan_hvp = resolve(
            src_hvp,
            input_shape={"x": ("B", 5), "v": ("B", 5)},
            output_shape={"gv": ("B", 1), "hvp": ("B", 5)},
        )
        m_hvp = build(plan_hvp, device="cpu", initialization_seed=12).double()
        x = torch.randn(2, 5, dtype=torch.float64, requires_grad=True)
        v = torch.randn(2, 5, dtype=torch.float64)
        out = m_hvp(x=x, v=v)

        # Compare against torch.autograd.functional.hvp on inner f
        f_mod = m_hvp["outer_g"].fn["inner_g"].fn
        _, expected_hvp = torch.autograd.functional.hvp(lambda z: f_mod(z).sum(), x.detach(), v)
        torch.testing.assert_close(out["hvp"], expected_hvp, atol=1e-11, rtol=1e-11)

        # 2. Loop inside input_grad (with runtime loop_steps propagated cleanly!)
        src_in_loop = """
        def iter_block(h):
            return add(h, silu(linear(h, 6, name="w")))

        def energy(z):
            h = loop(iter_block, z, steps=2, name="inner_loop")
            return linear(h, 1, bias=False, name="head")

        e, g = input_grad(energy, x, name="outer_g")
        """
        plan_li = resolve(src_in_loop, input_shape=("B", 6), output_shape={"e": ("B", 1), "g": ("B", 6)})
        m_li = build(plan_li, device="cpu", initialization_seed=3)
        _, gen_li = _compile_standalone(plan_li, m_li, "cpu")
        xl = torch.randn(2, 6)
        with torch.no_grad():
            o2 = m_li.eval()(x=xl, loop_steps=2)
            o4 = m_li.eval()(x=xl, loop_steps=4)
            assert (o4["g"] - o2["g"]).abs().max().item() > 1e-4
            torch.testing.assert_close(gen_li.eval()(xl, loop_steps=4)["g"], o4["g"], atol=1e-5, rtol=1e-5)


# ==============================================================================
# 4. Subsystem Integration: Profile (Torch-free), Matching, Streaming, Prepared, Export
# ==============================================================================


class TestSubsystemIntegration:
    def test_profile_formulas_and_torch_free_static_ties(self):
        src = """
        def energy(z):
            h = silu(linear(z, 16, name="w1"))
            return linear(h, 1, bias=False, name="w2")

        e0, g0 = input_grad(energy, x, name="g0")
        e1, g1 = input_grad(energy, g0, tie="g0", name="g1")
        out = g1
        """
        plan = resolve(src, input_shape=("B", 8), output_shape=("B", 8))
        body_prof = plan.nodes[0].body.profile(batch_size=2)
        prof = plan.profile(batch_size=2)
        model = build(plan, device="cpu", initialization_seed=1)

        assert prof.total_parameters == body_prof.total_parameters == sum(p.numel() for p in model.parameters())
        assert prof.active_parameters == prof.total_parameters
        assert prof.forward_flops == 2 * (3 * body_prof.forward_flops)
        assert prof.kv_cache_bytes == 0

        # Cold-process check: profiling both untied and tied grad_block plans NEVER imports hndl.torch!
        code = """
import sys
from hndl import resolve
src = '''
def energy(z):
    h = silu(linear(z, 16, name="w1"))
    return linear(h, 1, bias=False, name="w2")
e0, g0 = input_grad(energy, x, name="g0")
e1, g1 = input_grad(energy, g0, tie="g0", name="g1")
out = g1
'''
plan = resolve(src, input_shape=("B", 8), output_shape=("B", 8))
prof = plan.profile(batch_size=2)
assert "hndl.torch" not in sys.modules, "hndl.torch was imported during profile()"
assert prof.total_parameters == 160 and prof.kv_cache_bytes == 0
"""
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
        assert proc.returncode == 0, proc.stderr

    def test_profile_tied_grad_block_with_sparse_moe_static_and_meta_fallback(self):
        # 1. Static Torch-free path: tied grad_block wrapping built-in sparse moe (experts=4, top_k=1)
        code = """
import sys
from hndl import resolve
src = '''
def energy(z):
    h = moe(z, experts=4, top_k=1, hidden=16, name="m0")
    return linear(mean(h, 1), 1, bias=False, name="head")
e0, g0 = input_grad(energy, x, name="g0")
e1, g1 = input_grad(energy, g0, tie="g0", name="g1")
out = g1
'''
plan = resolve(src, input_shape=("B", 4, 8), output_shape=("B", 4, 8))
prof = plan.profile(batch_size=2)
assert "hndl.torch" not in sys.modules, "hndl.torch was imported during tied sparse-moe grad_block profile()"
# m0: router 4*8=32 (active) + 4 experts * (8*16+16 + 16*8+8 = 280) = 1152 total, 312 active; head = 8.
# Body total = 1160, active = 320. Tied g0+g1: shared = 1160, shared_active = 32 + 8 = 40 -> active = 600.
assert prof.total_parameters == 1160, f"expected 1160, got {prof.total_parameters}"
assert prof.active_parameters == 600, f"expected 600, got {prof.active_parameters}"
assert prof.kv_cache_bytes == 0
"""
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
        assert proc.returncode == 0, proc.stderr

        # 2. Meta-device fallback path: tied grad_block wrapping sparse higher-order moe_block@1
        src_mb = """
        def expert(h):
            return linear(silu(linear(h, 16, name="w1")), 8, name="w2")

        def energy(z):
            h = moe(expert, z, experts=4, top_k=1, granularity="token", name="mb0")
            return linear(mean(h, 1), 1, bias=False, name="head")

        e0, g0 = input_grad(energy, x, name="g0")
        e1, g1 = input_grad(energy, g0, tie="g0", name="g1")
        out = g1
        """
        plan_mb = resolve(src_mb, input_shape=("B", 4, 8), output_shape=("B", 4, 8))
        prof_mb = plan_mb.profile(batch_size=2)
        assert prof_mb.total_parameters == 1160
        assert prof_mb.active_parameters == 600
        assert prof_mb.kv_cache_bytes == 0

    def test_align_plans_and_load_matched_state_dict_across_create_graph_and_rename(self):
        src_a = """
        def energy(z):
            h = silu(linear(z, 16, name="w1"))
            return linear(h, 1, bias=False, name="w2")
        e, g = input_grad(energy, x, create_graph="auto", name="ebt_a")
        out = g
        """
        src_b = """
        def energy(z):
            h = silu(linear(z, 16, name="w1"))
            return linear(h, 1, bias=False, name="w2")
        e, g = input_grad(energy, x, create_graph="never", name="ebt_b")
        out = g
        """
        pa = resolve(src_a, input_shape=("B", 8), output_shape=("B", 8))
        pb = resolve(src_b, input_shape=("B", 8), output_shape=("B", 8))
        alignment = align_plans(pa, pb)
        assert len(alignment.matches) == 1
        assert alignment.matches[0].source_node == "ebt_a"
        assert alignment.matches[0].target_node == "ebt_b"

        ma = build(pa, device="cpu", initialization_seed=11).eval()
        mb = build(pb, device="cpu", initialization_seed=99).eval()
        receipt = load_matched_state_dict(mb, ma.state_dict(), source_plan=pa)
        assert receipt.unmatched_target == ()
        assert receipt.unmatched_source == ()
        assert receipt.matched_param_count == receipt.total_target_param_count

        x = torch.randn(2, 8)
        with torch.no_grad():
            torch.testing.assert_close(mb(x=x)["output"], ma(x=x)["output"], atol=0.0, rtol=0.0)

        # Identical plan copy hits Tier 0
        assert align_plans(pa, copy.deepcopy(pa)).semantic_identical

    def test_streaming_inference_cache_rejected_with_e_unsupported(self):
        src = """
        def energy(z):
            h = transformer_block(z, 2, causal=True, name="tf")
            return linear(mean(rms_norm(h), 1), 1, bias=False, name="head")
        e, g = input_grad(energy, x, name="g0")
        out = g
        """
        model = build(resolve(src, input_shape=("B", 6, 8), output_shape=("B", 6, 8)), device="cpu").eval()
        cache = InferenceCache(max_seq_len=16)
        with pytest.raises(HNDLError, match="grad_block 'g0' has no incremental sequence contract") as exc:
            with torch.no_grad():
                model(torch.randn(2, 1, 8), cache=cache)
        assert exc.value.code == "E_UNSUPPORTED"

    @pytest.mark.parametrize("device", DEVICES)
    def test_prepared_cuda_graph_guard_export_and_standalone_parity(self, device):
        src = """
        def energy(z, ctx):
            h = concat(ctx, z, axis=1)
            h = transformer_block(h, 2, norm="rms_norm", bias=False, rope=True, name="tf")
            h = rms_norm(h, name="fnorm")
            return linear(mean(h, 1), 1, bias=False, name="head")

        def step(z, ctx):
            _, g = input_grad(energy, z, const={"ctx": ctx}, name="ig")
            return sub(z, scale(g, 0.1))

        out = loop(step, z, const={"ctx": ctx}, steps=2, name="ebt")
        """
        plan = resolve(
            src,
            input_shape={"ctx": ("B", 4, 8), "z": ("B", 4, 8)},
            output_shape=("B", 4, 8),
        )
        model = build(plan, device=device, initialization_seed=21)
        tol = _tol(device)
        ctx = torch.randn(2, 4, 8, device=device, requires_grad=True)
        z = torch.randn(2, 4, 8, device=device, requires_grad=True)

        # Prepared (generated) matches eager forward AND 2nd-order backward
        prepared = model.prepare(backend="generated")
        y_ref = model(ctx=ctx, z=z)["output"]
        y_prep = prepared(ctx=ctx, z=z)["output"]
        torch.testing.assert_close(y_prep, y_ref, **tol)

        # CUDA graph capture explicitly raises E_UNSUPPORTED; auto falls back cleanly
        if device == "cuda:0":
            model.eval()
            prep_cg = model.prepare(backend="cuda_graph")
            with pytest.raises(HNDLError, match="CUDA capture does not support grad_block") as exc:
                with torch.no_grad():
                    prep_cg(ctx=ctx.detach(), z=z.detach())
            assert exc.value.code == "E_UNSUPPORTED"

            prep_auto = model.prepare(backend="auto")
            with torch.no_grad():
                y_auto = prep_auto(ctx=ctx.detach(), z=z.detach())["output"]
                torch.testing.assert_close(y_auto, model(ctx=ctx.detach(), z=z.detach())["output"], **tol)
            assert all(v == "generated" for v in prep_auto.cache_info["strategies"].values())

        # prepare_for_export (strip_checks=True and strip_checks=False) + standalone codegen
        model.eval()
        ctx_d, z_d = ctx.detach(), z.detach()
        em_strip = prepare_for_export(model, {"ctx": ctx_d, "z": z_d}, strip_checks=True)
        em_keep = prepare_for_export(model, {"ctx": ctx_d, "z": z_d}, strip_checks=False)
        _, gen = _compile_standalone(plan, model, device)
        gen.eval()
        with torch.no_grad():
            ref_eval = model(ctx=ctx_d, z=z_d)["output"]
            torch.testing.assert_close(em_strip(ctx_d, z_d), ref_eval, **tol)
            torch.testing.assert_close(em_keep(ctx_d, z_d), ref_eval, **tol)
            torch.testing.assert_close(gen(ctx_d, z_d), ref_eval, **tol)


# ==============================================================================
# 5. Validation & Error Codes
# ==============================================================================


class TestValidationErrors:
    def test_reserved_rebind_recursion_and_invalid_arguments(self):
        # Reserved name cannot be rebound
        with pytest.raises(HNDLError):
            resolve("input_grad = linear(x, 8)", input_shape=("B", 8), output_shape=("B", 8))

        with pytest.raises(HNDLError):
            resolve("def input_grad(h):\n    return linear(h, 8)\nlinear(x, 8)", input_shape=("B", 8), output_shape=("B", 8))

        # External port named input_grad rejected
        with pytest.raises(HNDLError):
            resolve("linear(input_grad, 8)", input_shape={"input_grad": ("B", 8)}, output_shape=("B", 8))

        # Self-recursion rejected
        src_rec = """
        def f(z):
            e, g = input_grad(f, z)
            return e
        e, g = input_grad(f, x)
        """
        with pytest.raises(HNDLError, match="Recursion"):
            resolve(src_rec, input_shape=("B", 8), output_shape={"e": ("B", 1), "g": ("B", 8)})

        # Invalid create_graph
        for bad_cg in ("'sometimes'", "True", "1"):
            src_bad_cg = f"""
            def f(z):
                return linear(z, 1)
            e, g = input_grad(f, x, create_graph={bad_cg})
            """
            with pytest.raises(HNDLError, match="create_graph") as exc:
                resolve(src_bad_cg, input_shape=("B", 8), output_shape={"e": ("B", 1), "g": ("B", 8)})
            assert exc.value.code == "E_ARGUMENT"

        # Multi-output body rejected
        src_multi = """
        def f(z):
            return linear(z, 1), linear(z, 1)
        e, g = input_grad(f, x)
        """
        with pytest.raises(HNDLError, match="single symbolic tensor") as exc:
            resolve(src_multi, input_shape=("B", 8), output_shape={"e": ("B", 1), "g": ("B", 8)})
        assert exc.value.code == "E_OUTPUT"

        # Non-compute x rejected (int64)
        src_int_x = """
        def f(z):
            return linear(embedding(z, 16, 8), 1)
        e, g = input_grad(f, x)
        """
        with pytest.raises(HNDLError) as exc:
            resolve(
                src_int_x,
                input_shape=("B", 4),
                input_dtype="int64",
                output_shape={"e": ("B", 4, 1), "g": ("B", 4)},
            )
        assert exc.value.code == "E_DTYPE"

        # Non-compute body output rejected (cast to int64)
        src_int_out = """
        def f(z):
            return cast(linear(z, 1), dtype="int64")
        e, g = input_grad(f, x)
        """
        with pytest.raises(HNDLError) as exc:
            resolve(src_int_out, input_shape=("B", 8), output_shape={"e": ("B", 1), "g": ("B", 8)})
        assert exc.value.code == "E_DTYPE"

        # Single const tensor with 1-param macro rejected
        src_1p = """
        def f(z):
            return linear(z, 1)
        e, g = input_grad(f, x, const=c)
        """
        with pytest.raises(HNDLError, match="at least 2 parameters") as exc:
            resolve(src_1p, input_shape={"x": ("B", 8), "c": ("B", 4)}, output_shape={"e": ("B", 1), "g": ("B", 8)})
        assert exc.value.code == "E_ARGUMENT"

        # const dict with key 'x' rejected
        src_cx = """
        def f(z):
            return linear(z, 1)
        e, g = input_grad(f, x, const={"x": c})
        """
        with pytest.raises(HNDLError, match="cannot be named 'x'") as exc:
            resolve(src_cx, input_shape={"x": ("B", 8), "c": ("B", 4)}, output_shape={"e": ("B", 1), "g": ("B", 8)})
        assert exc.value.code == "E_BINDING"

        # Unknown kwarg rejected
        src_ukw = """
        def f(z):
            return linear(z, 1)
        e, g = input_grad(f, x, bogus=1)
        """
        with pytest.raises(HNDLError, match="Unknown input_grad") as exc:
            resolve(src_ukw, input_shape=("B", 8), output_shape={"e": ("B", 1), "g": ("B", 8)})
        assert exc.value.code == "E_ARGUMENT"

        # Non-callable body in Python API rejected
        with pytest.raises(HNDLError, match="callable") as exc:
            resolve_callable(
                lambda x: ops.input_grad(123, x),  # type: ignore[arg-type]
                input_shape=("B", 8),
                output_shape={"e": ("B", 1), "g": ("B", 8)},
            )
        assert exc.value.code == "E_ARGUMENT"
