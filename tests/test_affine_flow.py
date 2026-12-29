"""Comprehensive CPU & CUDA tests for higher-order affine_flow(...) (flow_block@1)."""

from __future__ import annotations

import copy
import json
import textwrap

import pytest
import torch
import torch.autograd.forward_ad as fwAD

import hndl
from hndl import (
    HNDLError,
    ResolvedPlan,
    align_plans,
    invert_flow,
    ops,
    prepare_for_export,
    resolve,
    resolve_callable,
)
from hndl.inference import InferenceCache
from hndl.torch import (
    FlowBlockModule,
    build,
    invert_flow as torch_invert_flow,
    load_matched_state_dict,
    network,
    parameter_counts,
)

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])

FORBIDDEN_EXPORT_OPS = frozenset({
    "aten._grouped_mm.default",
    "aten.searchsorted.Tensor",
    "aten.searchsorted.Scalar",
    "aten.sort.default",
    "aten.sort.stable",
    "aten.index_put_.default",
    "aten.index_put.default",
    "aten.index_add.default",
    "aten.index_add_.default",
    "aten.nonzero.default",
    "aten.where.default",
    "aten.mv.default",
    "aten.vdot.default",
    "aten.im2col.default",
})


def _exec_standalone(plan: ResolvedPlan, class_name: str = "Model"):
    source = plan.to_python_source(class_name=class_name)
    assert "import hndl" not in source and "from hndl" not in source
    namespace: dict = {}
    exec(compile(source, "<standalone>", "exec"), namespace)
    return source, namespace[class_name]()


def _perturb_zero_inits(model: torch.nn.Module, seed: int = 123) -> None:
    """Give zero-initialized AdaLN-Zero / gate parameters non-zero values so all paths are active."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "modulation" in name or p.abs().max().item() == 0.0:
                p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32).to(device=p.device, dtype=p.dtype) * 0.15)


# ==============================================================================
# 1. Capture Parity (DSL vs Python API), Piped Input, Conditioner Output Forms
# ==============================================================================


class TestCaptureAndShapes:
    def test_dsl_and_python_capture_byte_identical_semantic_digest(self):
        src = """
        def cond(h, ctx):
            h = linear(h, 16, name="in_proj")
            h, g = adaln_zero(h, ctx, name="adaln")
            h = mul(h, g, name="gated")
            h = transformer_block(h, 2, causal=True, norm="rms_norm", rope=True, name="tf")
            return linear(h, 16, name="out_proj")

        z, log_det = affine_flow(cond, x, reverse=True, scale_clamp=4.0, const={"ctx": ctx}, name="flow0")
        """
        plan_dsl = resolve(
            src,
            input_shape={"x": ("B", 6, 8), "ctx": ("B", 12)},
            output_shape={"z": ("B", 6, 8), "log_det": ("B", 1)},
        )

        def build_py(x, ctx):
            def cond(h, ctx):
                h = ops.linear(h, 16, name="in_proj")
                h, g = ops.adaln_zero(h, ctx, name="adaln")
                h = ops.mul(h, g, name="gated")
                h = ops.transformer_block(h, 2, causal=True, norm="rms_norm", rope=True, name="tf")
                return ops.linear(h, 16, name="out_proj")

            z, log_det = ops.affine_flow(
                cond, x, reverse=True, scale_clamp=4.0, const={"ctx": ctx}, name="flow0"
            )
            return {"z": z, "log_det": log_det}

        plan_py = resolve_callable(
            build_py,
            input_shape={"x": ("B", 6, 8), "ctx": ("B", 12)},
            output_shape={"z": ("B", 6, 8), "log_det": ("B", 1)},
        )
        assert plan_dsl.schema_version == 2
        assert plan_dsl.nodes[0].op == "flow_block@1"
        assert plan_dsl.semantic_digest == plan_py.semantic_digest
        assert invert_flow is torch_invert_flow
        assert hndl.invert_flow is torch_invert_flow

    def test_piped_and_keyword_x_binding(self):
        src_piped = """
        def cond(h):
            h = transformer_block(h, 2, causal=True, name="tf")
            return linear(h, 16, name="head")

        z, log_det = affine_flow(cond, reverse=False, name="f0")
        """
        src_kw = """
        def cond(h):
            h = transformer_block(h, 2, causal=True, name="tf")
            return linear(h, 16, name="head")

        z, log_det = affine_flow(cond, x=x, reverse=False, name="f0")
        """
        p1 = resolve(src_piped, input_shape=("B", 5, 8), output_shape={"z": ("B", 5, 8), "log_det": ("B", 1)})
        p2 = resolve(src_kw, input_shape=("B", 5, 8), output_shape={"z": ("B", 5, 8), "log_det": ("B", 1)})
        assert p1.semantic_digest == p2.semantic_digest

    def test_two_output_tuple_and_dict_conditioners_match(self):
        src_tuple = """
        def cond(h):
            h = transformer_block(h, 2, causal=True, name="tf")
            mu = linear(h, 8, name="mu_head")
            ls = linear(h, 8, name="ls_head")
            return mu, ls

        z, log_det = affine_flow(cond, x, name="f0")
        """
        src_dict = """
        def cond(h):
            h = transformer_block(h, 2, causal=True, name="tf")
            mu = linear(h, 8, name="mu_head")
            ls = linear(h, 8, name="ls_head")
            return {"log_scale": ls, "mu": mu}

        z, log_det = affine_flow(cond, x, name="f0")
        """

        def py_raw_dict(x):
            def cond(h):
                h = ops.transformer_block(h, 2, causal=True, name="tf")
                mu = ops.linear(h, 8, name="mu_head")
                ls = ops.linear(h, 8, name="ls_head")
                return {"raw_log_scale": ls, "mu": mu}

            z, log_det = ops.affine_flow(cond, x, name="f0")
            return {"z": z, "log_det": log_det}

        p_tuple = resolve(src_tuple, input_shape=("B", 5, 8), output_shape={"z": ("B", 5, 8), "log_det": ("B", 1)})
        p_dict = resolve(src_dict, input_shape=("B", 5, 8), output_shape={"z": ("B", 5, 8), "log_det": ("B", 1)})
        p_py = resolve_callable(py_raw_dict, input_shape=("B", 5, 8), output_shape={"z": ("B", 5, 8), "log_det": ("B", 1)})
        assert p_tuple.semantic_digest == p_dict.semantic_digest == p_py.semantic_digest
        assert tuple(p_tuple.nodes[0].body.outputs) == ("mu", "log_scale")

    def test_bidirectional_shape_inference_and_fixed_batch(self):
        # Intermediate width D=6 inferred backwards from single-output conditioner width 12 = 2*D!
        src = """
        def cond(h):
            h = rms_norm(h, name="norm")
            h = attention(h, 2, causal=True, name="attn")
            return linear(h, 12, name="head")

        h = linear(x, name="stem")
        z, log_det = affine_flow(cond, h, name="f0")
        out = linear(z, 4, name="tail")
        """
        plan = resolve(src, input_shape=(4, 5, 10), output_shape={"out": (4, 5, 4), "log_det": (4, 1)})
        assert plan.nodes[0].output_shapes["out"] == (4, 5, 6)
        assert plan.nodes[1].input_shapes["x"] == (4, 5, 6)
        assert plan.nodes[1].output_shapes["z"] == (4, 5, 6)
        assert plan.nodes[1].output_shapes["log_det"] == (4, 1)
        assert plan.nodes[1].body.input_shape == (4, 5, 6)
        assert plan.nodes[1].body.output_shape == (4, 5, 12)


# ==============================================================================
# 2. Exact Math: Jacobian Determinant, Scale Clamp, Identity Anchor, Invertibility
# ==============================================================================


class TestExactFlowMathematics:
    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("scale_clamp", [5.0, 2.5, None])
    @pytest.mark.parametrize("cond_mode", ["single", "two_output"])
    def test_exact_jacobian_slogdet_and_roundtrip_float64(self, reverse, scale_clamp, cond_mode):
        if cond_mode == "single":
            body_src = """
            def cond(h):
                h = pos_embed(h, 8, name="pe")
                h = transformer_block(h, 2, causal=True, norm="rms_norm", rope=True, name="tf")
                return linear(h, 16, name="head")
            """
        else:
            body_src = """
            def cond(h):
                h = pos_embed(h, 8, name="pe")
                h = transformer_block(h, 2, causal=True, norm="rms_norm", rope=True, name="tf")
                return linear(h, 8, name="mu_head"), linear(h, 8, name="ls_head")
            """
        src = (
            textwrap.dedent(body_src)
            + f"\nz, log_det = affine_flow(cond, x, reverse={reverse}, scale_clamp={scale_clamp!r}, name='flow')\n"
        )
        plan = resolve(src, input_shape=("B", 5, 8), output_shape={"z": ("B", 5, 8), "log_det": ("B", 1)})
        model = build(plan, device="cpu", initialization_seed=19).double().eval()
        block: FlowBlockModule = model["flow"]

        torch.manual_seed(7)
        x = torch.randn(2, 5, 8, dtype=torch.float64)
        with torch.no_grad():
            out = model(x=x)
            z, log_det = out["z"], out["log_det"]

            # Anchor position t=0 in scan order is strictly identity!
            anchor_idx = -1 if reverse else 0
            torch.testing.assert_close(z[:, anchor_idx], x[:, anchor_idx], atol=0.0, rtol=0.0)

            # KV-cached inverse and prefix-fallback inverse both reconstruct x to 1e-11 and agree with each other!
            x_cached = block.inverse(z, use_cache=True)
            x_prefix = block.inverse(z, use_cache=False)
            x_auto = block.inverse(z)
            torch.testing.assert_close(x_cached, x, atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(x_prefix, x, atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(x_cached, x_prefix, atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(x_auto, x_cached, atol=0.0, rtol=0.0)

        # Exact Jacobian log|det J| via torch.autograd.functional.jacobian on B=1
        x1 = x[:1]
        J = torch.autograd.functional.jacobian(
            lambda flat: model(x=flat.view(1, 5, 8))["z"].reshape(-1),
            x1.reshape(-1),
        )
        sign, exact_logabsdet = torch.linalg.slogdet(J)
        assert abs(sign.item()) == 1.0
        torch.testing.assert_close(
            log_det[0, 0],
            exact_logabsdet,
            atol=1e-11,
            rtol=1e-11,
        )

    def test_zero_init_identity_behavior(self):
        src = """
        def cond(h):
            h = transformer_block(h, 2, causal=True, name="tf")
            return linear(h, 16, init={"weight": 0, "bias": 0}, name="head")

        z, log_det = affine_flow(cond, x, reverse=True, name="f0")
        """
        model = network(
            src,
            input_shape=("B", 4, 8),
            output_shape={"z": ("B", 4, 8), "log_det": ("B", 1)},
            device="cpu",
            initialization_seed=3,
        ).eval()
        x = torch.randn(2, 4, 8)
        with torch.no_grad():
            out = model(x)
            torch.testing.assert_close(out["z"], x, atol=0.0, rtol=0.0)
            torch.testing.assert_close(out["log_det"], torch.zeros(2, 1), atol=0.0, rtol=0.0)

    def test_empty_batch_and_single_token_edge_cases(self):
        src = """
        def cond(h):
            h = transformer_block(h, 2, causal=True, name="tf")
            return linear(h, 16, name="head")

        z, log_det = affine_flow(cond, x, reverse=True, name="f0")
        """
        # B=0 on T=4
        plan4 = resolve(src, input_shape=("B", 4, 8), output_shape={"z": ("B", 4, 8), "log_det": ("B", 1)})
        block4 = build(plan4, device="cpu", initialization_seed=5)["f0"].eval()
        _, standalone4 = _exec_standalone(plan4)
        standalone4.load_state_dict(build(plan4, device="cpu", initialization_seed=5).state_dict())
        for mod in (block4, standalone4.nodes["n_f0"]):
            x0 = torch.empty((0, 4, 8), requires_grad=True)
            z0, ld0 = mod(x0)
            assert z0.shape == (0, 4, 8) and ld0.shape == (0, 1)
            (z0.sum() + ld0.sum()).backward()
            assert x0.grad is not None and x0.grad.shape == (0, 4, 8)
            x0_inv = mod.inverse(z0.detach())
            assert x0_inv.shape == (0, 4, 8)

        # T=1: strictly identity, log_det == 0
        plan1 = resolve(src, input_shape=("B", 1, 8), output_shape={"z": ("B", 1, 8), "log_det": ("B", 1)})
        model1 = build(plan1, device="cpu", initialization_seed=5).eval()
        x1 = torch.randn(2, 1, 8)
        with torch.no_grad():
            out1 = model1(x=x1)
            torch.testing.assert_close(out1["z"], x1, atol=0.0, rtol=0.0)
            torch.testing.assert_close(out1["log_det"], torch.zeros(2, 1), atol=0.0, rtol=0.0)
            torch.testing.assert_close(invert_flow(model1, out1["z"]), x1, atol=0.0, rtol=0.0)


# ==============================================================================
# 3. Diverse Causal Conditioners (Attention, Mamba-2/3, GDN, SDPA, Per-Token Const, Non-Streamable)
# ==============================================================================


class TestConditionerBackendsAndCaching:
    @pytest.mark.parametrize(
        "cond_src",
        [
            """
            def cond(h):
                h = mamba2(h, d_state=8, d_conv=4, expand=2, heads=2, head_dim=8, chunk_size=4, name="m2")
                return linear(h, 16, name="head")
            """,
            """
            def cond(h):
                h = mamba3(h, d_state=8, heads=2, head_dim=8, chunk_size=4, name="m3")
                return linear(h, 16, name="head")
            """,
            """
            def cond(h):
                h = gated_delta_attention(h, 2, head_dim=4, conv_size=4, chunk_size=4, name="gdn")
                return linear(h, 16, name="head")
            """,
            """
            def cond(h):
                q = linear(h, 8, name="q")
                k = linear(h, 8, name="k")
                v = linear(h, 8, name="v")
                h = sdpa(q, k, v, 2, causal=True, name="attn")
                return linear(h, 16, name="head")
            """,
        ],
        ids=["mamba2", "mamba3", "gated_delta_attention", "sdpa"],
    )
    def test_kv_cached_vs_prefix_parity_across_causal_mixers(self, cond_src):
        src = textwrap.dedent(cond_src) + "\nz, log_det = affine_flow(cond, x, reverse=False, name='flow')\n"
        plan = resolve(src, input_shape=("B", 6, 8), output_shape={"z": ("B", 6, 8), "log_det": ("B", 1)})
        model = build(plan, device="cpu", initialization_seed=11).eval()
        block = model["flow"]
        x = torch.randn(2, 6, 8)
        with torch.no_grad():
            z, _ = block(x)
            x_cached = block.inverse(z, use_cache=True)
            x_prefix = block.inverse(z, use_cache=False)
            torch.testing.assert_close(x_cached, x, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(x_prefix, x, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(x_cached, x_prefix, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("reverse", [False, True])
    def test_per_token_and_global_const_kv_cached_and_prefix_parity(self, reverse):
        src = """
        def cond(h, g_ctx, tok_ctx):
            h, g1 = adaln_zero(h, g_ctx, name="adaln_g")
            h = mul(h, g1, name="m1")
            h, g2 = adaln_zero(h, tok_ctx, name="adaln_t")
            h = add(h, mul(h, g2), name="m2")
            h = transformer_block(h, 2, causal=True, rope=True, name="tf")
            return linear(h, 16, name="head")

        z, log_det = affine_flow(cond, x, const={"g_ctx": g_ctx, "tok_ctx": tok_ctx}, reverse=%s, name="flow")
        """ % reverse
        plan = resolve(
            src,
            input_shape={"x": ("B", 6, 8), "g_ctx": ("B", 12), "tok_ctx": ("B", 6, 10)},
            output_shape={"z": ("B", 6, 8), "log_det": ("B", 1)},
        )
        model = build(plan, device="cpu", initialization_seed=23).double().eval()
        _perturb_zero_inits(model)
        block = model["flow"]
        x = torch.randn(2, 6, 8, dtype=torch.float64)
        g_ctx = torch.randn(2, 12, dtype=torch.float64)
        tok_ctx = torch.randn(2, 6, 10, dtype=torch.float64)
        with torch.no_grad():
            z = model(x=x, g_ctx=g_ctx, tok_ctx=tok_ctx)["z"]
            x_cached = block.inverse(z, const={"g_ctx": g_ctx, "tok_ctx": tok_ctx}, use_cache=True)
            x_prefix = block.inverse(z, g_ctx=g_ctx, tok_ctx=tok_ctx, use_cache=False)
            x_pos = block.inverse(z, g_ctx, tok_ctx, use_cache=True)
            torch.testing.assert_close(x_cached, x, atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(x_prefix, x, atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(x_cached, x_prefix, atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(x_pos, x_cached, atol=0.0, rtol=0.0)

    def test_non_streamable_conditioners_fall_back_cleanly(self):
        # 1. Cross-attention to an external context of different sequence length S=3 != T=5
        src_xattn = """
        def cond(h, ctx):
            h = transformer_block(h, 2, causal=True, name="tf")
            h = add(h, cross_attention(rms_norm(h), ctx, 2, name="xattn"), name="xres")
            return linear(h, 16, name="head")

        z, log_det = affine_flow(cond, x, const={"ctx": ctx}, reverse=False, name="flow")
        """
        plan_x = resolve(
            src_xattn,
            input_shape={"x": ("B", 5, 8), "ctx": ("B", 3, 8)},
            output_shape={"z": ("B", 5, 8), "log_det": ("B", 1)},
        )
        m_x = build(plan_x, device="cpu", initialization_seed=31).double().eval()
        x = torch.randn(2, 5, 8, dtype=torch.float64)
        ctx = torch.randn(2, 3, 8, dtype=torch.float64)
        with torch.no_grad():
            z = m_x(x=x, ctx=ctx)["z"]
            # Auto falls back to exact prefix evaluation seamlessly
            x_rec = invert_flow(m_x, z, ctx=ctx)
            torch.testing.assert_close(x_rec, x, atol=1e-11, rtol=1e-11)
            # Forcing use_cache=True cleanly reports E_UNSUPPORTED
            with pytest.raises(HNDLError, match="not causally streamable"):
                m_x["flow"].inverse(z, ctx=ctx, use_cache=True)

        # 2. Purely stateless shallow MLP conditioner (STARFlow shallow MLP block)
        src_mlp = """
        def shallow_mlp(h):
            h = rms_norm(h, name="norm")
            h = silu(linear(h, 24, name="fc1"))
            return linear(h, 16, name="fc2")

        z, log_det = affine_flow(shallow_mlp, x, reverse=True, name="flow")
        """
        plan_m = resolve(src_mlp, input_shape=("B", 5, 8), output_shape={"z": ("B", 5, 8), "log_det": ("B", 1)})
        m_m = build(plan_m, device="cpu", initialization_seed=33).double().eval()
        with torch.no_grad():
            z_m = m_m(x=x)["z"]
            torch.testing.assert_close(invert_flow(m_m, z_m), x, atol=1e-11, rtol=1e-11)

        # 3. Broadcast [B, 1, D] rank-3 const port (K=1 != T=6) falls back cleanly to exact prefix eval
        src_bcast = """
        def cond(h, c):
            h = broadcast_add(h, c, name="badd")
            h = transformer_block(h, 2, causal=True, name="tf")
            return linear(h, 16, name="head")

        z, log_det = affine_flow(cond, x, const={"c": c}, reverse=True, name="flow")
        """
        plan_b = resolve(
            src_bcast,
            input_shape={"x": ("B", 6, 8), "c": ("B", 1, 8)},
            output_shape={"z": ("B", 6, 8), "log_det": ("B", 1)},
        )
        m_b = build(plan_b, device="cpu", initialization_seed=35).double().eval()
        xb = torch.randn(2, 6, 8, dtype=torch.float64)
        cb = torch.randn(2, 1, 8, dtype=torch.float64)
        with torch.no_grad():
            zb = m_b(x=xb, c=cb)["z"]
            torch.testing.assert_close(invert_flow(m_b, zb, c=cb), xb, atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(m_b["flow"].inverse(zb, c=cb, use_cache=False), xb, atol=1e-11, rtol=1e-11)
            with pytest.raises(HNDLError, match="not causally streamable"):
                m_b["flow"].inverse(zb, c=cb, use_cache=True)

        # 4. Class-ID [B, 1]:int64 const port (K=1 != T=6) via embedding + broadcast_add falls back cleanly
        src_cls = """
        def cond(h, tok):
            e = embedding(tok, 16, 8, name="cls_emb")
            h = broadcast_add(h, e, name="badd")
            h = transformer_block(h, 2, causal=True, name="tf")
            return linear(h, 16, name="head")

        z, log_det = affine_flow(cond, x, const={"tok": tok}, reverse=False, name="flow")
        """
        plan_c = resolve(
            src_cls,
            input_shape={"x": ("B", 6, 8), "tok": ("B", 1)},
            input_dtype={"tok": "int64"},
            output_shape={"z": ("B", 6, 8), "log_det": ("B", 1)},
        )
        m_c = build(plan_c, device="cpu", initialization_seed=37).double().eval()
        tok = torch.tensor([[3], [7]], dtype=torch.int64)
        with torch.no_grad():
            zc = m_c(x=xb, tok=tok)["z"]
            torch.testing.assert_close(invert_flow(m_c, zc, tok=tok), xb, atol=1e-11, rtol=1e-11)
            with pytest.raises(HNDLError, match="not causally streamable"):
                m_c["flow"].inverse(zc, tok=tok, use_cache=True)


# ==============================================================================
# 4. Multi-Block invert_flow() Chains & Conditioned Stems
# ==============================================================================


class TestMultiBlockInvertFlow:
    def test_four_block_alternating_conditioned_chain_with_stem_and_transforms(self):
        src = """
        def cond_block(h, c):
            h = linear(h, 16, name="in_proj")
            h, g = adaln_zero(h, c, name="adaln")
            h = add(h, mul(h, g), name="mod")
            h = transformer_block(h, 2, causal=True, rope=True, name="tf")
            return linear(h, 16, name="out_proj")

        c = silu(linear(cond, 16, name="cond_proj"))
        bias = linear(c, 8, name="bias_proj")
        bias3 = unsqueeze(bias, 1, name="bias_3d")
        z1, ld1 = affine_flow(cond_block, x, const={"c": c}, reverse=False, name="f0")
        z1 = identity(z1, name="id_pass")
        z2, ld2 = affine_flow(cond_block, z1, const={"c": c}, reverse=True, name="f1")
        z2 = scale(z2, 0.5, name="half_scale")
        z3, ld3 = affine_flow(cond_block, z2, const={"c": c}, reverse=False, name="f2")
        z3 = flip(z3, dim=1, name="rev_seq")
        z, ld4 = affine_flow(cond_block, z3, const={"c": c}, reverse=True, name="f3")
        log_det = add(add(ld1, ld2), add(ld3, ld4))
        """
        # Drop unused bias3 so graph has no dead nodes, and test add_const cleanly in a separate check
        src = src.replace('bias = linear(c, 8, name="bias_proj")\n        bias3 = unsqueeze(bias, 1, name="bias_3d")\n        ', "")
        plan = resolve(
            src,
            input_shape={"x": ("B", 6, 8), "cond": ("B", 10)},
            output_shape={"z": ("B", 6, 8), "log_det": ("B", 1)},
        )
        model = build(plan, device="cpu", initialization_seed=41).double().eval()
        _perturb_zero_inits(model)

        x = torch.randn(2, 6, 8, dtype=torch.float64)
        cond = torch.randn(2, 10, dtype=torch.float64)
        with torch.no_grad():
            out = model(x=x, cond=cond)
            x_cached = invert_flow(model, out["z"], cond=cond, use_cache=True)
            x_prefix = invert_flow(model, out["z"], cond=cond, use_cache=False)
            torch.testing.assert_close(x_cached, x, atol=1e-10, rtol=1e-10)
            torch.testing.assert_close(x_prefix, x, atol=1e-10, rtol=1e-10)

            # Standalone generated Model.inverse() matches bit-for-bit!
            _, gen = _exec_standalone(plan)
            gen64 = gen.double().eval()
            gen64.load_state_dict(model.state_dict())
            g_out = gen64(x, cond)
            torch.testing.assert_close(g_out["z"], out["z"], atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(g_out["log_det"], out["log_det"], atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(gen64.inverse(g_out["z"], cond), x, atol=1e-10, rtol=1e-10)

            # invert_flow also unwraps PreparedNetwork cleanly
            prepared = model.float().prepare()
            out_f32 = prepared(x=x.float(), cond=cond.float())
            x_prep = invert_flow(prepared, out_f32["z"], cond=cond.float())
            torch.testing.assert_close(x_prep, x.float(), atol=1e-4, rtol=1e-4)

    def test_invert_flow_errors_on_non_invertible_or_missing_conditioning(self):
        # Non-invertible ReLU on latent path
        src_bad = """
        def cond(h):
            return linear(transformer_block(h, 2, causal=True), 16)

        z1, ld1 = affine_flow(cond, x, name="f0")
        z = relu(z1, name="non_inv")
        log_det = ld1
        """
        m_bad = build(
            resolve(src_bad, input_shape=("B", 4, 8), output_shape={"z": ("B", 4, 8), "log_det": ("B", 1)}),
            device="cpu",
        ).eval()
        with pytest.raises(HNDLError, match="cannot invert node 'non_inv'"):
            invert_flow(m_bad, torch.randn(2, 4, 8))

        # x-dependent const port
        src_dep = """
        def cond(h, c):
            h, g = adaln_zero(h, c)
            return linear(mul(h, g), 16)

        c = mean(x, 1, name="x_mean")
        z, log_det = affine_flow(cond, x, const={"c": c}, name="f0")
        """
        m_dep = build(
            resolve(src_dep, input_shape=("B", 4, 8), output_shape={"z": ("B", 4, 8), "log_det": ("B", 1)}),
            device="cpu",
        ).eval()
        with pytest.raises(HNDLError, match="const port 'c' depends on 'x'"):
            invert_flow(m_dep, torch.randn(2, 4, 8))

        # Missing conditioning input
        src_cond = """
        def cond(h, c):
            h, g = adaln_zero(h, c)
            return linear(mul(h, g), 16)

        z, log_det = affine_flow(cond, x, const={"c": c}, name="f0")
        """
        m_cond = build(
            resolve(
                src_cond,
                input_shape={"x": ("B", 4, 8), "c": ("B", 8)},
                output_shape={"z": ("B", 4, 8), "log_det": ("B", 1)},
            ),
            device="cpu",
        ).eval()
        with pytest.raises(HNDLError, match="missing c"):
            invert_flow(m_cond, torch.randn(2, 4, 8))

    def test_flow_block_inside_conditioning_stem_invert_and_standalone_codegen(self):
        src = """
        def cond_c(h):
            h = transformer_block(h, 2, causal=True, name="tf_c")
            return linear(h, 16, name="head_c")

        def cond_x(h, c_lat):
            h = add(h, c_lat, name="fuse")
            h = transformer_block(h, 2, causal=True, name="tf_x")
            return linear(h, 16, name="head_x")

        c_lat, ld_c = affine_flow(cond_c, cond, reverse=False, name="fc")
        z, ld_x = affine_flow(cond_x, x, const={"c_lat": c_lat}, reverse=True, name="fx")
        log_det = add(ld_c, ld_x, name="total_ld")
        """
        plan = resolve(
            src,
            input_shape={"x": ("B", 6, 8), "cond": ("B", 6, 8)},
            output_shape={"z": ("B", 6, 8), "log_det": ("B", 1)},
        )
        model = build(plan, device="cpu", initialization_seed=47).double().eval()
        x = torch.randn(2, 6, 8, dtype=torch.float64)
        cond = torch.randn(2, 6, 8, dtype=torch.float64)
        with torch.no_grad():
            out = model(x=x, cond=cond)
            x_cached = invert_flow(model, out["z"], cond=cond, use_cache=True)
            x_prefix = invert_flow(model, out["z"], cond=cond, use_cache=False)
            torch.testing.assert_close(x_cached, x, atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(x_prefix, x, atol=1e-11, rtol=1e-11)

            _, gen = _exec_standalone(plan)
            gen64 = gen.double().eval()
            gen64.load_state_dict(model.state_dict())
            g_out = gen64(x, cond)
            torch.testing.assert_close(g_out["z"], out["z"], atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(g_out["log_det"], out["log_det"], atol=1e-11, rtol=1e-11)
            torch.testing.assert_close(gen64.inverse(g_out["z"], cond), x, atol=1e-11, rtol=1e-11)


# ==============================================================================
# 5. Autodiff (float64 gradcheck, fwAD), torch.compile, CUDA fp16/bf16
# ==============================================================================


class TestAutodiffCompileAndMixedPrecision:
    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("scale_clamp", [5.0, None])
    def test_float64_gradcheck_forward_and_inverse(self, reverse, scale_clamp):
        src = f"""
        def cond(h, c):
            h, g = adaln_zero(h, c, name="adaln")
            h = add(h, mul(h, g), name="mod")
            h = transformer_block(h, 2, causal=True, norm="rms_norm", name="tf")
            return linear(h, 4, name="mu_head"), linear(h, 4, name="ls_head")

        z, log_det = affine_flow(cond, x, const={{"c": c}}, reverse={reverse}, scale_clamp={scale_clamp!r}, name="flow")
        """
        model = network(
            src,
            input_shape={"x": ("B", 3, 4), "c": ("B", 6)},
            output_shape={"z": ("B", 3, 4), "log_det": ("B", 1)},
            device="cpu",
            initialization_seed=13,
        ).double().eval()
        _perturb_zero_inits(model)

        torch.manual_seed(9)
        x = torch.randn(1, 3, 4, dtype=torch.float64, requires_grad=True)
        c = torch.randn(1, 6, dtype=torch.float64, requires_grad=True)

        def fwd_fn(x_in, c_in):
            out = model(x=x_in, c=c_in)
            return out["z"], out["log_det"]

        assert torch.autograd.gradcheck(fwd_fn, (x, c), eps=1e-6, atol=1e-4, rtol=1e-3)

        # Differentiable .inverse() gradcheck too!
        block = model["flow"]
        z = torch.randn(1, 3, 4, dtype=torch.float64, requires_grad=True)
        c2 = torch.randn(1, 6, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda z_in, c_in: block.inverse(z_in, c=c_in, use_cache=False),
            (z, c2),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )

    def test_exact_fwad_jvp_parity(self):
        src = """
        def cond(h):
            h = transformer_block(h, 2, causal=True, norm="rms_norm", rope=True, name="tf")
            return linear(h, 16, name="head")

        z, log_det = affine_flow(cond, x, reverse=True, scale_clamp=5.0, name="flow")
        """
        model = network(
            src,
            input_shape=("B", 4, 8),
            output_shape={"z": ("B", 4, 8), "log_det": ("B", 1)},
            device="cpu",
            initialization_seed=29,
        ).double().eval()
        x = torch.randn(2, 4, 8, dtype=torch.float64)
        v = torch.randn_like(x)

        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH), fwAD.dual_level():
            dual_x = fwAD.make_dual(x, v)
            out = model(dual_x)
            _, dz_fw = fwAD.unpack_dual(out["z"])
            _, dld_fw = fwAD.unpack_dual(out["log_det"])

        # Compare against finite-difference JVP
        eps = 1e-6
        with torch.no_grad():
            p = model(x + eps * v)
            m = model(x - eps * v)
            dz_fd = (p["z"] - m["z"]) / (2 * eps)
            dld_fd = (p["log_det"] - m["log_det"]) / (2 * eps)

        torch.testing.assert_close(dz_fw, dz_fd, atol=1e-7, rtol=1e-7)
        torch.testing.assert_close(dld_fw, dld_fd, atol=1e-7, rtol=1e-7)

    @pytest.mark.parametrize("device", DEVICES)
    def test_torch_compile_fullgraph_true(self, device):
        src = """
        def cond(h):
            h = transformer_block(h, 2, causal=True, norm="rms_norm", rope=True, name="tf")
            return linear(h, 16, name="head")

        z1, ld1 = affine_flow(cond, x, reverse=False, name="f0")
        z, ld2 = affine_flow(cond, z1, reverse=True, name="f1")
        log_det = add(ld1, ld2)
        """
        model = network(
            src,
            input_shape=("B", 6, 8),
            output_shape={"z": ("B", 6, 8), "log_det": ("B", 1)},
            device=device,
            initialization_seed=7,
        ).eval()
        x = torch.randn(2, 6, 8, device=device)
        with torch.no_grad():
            ref = model(x)
        compiled = torch.compile(model, fullgraph=True)
        with torch.no_grad():
            got = compiled(x)
        tol = {"atol": 1e-4, "rtol": 1e-4} if device == "cuda:0" else {"atol": 1e-5, "rtol": 1e-5}
        torch.testing.assert_close(got["z"], ref["z"], **tol)
        torch.testing.assert_close(got["log_det"], ref["log_det"], **tol)

    @pytest.mark.cuda
    @pytest.mark.parametrize("dtype_str", ["float16", "bfloat16"])
    def test_cuda_fp16_bf16_stability_and_scale_clamp(self, dtype_str):
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        src = """
        def cond(h, c):
            h = linear(h, 16, name="in_proj")
            h, g = adaln_zero(h, c, name="adaln")
            h = add(h, mul(h, g), name="mod")
            h = transformer_block(h, 2, causal=True, rope=True, name="tf")
            return linear(h, 16, name="out_proj")

        z1, ld1 = affine_flow(cond, x, const={"c": c}, reverse=False, scale_clamp=5.0, name="f0")
        z, ld2 = affine_flow(cond, z1, const={"c": c}, reverse=True, scale_clamp=5.0, name="f1")
        log_det = add(ld1, ld2)
        """
        model = network(
            src,
            input_shape={"x": ("B", 8, 8), "c": ("B", 12)},
            output_shape={"z": ("B", 8, 8), "log_det": ("B", 1)},
            dtype=dtype_str,
            device="cuda:0",
            initialization_seed=17,
        )
        _perturb_zero_inits(model)
        # Push out_proj bias to extreme value (+/- 50) to prove scale_clamp prevents exp overflow in fp16!
        with torch.no_grad():
            model["f0"].conditioner["out_proj"].bias[8:].fill_(50.0)
            model["f1"].conditioner["out_proj"].bias[8:].fill_(-50.0)

        torch_dtype = getattr(torch, dtype_str)
        x = torch.randn(2, 8, 8, device="cuda:0", dtype=torch_dtype, requires_grad=True)
        c = torch.randn(2, 12, device="cuda:0", dtype=torch_dtype, requires_grad=True)
        out = model(x=x, c=c)
        assert out["z"].dtype == torch_dtype and out["log_det"].dtype == torch_dtype
        assert out["z"].isfinite().all() and out["log_det"].isfinite().all()
        (out["z"].float().square().mean() - out["log_det"].float().mean()).backward()
        assert x.grad is not None and x.grad.isfinite().all()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())

        # Now with realistic TarFlow-scale output head, verify fp16/bf16 CUDA round-trip inversion!
        model2 = network(
            src,
            input_shape={"x": ("B", 8, 8), "c": ("B", 12)},
            output_shape={"z": ("B", 8, 8), "log_det": ("B", 1)},
            dtype=dtype_str,
            device="cuda:0",
            initialization_seed=19,
        ).eval()
        with torch.no_grad():
            for blk_name in ("f0", "f1"):
                model2[blk_name].conditioner["out_proj"].weight.mul_(0.1)
                model2[blk_name].conditioner["out_proj"].bias.mul_(0.1)
        x2 = torch.randn(2, 8, 8, device="cuda:0", dtype=torch_dtype)
        c2 = torch.randn(2, 12, device="cuda:0", dtype=torch_dtype)
        with torch.no_grad():
            z2 = model2(x=x2, c=c2)["z"]
            x2_rec = invert_flow(model2, z2, c=c2, use_cache=True)
            tol = {"atol": 2e-2, "rtol": 2e-2} if dtype_str == "bfloat16" else {"atol": 5e-3, "rtol": 5e-3}
            torch.testing.assert_close(x2_rec, x2, **tol)


# ==============================================================================
# 6. Full HNDL Ecosystem Integration
# ==============================================================================


class TestEcosystemIntegration:
    def test_json_roundtrip_digests_mermaid_describe_diff(self):
        src_fwd = """
        def cond(h):
            h = transformer_block(h, 2, causal=True, name="tf")
            return linear(h, 16, name="head")

        z, log_det = affine_flow(cond, x, reverse=False, scale_clamp=5.0, name="f0")
        """
        src_rev = src_fwd.replace("reverse=False", "reverse=True")
        src_noclamp = src_fwd.replace("scale_clamp=5.0", "scale_clamp=None")

        p_fwd = resolve(src_fwd, input_shape=("B", 5, 8), output_shape={"z": ("B", 5, 8), "log_det": ("B", 1)})
        p_rev = resolve(src_rev, input_shape=("B", 5, 8), output_shape={"z": ("B", 5, 8), "log_det": ("B", 1)})
        p_nc = resolve(src_noclamp, input_shape=("B", 5, 8), output_shape={"z": ("B", 5, 8), "log_det": ("B", 1)})

        assert p_fwd.semantic_digest != p_rev.semantic_digest
        assert p_fwd.semantic_digest != p_nc.semantic_digest

        raw_json = p_fwd.to_json()
        parsed = json.loads(raw_json)
        assert parsed["schema_version"] == 2
        restored = ResolvedPlan.from_json(raw_json)
        assert restored.to_json() == raw_json
        assert restored.semantic_digest == p_fwd.semantic_digest

        assert "flow_block" in p_fwd.describe()
        assert "flow_block(reverse=False)" in repr(p_fwd)
        assert "flow_block(reverse=True)" in p_rev.to_mermaid()
        diff = p_fwd.diff(p_rev)
        assert not diff.same_digest
        assert "f0" in diff.modified_nodes and "args" in diff.modified_nodes["f0"]

    def test_init_trainable_tie_and_depth_scaled_init(self):
        src = """
        def cond(h):
            h = transformer_block(h, 2, causal=True, name="tf")
            return linear(h, 16, name="head")

        z1, ld1 = affine_flow(
            cond, x, reverse=False,
            init={"conditioner.nodes.n_head.bias": 0.25},
            trainable={"conditioner.nodes.n_head.bias": False},
            name="f0",
        )
        z, ld2 = affine_flow(
            cond, z1, reverse=True,
            tie="f0",
            name="f1",
        )
        log_det = add(ld1, ld2)
        """
        plan = resolve(src, input_shape=("B", 4, 8), output_shape={"z": ("B", 4, 8), "log_det": ("B", 1)})
        model = build(plan, device="cpu", initialization_seed=5)
        b0, b1 = model["f0"], model["f1"]
        assert b0.conditioner["head"].weight is b1.conditioner["head"].weight
        assert b0.conditioner["head"].bias is b1.conditioner["head"].bias
        torch.testing.assert_close(b0.conditioner["head"].bias, torch.full((16,), 0.25))
        assert not b0.conditioner["head"].bias.requires_grad
        assert b0.conditioner["head"].weight.requires_grad

        # Parameter counts with unique=True count tied flow block once!
        counts = parameter_counts(plan, unique=True)
        assert sum(counts.values()) == sum(p.numel() for p in model.parameters())
        assert counts["f1"] == 0

        # Standalone codegen preserves ties, init, and trainability
        _, gen = _exec_standalone(plan)
        assert gen.nodes["n_f0"].conditioner.nodes["n_head"].weight is gen.nodes["n_f1"].conditioner.nodes["n_head"].weight
        torch.testing.assert_close(gen.nodes["n_f0"].conditioner.nodes["n_head"].bias, torch.full((16,), 0.25))
        assert not gen.nodes["n_f0"].conditioner.nodes["n_head"].bias.requires_grad

        # depth_scaled init scales conditioner residual projections without error
        src_untied = """
        def cond(h):
            h = transformer_block(h, 2, causal=True, name="tf")
            return linear(h, 16, name="head")

        z, log_det = affine_flow(cond, x, name="f0")
        """
        p_u = resolve(src_untied, input_shape=("B", 4, 8), output_shape={"z": ("B", 4, 8), "log_det": ("B", 1)})
        m_def = build(p_u, device="cpu", initialization_seed=9, init_policy="default")
        m_ds = build(p_u, device="cpu", initialization_seed=9, init_policy="depth_scaled")
        # TransformerBlock inside conditioner has 1 residual composite -> scaled by 1/sqrt(2)
        ratio = m_ds["f0"].conditioner["tf"].attn.o_proj.weight.norm() / m_def["f0"].conditioner["tf"].attn.o_proj.weight.norm()
        torch.testing.assert_close(ratio, torch.tensor(2.0 ** -0.5), atol=1e-5, rtol=1e-5)

    def test_profile_matching_and_streaming_guard(self):
        src = """
        def cond(h):
            h = transformer_block(h, 2, causal=True, rope=True, name="tf")
            return linear(h, 16, name="head")

        z1, ld1 = affine_flow(cond, x, reverse=False, name="f0")
        z, ld2 = affine_flow(cond, z1, reverse=True, name="f1")
        log_det = add(ld1, ld2)
        """
        plan = resolve(src, input_shape=("B", 6, 8), output_shape={"z": ("B", 6, 8), "log_det": ("B", 1)})
        model = build(plan, device="cpu", initialization_seed=7).eval()

        # profile()
        prof = plan.profile(batch_size=2)
        assert prof.total_parameters == sum(p.numel() for p in model.parameters())
        assert prof.active_parameters == prof.total_parameters
        assert prof.forward_flops > 0
        assert prof.kv_cache_bytes > 0

        # align_plans() + load_matched_state_dict()
        plan2 = copy.deepcopy(plan)
        alignment = align_plans(plan, plan2)
        assert alignment.semantic_identical and len(alignment.matches) == 2
        m2 = build(plan2, device="cpu", initialization_seed=99).eval()
        receipt = load_matched_state_dict(m2, model.state_dict(), source_plan=plan)
        assert len(receipt.matched) == len(list(model.named_parameters()))
        x = torch.randn(2, 6, 8)
        with torch.no_grad():
            torch.testing.assert_close(m2(x=x)["z"], model(x=x)["z"], atol=0.0, rtol=0.0)

        # streaming forward guard -> E_UNSUPPORTED
        cache = InferenceCache(max_seq_len=16)
        with pytest.raises(HNDLError, match="has no incremental forward sequence contract"):
            with torch.no_grad():
                model(x=x[:, :1], cache=cache)

    @pytest.mark.parametrize("device", DEVICES)
    def test_prepared_and_prepare_for_export_with_hygiene_and_standalone(self, device):
        src = """
        def cond(h, c):
            h = linear(h, 16, name="in_proj")
            h, g = adaln_zero(h, c, name="adaln")
            h = add(h, mul(h, g), name="mod")
            h = transformer_block(h, 2, causal=True, norm="rms_norm", rope=True, name="tf")
            return linear(h, 8, name="mu_head"), linear(h, 8, name="ls_head")

        z1, ld1 = affine_flow(cond, x, const={"c": c}, reverse=False, name="f0")
        z, ld2 = affine_flow(cond, z1, const={"c": c}, reverse=True, name="f1")
        log_det = add(ld1, ld2)
        """
        plan = resolve(
            src,
            input_shape={"x": ("B", 6, 8), "c": ("B", 10)},
            output_shape={"z": ("B", 6, 8), "log_det": ("B", 1)},
        )
        model = build(plan, device=device, initialization_seed=21).eval()
        _perturb_zero_inits(model)

        x = torch.randn(2, 6, 8, device=device)
        c = torch.randn(2, 10, device=device)
        tol = {"atol": 1e-4, "rtol": 1e-4} if device == "cuda:0" else {"atol": 1e-5, "rtol": 1e-5}

        with torch.no_grad():
            ref = model(x=x, c=c)

            # PreparedNetwork (generated on CPU, CUDA graph on CUDA!)
            prepared = model.prepare()
            prep_out = prepared(x=x, c=c)
            torch.testing.assert_close(prep_out["z"], ref["z"], **tol)
            torch.testing.assert_close(prep_out["log_det"], ref["log_det"], **tol)

            # prepare_for_export + dynamic-batch torch.export + hygiene check
            em = prepare_for_export(model, {"x": x, "c": c}, freeze_caches=True)
            em_out = em(x, c)
            torch.testing.assert_close(em_out["z"], ref["z"], **tol)
            torch.testing.assert_close(em_out["log_det"], ref["log_det"], **tol)
            torch.testing.assert_close(invert_flow(em, em_out["z"], c=c), x, **tol)

            batch_dim = torch.export.Dim("batch", min=1)
            ep = torch.export.export(
                em, (x, c), dynamic_shapes={"x": {0: batch_dim}, "c": {0: batch_dim}}, strict=False
            )
            ops_present = {str(n.target) for n in ep.graph.nodes if n.op == "call_function"}
            assert not (ops_present & FORBIDDEN_EXPORT_OPS), f"Forbidden ops: {ops_present & FORBIDDEN_EXPORT_OPS}"
            for bs in (1, 3):
                xb = torch.randn(bs, 6, 8, device=device)
                cb = torch.randn(bs, 10, device=device)
                ref_b = model(x=xb, c=cb)
                ep_b = ep.module()(xb, cb)
                torch.testing.assert_close(ep_b["z"], ref_b["z"], **tol)
                torch.testing.assert_close(ep_b["log_det"], ref_b["log_det"], **tol)

            # Standalone zero-HNDL-dependency codegen (forward + block.inverse + model.inverse)
            _, gen = _exec_standalone(plan)
            gen = gen.to(device=device).eval()
            gen.load_state_dict(model.state_dict())
            g_out = gen(x, c)
            torch.testing.assert_close(g_out["z"], ref["z"], **tol)
            torch.testing.assert_close(g_out["log_det"], ref["log_det"], **tol)
            g_x = gen.inverse(g_out["z"], c)
            torch.testing.assert_close(g_x, x, **tol)
            # Direct single-block inverse on standalone _FlowBlock
            z1_ref, _ = model["f0"](x, c)
            torch.testing.assert_close(gen.nodes["n_f0"].inverse(z1_ref, const={"c": c}), x, **tol)


# ==============================================================================
# 7. Validation & Error Codes
# ==============================================================================


class TestValidationErrors:
    def test_invalid_arguments_and_shapes_raise_hndl_errors(self):
        # Reserved name cannot be rebound
        with pytest.raises(HNDLError):
            resolve("affine_flow = linear(x, 8)", input_shape=("B", 4, 8), output_shape=("B", 4, 8))

        # Non-positive scale_clamp
        src_bad_clamp = """
        def cond(h):
            return linear(h, 16)
        z, ld = affine_flow(cond, x, scale_clamp=0.0)
        """
        with pytest.raises(HNDLError, match="scale_clamp"):
            resolve(src_bad_clamp, input_shape=("B", 4, 8), output_shape={"z": ("B", 4, 8), "ld": ("B", 1)})

        # Boolean scale_clamp
        src_bool_clamp = """
        def cond(h):
            return linear(h, 16)
        z, ld = affine_flow(cond, x, scale_clamp=True)
        """
        with pytest.raises(HNDLError, match="scale_clamp"):
            resolve(src_bool_clamp, input_shape=("B", 4, 8), output_shape={"z": ("B", 4, 8), "ld": ("B", 1)})

        # Non-bool reverse
        src_bad_rev = """
        def cond(h):
            return linear(h, 16)
        z, ld = affine_flow(cond, x, reverse=1)
        """
        with pytest.raises(HNDLError, match="reverse"):
            resolve(src_bad_rev, input_shape=("B", 4, 8), output_shape={"z": ("B", 4, 8), "ld": ("B", 1)})

        # Rank-2 x rejected (must be rank 3 [B, T, D])
        src_rank2 = """
        def cond(h):
            return linear(h, 16)
        z, ld = affine_flow(cond, x)
        """
        with pytest.raises(HNDLError):
            resolve(src_rank2, input_shape=("B", 8), output_shape={"z": ("B", 8), "ld": ("B", 1)})

        # Mismatched single-output width (not 2*D)
        src_odd = """
        def cond(h):
            return linear(h, 15)
        z, ld = affine_flow(cond, x)
        """
        with pytest.raises(HNDLError):
            resolve(src_odd, input_shape=("B", 4, 8), output_shape={"z": ("B", 4, 8), "ld": ("B", 1)})

        # Bad dict output keys
        src_bad_dict = """
        def cond(h):
            return {"a": linear(h, 8), "b": linear(h, 8)}
        z, ld = affine_flow(cond, x)
        """
        with pytest.raises(HNDLError, match="mu.*log_scale"):
            resolve(src_bad_dict, input_shape=("B", 4, 8), output_shape={"z": ("B", 4, 8), "ld": ("B", 1)})

        # Recursive macro rejected
        src_rec = """
        def cond(h):
            z, _ = affine_flow(cond, h)
            return linear(z, 16)
        z, ld = affine_flow(cond, x)
        """
        with pytest.raises(HNDLError, match="Recursion"):
            resolve(src_rec, input_shape=("B", 4, 8), output_shape={"z": ("B", 4, 8), "ld": ("B", 1)})
