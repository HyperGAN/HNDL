"""Comprehensive CPU & CUDA tests for higher-order jvp(...) (jvp_block@1)."""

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
from hndl.torch import JVPBlockModule, build, load_matched_state_dict, parameter_counts
from hndl.types import diff_plans

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
REPO_ROOT = Path(__file__).resolve().parent.parent


def _tol(device: str) -> dict[str, float]:
    return {"atol": 2e-4, "rtol": 2e-4} if device == "cuda:0" else {"atol": 1e-5, "rtol": 1e-5}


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
    def test_dsl_and_python_capture_parity_single_multi_and_const_forms(self):
        # 1. Single primal/tangent, no const (scalar vs 1-tuple vs keyword forms)
        dsl_single = """
        def f(z):
            h = silu(linear(z, 16, name="w1"))
            return linear(h, 6, bias=False, name="w2")

        y, dy = jvp(f, x, v, stop_tangent_grad=False, name="jvp0")
        """
        dsl_tuple1 = """
        def f(z):
            h = silu(linear(z, 16, name="w1"))
            return linear(h, 6, bias=False, name="w2")

        y, dy = jvp(f, (x,), (v,), name="jvp0")
        """
        dsl_kw = """
        def f(z):
            h = silu(linear(z, 16, name="w1"))
            return linear(h, 6, bias=False, name="w2")

        y, dy = jvp(f, primals=x, tangents=v, name="jvp0")
        """

        def py_single(x, v):
            def f(z):
                h = ops.silu(ops.linear(z, 16, name="w1"))
                return ops.linear(h, 6, bias=False, name="w2")

            y, dy = ops.jvp(f, x, v, name="jvp0")
            return {"y": y, "dy": dy}

        in_s = {"x": ("B", 8), "v": ("B", 8)}
        out_s = {"y": ("B", 6), "dy": ("B", 6)}
        p_dsl = resolve(dsl_single, input_shape=in_s, output_shape=out_s)
        p_t1 = resolve(dsl_tuple1, input_shape=in_s, output_shape=out_s)
        p_kw = resolve(dsl_kw, input_shape=in_s, output_shape=out_s)
        p_py = resolve_callable(py_single, input_shape=in_s, output_shape=out_s)
        assert p_dsl.schema_version == 2
        assert p_dsl.nodes[0].op == "jvp_block@1"
        assert p_dsl.nodes[0].args["num_primals"] == 1
        assert p_dsl.nodes[0].args["stop_tangent_grad"] is False
        assert p_dsl.semantic_digest == p_t1.semantic_digest == p_kw.semantic_digest == p_py.semantic_digest

        # 2. Single-tensor const (keyword and positional)
        dsl_c1 = """
        def f(z, ctx):
            return linear(silu(linear(concat(z, ctx, axis=1), 16, name="w1")), 6, name="w2")

        y, dy = jvp(f, x, v, const=c, stop_tangent_grad=True, name="jvp1")
        """
        dsl_c1_pos = """
        def f(z, ctx):
            return linear(silu(linear(concat(z, ctx, axis=1), 16, name="w1")), 6, name="w2")

        y, dy = jvp(f, x, v, c, stop_tangent_grad=True, name="jvp1")
        """

        def py_c1(x, v, c):
            def f(z, ctx):
                return ops.linear(ops.silu(ops.linear(ops.concat(z, ctx, axis=1), 16, name="w1")), 6, name="w2")

            y, dy = ops.jvp(f, x, v, const=c, stop_tangent_grad=True, name="jvp1")
            return {"y": y, "dy": dy}

        in_c1 = {"x": ("B", 8), "v": ("B", 8), "c": ("B", 4)}
        p_c1 = resolve(dsl_c1, input_shape=in_c1, output_shape=out_s)
        p_c1_pos = resolve(dsl_c1_pos, input_shape=in_c1, output_shape=out_s)
        p_py_c1 = resolve_callable(py_c1, input_shape=in_c1, output_shape=out_s)
        assert p_c1.semantic_digest == p_c1_pos.semantic_digest == p_py_c1.semantic_digest

        # 3. Multi-primal (z, t) with dict const (including const-first parameter ordering)
        dsl_multi = """
        def f(z_in, t_in, r, c):
            te = sinusoidal_embed(t_in, 8, name="ts")
            re = sinusoidal_embed(sub(t_in, r), 8, name="rs")
            cond = add(add(te, re), c)
            return linear(silu(add(z_in, linear(cond, 8, name="wc"))), 8, name="wo")

        y, dy = jvp(f, (z, t), (vz, vt), const={"r": r, "c": c}, stop_tangent_grad=True, name="jvp2")
        """
        dsl_const_first = """
        def f(r, z_in, c, t_in):
            te = sinusoidal_embed(t_in, 8, name="ts")
            re = sinusoidal_embed(sub(t_in, r), 8, name="rs")
            cond = add(add(te, re), c)
            return linear(silu(add(z_in, linear(cond, 8, name="wc"))), 8, name="wo")

        y, dy = jvp(f, (z, t), (vz, vt), const={"r": r, "c": c}, stop_tangent_grad=True, name="jvp2")
        """

        def py_multi(z, t, vz, vt, r, c):
            def f(r, z_in, c, t_in):
                te = ops.sinusoidal_embed(t_in, 8, name="ts")
                re = ops.sinusoidal_embed(ops.sub(t_in, r), 8, name="rs")
                cond = ops.add(ops.add(te, re), c)
                return ops.linear(ops.silu(ops.add(z_in, ops.linear(cond, 8, name="wc"))), 8, name="wo")

            y, dy = ops.jvp(f, (z, t), (vz, vt), const={"r": r, "c": c}, stop_tangent_grad=True, name="jvp2")
            return {"y": y, "dy": dy}

        in_m = {"z": ("B", 8), "t": ("B", 1), "vz": ("B", 8), "vt": ("B", 1), "r": ("B", 1), "c": ("B", 8)}
        out_m = {"y": ("B", 8), "dy": ("B", 8)}
        pm1 = resolve(dsl_multi, input_shape=in_m, output_shape=out_m)
        pm2 = resolve(dsl_const_first, input_shape=in_m, output_shape=out_m)
        pm3 = resolve_callable(py_multi, input_shape=in_m, output_shape=out_m)
        assert pm1.nodes[0].args["num_primals"] == 2
        assert pm1.semantic_digest == pm2.semantic_digest == pm3.semantic_digest

        # 4. Direct Capture.emit_jvp parity
        cap = Capture(input_shape=in_s, output_shape=out_s, dtype="float32")
        with cap:
            y_c, dy_c = cap.emit_jvp(
                lambda z: ops.linear(ops.silu(ops.linear(z, 16, name="w1")), 6, bias=False, name="w2"),
                cap.inputs["x"],
                cap.inputs["v"],
                name="jvp0",
            )
            g_cap = cap.finish({"y": y_c, "dy": dy_c})
        from hndl.resolver import resolve_graph

        p_cap = resolve_graph(g_cap)
        assert p_cap.semantic_digest == p_dsl.semantic_digest

    def test_max_arity_eight_primals_and_integer_const(self):
        def py_8(p0, p1, p2, p3, p4, p5, p6, p7, v0, v1, v2, v3, v4, v5, v6, v7, cls_id):
            def f(a0, a1, a2, a3, a4, a5, a6, a7, cls_id):
                emb = ops.mean(ops.embedding(cls_id, 16, 4, name="emb"), 1)
                s = ops.add(ops.add(ops.add(a0, a1), ops.add(a2, a3)), ops.add(ops.add(a4, a5), ops.add(a6, a7)))
                return ops.linear(ops.silu(ops.add(s, emb)), 4, name="out_fc")

            y, dy = ops.jvp(
                f,
                (p0, p1, p2, p3, p4, p5, p6, p7),
                (v0, v1, v2, v3, v4, v5, v6, v7),
                const={"cls_id": cls_id},
                name="j8",
            )
            return {"y": y, "dy": dy}

        in_shapes = {f"p{i}": ("B", 4) for i in range(8)}
        in_shapes.update({f"v{i}": ("B", 4) for i in range(8)})
        in_shapes["cls_id"] = ("B", 1)
        in_dtypes = {k: "float32" for k in in_shapes}
        in_dtypes["cls_id"] = "int64"
        plan = resolve_callable(
            py_8,
            input_shape=in_shapes,
            input_dtype=in_dtypes,
            output_shape={"y": ("B", 4), "dy": ("B", 4)},
        )
        assert plan.nodes[0].args["num_primals"] == 8
        model = build(plan, device="cpu", initialization_seed=3)
        feed = {f"p{i}": torch.randn(2, 4, requires_grad=True) for i in range(8)}
        feed.update({f"v{i}": torch.randn(2, 4, requires_grad=True) for i in range(8)})
        feed["cls_id"] = torch.randint(0, 16, (2, 1), dtype=torch.int64)
        out = model(**feed)
        assert out["y"].shape == (2, 4) and out["dy"].shape == (2, 4)
        (out["y"].pow(2).sum() + out["dy"].pow(2).sum()).backward()
        assert all(feed[f"p{i}"].grad is not None and feed[f"v{i}"].grad is not None for i in range(8))

    def test_schema1_invariance_json_roundtrip_and_renderers(self):
        flat = resolve("linear(16)\nsilu()\nlinear(4)", input_shape=("B", 8), output_shape=("B", 4))
        assert flat.schema_version == 1

        src = """
        def f(z, t, c):
            h = silu(linear(add(z, linear(t, 8, name="wt")), 16, name="w1"))
            return linear(add(h, linear(c, 16, name="wc")), 4, name="w2")

        y, dy = jvp(f, (z, t), (vz, vt), const={"c": c}, stop_tangent_grad=True, name="jb")
        """
        in_s = {"z": ("B", 8), "t": ("B", 1), "vz": ("B", 8), "vt": ("B", 1), "c": ("B", 4)}
        plan = resolve(src, input_shape=in_s, output_shape={"y": ("B", 4), "dy": ("B", 4)})
        assert plan.schema_version == 2

        raw = plan.to_json()
        restored = ResolvedPlan.from_json(raw)
        assert restored.schema_version == 2
        assert restored.semantic_digest == plan.semantic_digest
        assert restored.to_json() == raw

        # Corrupting schema_version to 1 fails cleanly with E_STATE_VERSION
        payload = json.loads(raw)
        payload["schema_version"] = 1
        with pytest.raises(HNDLError) as exc:
            ResolvedPlan.from_json(json.dumps(payload))
        assert exc.value.code == "E_STATE_VERSION"

        # Renderers & diff_plans
        table = repr(plan)
        desc = plan.describe()
        mermaid = plan.to_mermaid()
        assert "jvp_block(primals=2, stop_tangent_grad=True)" in table
        assert "jvp_block body (num_primals=2, stop_tangent_grad=True):" in desc
        assert "jvp_block(primals=2, stop_tangent_grad=True)" in mermaid

        src_diff = src.replace("stop_tangent_grad=True", "stop_tangent_grad=False")
        plan_diff = resolve(src_diff, input_shape=in_s, output_shape={"y": ("B", 4), "dy": ("B", 4)})
        d = diff_plans(plan, plan_diff)
        assert not d.same_digest
        assert d.param_delta == 0 and d.flop_delta == 0

    def test_bidirectional_shape_inference_ranks_2_to_5_and_batch_multiples(self):
        # 1. Backward shape inference: hidden width of linear before v AND linear after dout inferred!
        src_bidir = """
        def f(z):
            h = silu(linear(z, 12, name="w1"))
            return linear(h, name="w2")

        p = linear(x_raw, 8, name="in_p")
        t = linear(v_raw, name="in_v")
        y, dy = jvp(f, p, t, name="jb")
        out = linear(dy, 5, name="post")
        """
        # Wait: w2 needs output width -> inferred from post? post's in_features is unknown,
        # so give y an explicit output shape to infer w2 -> dy -> post's in_features!
        src_bidir = """
        def f(z):
            h = silu(linear(z, 12, name="w1"))
            return linear(h, name="w2")

        p = linear(x_raw, 8, name="in_p")
        t = linear(v_raw, name="in_v")
        y, dy = jvp(f, p, t, name="jb")
        """
        plan = resolve(
            src_bidir,
            input_shape={"x_raw": ("B", 4), "v_raw": ("B", 4)},
            output_shape={"y": ("B", 6), "dy": ("B", 6)},
        )
        # in_v inferred out_features=8 from p via jvp primal/tangent equality!
        in_v = next(n for n in plan.nodes if n.id == "in_v")
        assert in_v.output_shapes["out"] == ("B", 8)
        # w2 inside body inferred out_features=6 from outer y/dy!
        jb = next(n for n in plan.nodes if n.id == "jb")
        w2 = next(n for n in jb.body.nodes if n.id == "w2")
        assert w2.output_shapes["out"] == ("B", 6)

        # 2. Reverse direction: outer v gives shape to outer p and body input!
        src_rev = """
        def f(z):
            return linear(silu(z), 6, name="w1")

        p = linear(x_raw, name="in_p")
        t = linear(v_raw, 10, name="in_v")
        y, dy = jvp(f, p, t, name="jb")
        """
        plan_rev = resolve(
            src_rev,
            input_shape={"x_raw": ("B", 4), "v_raw": ("B", 4)},
            output_shape={"y": ("B", 6), "dy": ("B", 6)},
        )
        in_p = next(n for n in plan_rev.nodes if n.id == "in_p")
        assert in_p.output_shapes["out"] == ("B", 10)

        # 3. Ranks 2, 3, 4, 5
        rank_shapes = [
            ("B", 8),
            ("B", 4, 8),
            ("B", 4, 4, 4),
            ("B", 2, 2, 4, 4),
        ]
        for shape in rank_shapes:
            if len(shape) == 4:
                body = "def f(z):\n    return silu(conv(z, 4, kernel_size=3, padding=1))\ny, dy = jvp(f, x, v)\n"
            elif len(shape) == 5:
                body = "def f(z):\n    return silu(conv3d(z, 2, kernel_size=3, padding=1))\ny, dy = jvp(f, x, v)\n"
            else:
                body = f"def f(z):\n    return silu(linear(z, {shape[-1]}))\ny, dy = jvp(f, x, v)\n"
            p_r = resolve(body, input_shape={"x": shape, "v": shape}, output_shape={"y": shape, "dy": shape})
            m_r = build(p_r, device="cpu", initialization_seed=0)
            concrete = (2, *shape[1:])
            out_r = m_r(x=torch.randn(*concrete), v=torch.randn(*concrete))
            assert out_r["y"].shape == concrete and out_r["dy"].shape == concrete

        # 4. 2*B batch multiple
        src_2b = """
        def f(z):
            return linear(silu(linear(z, 8)), 4)

        x2 = concat(x, x, axis=0)
        v2 = concat(v, v, axis=0)
        y2, dy2 = jvp(f, x2, v2, name="jb2")
        y, _ = chunk(y2, 2, dim=0)
        dy, _ = chunk(dy2, 2, dim=0)
        """
        p_2b = resolve(src_2b, input_shape={"x": ("B", 6), "v": ("B", 6)}, output_shape={"y": ("B", 4), "dy": ("B", 4)})
        jb2 = next(n for n in p_2b.nodes if n.id == "jb2")
        assert jb2.input_shapes["x"] == ("2*B", 6)
        assert jb2.output_shapes["dout"] == ("2*B", 4)
        m_2b = build(p_2b, device="cpu", initialization_seed=0)
        o_2b = m_2b(x=torch.randn(3, 6), v=torch.randn(3, 6))
        assert o_2b["y"].shape == (3, 4) and o_2b["dy"].shape == (3, 4)


# ==============================================================================
# 2. Numerical Accuracy, Gradcheck, CUDA fp32/bf16 DiT/Attn, Modes & Nesting
# ==============================================================================


class TestExecutionAccuracyAndModes:
    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("stop_tg", [True, False])
    def test_finite_difference_jvp_and_float64_gradcheck(self, device, stop_tg):
        src = f"""
        def f(z, t, r, c):
            te = sinusoidal_embed(t, 8, name="ts")
            re = sinusoidal_embed(sub(t, r), 8, name="rs")
            cond = silu(linear(add(add(te, re), c), 8, name="cm"))
            h = rms_norm(z, name="rn")
            h = add(h, broadcast_mul(h, reshape(cond, 1, 8)))
            h = attention(h, 2, rope=True, qk_norm="rms_norm", name="attn")
            return linear(rms_norm(h, name="rn2"), 8, name="out_fc")

        y, dy = jvp(f, (z, t), (vz, vt), const={{"r": r, "c": c}}, stop_tangent_grad={stop_tg}, name="jb")
        """
        in_s = {"z": ("B", 4, 8), "t": ("B", 1), "vz": ("B", 4, 8), "vt": ("B", 1), "r": ("B", 1), "c": ("B", 8)}
        out_s = {"y": ("B", 4, 8), "dy": ("B", 4, 8)}
        plan = resolve(src, input_shape=in_s, output_shape=out_s)
        model = build(plan, device=device, initialization_seed=17).double().eval()

        torch.manual_seed(101)
        z = torch.randn(2, 4, 8, device=device, dtype=torch.float64, requires_grad=True)
        t = torch.rand(2, 1, device=device, dtype=torch.float64, requires_grad=True)
        vz = torch.randn(2, 4, 8, device=device, dtype=torch.float64, requires_grad=True)
        vt = torch.randn(2, 1, device=device, dtype=torch.float64, requires_grad=True)
        r = torch.rand(2, 1, device=device, dtype=torch.float64, requires_grad=True)
        c = torch.randn(2, 8, device=device, dtype=torch.float64, requires_grad=True)

        # 1. Central finite-difference JVP accuracy check
        eps = 1e-6
        with torch.no_grad():
            res = model(z=z, t=t, vz=vz, vt=vt, r=r, c=c)
            res_p = model(z=z + eps * vz, t=t + eps * vt, vz=vz, vt=vt, r=r, c=c)
            res_m = model(z=z - eps * vz, t=t - eps * vt, vz=vz, vt=vt, r=r, c=c)
            fd_jvp = (res_p["y"] - res_m["y"]) / (2.0 * eps)
        torch.testing.assert_close(res["dy"], fd_jvp, atol=1e-6, rtol=1e-6)

        # 2. Exact float64 gradcheck over inputs
        if stop_tg:
            out = model(z=z, t=t, vz=vz, vt=vt, r=r, c=c)
            assert out["y"].requires_grad and not out["dy"].requires_grad
            loss = (out["y"] - out["dy"]).pow(2).sum()
            loss.backward()
            assert vz.grad is None and vt.grad is None
            assert z.grad is not None and t.grad is not None and r.grad is not None and c.grad is not None

            def fn_primal(pz, pt, pr, pc):
                return model(z=pz, t=pt, vz=vz.detach(), vt=vt.detach(), r=pr, c=pc)["y"]

            assert torch.autograd.gradcheck(
                fn_primal,
                (z.detach().clone().requires_grad_(True), t.detach().clone().requires_grad_(True),
                 r.detach().clone().requires_grad_(True), c.detach().clone().requires_grad_(True)),
                eps=1e-6,
                atol=1e-4,
                rtol=1e-3,
            )
        else:
            def fn_both(pz, pt, pvz, pvt, pr, pc):
                o = model(z=pz, t=pt, vz=pvz, vt=pvt, r=pr, c=pc)
                return o["y"], o["dy"]

            assert torch.autograd.gradcheck(
                fn_both,
                (z, t, vz, vt, r, c),
                eps=1e-6,
                atol=1e-4,
                rtol=1e-3,
            )

            # 3. Exact parameter gradients through dout against finite differences!
            model.zero_grad()
            o_p = model(z=z, t=t, vz=vz, vt=vt, r=r, c=c)
            (o_p["y"].pow(2).sum() + 0.5 * o_p["dy"].pow(2).sum()).backward()
            params = list(model.parameters())
            assert all(p.grad is not None for p in params)
            for idx in (0, len(params) // 2, -1):
                p = params[idx]
                analytic = p.grad.view(-1)[0].item()
                with torch.no_grad():
                    orig = p.view(-1)[0].item()
                    p.view(-1)[0] = orig + eps
                    op = model(z=z, t=t, vz=vz, vt=vt, r=r, c=c)
                    lp = (op["y"].pow(2).sum() + 0.5 * op["dy"].pow(2).sum()).item()
                    p.view(-1)[0] = orig - eps
                    om = model(z=z, t=t, vz=vz, vt=vt, r=r, c=c)
                    lm = (om["y"].pow(2).sum() + 0.5 * om["dy"].pow(2).sum()).item()
                    p.view(-1)[0] = orig
                fd = (lp - lm) / (2.0 * eps)
                assert abs(fd - analytic) < 1e-5, f"param[{idx}] fd={fd} vs analytic={analytic}"

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("stop_tg", [True, False])
    def test_dit_attention_sdpa_block_sparse_fp32_and_cuda_bf16(self, device, stop_tg):
        src = f"""
        def dit_body(z_in, t_in):
            te = sinusoidal_embed(t_in, 32, name="ts")
            c = silu(linear(te, 32, name="tc"))
            h = rope(z_in, grid_shape=(4, 4), name="rp")
            h = rms_norm(h, name="rn")
            h, gate = adaln_zero(h, c, name="az")
            h = attention(h, 4, qk_norm="rms_norm", name="at")
            h = add(z_in, broadcast_mul(h, gate))
            h = transformer_block(
                h, 4, norm="rms_norm", ffn_kind="swiglu", mlp_ratio=2, qk_norm="rms_norm", rope=True, name="tb"
            )
            q = linear(h, 32, name="qp")
            k = linear(h, 32, name="kp")
            v = linear(h, 32, name="vp")
            bsa = block_sparse_attention(q, k, v, 4, block_size=4, name="bsa")
            s = sdpa(q, k, v, 4, name="sd")
            return linear(add(bsa, s), 32, name="out_p")

        y, dy = jvp(dit_body, (z, t), (vz, vt), stop_tangent_grad={stop_tg}, name="jb")
        """
        in_s = {"z": ("B", 16, 32), "t": ("B", 1), "vz": ("B", 16, 32), "vt": ("B", 1)}
        out_s = {"y": ("B", 16, 32), "dy": ("B", 16, 32)}
        dtypes = ["float32", "bfloat16"] if device == "cuda:0" else ["float32"]
        for dt_name in dtypes:
            dt = torch.bfloat16 if dt_name == "bfloat16" else torch.float32
            plan = resolve(src, input_shape=in_s, output_shape=out_s, dtype=dt_name)
            model = build(plan, device=device, initialization_seed=5)
            with torch.no_grad():
                for p in model.parameters():
                    if p.abs().max() == 0:
                        p.normal_(0, 0.1)
            z = torch.randn(2, 16, 32, device=device, dtype=dt, requires_grad=True)
            t = torch.rand(2, 1, device=device, dtype=dt, requires_grad=True)
            vz = torch.randn(2, 16, 32, device=device, dtype=dt, requires_grad=True)
            vt = torch.ones_like(t, requires_grad=True)
            out = model(z=z, t=t, vz=vz, vt=vt)
            assert out["y"].dtype == dt and out["dy"].dtype == dt
            assert torch.isfinite(out["y"]).all() and torch.isfinite(out["dy"]).all()
            loss = (out["y"] - out["dy"]).pow(2).mean() if stop_tg else (out["y"] + out["dy"]).pow(2).mean()
            loss.backward()
            assert z.grad is not None and torch.isfinite(z.grad).all()
            if stop_tg:
                assert vz.grad is None and vt.grad is None
            else:
                assert vz.grad is not None and torch.isfinite(vz.grad).all()

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("stop_tg", [True, False])
    def test_checkpoint_true_parity_no_grad_inference_mode_empty_batch_and_unused_primal(self, device, stop_tg):
        src = f"""
        def f(z, t, c):
            h = rms_norm(broadcast_add(z, linear(t, 16, name="wt")), name="rn")
            h = attention(h, 2, rope=True, qk_norm="rms_norm", name="at")
            return linear(broadcast_add(h, reshape(c, 1, 16)), 16, name="wo")

        y, dy = jvp(f, (z, t), (vz, vt), const={{"c": c}}, stop_tangent_grad={stop_tg}, name="jb")
        """
        in_s = {"z": ("B", 4, 16), "t": ("B", 1, 1), "vz": ("B", 4, 16), "vt": ("B", 1, 1), "c": ("B", 16)}
        out_s = {"y": ("B", 4, 16), "dy": ("B", 4, 16)}
        plan = resolve(src, input_shape=in_s, output_shape=out_s)
        tol = _tol(device)

        m_ref = build(plan, device=device, initialization_seed=9)
        m_cp = build(plan, device=device, initialization_seed=9, checkpoint=True)

        z0 = torch.randn(2, 4, 16, device=device)
        t0 = torch.rand(2, 1, 1, device=device)
        vz0 = torch.randn(2, 4, 16, device=device)
        vt0 = torch.ones_like(t0)
        c0 = torch.randn(2, 16, device=device)

        # 1. checkpoint=True forward + backward parity
        in_ref = {k: v.clone().requires_grad_(True) for k, v in [("z", z0), ("t", t0), ("vz", vz0), ("vt", vt0), ("c", c0)]}
        in_cp = {k: v.clone().requires_grad_(True) for k, v in [("z", z0), ("t", t0), ("vz", vz0), ("vt", vt0), ("c", c0)]}
        o_ref = m_ref(**in_ref)
        o_cp = m_cp(**in_cp)
        torch.testing.assert_close(o_cp["y"], o_ref["y"], **tol)
        torch.testing.assert_close(o_cp["dy"], o_ref["dy"], **tol)
        loss_ref = (o_ref["y"] - o_ref["dy"]).pow(2).sum() if stop_tg else (o_ref["y"] + o_ref["dy"]).pow(2).sum()
        loss_cp = (o_cp["y"] - o_cp["dy"]).pow(2).sum() if stop_tg else (o_cp["y"] + o_cp["dy"]).pow(2).sum()
        loss_ref.backward()
        loss_cp.backward()
        torch.testing.assert_close(in_cp["z"].grad, in_ref["z"].grad, **tol)
        torch.testing.assert_close(in_cp["c"].grad, in_ref["c"].grad, **tol)
        for p1, p2 in zip(m_ref.parameters(), m_cp.parameters()):
            torch.testing.assert_close(p2.grad, p1.grad, **tol)

        # 2. no_grad and inference_mode produce exact non-zero JVP tangents!
        m_ref.eval()
        with torch.no_grad():
            o_ng = m_ref(z=z0, t=t0, vz=vz0, vt=vt0, c=c0)
        with torch.inference_mode():
            o_im = m_ref(z=z0, t=t0, vz=vz0, vt=vt0, c=c0)
        assert o_ng["dy"].abs().max().item() > 1e-3
        torch.testing.assert_close(o_ng["y"], o_ref["y"].detach(), **tol)
        torch.testing.assert_close(o_ng["dy"], o_ref["dy"].detach(), **tol)
        torch.testing.assert_close(o_im["y"], o_ng["y"], **tol)
        torch.testing.assert_close(o_im["dy"], o_ng["dy"], **tol)

        # 3. Empty batch B = 0 directly on JVPBlockModule (e.g. empty sparse route/MoE partition) & standalone _JVPBlock
        jb_mod = m_ref.nodes["n_jb"]
        z_e = torch.empty(0, 4, 16, device=device, requires_grad=True)
        t_e = torch.empty(0, 1, 1, device=device, requires_grad=True)
        vz_e = torch.empty(0, 4, 16, device=device, requires_grad=True)
        vt_e = torch.empty(0, 1, 1, device=device, requires_grad=True)
        c_e = torch.empty(0, 16, device=device, requires_grad=True)
        out_e, dout_e = jb_mod(z_e, t_e, vz_e, vt_e, c_e)
        assert out_e.shape == (0, 4, 16) and dout_e.shape == (0, 4, 16)
        (out_e.sum() + dout_e.sum()).backward()
        assert z_e.grad is not None and z_e.grad.shape == (0, 4, 16)
        if stop_tg:
            assert vz_e.grad is None
        else:
            assert vz_e.grad is not None and vz_e.grad.shape == (0, 4, 16)

        _, gen_e = _compile_standalone(plan, m_ref, device)
        g_out_e, g_dout_e = gen_e.nodes["n_jb"](z_e.detach(), t_e.detach(), vz_e.detach(), vt_e.detach(), c_e.detach())
        assert g_out_e.shape == (0, 4, 16) and g_dout_e.shape == (0, 4, 16)

        # 4. Detached / constant body output (no primal dependency -> zero dout, no crash)
        src_const = f"""
        def f(z, c):
            return add(zeros_like(z), linear(c, 8, name="wc"))
        y, dy = jvp(f, x, v, const={{"c": c}}, stop_tangent_grad={stop_tg}, name="jc")
        """
        p_c = resolve(
            src_const,
            input_shape={"x": ("B", 8), "v": ("B", 8), "c": ("B", 4)},
            output_shape={"y": ("B", 8), "dy": ("B", 8)},
        )
        m_c = build(p_c, device=device, initialization_seed=1)
        xc = torch.randn(2, 8, device=device, requires_grad=True)
        vc = torch.randn(2, 8, device=device, requires_grad=True)
        cc = torch.randn(2, 4, device=device, requires_grad=True)
        oc = m_c(x=xc, v=vc, c=cc)
        assert torch.all(oc["dy"] == 0)
        (oc["y"].pow(2).sum() + oc["dy"].pow(2).sum()).backward()
        assert cc.grad is not None and cc.grad.abs().max().item() > 0

    @pytest.mark.parametrize("device", DEVICES)
    def test_composition_with_loop_both_directions(self, device):
        # 1. jvp inside loop (with runtime loop_steps override + standalone codegen)
        src_jvp_in_loop = """
        def vel(z):
            return linear(silu(linear(z, 12, name="w1")), 8, name="w2")

        def step(z_cur, v_dir):
            u, du = jvp(vel, z_cur, v_dir, stop_tangent_grad=True, name="step_jvp")
            return add(z_cur, scale(sub(u, du), 0.1))

        out = loop(step, x, const={"v_dir": v}, steps=2, name="outer_loop")
        """
        p1 = resolve(src_jvp_in_loop, input_shape={"x": ("B", 8), "v": ("B", 8)}, output_shape=("B", 8))
        m1 = build(p1, device=device, initialization_seed=4)
        x = torch.randn(2, 8, device=device, requires_grad=True)
        v = torch.randn(2, 8, device=device)
        y2 = m1(x=x, v=v)["output"]
        y3 = m1(x=x, v=v, loop_steps=3)["output"]
        assert y2.shape == (2, 8) and not torch.allclose(y2, y3)
        y3.pow(2).sum().backward()
        assert x.grad is not None

        _, gen1 = _compile_standalone(p1, m1, device)
        with torch.no_grad():
            torch.testing.assert_close(gen1(x.detach(), v, loop_steps=3), m1(x=x.detach(), v=v, loop_steps=3)["output"], **_tol(device))

        # 2. loop inside jvp (with runtime loop_steps override + standalone codegen)
        src_loop_in_jvp = """
        def body_step(h):
            return add(h, scale(silu(linear(h, 8, name="lw")), 0.2))

        def recurrent_fn(z):
            return loop(body_step, z, steps=2, name="inner_loop")

        y, dy = jvp(recurrent_fn, x, v, stop_tangent_grad=False, name="outer_jvp")
        """
        p2 = resolve(src_loop_in_jvp, input_shape={"x": ("B", 8), "v": ("B", 8)}, output_shape={"y": ("B", 8), "dy": ("B", 8)})
        m2 = build(p2, device=device, initialization_seed=7)
        x2 = torch.randn(2, 8, device=device, requires_grad=True)
        v2 = torch.randn(2, 8, device=device, requires_grad=True)
        o2 = m2(x=x2, v=v2, loop_steps=3)
        (o2["y"].pow(2).sum() + o2["dy"].pow(2).sum()).backward()
        assert x2.grad is not None and v2.grad is not None

        _, gen2 = _compile_standalone(p2, m2, device)
        with torch.no_grad():
            g2 = gen2(x2.detach(), v2.detach(), loop_steps=3)
            r2 = m2(x=x2.detach(), v=v2.detach(), loop_steps=3)
            torch.testing.assert_close(g2["y"], r2["y"], **_tol(device))
            torch.testing.assert_close(g2["dy"], r2["dy"], **_tol(device))


# ==============================================================================
# 3. Parameter Policies (init, trainable, tie, depth_scaled, parameter_roles)
# ==============================================================================


class TestParameterPoliciesAndRoles:
    def test_fn_nodes_init_trainable_tie_depth_scaled_and_parameter_roles(self):
        src = """
        def f(z):
            h = silu(linear(z, 16, name="w1"))
            return linear(h, 8, name="w2")

        y0, dy0 = jvp(
            f, x, v,
            init={"fn.nodes.n_w1.weight": normal(std=0.01)},
            trainable={"fn.nodes.n_w1.weight": False},
            name="j0",
        )
        y1, dy1 = jvp(f, y0, dy0, tie="j0", name="j1")
        out = dy1
        """
        plan = resolve(src, input_shape={"x": ("B", 8), "v": ("B", 8)}, output_shape=("B", 8))
        model = build(plan, device="cpu", initialization_seed=12)
        j0 = model.nodes["n_j0"]
        j1 = model.nodes["n_j1"]
        assert isinstance(j0, JVPBlockModule) and isinstance(j1, JVPBlockModule)

        # init std check & trainable=False check
        w1_0 = j0.fn.nodes["n_w1"].weight
        w2_0 = j0.fn.nodes["n_w2"].weight
        assert not w1_0.requires_grad and w2_0.requires_grad
        assert w1_0.std().item() < 0.05

        # Tie identity check
        assert j1.fn.nodes["n_w1"].weight is w1_0
        assert j1.fn.nodes["n_w2"].weight is w2_0

        # parameter_counts deduplicates tied storage properly
        pc = parameter_counts(plan)
        assert pc["j0"] == 8 * 16 + 16 + 16 * 8 + 8
        assert sum(p.numel() for p in model.parameters()) == pc["j0"]

        # parameter_roles covers all inner parameters cleanly
        roles = parameter_roles(model)
        assert roles["nodes.n_j0.fn.nodes.n_w1.weight"] == "projection_weight"
        assert roles["nodes.n_j0.fn.nodes.n_w2.bias"] == "bias"
        groups = model.param_groups(weight_decay=0.05)
        assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))

        # Standalone codegen preserves ties and trainability
        _, gen = _compile_standalone(plan, device="cpu")
        assert gen.nodes["n_j0"].fn.nodes["n_w1"].weight is gen.nodes["n_j1"].fn.nodes["n_w1"].weight
        assert not gen.nodes["n_j0"].fn.nodes["n_w1"].weight.requires_grad

        # depth_scaled init_policy scales residual exit weights inside JVPBlockModule.fn
        src_ds = """
        def tf_fn(z):
            h = transformer_block(z, 2, norm="rms_norm", name="tf")
            return linear(rms_norm(h), 8, bias=False, name="head")

        y, dy = jvp(tf_fn, x, v, name="j0")
        out = dy
        """
        p_ds = resolve(src_ds, input_shape={"x": ("B", 4, 8), "v": ("B", 4, 8)}, output_shape=("B", 4, 8))
        m_def = build(p_ds, device="cpu", initialization_seed=19, init_policy="default")
        m_ds = build(p_ds, device="cpu", initialization_seed=19, init_policy="depth_scaled")
        ratio = m_ds["j0"].fn["tf"].attn.o_proj.weight.norm() / m_def["j0"].fn["tf"].attn.o_proj.weight.norm()
        torch.testing.assert_close(ratio, torch.tensor(2.0 ** -0.5), atol=1e-5, rtol=1e-5)


# ==============================================================================
# 4. Subsystems: Torch-Free profile(), align_plans(), streaming, prepare, export
# ==============================================================================


class TestSubsystemsIntegration:
    def test_profile_torch_free_and_tied_sparse_moe(self):
        # 1. Cold Torch-free profile: total_parameters, 3*body.forward_flops, kv_cache_bytes=0
        code_basic = """
import sys
from hndl import resolve
src = '''
def f(z):
    h = silu(linear(z, 16, name="w1"))
    return linear(h, 8, bias=False, name="w2")
y0, dy0 = jvp(f, x, v, name="j0")
y1, dy1 = jvp(f, y0, dy0, tie="j0", name="j1")
out = dy1
'''
plan = resolve(src, input_shape={"x": ("B", 8), "v": ("B", 8)}, output_shape=("B", 8))
prof = plan.profile(batch_size=2)
body_prof = plan.nodes[0].body.profile(batch_size=2)
assert "hndl.torch" not in sys.modules, "hndl.torch imported during profile()"
assert prof.total_parameters == body_prof.total_parameters == 272
assert prof.forward_flops == 2 * (3 * body_prof.forward_flops)
assert prof.kv_cache_bytes == 0
"""
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
        proc = subprocess.run([sys.executable, "-c", code_basic], capture_output=True, text=True, env=env, check=False)
        assert proc.returncode == 0, proc.stderr

        # 2. Static Torch-free tied jvp wrapping sparse built-in moe (experts=4, top_k=1)
        code_moe = """
import sys
from hndl import resolve
src = '''
def f(z):
    h = moe(z, experts=4, top_k=1, hidden=16, name="m0")
    return linear(h, 8, bias=False, name="head")
y0, dy0 = jvp(f, x, v, name="j0")
y1, dy1 = jvp(f, y0, dy0, tie="j0", name="j1")
out = dy1
'''
plan = resolve(src, input_shape={"x": ("B", 4, 8), "v": ("B", 4, 8)}, output_shape=("B", 4, 8))
prof = plan.profile(batch_size=2)
assert "hndl.torch" not in sys.modules, "hndl.torch imported during tied sparse-moe jvp profile()"
# m0: router 4*8=32 (active) + 4 experts * (8*16+16 + 16*8+8 = 280) = 1152 total, 312 active; head = 64.
# Body total = 1216, active = 376. Tied j0+j1: shared = 1216, shared_active = 32 + 64 = 96 -> active = 376 + 376 - 96 = 656.
assert prof.total_parameters == 1216, f"expected 1216, got {prof.total_parameters}"
assert prof.active_parameters == 656, f"expected 656, got {prof.active_parameters}"
assert prof.kv_cache_bytes == 0
"""
        proc_moe = subprocess.run([sys.executable, "-c", code_moe], capture_output=True, text=True, env=env, check=False)
        assert proc_moe.returncode == 0, proc_moe.stderr

        # 3. Meta-device fallback path: tied jvp wrapping sparse higher-order moe_block@1
        src_mb = """
        def expert(h):
            return linear(silu(linear(h, 16, name="e1")), 8, name="e2")
        def f(z):
            return moe(expert, z, experts=4, top_k=1, granularity="token", name="mb")
        y0, dy0 = jvp(f, x, v, name="j0")
        y1, dy1 = jvp(f, y0, dy0, tie="j0", name="j1")
        out = dy1
        """
        p_mb = resolve(src_mb, input_shape={"x": ("B", 4, 8), "v": ("B", 4, 8)}, output_shape=("B", 4, 8))
        prof_mb = p_mb.profile(batch_size=2)
        assert prof_mb.total_parameters == 1152
        assert prof_mb.active_parameters == 592  # 312 + 312 - 32 (shared router)
        assert prof_mb.active_parameters > 0

    def test_align_plans_and_load_matched_state_dict_across_stop_tangent_grad(self):
        src_a = """
        def f(z, t, c):
            h = silu(linear(add(z, linear(t, 8, name="wt")), 16, name="w1"))
            return linear(add(h, linear(c, 16, name="wc")), 8, name="w2")

        y, dy = jvp(f, (z, t), (vz, vt), const={"c": c}, stop_tangent_grad=True, name="jvp_train")
        """
        src_b = """
        def f(z, t, c):
            h = silu(linear(add(z, linear(t, 8, name="wt")), 16, name="w1"))
            return linear(add(h, linear(c, 16, name="wc")), 8, name="w2")

        y, dy = jvp(f, (z, t), (vz, vt), const={"c": c}, stop_tangent_grad=False, name="jvp_eval")
        """
        in_s = {"z": ("B", 8), "t": ("B", 1), "vz": ("B", 8), "vt": ("B", 1), "c": ("B", 4)}
        out_s = {"y": ("B", 8), "dy": ("B", 8)}
        pa = resolve(src_a, input_shape=in_s, output_shape=out_s)
        pb = resolve(src_b, input_shape=in_s, output_shape=out_s)

        alignment = align_plans(pa, pb)
        assert len(alignment.matches) == 1
        assert alignment.matches[0].source_node == "jvp_train"
        assert alignment.matches[0].target_node == "jvp_eval"

        ma = build(pa, device="cpu", initialization_seed=11).eval()
        mb = build(pb, device="cpu", initialization_seed=99).eval()
        receipt = load_matched_state_dict(mb, ma.state_dict(), source_plan=pa)
        assert receipt.unmatched_target == ()
        assert receipt.unmatched_source == ()
        assert receipt.matched_param_count == receipt.total_target_param_count

        feed = {k: torch.randn(2, *s[1:]) for k, s in in_s.items()}
        with torch.no_grad():
            oa, ob = ma(**feed), mb(**feed)
            torch.testing.assert_close(ob["y"], oa["y"], atol=0.0, rtol=0.0)
            torch.testing.assert_close(ob["dy"], oa["dy"], atol=0.0, rtol=0.0)

        assert align_plans(pa, copy.deepcopy(pa)).semantic_identical

    def test_streaming_inference_cache_rejected_with_e_unsupported(self):
        src = """
        def f(z):
            return transformer_block(z, 2, causal=True, name="tf")
        y, dy = jvp(f, x, v, name="j0")
        out = dy
        """
        model = build(
            resolve(src, input_shape={"x": ("B", 6, 8), "v": ("B", 6, 8)}, output_shape=("B", 6, 8)),
            device="cpu",
        ).eval()
        cache = InferenceCache(max_seq_len=16)
        with pytest.raises(HNDLError, match="jvp_block 'j0' has no incremental sequence contract") as exc:
            with torch.no_grad():
                model(x=torch.randn(2, 1, 8), v=torch.randn(2, 1, 8), cache=cache)
        assert exc.value.code == "E_UNSUPPORTED"

    @pytest.mark.parametrize("device", DEVICES)
    def test_prepared_cuda_graph_guard_export_and_standalone_parity(self, device):
        src = """
        def f(z, t, c):
            te = sinusoidal_embed(t, 16, name="ts")
            cond = silu(linear(add(te, c), 16, name="cm"))
            h, gate = adaln_zero(z, cond, name="az")
            h = attention(h, 2, rope=True, qk_norm="rms_norm", name="at")
            return add(z, broadcast_mul(h, gate))

        y, dy = jvp(f, (z, t), (vz, vt), const={"c": c}, stop_tangent_grad=True, name="jb")
        """
        in_s = {"z": ("B", 4, 16), "t": ("B", 1), "vz": ("B", 4, 16), "vt": ("B", 1), "c": ("B", 16)}
        out_s = {"y": ("B", 4, 16), "dy": ("B", 4, 16)}
        plan = resolve(src, input_shape=in_s, output_shape=out_s)
        model = build(plan, device=device, initialization_seed=21)
        with torch.no_grad():
            for p in model.parameters():
                if p.abs().max() == 0:
                    p.normal_(0, 0.1)
        tol = _tol(device)
        feed = {k: torch.randn(2, *s[1:], device=device, requires_grad=True) for k, s in in_s.items()}

        # Prepared (generated) matches eager forward
        prepared = model.prepare(backend="generated")
        o_ref = model(**feed)
        o_prep = prepared(**feed)
        torch.testing.assert_close(o_prep["y"], o_ref["y"], **tol)
        torch.testing.assert_close(o_prep["dy"], o_ref["dy"], **tol)

        # CUDA graph capture raises E_UNSUPPORTED; auto falls back cleanly to generated
        if device == "cuda:0":
            model.eval()
            feed_d = {k: v.detach() for k, v in feed.items()}
            prep_cg = model.prepare(backend="cuda_graph")
            with pytest.raises(HNDLError, match="CUDA capture does not support jvp_block") as exc:
                with torch.no_grad():
                    prep_cg(**feed_d)
            assert exc.value.code == "E_UNSUPPORTED"

            prep_auto = model.prepare(backend="auto")
            with torch.no_grad():
                o_auto = prep_auto(**feed_d)
                o_ev = model(**feed_d)
                torch.testing.assert_close(o_auto["y"], o_ev["y"], **tol)
                torch.testing.assert_close(o_auto["dy"], o_ev["dy"], **tol)
            assert all(v == "generated" for v in prep_auto.cache_info["strategies"].values())

        # prepare_for_export (strip_checks=True/False) + standalone codegen
        model.eval()
        feed_d = {k: v.detach() for k, v in feed.items()}
        em_strip = prepare_for_export(model, feed_d, strip_checks=True)
        em_keep = prepare_for_export(model, feed_d, strip_checks=False)
        _, gen = _compile_standalone(plan, model, device)
        gen.eval()
        pos_args = tuple(feed_d[k] for k in in_s)
        with torch.no_grad():
            ref_eval = model(**feed_d)
            for cand in (em_strip(*pos_args), em_keep(*pos_args), gen(*pos_args)):
                torch.testing.assert_close(cand["y"], ref_eval["y"], **tol)
                torch.testing.assert_close(cand["dy"], ref_eval["dy"], **tol)


# ==============================================================================
# 5. Validation & Error Codes
# ==============================================================================


class TestValidationErrors:
    def test_reserved_rebind_recursion_and_invalid_arguments(self):
        # Reserved name cannot be rebound
        with pytest.raises(HNDLError):
            resolve("jvp = linear(x, 8)", input_shape=("B", 8), output_shape=("B", 8))

        with pytest.raises(HNDLError):
            resolve("def jvp(h):\n    return linear(h, 8)\nlinear(x, 8)", input_shape=("B", 8), output_shape=("B", 8))

        with pytest.raises(HNDLError):
            resolve("linear(jvp, 8)", input_shape={"jvp": ("B", 8)}, output_shape=("B", 8))

        # Self-recursion rejected
        src_rec = """
        def f(z):
            y, dy = jvp(f, z, z)
            return y
        y, dy = jvp(f, x, v)
        """
        with pytest.raises(HNDLError, match="Recursion"):
            resolve(src_rec, input_shape={"x": ("B", 8), "v": ("B", 8)}, output_shape={"y": ("B", 8), "dy": ("B", 8)})

        # Arity mismatch between primals and tangents
        src_arity = """
        def f(a, b):
            return add(a, b)
        y, dy = jvp(f, (x, c), v)
        """
        with pytest.raises(HNDLError, match="matching arity") as exc:
            resolve(
                src_arity,
                input_shape={"x": ("B", 8), "c": ("B", 8), "v": ("B", 8)},
                output_shape={"y": ("B", 8), "dy": ("B", 8)},
            )
        assert exc.value.code == "E_ARGUMENT"

        # Empty tuple rejected
        with pytest.raises(HNDLError) as exc:
            resolve("def f(z):\n    return linear(z, 4)\ny, dy = jvp(f, (), ())", input_shape=("B", 8), output_shape={"y": ("B", 4), "dy": ("B", 4)})
        assert exc.value.code == "E_ARGUMENT"

        # > 8 primals rejected
        with pytest.raises(HNDLError, match="at most 8") as exc:
            resolve_callable(
                lambda x, v: ops.jvp(lambda *a: ops.linear(a[0], 4), (x,) * 9, (v,) * 9),
                input_shape={"x": ("B", 8), "v": ("B", 8)},
                output_shape={"y": ("B", 4), "dy": ("B", 4)},
            )
        assert exc.value.code == "E_ARGUMENT"

        # Invalid stop_tangent_grad
        for bad_val in ("'yes'", "1", "None"):
            with pytest.raises(HNDLError, match="stop_tangent_grad") as exc:
                resolve(
                    f"def f(z):\n    return linear(z, 4)\ny, dy = jvp(f, x, v, stop_tangent_grad={bad_val})",
                    input_shape={"x": ("B", 8), "v": ("B", 8)},
                    output_shape={"y": ("B", 4), "dy": ("B", 4)},
                )
            assert exc.value.code == "E_ARGUMENT"

        # Multi-output body rejected
        with pytest.raises(HNDLError, match="single symbolic tensor") as exc:
            resolve(
                "def f(z):\n    return linear(z, 4), linear(z, 4)\ny, dy = jvp(f, x, v)",
                input_shape={"x": ("B", 8), "v": ("B", 8)},
                output_shape={"y": ("B", 4), "dy": ("B", 4)},
            )
        assert exc.value.code == "E_OUTPUT"

        # Non-compute primal/tangent rejected
        with pytest.raises(HNDLError) as exc:
            resolve(
                "def f(z):\n    return linear(embedding(z, 16, 8), 4)\ny, dy = jvp(f, x, v)",
                input_shape={"x": ("B", 4), "v": ("B", 4)},
                input_dtype={"x": "int64", "v": "int64"},
                output_shape={"y": ("B", 4, 4), "dy": ("B", 4, 4)},
            )
        assert exc.value.code == "E_DTYPE"

        # Non-compute body output rejected
        with pytest.raises(HNDLError) as exc:
            resolve(
                "def f(z):\n    return cast(linear(z, 4), dtype='int64')\ny, dy = jvp(f, x, v)",
                input_shape={"x": ("B", 8), "v": ("B", 8)},
                output_shape={"y": ("B", 4), "dy": ("B", 4)},
            )
        assert exc.value.code == "E_DTYPE"

        # const port collision with primal/tangent ports
        with pytest.raises(HNDLError, match="collide") as exc:
            resolve(
                "def f(z, v):\n    return linear(z, 4)\ny, dy = jvp(f, x, vt, const={'v': c})",
                input_shape={"x": ("B", 8), "vt": ("B", 8), "c": ("B", 4)},
                output_shape={"y": ("B", 4), "dy": ("B", 4)},
            )
        assert exc.value.code == "E_BINDING"

        # Unknown kwarg rejected
        with pytest.raises(HNDLError, match="Unknown jvp") as exc:
            resolve(
                "def f(z):\n    return linear(z, 4)\ny, dy = jvp(f, x, v, bogus=1)",
                input_shape={"x": ("B", 8), "v": ("B", 8)},
                output_shape={"y": ("B", 4), "dy": ("B", 4)},
            )
        assert exc.value.code == "E_ARGUMENT"

        # Non-callable body rejected
        with pytest.raises(HNDLError, match="callable") as exc:
            resolve_callable(
                lambda x, v: ops.jvp(123, x, v),  # type: ignore[arg-type]
                input_shape={"x": ("B", 8), "v": ("B", 8)},
                output_shape={"y": ("B", 4), "dy": ("B", 4)},
            )
        assert exc.value.code == "E_ARGUMENT"
