"""Comprehensive tests for higher-order `ttt_memory(...)` (`ttt_block@1`)."""

from __future__ import annotations

import pytest
import torch

from hndl import HNDLError, Registry, ResolvedPlan, align_plans, ops, prepare_for_export, resolve, resolve_callable
from hndl.capture import Capture
from hndl.torch import InferenceCache, TTTBlockModule, build, load_matched_state_dict, parameter_counts

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _tol(device: str) -> dict[str, float]:
    return {"atol": 1e-4, "rtol": 1e-4} if device == "cuda:0" else {"atol": 1e-5, "rtol": 1e-5}


def _compile_standalone(plan: ResolvedPlan, reference_model, device: str):
    ns: dict = {}
    exec(plan.to_python_source(), ns)
    gen = ns["Model"]().to(device=device)
    gen.load_state_dict(reference_model.state_dict(), strict=True)
    return gen


# ---------------------------------------------------------------------------
# 1. Capture, DSL parity, serialization, schema 2, diagnostics
# ---------------------------------------------------------------------------


class TestCaptureAndSerialization:
    def test_dsl_and_python_capture_parity(self):
        dsl = """
        def mem(h):
            h = linear(h, 16, name="w1")
            h = silu(h)
            return linear(h, 8, name="w2")

        q = linear(x, 8, name="q_proj")
        k = linear(x, 8, name="k_proj")
        v = linear(x, 8, name="v_proj")
        lr = sigmoid(linear(x, 1, name="lr_proj"))
        decay = sigmoid(linear(x, 1, name="decay_proj"))
        mom = sigmoid(linear(x, 1, name="mom_proj"))
        out = ttt_memory(
            mem, q, k, v,
            lr=lr, decay=decay, momentum=mom,
            chunk_size=4, loss="huber", huber_delta=0.75, grad_clip=2.0,
            name="ltm",
        )
        """

        def py_fn(x):
            def mem(h):
                h = ops.linear(h, 16, name="w1")
                h = ops.silu(h)
                return ops.linear(h, 8, name="w2")

            q = ops.linear(x, 8, name="q_proj")
            k = ops.linear(x, 8, name="k_proj")
            v = ops.linear(x, 8, name="v_proj")
            lr = ops.sigmoid(ops.linear(x, 1, name="lr_proj"))
            decay = ops.sigmoid(ops.linear(x, 1, name="decay_proj"))
            mom = ops.sigmoid(ops.linear(x, 1, name="mom_proj"))
            return ops.ttt_memory(
                mem, q, k, v,
                lr=lr, decay=decay, momentum=mom,
                chunk_size=4, loss="huber", huber_delta=0.75, grad_clip=2.0,
                name="ltm",
            )

        p_dsl = resolve(dsl, input_shape=("B", 10, 8), output_shape=("B", 10, 8))
        p_py = resolve_callable(py_fn, input_shape=("B", 10, 8), output_shape=("B", 10, 8))
        assert p_dsl.schema_version == 2
        assert p_py.schema_version == 2
        assert p_dsl.semantic_digest == p_py.semantic_digest

        # Also test keyword q/k/v binding and explicit None optional ports in DSL.
        dsl_kw = """
        def mem(h):
            return linear(h, 8, name="w")
        q = linear(x, 8, name="qp")
        k = linear(x, 8, name="kp")
        v = linear(x, 8, name="vp")
        out = ttt_memory(mem, q=q, k=k, v=v, lr=None, decay=None, momentum=None, default_lr=0.2, name="m")
        """
        p_kw = resolve(dsl_kw, input_shape=("B", 8, 8), output_shape=("B", 8, 8))
        assert p_kw.schema_version == 2
        assert set(p_kw.nodes[-1].inputs) == {"q", "k", "v"}

    def test_direct_capture_emit_ttt_memory(self):
        with Capture(input_shape=("B", 6, 8), output_shape=("B", 6, 8)) as cap:
            q = ops.linear(cap.input, 8)
            k = ops.linear(cap.input, 8)
            v = ops.linear(cap.input, 8)
            y = cap.emit_ttt_memory(lambda h: ops.linear(h, 8), q, k, v, chunk_size=3, name="direct_mem")
            graph = cap.finish(y)
        from hndl.resolver import resolve_graph

        plan = resolve_graph(graph)
        assert plan.schema_version == 2
        assert plan.nodes[-1].id == "direct_mem"

    def test_json_roundtrip_digest_sensitivity_and_renderers(self):
        base = """
        def mem(h):
            h = linear(h, 12)
            h = silu(h)
            return linear(h, 8)
        out = ttt_memory(mem, x, x, x, chunk_size={chunk}, loss={loss!r}, huber_delta={delta}, grad_clip={clip}, default_lr={lr}, default_decay={decay}, default_momentum={mom}, name="ltm")
        """
        p0 = resolve(
            base.format(chunk=4, loss="l2", delta=1.0, clip="None", lr=0.1, decay=0.0, mom=0.0),
            input_shape=("B", 8, 8),
            output_shape=("B", 8, 8),
        )
        rt = ResolvedPlan.from_json(p0.to_json())
        assert rt.semantic_digest == p0.semantic_digest
        assert rt.schema_version == 2

        # Digest must change on every semantic hyperparameter.
        variants = [
            dict(chunk=2, loss="l2", delta=1.0, clip="None", lr=0.1, decay=0.0, mom=0.0),
            dict(chunk=4, loss="huber", delta=1.0, clip="None", lr=0.1, decay=0.0, mom=0.0),
            dict(chunk=4, loss="huber", delta=0.5, clip="None", lr=0.1, decay=0.0, mom=0.0),
            dict(chunk=4, loss="l2", delta=1.0, clip="1.5", lr=0.1, decay=0.0, mom=0.0),
            dict(chunk=4, loss="l2", delta=1.0, clip="None", lr=0.2, decay=0.0, mom=0.0),
            dict(chunk=4, loss="l2", delta=1.0, clip="None", lr=0.1, decay=0.1, mom=0.0),
            dict(chunk=4, loss="l2", delta=1.0, clip="None", lr=0.1, decay=0.0, mom=0.5),
        ]
        digests = {p0.semantic_digest}
        for v in variants:
            pv = resolve(base.format(**v), input_shape=("B", 8, 8), output_shape=("B", 8, 8))
            assert pv.semantic_digest not in digests
            digests.add(pv.semantic_digest)

        # Renderers and plan diff
        assert "ttt_block(chunk=4, loss=l2)" in repr(p0)
        assert "ttt_block body (chunk_size=4, loss='l2')" in p0.describe()
        assert "ttt_block(chunk=4, loss=l2)" in p0.to_mermaid()
        p_alt = resolve(base.format(**variants[0]), input_shape=("B", 8, 8), output_shape=("B", 8, 8))
        diff = p0.diff(p_alt)
        assert not diff.same_digest
        assert "ltm" in diff.modified_nodes

        # Non-structured schema 1 plans stay untouched.
        p_s1 = resolve("linear(8)", input_shape=("B", 8), output_shape=("B", 8))
        assert p_s1.schema_version == 1


# ---------------------------------------------------------------------------
# 2. Subgraph diversity, bidirectional inference, ties/init/trainable
# ---------------------------------------------------------------------------


class TestSubgraphsAndSettings:
    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize(
        "mem_body",
        [
            "return linear(h, 8, name='w')",
            "h = linear(h, 16, name='w1')\nh = silu(h)\nreturn linear(h, 8, name='w2')",
            "u = rms_norm(h, name='n')\nu = linear(u, 16, name='w1')\nu = silu(u)\nu = linear(u, 8, name='w2')\nreturn add(h, u)",
            "return swiglu(h, 16, name='sg')",
        ],
    )
    def test_diverse_memory_subgraphs_fwd_and_bwd(self, mem_body, device):
        indented = "\n".join("    " + line for line in mem_body.splitlines())
        src = f"""
def mem(h):
{indented}
q = linear(x, 8, name="qp")
k = linear(x, 8, name="kp")
v = linear(x, 8, name="vp")
out = ttt_memory(mem, q, k, v, chunk_size=3, default_lr=0.1, default_decay=0.05, default_momentum=0.2, name="ltm")
"""
        plan = resolve(src, input_shape=("B", 8, 8), output_shape=("B", 8, 8))
        model = build(plan, device=device, initialization_seed=11)
        assert isinstance(model.nodes["n_ltm"], TTTBlockModule)
        x = torch.randn(2, 8, 8, device=device, requires_grad=True)
        y = model(x)
        assert y.shape == (2, 8, 8)
        assert y.isfinite().all()
        y.square().mean().backward()
        assert x.grad is not None and x.grad.isfinite().all()
        for name, p in model.named_parameters():
            assert p.grad is not None and p.grad.isfinite().all(), f"Missing/non-finite grad for {name}"

    def test_asymmetric_dk_dv_and_bidirectional_inference(self):
        # Inner final linear width is inferred directly from v/out (D_v = 6) while q/k have D_k = 10!
        src = """
        def mem(h):
            h = linear(h, 12, name="w1")
            h = silu(h)
            return linear(h, name="w2")

        q = linear(x, 10, name="qp")
        k = linear(x, 10, name="kp")
        v = linear(x, 6, name="vp")
        out = ttt_memory(mem, q, k, v, chunk_size=4, name="ltm")
        """
        plan = resolve(src, input_shape=("B", 9, 8), output_shape=("B", 9, 6))
        body = plan.nodes[-1].body
        assert body.input_shape == ("B", 10)
        assert body.output_shape == ("B", 6)
        assert body.nodes[-1].args["out_features"] == 6
        model = build(plan, device="cpu", initialization_seed=3)
        x = torch.randn(2, 9, 8, requires_grad=True)
        y = model(x)
        assert y.shape == (2, 9, 6)
        y.sum().backward()
        assert all(p.grad is not None for p in model.parameters())

    def test_tied_inner_and_outer_params_init_trainable_depth_scaled(self):
        # 1. Tied parameters inside the memory subgraph itself
        src_inner_tie = """
        def mem(h):
            h = linear(h, 8, name="a")
            h = silu(h)
            return linear(h, 8, name="b", tie={"weight": "a.weight"})
        out = ttt_memory(mem, x, x, x, chunk_size=3, name="ltm")
        """
        p_it = resolve(src_inner_tie, input_shape=("B", 7, 8), output_shape=("B", 7, 8))
        m_it = build(p_it, device="cpu", initialization_seed=5)
        mem_mod = m_it.nodes["n_ltm"].memory
        assert mem_mod.nodes["n_a"].weight is mem_mod.nodes["n_b"].weight
        x = torch.randn(2, 7, 8, requires_grad=True)
        y = m_it(x)
        y.sum().backward()
        assert mem_mod.nodes["n_a"].weight.grad is not None
        gen = _compile_standalone(p_it, m_it, "cpu").eval()
        m_it.eval()
        with torch.no_grad():
            torch.testing.assert_close(gen(x.detach()), m_it(x.detach()))

        # 2. Outer init, trainable=False (frozen M0 still adapts at test time!), outer tie, and depth_scaled init
        src_outer = """
        def mem(h):
            h = linear(h, 12, name="w1")
            h = silu(h)
            return linear(h, 8, name="w2")
        h1 = ttt_memory(
            mem, x, x, x, chunk_size=3,
            init={"memory.nodes.n_w1.bias": 0.25},
            trainable=False,
            name="m0",
        )
        out = ttt_memory(
            mem, h1, h1, h1, chunk_size=3,
            tie={"memory.nodes.n_w1.weight": "m0.memory.nodes.n_w1.weight"},
            name="m1",
        )
        """
        p_out = resolve(src_outer, input_shape=("B", 6, 8), output_shape=("B", 6, 8))
        m_out = build(p_out, device="cpu", initialization_seed=7, init_policy="depth_scaled")
        m0 = m_out.nodes["n_m0"]
        m1 = m_out.nodes["n_m1"]
        assert m0.memory.nodes["n_w1"].weight is m1.memory.nodes["n_w1"].weight
        torch.testing.assert_close(m0.memory.nodes["n_w1"].bias, torch.full((12,), 0.25))
        assert not m0.memory.nodes["n_w1"].weight.requires_grad
        assert not m0.memory.nodes["n_w2"].weight.requires_grad
        assert m1.memory.nodes["n_w2"].weight.requires_grad
        # Unique parameter count reflects the tied weight.
        counts = parameter_counts(p_out, unique=True)
        assert sum(counts.values()) == sum(p.numel() for p in m_out.parameters())
        x2 = torch.randn(2, 6, 8, requires_grad=True)
        m_out(x2).sum().backward()
        assert x2.grad is not None and x2.grad.isfinite().all()
        assert m0.memory.nodes["n_w2"].weight.grad is None
        assert m1.memory.nodes["n_w2"].weight.grad is not None


# ---------------------------------------------------------------------------
# 3. Exact math: causality, batch independence, L2 vs Huber, grad_clip, defaults, gradcheck
# ---------------------------------------------------------------------------


class TestMathAndGradients:
    def test_strict_chunkwise_causality_and_batch_independence(self):
        src = """
        def mem(h):
            h = linear(h, 12, name="w1")
            h = silu(h)
            return linear(h, 6, name="w2")
        out = ttt_memory(mem, q, k, v, lr=lr, decay=decay, momentum=mom, chunk_size=4, name="ltm")
        """
        plan = resolve(
            src,
            input_shape={
                "q": ("B", 10, 6),
                "k": ("B", 10, 6),
                "v": ("B", 10, 6),
                "lr": ("B", 10, 1),
                "decay": ("B", 10, 1),
                "mom": ("B", 10, 1),
            },
            output_shape=("B", 10, 6),
        )
        model = build(plan, device="cpu", initialization_seed=1).eval()
        g = torch.Generator().manual_seed(2)
        q = torch.randn(3, 10, 6, generator=g)
        k = torch.randn(3, 10, 6, generator=g)
        v = torch.randn(3, 10, 6, generator=g)
        lr = torch.sigmoid(torch.randn(3, 10, 1, generator=g))
        dc = torch.sigmoid(torch.randn(3, 10, 1, generator=g))
        mm = torch.sigmoid(torch.randn(3, 10, 1, generator=g))

        with torch.no_grad():
            y0 = model(q, k, v, lr, dc, mm)

            # Mutating chunk 1's keys/values/gates must NOT affect chunk 0 (positions 0..3) OR chunk 1 reads (positions 4..7)!
            k_mut = k.clone()
            v_mut = v.clone()
            k_mut[:, 4:] += 5.0
            v_mut[:, 4:] -= 3.0
            y_mut = model(q, k_mut, v_mut, lr, dc, mm)
            torch.testing.assert_close(y_mut[:, :8], y0[:, :8], atol=0, rtol=0)
            # Chunk 2 (positions 8..9) MUST reflect the mutated chunk 1 update!
            assert (y_mut[:, 8:] - y0[:, 8:]).abs().max().item() > 1e-3

            # Mutating batch item 1 must NOT affect batch item 0 or 2!
            q_b = q.clone()
            k_b = k.clone()
            v_b = v.clone()
            q_b[1] *= -2.0
            k_b[1] += 4.0
            v_b[1] -= 7.0
            y_b = model(q_b, k_b, v_b, lr, dc, mm)
            torch.testing.assert_close(y_b[0], y0[0], atol=0, rtol=0)
            torch.testing.assert_close(y_b[2], y0[2], atol=0, rtol=0)

    def test_constant_gate_ports_match_default_scalars(self):
        src_def = """
        def mem(h):
            return linear(h, 6, name="w")
        out = ttt_memory(mem, q, k, v, chunk_size=3, default_lr=0.15, default_decay=0.05, default_momentum=0.3, name="ltm")
        """
        src_ports = """
        def mem(h):
            return linear(h, 6, name="w")
        out = ttt_memory(mem, q, k, v, lr=lr, decay=decay, momentum=mom, chunk_size=3, name="ltm")
        """
        p_def = resolve(
            src_def,
            input_shape={"q": ("B", 8, 6), "k": ("B", 8, 6), "v": ("B", 8, 6)},
            output_shape=("B", 8, 6),
        )
        p_ports = resolve(
            src_ports,
            input_shape={
                "q": ("B", 8, 6),
                "k": ("B", 8, 6),
                "v": ("B", 8, 6),
                "lr": ("B", 8, 1),
                "decay": ("B", 8, 1),
                "mom": ("B", 8, 1),
            },
            output_shape=("B", 8, 6),
        )
        m_def = build(p_def, device="cpu", initialization_seed=9).eval()
        m_ports = build(p_ports, device="cpu", initialization_seed=9).eval()
        m_ports.load_state_dict(m_def.state_dict())

        q = torch.randn(2, 8, 6)
        k = torch.randn(2, 8, 6)
        v = torch.randn(2, 8, 6)
        lr = torch.full((2, 8, 1), 0.15)
        dc = torch.full((2, 8, 1), 0.05)
        mm = torch.full((2, 8, 1), 0.3)
        with torch.no_grad():
            y_def = m_def(q=q, k=k, v=v)
            y_ports = m_ports(q=q, k=k, v=v, lr=lr, decay=dc, mom=mm)
        torch.testing.assert_close(y_def, y_ports, atol=1e-6, rtol=1e-6)

    def test_huber_vs_l2_and_grad_clip_behavior(self):
        src_tpl = """
        def mem(h):
            return linear(h, 6, name="w")
        out = ttt_memory(mem, q, k, v, chunk_size=2, loss={loss!r}, huber_delta=0.25, grad_clip={clip}, default_lr=0.5, name="ltm")
        """
        shapes = {"q": ("B", 4, 6), "k": ("B", 4, 6), "v": ("B", 4, 6)}
        m_l2 = build(resolve(src_tpl.format(loss="l2", clip="None"), input_shape=shapes, output_shape=("B", 4, 6)), device="cpu", initialization_seed=4)
        m_huber = build(resolve(src_tpl.format(loss="huber", clip="None"), input_shape=shapes, output_shape=("B", 4, 6)), device="cpu", initialization_seed=4)
        m_clip = build(resolve(src_tpl.format(loss="l2", clip="0.1"), input_shape=shapes, output_shape=("B", 4, 6)), device="cpu", initialization_seed=4)
        m_huber.load_state_dict(m_l2.state_dict())
        m_clip.load_state_dict(m_l2.state_dict())

        q = torch.randn(2, 4, 6)
        k = torch.randn(2, 4, 6)
        v = torch.randn(2, 4, 6)
        v[:, :2] *= 25.0  # inject extreme outlier target in chunk 0

        with torch.no_grad():
            y_base = m_l2.nodes["n_ltm"].memory(q[:, 2:].reshape(-1, 6)).reshape(2, 2, 6)
            y_l2 = m_l2(q, k, v)[:, 2:]
            y_huber = m_huber(q, k, v)[:, 2:]
            y_clip = m_clip(q, k, v)[:, 2:]
        # Both Huber loss and grad_clip dampen extreme outlier updates relative to unclipped L2!
        assert (y_huber - y_base).norm() < (y_l2 - y_base).norm()
        assert (y_clip - y_base).norm() < (y_l2 - y_base).norm()

        # Zero-gradient smoothness check with grad_clip enabled (must not produce NaN in outer backward!).
        k0 = torch.zeros(2, 4, 6, requires_grad=True)
        q0 = torch.randn(2, 4, 6, requires_grad=True)
        with torch.no_grad():
            v0 = m_clip.nodes["n_ltm"].memory(k0.detach().reshape(-1, 6)).reshape(2, 4, 6)
        v0 = v0.requires_grad_(True)
        m_clip.zero_grad()
        m_clip(q0, k0, v0).sum().backward()
        assert q0.grad.isfinite().all() and k0.grad.isfinite().all() and v0.grad.isfinite().all()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in m_clip.parameters())

    def test_outer_bptt_gradcheck_float64(self):
        src = """
        def mem(h):
            h = linear(h, 4, name="w1")
            h = silu(h)
            return linear(h, 3, name="w2")
        out = ttt_memory(mem, q, k, v, lr=lr, decay=decay, momentum=mom, chunk_size=2, loss="huber", huber_delta=0.5, grad_clip=1.0, name="ltm")
        """
        plan = resolve(
            src,
            input_shape={
                "q": ("B", 5, 3),
                "k": ("B", 5, 3),
                "v": ("B", 5, 3),
                "lr": ("B", 5, 1),
                "decay": ("B", 5, 1),
                "mom": ("B", 5, 1),
            },
            output_shape=("B", 5, 3),
        )
        model = build(plan, device="cpu", initialization_seed=12).double()
        layer = model.nodes["n_ltm"]
        g = torch.Generator().manual_seed(99)
        q = torch.randn(2, 5, 3, dtype=torch.float64, generator=g, requires_grad=True)
        k = torch.randn(2, 5, 3, dtype=torch.float64, generator=g, requires_grad=True)
        v = torch.randn(2, 5, 3, dtype=torch.float64, generator=g, requires_grad=True)
        lr = torch.sigmoid(torch.randn(2, 5, 1, dtype=torch.float64, generator=g)).detach().requires_grad_(True)
        dc = torch.sigmoid(torch.randn(2, 5, 1, dtype=torch.float64, generator=g)).detach().requires_grad_(True)
        mm = torch.sigmoid(torch.randn(2, 5, 1, dtype=torch.float64, generator=g)).detach().requires_grad_(True)

        assert torch.autograd.gradcheck(
            lambda q_, k_, v_, lr_, dc_, mm_: layer(q_, k_, v_, lr_, dc_, mm_),
            (q, k, v, lr, dc, mm),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )

    @pytest.mark.parametrize("device", DEVICES)
    def test_empty_batch_and_sequence_and_low_precision_cuda(self, device):
        src = """
        def mem(h):
            h = linear(h, 12, name="w1")
            h = silu(h)
            return linear(h, 6, name="w2")
        out = ttt_memory(mem, q, k, v, chunk_size=4, default_momentum=0.2, name="ltm")
        """
        plan = resolve(
            src,
            input_shape={"q": ("B", 8, 8), "k": ("B", 8, 8), "v": ("B", 8, 6)},
            output_shape=("B", 8, 6),
        )
        model = build(plan, device=device, initialization_seed=6)
        layer = model.nodes["n_ltm"]
        # Direct layer call handles empty batch and empty sequence cleanly.
        y_empty_b = layer(
            torch.empty(0, 8, 8, device=device),
            torch.empty(0, 8, 8, device=device),
            torch.empty(0, 8, 6, device=device),
        )
        assert y_empty_b.shape == (0, 8, 6)
        y_empty_t = layer(
            torch.empty(2, 0, 8, device=device),
            torch.empty(2, 0, 8, device=device),
            torch.empty(2, 0, 6, device=device),
        )
        assert y_empty_t.shape == (2, 0, 6)

        # Low-precision bfloat16/float16 forward + outer backward on CUDA.
        if device == "cuda:0":
            for dt_str in ("bfloat16", "float16"):
                p_lp = resolve(
                    src,
                    input_shape={"q": ("B", 8, 8), "k": ("B", 8, 8), "v": ("B", 8, 6)},
                    output_shape=("B", 8, 6),
                    dtype=dt_str,
                )
                m_lp = build(p_lp, device=device, initialization_seed=6)
                tdt = getattr(torch, dt_str)
                q = torch.randn(2, 8, 8, device=device, dtype=tdt, requires_grad=True)
                k = torch.randn(2, 8, 8, device=device, dtype=tdt, requires_grad=True)
                v = torch.randn(2, 8, 6, device=device, dtype=tdt, requires_grad=True)
                y = m_lp(q=q, k=k, v=v)
                assert y.dtype == tdt and y.isfinite().all()
                y.float().square().mean().backward()
                assert q.grad is not None and q.grad.isfinite().all()
                assert all(p.grad is not None and p.grad.isfinite().all() for p in m_lp.parameters())

    @pytest.mark.parametrize("device", DEVICES)
    def test_float16_grad_clip_zero_inner_grad_bptt_finite(self, device):
        # Regression test: float16 grad_clip must upcast norm accumulation to float32
        # so 1e-12 does not underflow to 0 and produce NaN outer BPTT gradients when pred == v.
        src = """
        def mem(h):
            h = linear(h, 8, name="w1")
            h = silu(h)
            return linear(h, 6, name="w2")
        q = linear(x, 6, name="q_proj")
        k = linear(x, 6, name="k_proj")
        v = linear(x, 6, name="v_proj")
        out = ttt_memory(mem, q, k, v, chunk_size=3, grad_clip=1.0, default_lr=0.1, name="ltm")
        """
        plan = resolve(src, input_shape=("B", 6, 6), output_shape=("B", 6, 6), dtype="float16")
        model = build(plan, device=device, initialization_seed=7)
        with torch.no_grad():
            model.nodes["n_v_proj"].weight.zero_()
            model.nodes["n_v_proj"].bias.zero_()
            model.nodes["n_ltm"].memory.nodes["n_w2"].weight.zero_()
            model.nodes["n_ltm"].memory.nodes["n_w2"].bias.zero_()
        gen = _compile_standalone(plan, model, device)

        for mod in (model, gen):
            mod.train()
            mod.zero_grad()
            x = torch.randn(2, 6, 6, device=device, dtype=torch.float16, requires_grad=True)
            y = mod(x)
            assert y.dtype == torch.float16 and y.isfinite().all()
            y.float().sum().backward()
            assert x.grad is not None and x.grad.isfinite().all()
            for name, p in mod.named_parameters():
                assert p.grad is not None and p.grad.isfinite().all(), f"Non-finite float16 grad for {name}"


# ---------------------------------------------------------------------------
# 4. InferenceCache streaming, profiling, alignment, prepare, export, codegen
# ---------------------------------------------------------------------------


class TestStreamingAndEcosystem:
    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("chunk_size", [1, 4])
    def test_inference_cache_streaming_exact_parity(self, device, chunk_size):
        src = f"""
        def mem(h):
            h = linear(h, 12, name="w1")
            h = silu(h)
            return linear(h, 8, name="w2")
        q = linear(x, 8, name="qp")
        k = linear(x, 8, name="kp")
        v = linear(x, 8, name="vp")
        lr = sigmoid(linear(x, 1, name="lrp"))
        dc = sigmoid(linear(x, 1, name="dcp"))
        mm = sigmoid(linear(x, 1, name="mmp"))
        out = ttt_memory(mem, q, k, v, lr=lr, decay=dc, momentum=mm, chunk_size={chunk_size}, loss="l2", name="ltm")
        """
        plan = resolve(src, input_shape=("B", 10, 8), output_shape=("B", 10, 8))
        model = build(plan, device=device, initialization_seed=21).eval()
        x = torch.randn(2, 10, 8, device=device)
        tol = _tol(device)

        with torch.no_grad():
            y_full = model(x)

        # 1. Chunk-aligned streaming (exact kv_cache_bytes match!)
        cache = InferenceCache(max_seq_len=32)
        with torch.no_grad():
            step_outs = []
            for t0 in range(0, 10, chunk_size):
                t1 = min(10, t0 + chunk_size)
                step_outs.append(model(x[:, t0:t1], cache=cache))
                if t1 % chunk_size == 0:
                    # On chunk boundaries, no staging buffer is retained so allocated_bytes == profile().kv_cache_bytes!
                    assert cache.allocated_bytes == plan.profile(batch_size=2).kv_cache_bytes
            y_aligned = torch.cat(step_outs, dim=1)
        torch.testing.assert_close(y_aligned, y_full, **tol)

        # 2. Pure token-by-token streaming under torch.inference_mode()
        cache.reset()
        with torch.inference_mode():
            y_tok = torch.cat([model(x[:, t:t + 1], cache=cache) for t in range(10)], dim=1)
        torch.testing.assert_close(y_tok, y_full, **tol)

        # 3. Arbitrary split (3 + 2 + 4 + 1) via PreparedNetwork!
        prep = model.prepare()
        cache_p = InferenceCache(max_seq_len=32)
        with torch.no_grad():
            y_prep_stream = torch.cat(
                [
                    prep(x[:, 0:3], cache=cache_p),
                    prep(x[:, 3:5], cache=cache_p),
                    prep(x[:, 5:9], cache=cache_p),
                    prep(x[:, 9:10], cache=cache_p),
                ],
                dim=1,
            )
        torch.testing.assert_close(y_prep_stream, y_full, **tol)

    def test_ttt_memory_inside_loop_streaming_and_codegen(self):
        src = """
        def mem(h):
            return linear(h, 8, name="w")

        def step(h):
            q = linear(h, 8, name="qp")
            k = linear(h, 8, name="kp")
            v = linear(h, 8, name="vp")
            y = ttt_memory(mem, q, k, v, chunk_size=2, default_lr=0.1, name="ltm")
            return add(h, y)

        out = loop(step, x, steps=2, name="rec")
        """
        plan = resolve(src, input_shape=("B", 6, 8), output_shape=("B", 6, 8))
        model = build(plan, device="cpu", initialization_seed=15).eval()
        x = torch.randn(2, 6, 8)
        with torch.no_grad():
            y_full = model(x)
            cache = InferenceCache(max_seq_len=16)
            y_stream = torch.cat([model(x[:, t:t + 2], cache=cache) for t in range(0, 6, 2)], dim=1)
        torch.testing.assert_close(y_stream, y_full, atol=1e-5, rtol=1e-5)

        gen = _compile_standalone(plan, model, "cpu").eval()
        with torch.no_grad():
            torch.testing.assert_close(gen(x), y_full, atol=1e-5, rtol=1e-5)

    def test_profile_params_flops_and_kv_cache_bytes(self):
        src_nomom = """
        def mem(h):
            h = linear(h, 16, name="w1")
            h = silu(h)
            return linear(h, 8, name="w2")
        out = ttt_memory(mem, q, k, v, chunk_size=4, default_momentum=0.0, name="ltm")
        """
        src_mom_default = """
        def mem(h):
            h = linear(h, 16, name="w1")
            h = silu(h)
            return linear(h, 8, name="w2")
        out = ttt_memory(mem, q, k, v, chunk_size=4, default_momentum=0.5, name="ltm")
        """
        src_mom_port = """
        def mem(h):
            h = linear(h, 16, name="w1")
            h = silu(h)
            return linear(h, 8, name="w2")
        out = ttt_memory(mem, q, k, v, momentum=mom, chunk_size=4, name="ltm")
        """
        shapes = {"q": ("B", 12, 8), "k": ("B", 12, 8), "v": ("B", 12, 8)}
        p0 = resolve(src_nomom, input_shape=shapes, output_shape=("B", 12, 8))
        p1 = resolve(src_mom_default, input_shape=shapes, output_shape=("B", 12, 8))
        p2 = resolve(src_mom_port, input_shape={**shapes, "mom": ("B", 12, 1)}, output_shape=("B", 12, 8))

        # Body params: w1 (8*16 + 16 = 144) + w2 (16*8 + 8 = 136) = 280
        mem_params = 280
        B, T = 3, 12
        prof0 = p0.profile(batch_size=B)
        prof1 = p1.profile(batch_size=B)
        prof2 = p2.profile(batch_size=B)
        body_prof = p0.nodes[0].body.profile(batch_size=B * T)

        assert prof0.total_parameters == mem_params
        assert prof0.active_parameters == mem_params
        assert prof0.forward_flops == 3 * body_prof.forward_flops
        assert prof0.kv_cache_bytes == B * mem_params * 4
        assert prof1.kv_cache_bytes == 2 * B * mem_params * 4
        assert prof2.kv_cache_bytes == 2 * B * mem_params * 4

    def test_align_plans_and_matched_weight_transfer_across_hyperparams(self):
        src_a = """
        def mem(h):
            h = linear(h, 16, name="w1")
            h = silu(h)
            return linear(h, 8, name="w2")
        out = ttt_memory(mem, x, x, x, chunk_size=4, loss="l2", name="ltm")
        """
        src_b = """
        def mem(h):
            h = linear(h, 16, name="w1")
            h = silu(h)
            return linear(h, 8, name="w2")
        out = ttt_memory(mem, x, x, x, chunk_size=8, loss="huber", huber_delta=0.5, name="ltm")
        """
        pa = resolve(src_a, input_shape=("B", 16, 8), output_shape=("B", 16, 8))
        pb = resolve(src_b, input_shape=("B", 16, 8), output_shape=("B", 16, 8))
        alignment = align_plans(pa, pb)
        assert any(m.source_node == "ltm" and m.target_node == "ltm" for m in alignment.matches)

        ma = build(pa, device="cpu", initialization_seed=31)
        mb = build(pb, device="cpu", initialization_seed=99)
        receipt = load_matched_state_dict(mb, ma.state_dict(), source_plan=pa)
        assert receipt.unmatched_target == ()
        assert receipt.unmatched_source == ()
        assert receipt.matched_param_count == receipt.total_target_param_count
        for k, v in ma.state_dict().items():
            torch.testing.assert_close(mb.state_dict()[k], v)

    @pytest.mark.parametrize("device", DEVICES)
    def test_prepare_export_and_standalone_codegen(self, device):
        src = """
        def mem(h):
            h = linear(h, 12, name="w1")
            h = silu(h)
            return linear(h, 8, name="w2")
        q = linear(x, 8, name="qp")
        k = linear(x, 8, name="kp")
        v = linear(x, 8, name="vp")
        lr = sigmoid(linear(x, 1, name="lrp"))
        out = ttt_memory(mem, q, k, v, lr=lr, chunk_size=3, loss="huber", huber_delta=0.5, grad_clip=1.5, default_decay=0.1, default_momentum=0.4, name="ltm")
        """
        plan = resolve(src, input_shape=("B", 8, 8), output_shape=("B", 8, 8))
        model = build(plan, device=device, initialization_seed=42).eval()
        x = torch.randn(2, 8, 8, device=device)
        tol = _tol(device)

        with torch.no_grad():
            y_ref = model(x)

        # PreparedNetwork (auto + generated; cuda_graph explicitly unsupported!)
        prep_auto = model.prepare(backend="auto")
        prep_gen = model.prepare(backend="generated")
        with torch.no_grad():
            torch.testing.assert_close(prep_auto(x), y_ref, **tol)
            torch.testing.assert_close(prep_gen(x), y_ref, **tol)
        if device == "cuda:0":
            prep_cg = model.prepare(backend="cuda_graph")
            with pytest.raises(HNDLError) as caught:
                with torch.no_grad():
                    prep_cg(x)
            assert caught.value.code == "E_UNSUPPORTED"

        # prepare_for_export (strip_checks=True and False)
        for strip in (True, False):
            exported = prepare_for_export(model, strip_checks=strip)
            with torch.no_grad():
                torch.testing.assert_close(exported(x), y_ref, **tol)

        # Standalone zero-HNDL codegen (forward + backward + inference_mode)
        gen = _compile_standalone(plan, model, device)
        gen.eval()
        with torch.no_grad():
            torch.testing.assert_close(gen(x), y_ref, **tol)
        with torch.inference_mode():
            torch.testing.assert_close(gen(x), y_ref, **tol)

        # Outer backward parity between standalone codegen and HNDL runtime
        model.train()
        gen.train()
        x1 = x.detach().clone().requires_grad_(True)
        x2 = x.detach().clone().requires_grad_(True)
        model.zero_grad()
        gen.zero_grad()
        model(x1).square().mean().backward()
        gen(x2).square().mean().backward()
        torch.testing.assert_close(x2.grad, x1.grad, **tol)
        for (n1, p1), (n2, p2) in zip(model.named_parameters(), gen.named_parameters()):
            assert n1 == n2
            torch.testing.assert_close(p2.grad, p1.grad, **tol)


# ---------------------------------------------------------------------------
# 5. Validation & Error Codes
# ---------------------------------------------------------------------------


class TestValidationAndErrors:
    @pytest.mark.parametrize(
        "src,expected_code",
        [
            ("ttt_memory = linear(8)", "E_SYNTAX"),
            ("def ttt_memory(h):\n    return linear(h, 8)\nout = ttt_memory(x)", "E_SYNTAX"),
            ("def f(ttt_memory):\n    return linear(ttt_memory, 8)\nout = f(x)", "E_SYNTAX"),
            ("def f(h):\n    return ttt_memory(f, h, h, h)\nout = f(x)", "E_SYNTAX"),
            ("def m(h):\n    return linear(h, 8)\nout = ttt_memory(m, x, x, x, chunk_size=0)", "E_ARGUMENT"),
            ("def m(h):\n    return linear(h, 8)\nout = ttt_memory(m, x, x, x, loss='cosine')", "E_ARGUMENT"),
            ("def m(h):\n    return linear(h, 8)\nout = ttt_memory(m, x, x, x, huber_delta=0.0)", "E_ARGUMENT"),
            ("def m(h):\n    return linear(h, 8)\nout = ttt_memory(m, x, x, x, grad_clip=-1.0)", "E_ARGUMENT"),
            ("def m(h):\n    return linear(h, 8)\nout = ttt_memory(m, x, x, x, default_lr=-0.1)", "E_ARGUMENT"),
            ("def m(h):\n    return linear(h, 8)\nout = ttt_memory(m, x, x, x, default_decay=1.5)", "E_ARGUMENT"),
            ("def m(h):\n    return linear(h, 8)\nout = ttt_memory(m, x, x, x, default_momentum=-0.2)", "E_ARGUMENT"),
            ("def m(h):\n    return linear(h, 8)\nout = ttt_memory(m, x, x, x, bad_kw=1)", "E_ARGUMENT"),
            ("def m(h):\n    return linear(h, 8)\nout = ttt_memory(m, x, x)", "E_ARGUMENT"),
            ("def m(h):\n    return linear(h, 8)\nout = ttt_memory(m, x, x, x, q=x)", "E_BINDING"),
            ("out = ttt_memory(undefined_macro, x, x, x)", "E_NAME"),
            # Forbidden body ops
            ("def m(h):\n    return silu(h)\nout = ttt_memory(m, x, x, x)", "E_CONSTRAINT"),
            ("def m(h):\n    h = linear(h, 8)\n    return batch_norm(h)\nout = ttt_memory(m, x, x, x)", "E_UNSUPPORTED"),
            ("def m(h):\n    h = linear(h, 8)\n    return dropout(h, 0.1)\nout = ttt_memory(m, x, x, x)", "E_UNSUPPORTED"),
            ("def m(h):\n    return linear(h, 8, spectral_norm=True)\nout = ttt_memory(m, x, x, x)", "E_UNSUPPORTED"),
            ("def m(h):\n    return moe(h, experts=2, hidden=8)\nout = ttt_memory(m, x, x, x)", "E_UNSUPPORTED"),
            ("def inner(h):\n    return linear(h, 8)\ndef m(h):\n    return loop(inner, h, steps=2)\nout = ttt_memory(m, x, x, x)", "E_UNSUPPORTED"),
        ],
    )
    def test_dsl_validation_errors(self, src, expected_code):
        with pytest.raises(HNDLError) as caught:
            resolve(src, input_shape=("B", 6, 8), output_shape=("B", 6, 8))
        assert caught.value.code == expected_code

    def test_shape_and_dtype_and_reserved_port_errors(self):
        src = "def m(h):\n    return linear(h, 8)\nout = ttt_memory(m, q, k, v, lr=lr)"
        # Gate trailing dim != 1
        with pytest.raises(HNDLError) as c1:
            resolve(
                src,
                input_shape={"q": ("B", 6, 8), "k": ("B", 6, 8), "v": ("B", 6, 8), "lr": ("B", 6, 2)},
                output_shape=("B", 6, 8),
            )
        assert c1.value.code == "E_CONSTRAINT"

        # Rank-2 input rejected
        with pytest.raises(HNDLError) as c2:
            resolve(
                "def m(h):\n    return linear(h, 8)\nout = ttt_memory(m, x, x, x)",
                input_shape=("B", 8),
                output_shape=("B", 8),
            )
        assert c2.value.code == "E_CONSTRAINT"

        # Non-compute input dtype rejected
        with pytest.raises(HNDLError) as c3:
            resolve(
                "def m(h):\n    return linear(h, 8)\nout = ttt_memory(m, x, x, x)",
                input_shape=("B", 6, 8),
                output_shape=("B", 6, 8),
                input_dtype="int64",
            )
        assert c3.value.code == "E_DTYPE"

        # Reserved external port name ttt_memory rejected in Python capture / resolver
        with pytest.raises(HNDLError) as c4:
            resolve_callable(
                lambda ttt_memory: ops.linear(ttt_memory, 8),
                input_shape={"ttt_memory": ("B", 8)},
                output_shape=("B", 8),
            )
        assert c4.value.code == "E_NAME"

        # Operator alias colliding with ttt_memory rejected
        reg = Registry()

        @reg.operator("ttt_memory", shape="x[B,D] -> out[B,D]", summary="Bad.")
        class _Bad(torch.nn.Module):
            def forward(self, x):
                return x

        with pytest.raises(HNDLError) as c5:
            resolve("ttt_memory(x)", input_shape=("B", 8), output_shape=("B", 8), registry=reg)
        assert c5.value.code == "E_NAME"

    def test_parameterless_layer_norm_affine_false_rejected_at_build(self):
        src = """
        def m(h):
            return layer_norm(h, affine=False)
        out = ttt_memory(m, x, x, x)
        """
        plan = resolve(src, input_shape=("B", 6, 8), output_shape=("B", 6, 8))
        with pytest.raises(HNDLError) as caught:
            build(plan, device="cpu")
        assert caught.value.code == "E_CONSTRAINT"
