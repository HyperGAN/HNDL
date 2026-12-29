"""Comprehensive CPU & CUDA tests for higher-order route(...) deterministic dispatch (route_block@1)."""

from __future__ import annotations

import copy
import json

import pytest
import torch
import torch.autograd.forward_ad as fwAD

from hndl import (
    HNDLError,
    ResolvedPlan,
    align_plans,
    ops,
    prepare_for_export,
    resolve,
    resolve_callable,
)
from hndl.inference import InferenceCache
from hndl.torch import (
    LoopModule,
    RouteBlockModule,
    build,
    load_matched_state_dict,
    network,
    network_from_callable,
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


def _dense_route_oracle(
    module: RouteBlockModule,
    x: torch.Tensor,
    route_ids: torch.Tensor,
    *consts: torch.Tensor,
):
    if module.granularity == "token":
        is_3d = x.ndim == 3
        if is_3d:
            b, t, d = x.shape
            n = b * t
            flat_x = x.reshape(n, d)
            flat_ids = route_ids.reshape(n)
            flat_consts = tuple(
                c.reshape(n, c.shape[-1])
                if per_tok
                else c.unsqueeze(1).expand(b, t, c.shape[-1]).reshape(n, c.shape[-1])
                for c, per_tok in zip(consts, module._const_per_token)
            )
        else:
            b = x.shape[0]
            t = None
            n = b
            flat_x = x
            flat_ids = route_ids.reshape(n)
            flat_consts = consts
    else:
        t = None
        n = x.shape[0]
        flat_x = x
        flat_ids = route_ids.reshape(n)
        flat_consts = consts

    outs = None
    for m, branch in enumerate(module.branches):
        raw = branch._execute((flat_x, *flat_consts), single=module._single_out)
        b_outs = (raw,) if module._single_out else tuple(raw[k] for k in module._branch_out_keys)
        mask = flat_ids == m
        if outs is None:
            outs = [
                y * mask.reshape((n,) + (1,) * (y.ndim - 1)).to(y.dtype)
                for y in b_outs
            ]
        else:
            for k, y in enumerate(b_outs):
                outs[k] = outs[k] + y * mask.reshape((n,) + (1,) * (y.ndim - 1)).to(y.dtype)
    if t is not None:
        outs = [o.reshape(b, t, *o.shape[1:]) for o in outs]
    return outs[0] if module._single_out else tuple(outs)


# ==============================================================================
# Empty Inputs, Heterogeneous Branches, Multi-Output, Sparse Skipping & Dense Parity
# ==============================================================================


@pytest.mark.parametrize("dispatch", ["sparse", "dense"])
@pytest.mark.parametrize(
    "granularity,x_shape,ids_shape",
    [
        ("token", (0, 16), (0, 1)),
        ("token", (0, 4, 16), (0, 4)),
        ("token", (2, 0, 16), (2, 0)),
        ("sample", (0, 4, 16), (0, 1)),
    ],
)
def test_empty_route_uses_branch_output_shape(granularity, x_shape, ids_shape, dispatch):
    src = f"""
    def br0(h):
        return relu(linear(h, 12))

    def br1(h):
        return linear(silu(linear(h, 20)), 12)

    out = route((br0, br1), x, route_ids, granularity="{granularity}", name="r")
    """
    prefix = ("B", 4) if len(x_shape) == 3 else ("B",)
    id_contract = ("B", 4) if (granularity == "token" and len(x_shape) == 3) else ("B", 1)
    plan = resolve(
        src,
        input_shape={"x": (*prefix, 16), "route_ids": id_contract},
        input_dtype={"route_ids": "int64"},
        output_shape=(*prefix, 12),
    )
    layer = build(plan, device="cpu")["r"]
    layer.configure_dispatch(dispatch)
    _, standalone = _exec_standalone(plan)
    standalone.nodes["n_r"].configure_dispatch(dispatch)
    for mod in (layer, standalone):
        x = torch.randn(x_shape, requires_grad=True)
        ids = torch.zeros(ids_shape, dtype=torch.int64)
        y = mod(x, ids)
        assert y.shape == (*x_shape[:-1], 12)
        assert y.dtype == x.dtype and y.device == x.device
        y.sum().backward()
        assert x.grad is not None and x.grad.shape == x.shape
        assert all(p.grad is None for p in mod.parameters())


@pytest.mark.parametrize("plan_dtype,expected_torch_dtype", [
    ("bfloat16", torch.bfloat16),
    ("float16", torch.float16),
])
def test_empty_route_preserves_branch_output_dtype_for_integer_inputs(plan_dtype, expected_torch_dtype):
    src = """
    def text_emb(tok):
        return embedding(tok, 16, 12, name="emb")

    def img_emb(tok):
        return embedding(tok, 16, 12, name="emb")

    out = route((text_emb, img_emb), x, route_ids, granularity="sample", name="embed")
    """
    plan = resolve(
        src,
        input_shape={"x": ("B", 4), "route_ids": ("B", 1)},
        input_dtype={"x": "int64", "route_ids": "int64"},
        output_shape=("B", 4, 12),
        dtype=plan_dtype,
    )
    layer = build(plan, device="cpu")["embed"]
    _, standalone = _exec_standalone(plan)
    empty_x = torch.empty((0, 4), dtype=torch.int64)
    empty_ids = torch.empty((0, 1), dtype=torch.int64)
    for mod in (layer, standalone):
        y = mod(empty_x, empty_ids)
        assert y.shape == (0, 4, 12)
        assert y.dtype == expected_torch_dtype
    # Also verify standalone tracks dtype changes after .double()
    standalone_f64 = standalone.double()
    y64 = standalone_f64(empty_x, empty_ids)
    assert y64.shape == (0, 4, 12) and y64.dtype == torch.float64


class TestTokenLevelRoute:
    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("ids_dtype", ["int64", "int32"])
    def test_heterogeneous_branches_sparse_dense_parity_and_gradients(self, device, ids_dtype):
        src = """
        def text_branch(h):
            h = rms_norm(h, name="norm")
            return swiglu(h, 48, bias=False, name="ffn")

        def image_branch(h):
            h = layer_norm(h, name="norm")
            h = silu(linear(h, 32, name="up"))
            return linear(h, 16, name="down")

        def speech_branch(h):
            return linear(gelu(linear(h, 24, name="l1")), 16, name="l2")

        out = route((text_branch, image_branch, speech_branch), x, modality_ids, granularity="token", name="modal")
        """
        plan = resolve(
            src,
            input_shape={"x": ("B", 8, 16), "modality_ids": ("B", 8)},
            input_dtype={"modality_ids": ids_dtype},
            output_shape=("B", 8, 16),
        )
        assert plan.schema_version == 2
        assert plan.nodes[0].op == "route_block@1"
        assert plan.nodes[0].branches is not None and len(plan.nodes[0].branches) == 3

        model = build(plan, device=device, initialization_seed=17)
        layer = model["modal"]
        assert isinstance(layer, RouteBlockModule)
        # Verify truly heterogeneous branch parameter counts!
        branch_counts = [sum(p.numel() for p in b.parameters()) for b in layer.branches]
        assert len(set(branch_counts)) == 3

        torch_ids_dtype = getattr(torch, ids_dtype)
        torch.manual_seed(5)
        x_base = torch.randn(2, 8, 16, device=device)
        ids = torch.tensor(
            [[0, 0, 1, 1, 2, 2, 0, 1], [2, 1, 0, 2, 1, 0, 2, 1]],
            device=device,
            dtype=torch_ids_dtype,
        )
        w = torch.randn(2, 8, 16, device=device)

        # Sparse forward + backward
        layer.configure_dispatch("sparse")
        x_sp = x_base.clone().requires_grad_()
        y_sp = model(x=x_sp, modality_ids=ids)["output"]
        (y_sp * w).sum().backward()
        grad_x_sp = x_sp.grad.clone()
        grads_sp = [p.grad.clone() for p in model.parameters()]

        # Dense forward + backward
        model.zero_grad()
        layer.configure_dispatch("dense")
        x_dn = x_base.clone().requires_grad_()
        y_dn = model(x=x_dn, modality_ids=ids)["output"]
        (y_dn * w).sum().backward()
        grad_x_dn = x_dn.grad.clone()
        grads_dn = [p.grad.clone() for p in model.parameters()]

        tol = {"atol": 1e-5, "rtol": 1e-4} if device == "cuda:0" else {"atol": 1e-6, "rtol": 1e-5}
        torch.testing.assert_close(y_sp, y_dn, **tol)
        torch.testing.assert_close(grad_x_sp, grad_x_dn, **tol)
        for g_s, g_d in zip(grads_sp, grads_dn):
            torch.testing.assert_close(g_s, g_d, **tol)

        with torch.no_grad():
            oracle = _dense_route_oracle(layer, x_base, ids)
            torch.testing.assert_close(y_sp.detach(), oracle, **tol)

    def test_sparse_skipping_zero_flops_on_absent_branches(self):
        src = """
        def b0(h):
            return linear(h, 16, name="p")

        def b1(h):
            return linear(silu(linear(h, 32)), 16, name="p")

        def b2(h):
            return swiglu(h, 24, name="p")

        out = route((b0, b1, b2), x, route_ids, name="r")
        """
        model = network(
            src,
            input_shape={"x": ("B", 6, 16), "route_ids": ("B", 6)},
            input_dtype={"route_ids": "int64"},
            output_shape=("B", 6, 16),
            device="cpu",
            initialization_seed=9,
        )
        layer = model["r"]
        calls = [0, 0, 0]
        handles = []
        for idx, branch in enumerate(layer.branches):
            def _make(i):
                def _hook(_m, _inp, _out):
                    calls[i] += 1
                return _hook
            handles.append(branch["p"].register_forward_hook(_make(idx)))
        try:
            x = torch.randn(2, 6, 16, requires_grad=True)
            # Only branch 0 and branch 2 are present; branch 1 is completely absent!
            ids = torch.tensor([[0, 0, 2, 0, 2, 0], [2, 2, 0, 2, 0, 2]], dtype=torch.int64)
            y = model(x=x, route_ids=ids)
            y.square().mean().backward()
        finally:
            for h in handles:
                h.remove()

        assert calls == [1, 0, 1]
        for idx in (0, 2):
            assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in layer.branches[idx].parameters())
        assert all(p.grad is None for p in layer.branches[1].parameters())

        # Verify sparse output matches dense output even when branch 1 is absent!
        with torch.no_grad():
            y_sparse = model(x=x.detach(), route_ids=ids)
            layer.configure_dispatch("dense")
            y_dense = model(x=x.detach(), route_ids=ids)
            torch.testing.assert_close(y_sparse, y_dense, atol=1e-6, rtol=1e-5)

    def test_multi_output_tuple_and_dict_branches_with_bidirectional_inference(self):
        # Tuple multi-output: branch 1 omits linear dims, inferred from branch 0 & outer contract!
        src_tuple = """
        def br0(h):
            h = rms_norm(h)
            return linear(h, 32), linear(h, 16), linear(h, 16)

        def br1(h):
            h = layer_norm(h)
            return linear(h), linear(h), linear(h)

        q, k, v = route((br0, br1), x, route_ids, name="qkv")
        out = sdpa(q, k, v, 4, kv_heads=2, causal=True)
        """
        plan_t = resolve(
            src_tuple,
            input_shape={"x": ("B", 6, 32), "route_ids": ("B", 6)},
            input_dtype={"route_ids": "int64"},
            output_shape=("B", 6, 32),
        )
        assert plan_t.nodes[0].outputs == ("out0", "out1", "out2")
        assert plan_t.nodes[0].output_shapes["out0"] == ("B", 6, 32)
        assert plan_t.nodes[0].output_shapes["out1"] == ("B", 6, 16)
        assert plan_t.nodes[0].output_shapes["out2"] == ("B", 6, 16)

        # Dict multi-output with reversed key order in branch 1 (canonicalized to branch 0 order!)
        src_dict = """
        def br0(h):
            return {"q": linear(h, 32), "k": linear(h, 16), "v": linear(h, 16)}

        def br1(h):
            return {"v": linear(h, 16), "q": linear(h, 32), "k": linear(h, 16)}

        q, k, v = route([br0, br1], x, route_ids, name="qkv")
        out = sdpa(q, k, v, 4, kv_heads=2, causal=True)
        """
        plan_d = resolve(
            src_dict,
            input_shape={"x": ("B", 6, 32), "route_ids": ("B", 6)},
            input_dtype={"route_ids": "int64"},
            output_shape=("B", 6, 32),
        )
        assert plan_d.nodes[0].outputs == ("q", "k", "v")

        for pl in (plan_t, plan_d):
            assert ResolvedPlan.from_json(pl.to_json()).semantic_digest == pl.semantic_digest
            m = build(pl, device="cpu", initialization_seed=11)
            x = torch.randn(2, 6, 32, requires_grad=True)
            ids = torch.tensor([[0, 1, 0, 1, 0, 1], [1, 1, 0, 0, 1, 0]], dtype=torch.int64)
            y = m(x=x, route_ids=ids)["output"]
            y.square().mean().backward()
            assert x.grad is not None and torch.isfinite(x.grad).all()
            # Dense vs sparse vs standalone codegen parity
            m.eval()
            _, sa = _exec_standalone(pl)
            sa.load_state_dict(m.state_dict(), strict=True)
            sa.eval()
            with torch.no_grad():
                ref = m(x=x.detach(), route_ids=ids)["output"]
                torch.testing.assert_close(sa(x.detach(), ids), ref, atol=1e-5, rtol=1e-5)
                m["qkv"].configure_dispatch("dense")
                torch.testing.assert_close(m(x=x.detach(), route_ids=ids)["output"], ref, atol=1e-5, rtol=1e-5)

    def test_token_const_per_sample_and_per_token_and_rank2(self):
        src = """
        def br0(h, c):
            return linear(add(h, linear(c, 16)), 20)

        def br1(h, c):
            return linear(mul(h, sigmoid(linear(c, 16))), 20)

        out = route((br0, br1), x, route_ids, const={"c": cond}, granularity="token", name="rc")
        """
        # Per-sample cond [B, 10]
        plan_s = resolve(
            src,
            input_shape={"x": ("B", 5, 16), "route_ids": ("B", 5), "cond": ("B", 10)},
            input_dtype={"route_ids": "int64"},
            output_shape=("B", 5, 20),
        )
        # Per-token cond [B, 5, 10]
        plan_t = resolve(
            src,
            input_shape={"x": ("B", 5, 16), "route_ids": ("B", 5), "cond": ("B", 5, 10)},
            input_dtype={"route_ids": "int64"},
            output_shape=("B", 5, 20),
        )
        # Rank-2 x [B, 16], route_ids [B, 1], cond [B, 10]
        plan_r2 = resolve(
            src,
            input_shape={"x": ("B", 16), "route_ids": ("B", 1), "cond": ("B", 10)},
            input_dtype={"route_ids": "int64"},
            output_shape=("B", 20),
        )
        for pl, x_s, ids_t, cond_s in (
            (plan_s, (2, 5, 16), torch.tensor([[0, 1, 0, 1, 0], [1, 0, 1, 0, 1]]), (2, 10)),
            (plan_t, (2, 5, 16), torch.tensor([[0, 1, 0, 1, 0], [1, 0, 1, 0, 1]]), (2, 5, 10)),
            (plan_r2, (4, 16), torch.tensor([[0], [1], [0], [1]]), (4, 10)),
        ):
            m = build(pl, device="cpu", initialization_seed=7)
            x = torch.randn(*x_s, requires_grad=True)
            cond = torch.randn(*cond_s, requires_grad=True)
            y = m(x=x, route_ids=ids_t, cond=cond)["output"]
            y.square().mean().backward()
            assert x.grad is not None and cond.grad is not None and cond.grad.abs().sum() > 0

            with torch.no_grad():
                ref = _dense_route_oracle(m["rc"], x.detach(), ids_t, cond.detach())
                torch.testing.assert_close(y.detach(), ref, atol=1e-5, rtol=1e-5)
                _, sa = _exec_standalone(pl)
                sa.load_state_dict(m.state_dict(), strict=True)
                torch.testing.assert_close(sa(x.detach(), ids_t, cond.detach()), ref, atol=1e-5, rtol=1e-5)

    def test_integer_token_id_routing_modality_embeddings(self):
        src = """
        def text_emb(tok):
            return embedding(tok, 16, 12, name="emb")

        def img_emb(tok):
            return embedding(tok, 16, 12, name="emb")

        out = route((text_emb, img_emb), x, modality_ids, granularity="sample", name="embed")
        """
        plan = resolve(
            src,
            input_shape={"x": ("B", 6), "modality_ids": ("B", 1)},
            input_dtype={"x": "int64", "modality_ids": "int64"},
            output_shape=("B", 6, 12),
        )
        m = build(plan, device="cpu", initialization_seed=3)
        toks = torch.randint(0, 16, (3, 6), dtype=torch.int64)
        ids = torch.tensor([[0], [1], [0]], dtype=torch.int64)
        y_sp = m(x=toks, modality_ids=ids)["output"]
        assert y_sp.shape == (3, 6, 12) and y_sp.dtype == torch.float32
        m["embed"].configure_dispatch("dense")
        y_dn = m(x=toks, modality_ids=ids)["output"]
        torch.testing.assert_close(y_sp, y_dn, atol=0, rtol=0)


# ==============================================================================
# Sample-Level Route (Rank-2, Rank-3, Rank-4 Image Tensors, Fixed Batch, Const)
# ==============================================================================


class TestSampleLevelRoute:
    def test_sample_4d_image_heterogeneous_conv_branches(self):
        src = """
        def fast_conv(h):
            return silu(conv(h, 12, kernel_size=3, stride=2, padding=1))

        def deep_conv(h):
            h = silu(conv(h, 16, kernel_size=3, stride=2, padding=1))
            return conv(h, 12, kernel_size=1)

        out = route((fast_conv, deep_conv), x, route_ids, granularity="sample", name="img_route")
        """
        plan = resolve(
            src,
            input_shape={"x": ("B", 8, 8, 8), "route_ids": ("B", 1)},
            input_dtype={"route_ids": "int64"},
            output_shape=("B", 12, 4, 4),
        )
        model = build(plan, device="cpu", initialization_seed=5)
        x = torch.randn(4, 8, 8, 8, requires_grad=True)
        ids = torch.tensor([[0], [1], [1], [0]], dtype=torch.int64)
        y = model(x=x, route_ids=ids)["output"]
        assert y.shape == (4, 12, 4, 4)
        with torch.no_grad():
            ref = _dense_route_oracle(model["img_route"], x.detach(), ids)
            torch.testing.assert_close(y.detach(), ref, atol=1e-5, rtol=1e-5)
        y.square().mean().backward()
        assert x.grad is not None and x.grad.abs().sum() > 0

        # Static export + torch.export on 4D sample route
        model.eval()
        exp = prepare_for_export(model, {"x": x.detach(), "route_ids": ids})
        with torch.no_grad():
            torch.testing.assert_close(exp(x.detach(), ids), model(x=x.detach(), route_ids=ids)["output"], atol=1e-5, rtol=1e-5)
            ep = torch.export.export(exp, (x.detach(), ids), strict=False)
            torch.testing.assert_close(ep.module()(x.detach(), ids), model(x=x.detach(), route_ids=ids)["output"], atol=1e-5, rtol=1e-5)

    def test_sample_const_conditioning_and_fixed_batch(self):
        src = """
        def cross_a(h, c):
            return cross_attention(h, c, 4)

        def cross_b(h, c):
            h = rms_norm(h)
            return cross_attention(h, c, 4)

        out = route((cross_a, cross_b), x, route_ids, const={"c": cond}, granularity="sample", name="ca")
        """
        plan = resolve(
            src,
            input_shape={"x": (3, 6, 16), "route_ids": (3, 1), "cond": (3, 4, 16)},
            input_dtype={"route_ids": "int64"},
            output_shape=(3, 6, 16),
        )
        m = build(plan, device="cpu", initialization_seed=8)
        x = torch.randn(3, 6, 16, requires_grad=True)
        ids = torch.tensor([[0], [1], [0]], dtype=torch.int64)
        cond = torch.randn(3, 4, 16, requires_grad=True)
        y = m(x=x, route_ids=ids, cond=cond)["output"]
        assert y.shape == (3, 6, 16)
        with torch.no_grad():
            torch.testing.assert_close(y.detach(), _dense_route_oracle(m["ca"], x.detach(), ids, cond.detach()), atol=1e-5, rtol=1e-5)
        y.square().mean().backward()
        assert x.grad is not None and cond.grad is not None and cond.grad.abs().sum() > 0


# ==============================================================================
# Composition with loop() (Both Directions!) and Unrolled for Loops
# ==============================================================================


class TestLoopComposition:
    def test_route_inside_loop_shared_weights_override_and_codegen(self):
        src = """
        def br0(h):
            return swiglu(rms_norm(h), 32, bias=False)

        def br1(h):
            return feed_forward(rms_norm(h), 24, bias=False)

        def step(h, ids):
            d = route((br0, br1), h, ids, granularity="token", name="modal")
            return add(h, d)

        out = loop(step, x, const={"ids": modality_ids}, steps=3, name="core")
        """
        plan = resolve(
            src,
            input_shape={"x": ("B", 6, 16), "modality_ids": ("B", 6)},
            input_dtype={"modality_ids": "int64"},
            output_shape=("B", 6, 16),
        )
        assert plan.schema_version == 2
        assert plan.nodes[0].op == "loop@1"
        assert plan.nodes[0].body.schema_version == 2
        assert plan.nodes[0].body.nodes[0].op == "route_block@1"
        assert ResolvedPlan.from_json(plan.to_json()).to_json() == plan.to_json()

        model = network(
            src,
            input_shape={"x": ("B", 6, 16), "modality_ids": ("B", 6)},
            input_dtype={"modality_ids": "int64"},
            output_shape=("B", 6, 16),
            device="cpu",
            initialization_seed=19,
        )
        loop_mod = model["core"]
        assert isinstance(loop_mod, LoopModule)
        route_mod = loop_mod.body["modal"]
        assert isinstance(route_mod, RouteBlockModule)

        # Shared parameters across all 3 loop iterations
        expected_params = sum(p.numel() for p in route_mod.parameters())
        assert sum(p.numel() for p in model.parameters()) == expected_params
        prof3 = plan.profile(batch_size=2)
        prof5 = plan.profile(batch_size=2, loop_steps=5)
        assert prof3.total_parameters == expected_params
        assert prof5.total_parameters == expected_params
        assert prof5.forward_flops > prof3.forward_flops

        x = torch.randn(2, 6, 16, requires_grad=True)
        ids = torch.tensor([[0, 0, 1, 1, 0, 1], [1, 0, 1, 0, 0, 1]], dtype=torch.int64)
        trace: dict = {}
        y3 = model(x=x, modality_ids=ids, loop_trace=trace)
        assert len(trace["core"]) == 3
        y3.square().mean().backward()
        assert x.grad is not None and x.grad.abs().sum() > 0

        with torch.no_grad():
            y2 = model(x=x.detach(), modality_ids=ids, loop_steps=2)
            y5 = model(x=x.detach(), modality_ids=ids, loop_steps=5)
            assert not torch.allclose(y2, y3.detach())
            assert not torch.allclose(y3.detach(), y5)

        _, sa = _exec_standalone(plan)
        sa.load_state_dict(model.state_dict(), strict=True)
        with torch.no_grad():
            torch.testing.assert_close(sa(x.detach(), ids), model(x=x.detach(), modality_ids=ids), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(sa(x.detach(), ids, loop_steps=2), y2, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(sa(x.detach(), ids, loop_steps=5), y5, atol=1e-5, rtol=1e-5)

    def test_loop_inside_heterogeneous_route_branch(self):
        src = """
        def inner_step(h):
            return add(h, tanh(linear(h, 16)))

        def looped_branch(h):
            return loop(inner_step, h, steps=3, name="inner_loop")

        def shallow_branch(h):
            return silu(linear(h, 16))

        out = route((looped_branch, shallow_branch), x, route_ids, granularity="sample", name="routed")
        """
        plan = resolve(
            src,
            input_shape={"x": ("B", 16), "route_ids": ("B", 1)},
            input_dtype={"route_ids": "int64"},
            output_shape=("B", 16),
        )
        assert plan.schema_version == 2
        assert plan.nodes[0].branches[0].schema_version == 2
        assert plan.nodes[0].branches[1].schema_version == 1
        saved = plan.to_json()
        restored = ResolvedPlan.from_json(saved)
        assert restored.to_json() == saved

        model = network(
            src,
            input_shape={"x": ("B", 16), "route_ids": ("B", 1)},
            input_dtype={"route_ids": "int64"},
            output_shape=("B", 16),
            device="cpu",
            initialization_seed=14,
        )
        prof3 = plan.profile(batch_size=2)
        prof5 = plan.profile(batch_size=2, loop_steps=5)
        assert prof3.total_parameters == sum(p.numel() for p in model.parameters())
        assert prof5.forward_flops > prof3.forward_flops

        x = torch.randn(4, 16, requires_grad=True)
        ids = torch.tensor([[0], [1], [0], [1]], dtype=torch.int64)
        y3 = model(x=x, route_ids=ids)
        y3.square().mean().backward()
        assert x.grad is not None and x.grad.abs().sum() > 0

        with torch.no_grad():
            y5 = model(x=x.detach(), route_ids=ids, loop_steps=5)
            y5_dict = model(x=x.detach(), route_ids=ids, loop_steps={"inner_loop": 5})
            torch.testing.assert_close(y5, y5_dict)
            assert not torch.allclose(y3.detach(), y5)
            # Shallow samples (ids == 1) are unaffected by loop_steps override!
            torch.testing.assert_close(y3.detach()[1], y5[1])

        _, sa = _exec_standalone(restored)
        sa.load_state_dict(model.state_dict(), strict=True)
        with torch.no_grad():
            torch.testing.assert_close(sa(x.detach(), ids), model(x=x.detach(), route_ids=ids), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(sa(x.detach(), ids, loop_steps=5), y5, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(sa(x.detach(), ids, loop_steps={"inner_loop": 5}), y5, atol=1e-5, rtol=1e-5)


# ==============================================================================
# Forward-mode AD (fwAD), Static Export Hygiene & torch.compile(fullgraph=True)
# ==============================================================================


class TestForwardADExportAndCompile:
    @pytest.mark.parametrize("dispatch", ["sparse", "dense"])
    @pytest.mark.parametrize("granularity", ["token", "sample"])
    def test_exact_fwad_and_r1_double_backward(self, dispatch, granularity):
        src = f"""
        def b0(h):
            return linear(silu(linear(h, 20)), 12, bias=False)

        def b1(h):
            return swiglu(h, 16, bias=False)

        out = route((b0, b1), x, route_ids, granularity="{granularity}", name="r")
        """
        ids_shape = ("B", 4) if granularity == "token" else ("B", 1)
        model = network(
            src,
            input_shape={"x": ("B", 4, 12), "route_ids": ids_shape},
            input_dtype={"route_ids": "int64"},
            output_shape=("B", 4, 12),
            device="cpu",
            initialization_seed=23,
        ).double()
        model["r"].configure_dispatch(dispatch)

        x = torch.randn(2, 4, 12, dtype=torch.float64)
        v = torch.randn_like(x)
        u = torch.randn_like(x)
        ids = (
            torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=torch.int64)
            if granularity == "token"
            else torch.tensor([[0], [1]], dtype=torch.int64)
        )

        with fwAD.dual_level():
            y_p, y_t = fwAD.unpack_dual(model(x=fwAD.make_dual(x, v), route_ids=ids))

        eps = 1e-6
        with torch.no_grad():
            fd = (model(x=x + eps * v, route_ids=ids) - model(x=x - eps * v, route_ids=ids)) / (2 * eps)
        torch.testing.assert_close(y_t, fd, rtol=1e-6, atol=1e-7)

        x_req = x.clone().requires_grad_(True)
        y_rev = model(x=x_req, route_ids=ids)
        (jtu,) = torch.autograd.grad((y_rev * u).sum(), x_req, create_graph=True)
        torch.testing.assert_close((u * y_t).sum(), (jtu * v).sum(), rtol=1e-10, atol=1e-10)

        model.zero_grad()
        y_t.square().mean().backward()
        fwad_grads = [p.grad.clone() for p in model.parameters()]
        assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in fwad_grads)

        model.zero_grad()
        x_req2 = x.clone().requires_grad_(True)
        y_rev2 = model(x=x_req2, route_ids=ids)
        w = torch.zeros_like(y_rev2, requires_grad=True)
        (g_x2,) = torch.autograd.grad((y_rev2 * w).sum(), x_req2, create_graph=True)
        (jv_ref,) = torch.autograd.grad((g_x2 * v).sum(), w, create_graph=True)
        jv_ref.square().mean().backward()
        ref_grads = [p.grad.clone() for p in model.parameters()]
        for g_fw, g_r in zip(fwad_grads, ref_grads):
            torch.testing.assert_close(g_fw, g_r, rtol=1e-9, atol=1e-9)

    def test_prepare_for_export_hygiene_and_dynamic_batch(self):
        src = """
        def b0(h):
            h = rms_norm(h)
            return linear(h, 24), linear(h, 12), linear(h, 12)

        def b1(h):
            h = layer_norm(h)
            return linear(h, 24), linear(h, 12), linear(h, 12)

        q, k, v = route((b0, b1), x, route_ids, name="qkv")
        y = sdpa(q, k, v, 4, kv_heads=2, causal=True)
        out = linear(dropout(y, 0.1, name="drop"), 24)
        """
        model = network(
            src,
            input_shape={"x": ("B", 8, 24), "route_ids": ("B", 8)},
            input_dtype={"route_ids": "int64"},
            output_shape=("B", 8, 24),
            device="cpu",
            initialization_seed=31,
        ).eval()
        x = torch.randn(2, 8, 24)
        ids = torch.tensor([[0, 0, 1, 1, 0, 1, 0, 1], [1, 1, 0, 0, 1, 0, 1, 0]], dtype=torch.int64)
        export_mod = prepare_for_export(model, {"x": x, "route_ids": ids})

        # Original model stays in auto/sparse dispatch (non-mutating)
        assert model["qkv"]._dispatch == "auto"
        assert export_mod["qkv"]._dispatch == "dense"

        batch_dim = torch.export.Dim("batch", min=1)
        with torch.no_grad():
            ep = torch.export.export(
                export_mod,
                (x, ids),
                dynamic_shapes={"x": {0: batch_dim}, "route_ids": {0: batch_dim}},
                strict=False,
            )
        ops_present = {str(n.target) for n in ep.graph.nodes if n.op == "call_function"}
        assert not (ops_present & FORBIDDEN_EXPORT_OPS), f"Forbidden ops: {sorted(ops_present & FORBIDDEN_EXPORT_OPS)}"

        for bs in (1, 3):
            xt = torch.randn(bs, 8, 24)
            idst = torch.randint(0, 2, (bs, 8), dtype=torch.int64)
            with torch.no_grad():
                torch.testing.assert_close(ep.module()(xt, idst), model(x=xt, route_ids=idst), atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("device", DEVICES)
    def test_torch_compile_fullgraph_true(self, device):
        src = """
        def b0(h):
            return swiglu(rms_norm(h), 32, bias=False)

        def b1(h):
            return feed_forward(rms_norm(h), 24, bias=False)

        out = route((b0, b1), x, route_ids, name="r")
        """
        model = network(
            src,
            input_shape={"x": ("B", 8, 16), "route_ids": ("B", 8)},
            input_dtype={"route_ids": "int64"},
            output_shape=("B", 8, 16),
            device=device,
            initialization_seed=41,
        ).eval()
        compiled = torch.compile(model, fullgraph=True)
        x = torch.randn(2, 8, 16, device=device)
        ids = torch.randint(0, 2, (2, 8), device=device, dtype=torch.int64)
        with torch.no_grad():
            ref = model(x=x, route_ids=ids)
            got = compiled(x=x, route_ids=ids)
        tol = {"atol": 1e-4, "rtol": 1e-4} if device == "cuda:0" else {"atol": 1e-5, "rtol": 1e-5}
        torch.testing.assert_close(got, ref, **tol)


# ==============================================================================
# Frontend Parity, Tooling (Tie/Init/Trainable, Profile, Align, Streaming, Prepared)
# ==============================================================================


class TestToolingAndIntegration:
    def test_hndl_and_python_ops_route_identical_semantic_digest(self):
        hndl_src = """
        def b0(h):
            return linear(rms_norm(h, name="n"), 16, name="p")

        def b1(h):
            return swiglu(rms_norm(h, name="n"), 24, name="p")

        out = route((b0, b1), x, route_ids, granularity="token", name="r")
        """
        hndl_list = hndl_src.replace("(b0, b1)", "[b0, b1]")
        hndl_piped = """
        def b0(h):
            return linear(rms_norm(h, name="n"), 16, name="p")

        def b1(h):
            return swiglu(rms_norm(h, name="n"), 24, name="p")

        route((b0, b1), route_ids=route_ids, granularity="token", name="r")
        """

        def py_fn(x, route_ids):
            def b0(z):
                return ops.linear(ops.rms_norm(z, name="n"), 16, name="p")

            def b1(z):
                return ops.swiglu(ops.rms_norm(z, name="n"), 24, name="p")

            return ops.route((b0, b1), x, route_ids, granularity="token", name="r")

        kw = {
            "input_shape": {"x": ("B", 4, 16), "route_ids": ("B", 4)},
            "input_dtype": {"route_ids": "int64"},
            "output_shape": ("B", 4, 16),
        }
        p1 = resolve(hndl_src, **kw)
        p2 = resolve(hndl_list, **kw)
        p3 = resolve(hndl_piped, **kw)
        p4 = resolve_callable(py_fn, **kw)
        assert p1.semantic_digest == p2.semantic_digest == p3.semantic_digest == p4.semantic_digest

        m = network_from_callable(py_fn, device="cpu", initialization_seed=1, **kw)
        assert m(x=torch.randn(2, 4, 16), route_ids=torch.zeros(2, 4, dtype=torch.int64)).shape == (2, 4, 16)

    def test_tie_init_trainable_profile_diff_mermaid_prepared_and_align(self):
        src = """
        def b0(h):
            return linear(h, 16, name="proj")

        def b1(h):
            return linear(silu(linear(h, 24, name="up")), 16, name="proj")

        h = route(
            (b0, b1), x, route_ids,
            init={"branches.0.nodes.n_proj.weight": 0},
            trainable={"branches.1.nodes.n_proj.weight": False},
            name="r0",
        )
        out = route((b0, b1), h, route_ids, name="r1", tie={"branches.0.*": "r0.branches.0.*"})
        """
        kw = {
            "input_shape": {"x": ("B", 4, 16), "route_ids": ("B", 4)},
            "input_dtype": {"route_ids": "int64"},
            "output_shape": ("B", 4, 16),
        }
        plan = resolve(src, **kw)
        model = build(plan, device="cpu", initialization_seed=13, init_policy="depth_scaled")
        r0, r1 = model["r0"], model["r1"]

        # Init & trainable overrides applied accurately
        assert torch.all(r0.branches[0]["proj"].weight == 0)
        assert not r0.branches[1]["proj"].weight.requires_grad
        assert r0.branches[0]["proj"].weight.requires_grad

        # Partial branch tie: branch 0 is shared; branch 1 is independent!
        assert r1.branches[0]["proj"].weight is r0.branches[0]["proj"].weight
        assert r1.branches[0]["proj"].bias is r0.branches[0]["proj"].bias
        assert r1.branches[1]["proj"].weight is not r0.branches[1]["proj"].weight

        # Unique parameter counts & profile match real unique parameters
        unique_total = sum(p.numel() for p in set(model.parameters()))
        counts = parameter_counts(plan, unique=True)
        assert sum(counts.values()) == unique_total
        prof = plan.profile(batch_size=2)
        assert prof.total_parameters == unique_total
        assert 0 < prof.active_parameters <= prof.total_parameters

        # Codegen preserves ties + init + trainable + numerics
        _, sa = _exec_standalone(plan)
        sa.load_state_dict(model.state_dict(), strict=True)
        assert sa.nodes["n_r0"].branches[0].nodes["n_proj"].weight.data_ptr() == (
            sa.nodes["n_r1"].branches[0].nodes["n_proj"].weight.data_ptr()
        )
        x = torch.randn(2, 4, 16)
        ids = torch.tensor([[0, 1, 0, 1], [1, 1, 0, 0]], dtype=torch.int64)
        prepared = model.prepare()
        cloned = copy.deepcopy(model)
        with torch.no_grad():
            ref = model(x=x, route_ids=ids)["output"]
            torch.testing.assert_close(sa(x, ids), ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(prepared(x=x, route_ids=ids)["output"], ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(cloned(x=x, route_ids=ids)["output"], ref, atol=1e-5, rtol=1e-5)

        # param_groups, describe, repr, to_mermaid, diff
        groups = model.param_groups(weight_decay=0.05)
        assert sum(len(g["params"]) for g in groups) == len(set(model.parameters()))
        assert "route_block" in plan.describe()
        assert "route_block(2x, token)" in repr(plan)
        assert "route_block(2x, token)" in plan.to_mermaid()

        # Swapping branch order changes semantic digest & diff reports branches change
        plan_swapped = resolve(src.replace("(b0, b1)", "(b1, b0)", 1), **kw)
        diff = plan.diff(plan_swapped)
        assert not diff.same_digest
        assert "r0" in diff.modified_nodes and "branches" in diff.modified_nodes["r0"]

        # Weight alignment & load_matched_state_dict
        src_align_a = """
        def b0(h):
            return linear(h, 16, name="p")
        def b1(h):
            return swiglu(h, 24, name="p")
        h = linear(x, 16, name="stem")
        out = route((b0, b1), h, route_ids, name="modal")
        """
        src_align_b = """
        def b0(h):
            return linear(h, 16, name="p")
        def b1(h):
            return swiglu(h, 24, name="p")
        h = linear(x, 16, name="stem")
        h = route((b0, b1), h, route_ids, name="modal")
        out = rms_norm(h, name="head_norm")
        """
        pa = resolve(src_align_a, **kw)
        pb = resolve(src_align_b, **kw)
        alignment = align_plans(pa, pb)
        matched = {(m.source_node, m.target_node) for m in alignment.matches}
        assert ("modal", "modal") in matched
        ma = build(pa, device="cpu", initialization_seed=2)
        mb = build(pb, device="cpu", initialization_seed=3)
        receipt = load_matched_state_dict(mb, ma.state_dict(), source_plan=pa)
        assert receipt.unmatched_target == ("nodes.n_head_norm.weight",)
        torch.testing.assert_close(mb["modal"].branches[0]["p"].weight, ma["modal"].branches[0]["p"].weight)
        torch.testing.assert_close(mb["modal"].branches[1]["p"].down.weight, ma["modal"].branches[1]["p"].down.weight)

    def test_streaming_inference_cache_and_unsupported_contracts(self):
        src_stream = """
        def b0(h):
            return linear(rms_norm(h), 16)

        def b1(h):
            return swiglu(rms_norm(h), 24, bias=False)

        h = attention(x, 4, causal=True, name="attn")
        out = route((b0, b1), h, route_ids, granularity="token", name="r")
        """
        kw = {
            "input_shape": {"x": ("B", 6, 16), "route_ids": ("B", 6)},
            "input_dtype": {"route_ids": "int64"},
            "output_shape": ("B", 6, 16),
        }
        m = network(src_stream, device="cpu", initialization_seed=5, **kw).eval()
        x = torch.randn(1, 6, 16)
        ids = torch.tensor([[0, 1, 0, 1, 1, 0]], dtype=torch.int64)
        with torch.no_grad():
            full = m(x=x, route_ids=ids)
            cache = InferenceCache(max_seq_len=12)
            chunks = [m(x=x[:, t : t + 1], route_ids=ids[:, t : t + 1], cache=cache) for t in range(6)]
            torch.testing.assert_close(torch.cat(chunks, dim=1), full, atol=1e-5, rtol=1e-5)

        # Sample-level route inside streaming model raises E_UNSUPPORTED
        src_sample = src_stream.replace('granularity="token"', 'granularity="sample"')
        m_sample = network(
            src_sample,
            input_shape={"x": ("B", 6, 16), "route_ids": ("B", 1)},
            input_dtype={"route_ids": "int64"},
            output_shape=("B", 6, 16),
            device="cpu",
        ).eval()
        with torch.no_grad(), pytest.raises(HNDLError, match="E_UNSUPPORTED"):
            m_sample(x=torch.randn(1, 2, 16), route_ids=torch.zeros(1, 1, dtype=torch.int64), cache=InferenceCache(max_seq_len=8))

        # Stateful/looped branch inside token route raises E_UNSUPPORTED
        src_loop_branch = """
        def step(h):
            return linear(h, 16)
        def b0(h):
            return loop(step, h, steps=2)
        def b1(h):
            return linear(h, 16)
        h = attention(x, 4, causal=True)
        out = route((b0, b1), h, route_ids, granularity="token")
        """
        m_lb = network(src_loop_branch, device="cpu", **kw).eval()
        with torch.no_grad(), pytest.raises(HNDLError, match="E_UNSUPPORTED"):
            m_lb(x=torch.randn(1, 2, 16), route_ids=torch.zeros(1, 2, dtype=torch.int64), cache=InferenceCache(max_seq_len=8))

        # Valid streaming with per-sample non-streaming const [B, 8] AND per-token streaming const [B, 6, 8]
        src_const_stream = """
        def b0(h, c):
            return linear(add(h, linear(c, 16)), 16)
        def b1(h, c):
            return swiglu(add(h, linear(c, 16)), 24, bias=False)
        h = attention(x, 4, causal=True, name="attn")
        out = route((b0, b1), h, route_ids, const={"c": cond}, granularity="token", name="r")
        """
        for cond_shape, slice_cond in ((("B", 8), False), (("B", 6, 8), True)):
            m_cs = network(
                src_const_stream,
                input_shape={"x": ("B", 6, 16), "route_ids": ("B", 6), "cond": cond_shape},
                input_dtype={"route_ids": "int64"},
                output_shape=("B", 6, 16),
                device="cpu",
                initialization_seed=11,
            ).eval()
            cond_t = torch.randn(1, *cond_shape[1:])
            with torch.no_grad():
                full_cs = m_cs(x=x, route_ids=ids, cond=cond_t)
                cache_cs = InferenceCache(max_seq_len=12)
                chunks_cs = [
                    m_cs(
                        x=x[:, t : t + 1],
                        route_ids=ids[:, t : t + 1],
                        cond=(cond_t[:, t : t + 1] if slice_cond else cond_t),
                        cache=cache_cs,
                    )
                    for t in range(6)
                ]
                torch.testing.assert_close(torch.cat(chunks_cs, dim=1), full_cs, atol=1e-5, rtol=1e-5)

        # Non-streaming rank-3 const (e.g. stacked from non-streaming [B, 8]) passed as per-token const -> E_UNSUPPORTED
        src_bad_per_tok = """
        def b0(h, c):
            return linear(add(h, linear(c, 16)), 16)
        def b1(h, c):
            return linear(add(h, linear(c, 16)), 16)
        c_fixed = stack(cond_vec, cond_vec, cond_vec, cond_vec, cond_vec, cond_vec, axis=1)
        h = route((b0, b1), x, route_ids, const={"c": c_fixed}, granularity="token", name="r")
        out = attention(h, 4, causal=True, name="attn")
        """
        m_bad_tok = network(
            src_bad_per_tok,
            input_shape={"x": ("B", 6, 16), "route_ids": ("B", 6), "cond_vec": ("B", 8)},
            input_dtype={"route_ids": "int64"},
            output_shape=("B", 6, 16),
            device="cpu",
        ).eval()
        with torch.no_grad(), pytest.raises(HNDLError, match="E_UNSUPPORTED"):
            m_bad_tok(
                x=torch.randn(1, 1, 16),
                route_ids=torch.zeros(1, 1, dtype=torch.int64),
                cond_vec=torch.randn(1, 8),
                cache=InferenceCache(max_seq_len=12),
            )

        # Streaming rank-2 int64 input passed as per-sample const -> E_UNSUPPORTED
        src_bad_per_sample = """
        def b0(h, c):
            return linear(add(h, linear(cast(c, "compute"), 16)), 16)
        def b1(h, c):
            return linear(add(h, linear(cast(c, "compute"), 16)), 16)
        h = route((b0, b1), x, route_ids, const={"c": seq_ids}, granularity="token", name="r")
        out = attention(h, 4, causal=True, name="attn")
        """
        m_bad_smp = network(
            src_bad_per_sample,
            input_shape={"x": ("B", 6, 16), "route_ids": ("B", 6), "seq_ids": ("B", 6)},
            input_dtype={"route_ids": "int64", "seq_ids": "int64"},
            output_shape=("B", 6, 16),
            device="cpu",
        ).eval()
        with torch.no_grad(), pytest.raises(HNDLError, match="E_UNSUPPORTED"):
            m_bad_smp(
                x=torch.randn(1, 1, 16),
                route_ids=torch.zeros(1, 1, dtype=torch.int64),
                seq_ids=torch.zeros(1, 1, dtype=torch.int64),
                cache=InferenceCache(max_seq_len=12),
            )


# ==============================================================================
# Validation, Corruption & Runtime Bounds Checks
# ==============================================================================


class TestValidationAndErrors:
    @pytest.mark.parametrize("dispatch", ["sparse", "dense"])
    @pytest.mark.parametrize("bad_id", [-1, 2, 99])
    def test_out_of_range_route_ids_raises_e_runtime(self, dispatch, bad_id):
        src = """
        def b0(h):
            return linear(h, 8)
        def b1(h):
            return linear(h, 8)
        out = route((b0, b1), x, route_ids, name="r")
        """
        m = network(
            src,
            input_shape={"x": ("B", 4, 8), "route_ids": ("B", 4)},
            input_dtype={"route_ids": "int64"},
            output_shape=("B", 4, 8),
            device="cpu",
        )
        m["r"].configure_dispatch(dispatch)
        x = torch.randn(2, 4, 8)
        ids = torch.tensor([[0, 1, bad_id, 0], [1, 0, 1, 0]], dtype=torch.int64)
        with pytest.raises(HNDLError, match="E_RUNTIME"):
            m(x=x, route_ids=ids)

    def test_json_corruption_and_schema_version_checks(self):
        src = """
        def b0(h):
            return linear(h, 8)
        def b1(h):
            return linear(h, 8)
        out = route((b0, b1), x, route_ids, name="r")
        """
        plan = resolve(
            src,
            input_shape={"x": ("B", 4, 8), "route_ids": ("B", 4)},
            input_dtype={"route_ids": "int64"},
            output_shape=("B", 4, 8),
        )
        raw = json.loads(plan.to_json())
        raw["schema_version"] = 1
        with pytest.raises(HNDLError, match="E_STATE_VERSION"):
            ResolvedPlan.from_json(json.dumps(raw))

        # Flat plan without structured ops remains schema_version == 1
        flat = resolve("linear(8)", input_shape=("B", 8), output_shape=("B", 8))
        assert flat.schema_version == 1
        assert "branches" not in json.loads(flat.to_json())["nodes"][0]

    def test_frontend_and_resolver_validation_errors(self):
        kw = {
            "input_shape": {"x": ("B", 4, 16), "route_ids": ("B", 4)},
            "input_dtype": {"route_ids": "int64"},
            "output_shape": ("B", 4, 16),
        }

        # Self-recursion forbidden
        with pytest.raises(HNDLError, match="E_SYNTAX"):
            resolve("def f(h):\n    return route((f,), h, route_ids)\nroute((f,), x, route_ids)", **kw)

        # Empty branches
        with pytest.raises(HNDLError, match="E_ARGUMENT"):
            resolve("route((), x, route_ids)", **kw)

        # Undefined macro
        with pytest.raises(HNDLError, match="E_NAME"):
            resolve("route((missing_macro,), x, route_ids)", **kw)

        # Missing route_ids
        with pytest.raises(HNDLError, match="E_ARGUMENT"):
            resolve("def f(h):\n    return linear(h, 16)\nroute((f,), x)", **kw)

        # Unknown kwarg / bad granularity
        with pytest.raises(HNDLError, match="E_ARGUMENT"):
            resolve("def f(h):\n    return linear(h, 16)\nroute((f,), x, route_ids, top_k=1)", **kw)
        with pytest.raises(HNDLError, match="E_ARGUMENT"):
            resolve('def f(h):\n    return linear(h, 16)\nroute((f,), x, route_ids, granularity="patch")', **kw)

        # Non-integer route_ids rejected with E_DTYPE
        with pytest.raises(HNDLError, match="E_DTYPE"):
            resolve(
                "def f(h):\n    return linear(h, 16)\nroute((f,), x, route_ids)",
                input_shape={"x": ("B", 4, 16), "route_ids": ("B", 4)},
                output_shape=("B", 4, 16),
            )

        # Branch output shape mismatch rejected with E_CONSTRAINT
        with pytest.raises(HNDLError, match="E_CONSTRAINT"):
            resolve(
                "def b0(h):\n    return linear(h, 16)\ndef b1(h):\n    return linear(h, 12)\nroute((b0, b1), x, route_ids)",
                **kw,
            )

        # Branch output arity mismatch rejected with E_OUTPUT
        with pytest.raises(HNDLError, match="E_OUTPUT"):
            resolve(
                "def b0(h):\n    return linear(h, 16), linear(h, 16)\ndef b1(h):\n    return linear(h, 16)\nroute((b0, b1), x, route_ids)",
                **kw,
            )

        # Branch output dtype mismatch rejected with E_DTYPE
        with pytest.raises(HNDLError, match="E_DTYPE"):
            resolve(
                'def b0(h):\n    return linear(h, 16)\ndef b1(h):\n    return cast(linear(h, 16), "int64")\nroute((b0, b1), x, route_ids)',
                **kw,
            )

        # Wrong route_ids sequence length rejected with E_CONSTRAINT
        with pytest.raises(HNDLError, match="E_CONSTRAINT"):
            resolve(
                "def f(h):\n    return linear(h, 16)\nroute((f,), x, route_ids)",
                input_shape={"x": ("B", 4, 16), "route_ids": ("B", 6)},
                input_dtype={"route_ids": "int64"},
                output_shape=("B", 4, 16),
            )

        # Sample granularity requires route_ids[B, 1], rejects [B, 4]
        with pytest.raises(HNDLError, match="E_CONSTRAINT"):
            resolve(
                'def f(h):\n    return linear(h, 16)\nroute((f,), x, route_ids, granularity="sample")',
                **kw,
            )

        # Token granularity rejects rank-4 input
        with pytest.raises(HNDLError, match="E_CONSTRAINT"):
            resolve(
                'def f(h):\n    return conv(h, 8, kernel_size=1)\nroute((f,), x, route_ids, granularity="token")',
                input_shape={"x": ("B", 8, 4, 4), "route_ids": ("B", 1)},
                input_dtype={"route_ids": "int64"},
                output_shape=("B", 8, 4, 4),
            )

        # Cannot name variable or external port 'route'
        with pytest.raises(HNDLError, match="E_SYNTAX"):
            resolve("route = linear(x, 16)", input_shape=("B", 16), output_shape=("B", 16))
        with pytest.raises(HNDLError, match="E_SYNTAX"):
            resolve(
                "linear(route, 16)",
                input_shape={"route": ("B", 16)},
                output_shape=("B", 16),
            )
        with pytest.raises(HNDLError, match="E_NAME"):
            resolve_callable(
                lambda route: ops.linear(route, 16),
                input_shape={"route": ("B", 16)},
                output_shape=("B", 16),
            )
