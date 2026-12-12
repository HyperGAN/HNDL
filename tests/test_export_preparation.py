"""Comprehensive tests for static-export preparation (`hndl.prepare_for_export`)."""

from __future__ import annotations

import inspect
import math

import pytest
import torch
from torch import nn
from torch.nn.utils import parametrize

import hndl
from hndl import HNDLError
from hndl.export import ExportModule, _FrozenAffine, _UnrolledLoopModule, prepare_for_export
from hndl.operators._equalized import EqualLinear
from hndl.operators.attention import Attention, _reference as attention_reference
from hndl.operators.moe import MixtureOfExperts
from hndl.torch import MoEBlockModule, network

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


def _op_names(program: torch.export.ExportedProgram) -> set[str]:
    names = set()
    for node in program.graph.nodes:
        if node.op == "call_function":
            names.add(str(node.target))
    return names


def _assert_hygienic(program: torch.export.ExportedProgram, *, forbid_trig_arange: bool = False) -> None:
    ops_present = _op_names(program)
    bad = ops_present & FORBIDDEN_EXPORT_OPS
    assert not bad, f"Forbidden export ops found: {sorted(bad)}"
    if forbid_trig_arange:
        trig_bad = {
            op
            for op in ops_present
            if any(tok in op for tok in ("aten.cos.", "aten.sin.", "aten.arange."))
        }
        assert not trig_bad, f"Unfrozen trig/arange ops found: {sorted(trig_bad)}"


def _export_dynamic(export_mod: ExportModule, example_inputs, *, min_batch: int = 1) -> torch.export.ExportedProgram:
    batch_dim = torch.export.Dim("batch", min=min_batch)
    if isinstance(example_inputs, torch.Tensor):
        args = (example_inputs,)
    else:
        args = tuple(example_inputs)
    dyn = {name: {0: batch_dim} for name in export_mod.input_names}
    with torch.no_grad():
        return torch.export.export(export_mod, args, dynamic_shapes=dyn, strict=False)


# ---------------------------------------------------------------------------
# 1. API surface, non-mutation, named args, metadata & selective FP16/FP32
# ---------------------------------------------------------------------------


def test_prepare_for_export_non_mutating_and_named_args():
    src = """
    h = concat(z, text)
    h = linear(h, 32, equalized=True, name="stem")
    h = gelu(h)
    h = dropout(h, 0.2, name="drop")
    out = linear(h, 12, spectral_norm=True, name="g_rgb")
    """
    model = network(
        src,
        input_shape={"z": ("B", 8), "text": ("B", 16)},
        output_shape=("B", 12),
        device="cpu",
        initialization_seed=11,
    )
    # Keep live model in train mode with requires_grad=True to verify zero mutation.
    model.train()
    orig_training = model.training
    orig_param_ids = {k: id(p) for k, p in model.named_parameters()}
    orig_req_grad = {k: p.requires_grad for k, p in model.named_parameters()}
    orig_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    z = torch.randn(2, 8)
    text = torch.randn(2, 16)
    export_mod = hndl.prepare_for_export(model, {"z": z, "text": text})
    assert isinstance(export_mod, ExportModule)

    # Original model is completely untouched.
    assert model.training is orig_training
    assert {k: id(p) for k, p in model.named_parameters()} == orig_param_ids
    assert {k: p.requires_grad for k, p in model.named_parameters()} == orig_req_grad
    for k, v in model.state_dict().items():
        assert torch.equal(v, orig_state[k])

    # ExportModule has explicit named forward args matching plan.inputs (no *inputs).
    sig = inspect.signature(export_mod.forward)
    assert list(sig.parameters) == ["z", "text"]
    assert all(p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for p in sig.parameters.values())

    # Positional and keyword calls work and match eval eager model.
    model.eval()
    with torch.no_grad():
        ref = model(z=z, text=text)
        torch.testing.assert_close(export_mod(z, text), ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(export_mod(z=z, text=text), ref, atol=1e-5, rtol=1e-5)

    # export_metadata is read-only and maps every module path accurately.
    meta = export_mod.export_metadata
    with pytest.raises(TypeError):
        meta["nodes.n_g_rgb"] = {}  # type: ignore[index]
    named_mods = dict(export_mod.named_modules())
    assert set(meta).issubset(named_mods)
    assert meta["nodes.n_g_rgb"]["node_id"] == "g_rgb"
    assert meta["nodes.n_g_rgb"]["binding"] == "out"
    assert meta["nodes.n_g_rgb"]["op"] == "linear"
    assert meta["nodes.n_g_rgb"]["folded"] is True
    assert meta["nodes.n_stem"]["folded"] is True
    assert isinstance(export_mod["stem"], nn.Linear) and not isinstance(export_mod["stem"], EqualLinear)
    assert not parametrize.is_parametrized(export_mod["g_rgb"])
    assert isinstance(export_mod["drop"], nn.Identity)

    # Dynamic batch export works with B=1 and B=3.
    ep = _export_dynamic(export_mod, (z, text))
    _assert_hygienic(ep)
    assert not any("_assert" in op for op in _op_names(ep))
    for bs in (1, 3):
        zt, tt = torch.randn(bs, 8), torch.randn(bs, 16)
        with torch.no_grad():
            torch.testing.assert_close(ep.module()(zt, tt), model(z=zt, text=tt), atol=1e-5, rtol=1e-5)


def test_selective_mixed_precision_fp16_with_fp32_sensitive_island():
    """Casting trunk nodes to FP16 while wrapping g_rgb in FP32 exports cleanly with zero _runtime_dtype errors."""
    src = """
    h = linear(x, 32, name="trunk0")
    h = gelu(h, name="act0")
    h = linear(h, 32, name="trunk1")
    h = gelu(h, name="act1")
    out = linear(h, 3, name="g_rgb")
    """
    model = network(src, input_shape=("B", 16), output_shape=("B", 3), device="cpu", initialization_seed=5).eval()
    x = torch.randn(2, 16)
    export_mod = model.prepare_for_export((x,))

    class _FP32Island(nn.Module):
        def __init__(self, inner: nn.Module):
            super().__init__()
            self.inner = inner.float()

        def forward(self, t: torch.Tensor) -> torch.Tensor:
            return self.inner(t.float())

    # Cast trunk to fp16, keep g_rgb in fp32 wrapped island.
    export_mod.half()
    for path, info in export_mod.export_metadata.items():
        if info["node_id"] == "g_rgb":
            key = path.removeprefix("nodes.")
            export_mod.nodes[key] = _FP32Island(export_mod.nodes[key])

    x_fp16 = x.half()
    ep = _export_dynamic(export_mod, x_fp16)
    for bs in (1, 4):
        xt = torch.randn(bs, 16, dtype=torch.float16)
        with torch.no_grad():
            out_ep = ep.module()(xt)
            out_ref = export_mod(xt)
        assert out_ep.dtype == torch.float32
        torch.testing.assert_close(out_ep, out_ref, atol=1e-3, rtol=1e-3)


def test_strip_checks_false_retains_runtime_checks():
    model = network("linear(8)\nrelu()\nlinear(4)", input_shape=("B", 6), output_shape=("B", 4), device="cpu").eval()
    x = torch.randn(2, 6)
    checked = prepare_for_export(model, (x,), strip_checks=False)
    assert isinstance(checked, ExportModule)
    torch.testing.assert_close(checked(x), model(x))
    with pytest.raises(HNDLError, match="E_RUNTIME"):
        checked(torch.randn(2, 99))

    # .double() / .float() / .train() must propagate to _checked_graph so runtime dtype checks stay synchronized.
    checked.double()
    x64 = x.double()
    with torch.no_grad():
        torch.testing.assert_close(checked(x64), model.double()(x64), atol=1e-12, rtol=1e-12)
    with pytest.raises(HNDLError, match="E_RUNTIME"):
        checked(x.float())
    checked.train(True)
    assert checked._checked_graph.training is True
    checked.eval()
    assert checked._checked_graph.training is False


def test_prepare_for_export_disables_flex_attention_on_clone_without_mutating_source():
    from hndl.operators._attention_backend import prepare_attention

    model = network(
        'attention(4, window_size=3, window_mode="1d", logit_softcap=15.0, name="a")',
        input_shape=("B", 8, 32),
        output_shape=("B", 8, 32),
        device="cpu",
        initialization_seed=17,
    ).eval()
    prepare_attention(model, backend="flex")
    assert getattr(model["a"], "_hndl_flex_attention", False) is True
    assert getattr(model["a"], "_hndl_attention_requested", None) == "flex"

    x = torch.randn(2, 8, 32)
    export_mod = prepare_for_export(model, (x,))
    assert getattr(export_mod["a"], "_hndl_flex_attention", False) is False
    assert getattr(export_mod["a"], "_hndl_attention_requested", None) == "reference"
    # Source model's flex setting remains untouched.
    assert getattr(model["a"], "_hndl_flex_attention", False) is True
    assert getattr(model["a"], "_hndl_attention_requested", None) == "flex"

    ep = _export_dynamic(export_mod, x)
    with torch.no_grad():
        torch.testing.assert_close(ep.module()(x), export_mod(x), atol=1e-5, rtol=1e-5)
        # Also verify parity vs reference attention on source.
        prepare_attention(model, backend="reference")
        torch.testing.assert_close(export_mod(x), model(x), atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 2. Weight & BatchNorm folding + Tied-Parameter Safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("groups", [1, 2])
def test_fold_conv_deconv_conv1d_deconv1d_linear_resblock_and_standalone_bn(groups):
    # Conv2d + BN, Deconv2d (grouped) + BN, ResBlock (basic & bottleneck), standalone BN
    src = f"""
    h = batch_norm(x, name="standalone_bn")
    h = conv(h, 8, kernel_size=3, padding=1, groups={groups}, spectral_norm=True, name="c2d")
    h = batch_norm(h, name="bn_c2d")
    h = relu(h)
    h = resblock(h, 8, stride=1, norm="batch_norm", kind="basic", name="rb_basic")
    h = resblock(h, 16, stride=2, norm="batch_norm", kind="bottleneck", bottleneck_ratio=2, name="rb_bottle")
    h = deconv(h, 8, kernel_size=4, stride=2, padding=1, groups={groups}, spectral_norm=True, name="dc2d")
    h = batch_norm(h, name="bn_dc2d")
    out = relu(h)
    """
    model = network(src, input_shape=("B", 4, 8, 8), output_shape=("B", 8, 8, 8), device="cpu", initialization_seed=21)
    # Populate non-trivial running statistics and BN affine params.
    model.train()
    with torch.no_grad():
        for _ in range(3):
            model(torch.randn(4, 4, 8, 8) * 2.0 + 0.5)
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.affine:
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.5, 0.5)
    model.eval()

    x = torch.randn(2, 4, 8, 8)
    export_mod = prepare_for_export(model, (x,))

    assert isinstance(export_mod["standalone_bn"], _FrozenAffine)
    assert isinstance(export_mod["bn_c2d"], nn.Identity)
    assert isinstance(export_mod["bn_dc2d"], nn.Identity)
    assert not any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in export_mod.modules())
    assert not any(parametrize.is_parametrized(m) for m in export_mod.modules())

    ep = _export_dynamic(export_mod, x)
    _assert_hygienic(ep)
    for bs in (1, 3):
        xt = torch.randn(bs, 4, 8, 8)
        with torch.no_grad():
            torch.testing.assert_close(export_mod(xt), model(xt), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(ep.module()(xt), model(xt), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("causal", [False, True])
def test_fold_conv1d_deconv1d_and_linear_rank2_bn(groups, causal):
    if causal:
        src = f"""
        h = conv1d(x, 8, kernel_size=3, groups={groups}, causal=True, spectral_norm=True, name="c1d")
        h = batch_norm(h, name="bn1")
        h = deconv1d(h, 8, kernel_size=4, stride=2, groups={groups}, causal=True, spectral_norm=True, name="dc1d")
        h = batch_norm(h, name="bn2")
        h = flatten(h)
        h = linear(h, 12, equalized=True, name="lin")
        out = batch_norm(h, name="bn3")
        """
    else:
        src = f"""
        h = conv1d(x, 8, kernel_size=3, padding=1, groups={groups}, spectral_norm=True, name="c1d")
        h = batch_norm(h, name="bn1")
        h = deconv1d(h, 8, kernel_size=4, stride=2, padding=1, groups={groups}, spectral_norm=True, name="dc1d")
        h = batch_norm(h, name="bn2")
        h = flatten(h)
        h = linear(h, 12, equalized=True, name="lin")
        out = batch_norm(h, name="bn3")
        """
    model = network(src, input_shape=("B", 4, 8), output_shape=("B", 12), device="cpu", initialization_seed=31)
    model.train()
    with torch.no_grad():
        for _ in range(3):
            model(torch.randn(4, 4, 8) * 1.5 - 0.3)
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.affine:
                m.weight.uniform_(0.6, 1.4)
                m.bias.uniform_(-0.3, 0.3)
    model.eval()

    x = torch.randn(2, 4, 8)
    export_mod = prepare_for_export(model, (x,))
    assert isinstance(export_mod["bn1"], nn.Identity)
    assert isinstance(export_mod["bn2"], nn.Identity)
    assert isinstance(export_mod["bn3"], nn.Identity)
    assert not isinstance(export_mod["lin"], EqualLinear)

    ep = _export_dynamic(export_mod, x)
    _assert_hygienic(ep)
    for bs in (1, 3):
        xt = torch.randn(bs, 4, 8)
        with torch.no_grad():
            torch.testing.assert_close(ep.module()(xt), model(xt), atol=1e-5, rtol=1e-5)


def test_tied_weights_are_safely_detached_during_folding():
    # Two convs share weights; only one is followed by BN (and another pair shares EqualLinear + spectral_norm).
    src_bn = """
    a = conv(x, 4, kernel_size=3, padding=1, name="c1")
    a = batch_norm(a, name="bn1")
    b = conv(x, 4, kernel_size=3, padding=1, tie="c1", name="c2")
    out = add(a, b)
    """
    m_bn = network(src_bn, input_shape=("B", 4, 6, 6), output_shape=("B", 4, 6, 6), device="cpu", initialization_seed=1)
    m_bn.train()
    with torch.no_grad():
        m_bn(torch.randn(4, 4, 6, 6) * 3.0 + 1.0)
        m_bn["bn1"].weight.fill_(2.5)
        m_bn["bn1"].bias.fill_(-0.7)
    m_bn.eval()
    assert m_bn["c1"].weight is m_bn["c2"].weight
    orig_c2_w = m_bn["c2"].weight.detach().clone()

    em_bn = prepare_for_export(m_bn)
    assert em_bn["c1"].weight is not em_bn["c2"].weight
    assert torch.equal(m_bn["c2"].weight, orig_c2_w)
    x = torch.randn(3, 4, 6, 6)
    with torch.no_grad():
        torch.testing.assert_close(em_bn(x), m_bn(x), atol=1e-5, rtol=1e-5)

    # Tied EqualLinear must not be double-scaled!
    src_eq = """
    a = linear(x, 8, equalized=True, name="l1")
    b = linear(a, 8, equalized=True, tie="l1", name="l2")
    out = add(a, b)
    """
    m_eq = network(src_eq, input_shape=("B", 8), output_shape=("B", 8), device="cpu", initialization_seed=2).eval()
    assert m_eq["l1"].weight is m_eq["l2"].weight
    em_eq = prepare_for_export(m_eq)
    x2 = torch.randn(3, 8)
    with torch.no_grad():
        torch.testing.assert_close(em_eq(x2), m_eq(x2), atol=1e-5, rtol=1e-5)

    # Tied spectral_norm must not corrupt shared original weight!
    src_sn = """
    a = linear(x, 8, spectral_norm=True, name="s1")
    b = linear(a, 8, spectral_norm=True, tie="s1", name="s2")
    out = add(a, b)
    """
    m_sn = network(src_sn, input_shape=("B", 8), output_shape=("B", 8), device="cpu", initialization_seed=3).eval()
    em_sn = prepare_for_export(m_sn)
    with torch.no_grad():
        torch.testing.assert_close(em_sn(x2), m_sn(x2), atol=1e-5, rtol=1e-5)


def test_bn_without_running_stats_and_multi_consumer_producer_stay_exact():
    src = """
    h = conv(x, 6, kernel_size=3, padding=1, name="c")
    a = batch_norm(h, name="bn_eval")
    b = batch_norm(h, track_running_stats=False, name="bn_live")
    out = add(a, b)
    """
    model = network(src, input_shape=("B", 4, 6, 6), output_shape=("B", 6, 6, 6), device="cpu", initialization_seed=9)
    model.train()
    with torch.no_grad():
        model(torch.randn(4, 4, 6, 6) * 2.0)
    model.eval()
    export_mod = prepare_for_export(model)
    # Multi-consumer conv -> bn_eval becomes standalone _FrozenAffine, bn_live stays live BatchNorm.
    assert isinstance(export_mod["bn_eval"], _FrozenAffine)
    assert isinstance(export_mod["bn_live"], nn.modules.batchnorm._BatchNorm)
    x = torch.randn(3, 4, 6, 6)
    with torch.no_grad():
        torch.testing.assert_close(export_mod(x), model(x), atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. Token MoE & Block MoE static dense dispatch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("expert_kind", ["mlp", "swiglu"])
@pytest.mark.parametrize("scoring", ["softmax", "sigmoid"])
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("scaling", [1.0, 1.75])
def test_token_moe_dense_dispatch_parity_and_clean_export(expert_kind, scoring, bias, scaling):
    src = (
        f'moe(4, 24, top_k=2, expert_kind="{expert_kind}", scoring="{scoring}", '
        f"bias={bias}, routed_scaling_factor={scaling}, name='moe0')"
    )
    model = network(src, input_shape=("B", 8, 16), output_shape=("B", 8, 16), device="cpu", initialization_seed=7).eval()
    x = torch.randn(2, 8, 16)
    export_mod = prepare_for_export(model, (x,), moe_dispatch="dense")
    moe_layer = export_mod["moe0"]
    assert isinstance(moe_layer, MixtureOfExperts)
    assert getattr(moe_layer, "_export_stacked", False)

    ep = _export_dynamic(export_mod, x)
    _assert_hygienic(ep)
    assert "aten.stack.default" not in _op_names(ep)
    for bs in (1, 3):
        xt = torch.randn(bs, 8, 16)
        with torch.no_grad():
            torch.testing.assert_close(export_mod(xt), model(xt), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(ep.module()(xt), model(xt), atol=1e-5, rtol=1e-5)


def test_token_moe_auto_symbolic_dynamic_batch_does_not_crash():
    """Even under moe_dispatch='auto', dynamic-batch torch.export avoids symbolic padding guard crash."""
    model = network("moe(4, 24, top_k=2)", input_shape=("B", 8, 16), output_shape=("B", 8, 16), device="cpu", initialization_seed=4).eval()
    x = torch.randn(2, 8, 16)
    export_mod = prepare_for_export(model, (x,), moe_dispatch="auto")
    ep = _export_dynamic(export_mod, x)
    for bs in (1, 3, 7):
        xt = torch.randn(bs, 8, 16)
        with torch.no_grad():
            torch.testing.assert_close(ep.module()(xt), model(xt), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("granularity", ["sample", "token"])
@pytest.mark.parametrize("scoring", ["softmax", "sigmoid"])
def test_block_moe_dense_dispatch_and_loop_kv_reuse_semantics(granularity, scoring):
    src = f"""
    def expert_block(h, c):
        h = linear(h, 16, name="e_lin")
        h = add(h, linear(c, 16, name="c_lin"))
        return silu(h)

    out = moe(
        expert_block, x, const={{"c": cond}},
        experts=4, top_k=2, granularity="{granularity}",
        scoring="{scoring}", routed_scaling_factor=1.25, router_bias=True, name="bmoe"
    )
    """
    cond_shape = ("B", 6, 16) if granularity == "sample" else ("B", 16)
    model = network(
        src,
        input_shape={"x": ("B", 6, 16), "cond": cond_shape},
        output_shape=("B", 6, 16),
        device="cpu",
        initialization_seed=19,
    ).eval()
    x = torch.randn(2, 6, 16)
    cond = torch.randn(2, *cond_shape[1:])

    # moe_dispatch="padded" must raise E_UNSUPPORTED on sparse MoEBlockModule.
    with pytest.raises(HNDLError, match="E_UNSUPPORTED"):
        prepare_for_export(model, (x, cond), moe_dispatch="padded")

    export_mod = prepare_for_export(model, (x, cond), moe_dispatch="dense")
    assert isinstance(export_mod["bmoe"], MoEBlockModule)
    # Check nested metadata paths for expert subgraphs.
    assert "nodes.n_bmoe.experts.0.nodes.n_e_lin" in export_mod.export_metadata
    assert set(export_mod.export_metadata).issubset(dict(export_mod.named_modules()))

    ep = _export_dynamic(export_mod, (x, cond))
    _assert_hygienic(ep)
    for bs in (1, 3):
        xt, ct = torch.randn(bs, 6, 16), torch.randn(bs, *cond_shape[1:])
        with torch.no_grad():
            torch.testing.assert_close(ep.module()(xt, ct), model(x=xt, cond=ct), atol=1e-5, rtol=1e-5)

    # Sparse MoEBlockModule inside loop(..., kv_mode="reuse_first") must preserve _suspend_kv_reuse()!
    loop_moe_src = """
    def attn_exp(h):
        return attention(h, 2, name="exp_attn")

    def step(s):
        return moe(attn_exp, s, experts=3, top_k=1, granularity="sample", name="inner_moe")

    out = loop(step, x, steps=3, kv_mode="reuse_first", name="outer_loop")
    """
    lm = network(loop_moe_src, input_shape=("B", 6, 16), output_shape=("B", 6, 16), device="cpu", initialization_seed=23).eval()
    xl = torch.randn(2, 6, 16)
    elm = prepare_for_export(lm, (xl,), moe_dispatch="dense", unroll_loops=True)
    ep_lm = _export_dynamic(elm, xl)
    _assert_hygienic(ep_lm)
    for bs in (1, 3):
        xt = torch.randn(bs, 6, 16)
        with torch.no_grad():
            torch.testing.assert_close(ep_lm.module()(xt), lm(xt), atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 4. 2D Window Attention 2-step separable gather & 128x128 peak memory check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape,win,extra",
    [
        ((8, 8), 2, {}),
        ((8, 12), 3, {"kv_heads": 2, "logit_softcap": 30.0}),
        ((8, 8), 3, {"relative_position_bias": True}),
        ((4, 10), 5, {"relative_position_bias": True, "logit_softcap": 15.0}),
        ((6, 6), 1, {}),
        ((4, 5), 5, {"rope": True}),  # window_size >= max(H, W) full-attention bypass
    ],
)
@pytest.mark.parametrize("mode_arg", ["local", "unfold"])
def test_window_2d_local_gather_parity_and_hygiene(shape, win, extra, mode_arg):
    h, w = shape
    t = h * w
    kw_parts = [f"spatial_shape=({h}, {w})", f"window_size={win}", 'window_mode="2d"']
    for k, v in extra.items():
        kw_parts.append(f"{k}={v!r}")
    src = f"attention(4, {', '.join(kw_parts)}, name='attn2d')"
    model = network(src, input_shape=("B", t, 32), output_shape=("B", t, 32), device="cpu", initialization_seed=42).eval()
    if extra.get("relative_position_bias"):
        with torch.no_grad():
            model["attn2d"].relative_position_bias_table.normal_(std=0.25)

    x = torch.randn(2, t, 32)
    export_mod = prepare_for_export(model, (x,), window_2d_mode=mode_arg, freeze_caches=True)
    ep = _export_dynamic(export_mod, x)
    _assert_hygienic(ep, forbid_trig_arange=True)

    for bs in (1, 3):
        xt = torch.randn(bs, t, 32)
        with torch.no_grad():
            ref = model(xt)
            torch.testing.assert_close(export_mod(xt), ref, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(ep.module()(xt), ref, atol=1e-5, rtol=1e-5)


def test_window_2d_local_live_training_gradients_match_dense():
    h, w = 4, 6
    torch.manual_seed(17)
    attn_local = Attention(
        heads=4, causal=False, dropout=0.0, bias=True, rope=False, D=32,
        spatial_shape=(h, w), window_size=2, window_mode="2d",
        relative_position_bias=True, kv_heads=2, logit_softcap=20.0,
    ).configure_window_2d("local")
    with torch.no_grad():
        attn_local.relative_position_bias_table.normal_(std=0.2)
    x = torch.randn(2, h * w, 32, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    out_local = attn_local(x)
    out_ref = attention_reference(attn_local)(x_ref)
    torch.testing.assert_close(out_local, out_ref, atol=1e-5, rtol=1e-5)

    out_local.square().mean().backward()
    grads_local = [p.grad.clone() for p in attn_local.parameters()]
    attn_local.zero_grad()
    out_ref.square().mean().backward()
    grads_ref = [p.grad.clone() for p in attn_local.parameters()]
    torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    for gl, gr in zip(grads_local, grads_ref):
        torch.testing.assert_close(gl, gr, atol=1e-5, rtol=1e-5)


def test_window_2d_128x128_peak_tensor_size_under_32mb():
    """Confirm 128x128 2D-window (win=3, D=16) eliminates the >9.5 GB mask allocation."""
    src = 'attention(2, rope=True, spatial_shape=(128, 128), window_size=3, window_mode="2d", name="attn128")'
    model = network(
        src,
        input_shape=("B", 16384, 16),
        output_shape=("B", 16384, 16),
        device="cpu",
        initialization_seed=3,
    ).eval()
    x = torch.randn(1, 16384, 16)
    export_mod = prepare_for_export(model, (x,), window_2d_mode="local", freeze_caches=True)

    attn = export_mod["attn128"]
    buf_bytes = sum(
        attn._buffers[name].numel() * attn._buffers[name].element_size()
        for name in ("_win2d_row_idx", "_win2d_col_idx", "_win2d_row_valid", "_win2d_col_valid")
    )
    assert buf_bytes == 11_520

    with torch.no_grad():
        ep = torch.export.export(export_mod, (x,), strict=False)
    _assert_hygienic(ep, forbid_trig_arange=True)

    max_bytes = 0
    for node in ep.graph.nodes:
        val = node.meta.get("val")
        tensors = [val] if isinstance(val, torch.Tensor) else (
            [t for t in val if isinstance(t, torch.Tensor)] if isinstance(val, (tuple, list)) else []
        )
        for t in tensors:
            nbytes = math.prod(int(s) for s in t.shape) * t.element_size()
            max_bytes = max(max_bytes, nbytes)
    assert max_bytes <= 32 * 1024 * 1024, f"Peak tensor {max_bytes / 1e6:.2f} MB exceeded 32 MB budget"


# ---------------------------------------------------------------------------
# 5. Cache freezing (Attention, RoPE, LatentAttention, SinusoidalEmbed) & Loops
# ---------------------------------------------------------------------------


def test_freeze_caches_eliminates_trig_arange_and_matches_fp16():
    src = """
    h = linear(x, 32)
    h = rope(h, 4, spatial_shape=(4, 4), name="rope0")
    h = attention(h, 4, rope=True, spatial_shape=(4, 4), window_size=3, window_mode="1d", name="attn0")
    h = latent_attention(h, 4, 16, qk_nope_head_dim=8, qk_rope_head_dim=8, causal=True, name="mla0")
    out = h
    """
    model = network(
        src,
        input_shape=("B", 16, 16),
        output_shape=("B", 16, 32),
        device="cpu",
        initialization_seed=13,
    ).eval()
    x = torch.randn(2, 16, 16)
    export_mod = prepare_for_export(model, (x,), freeze_caches=True)
    ep = _export_dynamic(export_mod, (x,))
    _assert_hygienic(ep, forbid_trig_arange=True)
    for bs in (1, 3):
        xt = torch.randn(bs, 16, 16)
        with torch.no_grad():
            torch.testing.assert_close(ep.module()(xt), model(xt), atol=1e-6, rtol=1e-6)

    # SinusoidalEmbed freezes its frequency vector (zero runtime exp/arange in both FP32 and after .half()).
    sin_model = network("sinusoidal_embed(32, name='s')", input_shape=("B", 1), output_shape=("B", 32), device="cpu").eval()
    sin_em = prepare_for_export(sin_model, freeze_caches=True)
    ep_fp32 = _export_dynamic(sin_em, torch.randn(2, 1))
    assert not any("aten.exp." in op or "aten.arange." in op for op in _op_names(ep_fp32))
    t3 = torch.randn(3, 1)
    with torch.no_grad():
        torch.testing.assert_close(ep_fp32.module()(t3), sin_model(t3), atol=1e-6, rtol=1e-6)

    sin_em_half = sin_em.half()
    assert sin_em_half["s"]._buffers["_frozen_freqs"].dtype == torch.float32
    ep_half = _export_dynamic(sin_em_half, torch.randn(2, 1, dtype=torch.float16))
    assert not any("aten.exp." in op or "aten.arange." in op for op in _op_names(ep_half))
    t_h = torch.randn(3, 1, dtype=torch.float16)
    with torch.no_grad():
        torch.testing.assert_close(ep_half.module()(t_h), sin_model.half()(t_h), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize(
    "kind,src",
    [
        (
            "fixed",
            """
            def step(s):
                return add(s, linear(silu(s), 16, name="lin"))
            out = loop(step, x, steps=3, name="core")
            """,
        ),
        (
            "step_input",
            """
            def step(s, idx):
                emb = embedding(idx, 8, 16)
                emb = reshape(emb, 16)
                return add(s, linear(add(s, emb), 16, name="lin"))
            out = loop(step, x, steps=3, step_input="idx", name="core")
            """,
        ),
        (
            "ponder",
            """
            def step(s):
                nxt = add(s, linear(silu(s), 16))
                h = sigmoid(linear(nxt, 1))
                return nxt, h
            out = loop(step, x, steps=4, halt_port="h", halt_mode="ponder", name="core")
            """,
        ),
        (
            "early_exit",
            """
            def step(s):
                nxt = add(s, linear(silu(s), 16))
                h = sigmoid(linear(nxt, 1))
                return nxt, h
            out = loop(step, x, steps=4, halt_port="h", halt_mode="early_exit", halt_threshold=0.7, name="core")
            """,
        ),
    ],
)
def test_loop_unrolling_all_modes_and_overrides(kind, src):
    model = network(src, input_shape=("B", 16), output_shape=("B", 16), device="cpu", initialization_seed=29).eval()
    x = torch.randn(2, 16)

    with pytest.raises(HNDLError, match="E_UNSUPPORTED"):
        prepare_for_export(model, (x,), unroll_loops=False)

    export_mod = prepare_for_export(model, (x,), unroll_loops=True)
    assert isinstance(export_mod["core"], _UnrolledLoopModule)
    ep = _export_dynamic(export_mod, x)
    _assert_hygienic(ep)
    for bs in (1, 3):
        xt = torch.randn(bs, 16)
        with torch.no_grad():
            torch.testing.assert_close(ep.module()(xt), model(xt), atol=1e-6, rtol=1e-6)

    # loop_steps override
    export_override = prepare_for_export(model, (x,), loop_steps={"core": 2})
    assert export_override["core"].steps == 2
    xt = torch.randn(3, 16)
    with torch.no_grad():
        torch.testing.assert_close(export_override(xt), model(xt, loop_steps=2), atol=1e-6, rtol=1e-6)


def test_loop_kv_reuse_first_unrolls_with_exact_parity():
    src = """
    def step(s):
        return add(s, attention(s, 2, rope=True, name="loop_attn"))
    out = loop(step, x, steps=3, kv_mode="reuse_first", name="core")
    """
    model = network(src, input_shape=("B", 8, 16), output_shape=("B", 8, 16), device="cpu", initialization_seed=37).eval()
    x = torch.randn(2, 8, 16)
    export_mod = prepare_for_export(model, (x,), unroll_loops=True, freeze_caches=True)
    assert "nodes.n_core.body.nodes.n_loop_attn" in export_mod.export_metadata
    ep = _export_dynamic(export_mod, x)
    _assert_hygienic(ep, forbid_trig_arange=True)
    for bs in (1, 3):
        xt = torch.randn(bs, 8, 16)
        with torch.no_grad():
            torch.testing.assert_close(ep.module()(xt), model(xt), atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# 6. Direct SymInt fixes (EqualLinear, Chunk(dim=0)) & Training-op Stripping
# ---------------------------------------------------------------------------


def test_equalized_linear_and_chunk_dim0_dynamic_batch_without_folding():
    src = """
    pair = concat(x, x, axis=0)
    h = linear(pair, 16, equalized=True, name="eq_lin")
    a, b = chunk(h, 2, dim=0, name="ch0")
    out = add(a, b)
    """
    model = network(src, input_shape=("B", 8), output_shape=("B", 16), device="cpu", initialization_seed=5).eval()
    x = torch.randn(2, 8)
    # Test EqualLinear live (fold_weights=False) AND Chunk(dim=0) under dynamic batch SymInt!
    export_mod = prepare_for_export(model, (x,), fold_weights=False)
    assert isinstance(export_mod["eq_lin"], EqualLinear) and export_mod["eq_lin"].equalized
    ep = _export_dynamic(export_mod, x)
    for bs in (1, 3, 5):
        xt = torch.randn(bs, 8)
        with torch.no_grad():
            torch.testing.assert_close(ep.module()(xt), model(xt), atol=1e-5, rtol=1e-5)


def test_strip_training_ops_and_flagship_combined_generator_pattern():
    src = """
    h = linear(x, 64 * 16, equalized=True, name="g_stem")
    h = reshape(h, 64, 16)
    h = drop_path(h, 0.1, name="dp")
    h = stop_grad(h, name="sg")
    b = attention(h, 2, rope=True, spatial_shape=(8, 8), name="s8_attn")
    h = add(h, b)
    sh = feed_forward(h, 32, activation="gelu", dropout=0.1, name="s8_shared")
    rt = moe(h, 4, 24, top_k=2, scoring="sigmoid", name="s8_moe")
    h = add(h, add(sh, rt))
    h = linear(h, 4 * 8, init={"weight": icnr(scale=2), "bias": 0}, name="up16_proj")
    h = permute(h, 2, 1)
    h = reshape(h, 4 * 8, 8, 8)
    h = pixel_shuffle(h, 2, blur=True, name="up16")
    h = reshape(h, 8, 256)
    h = permute(h, 2, 1)
    b = attention(h, 2, rope=True, spatial_shape=(16, 16), window_size=3, window_mode="2d", name="s16_attn")
    h = add(h, b)
    h = linear(h, 3, name="g_rgb")
    h = permute(h, 2, 1)
    h = reshape(h, 3, 16, 16)
    out = tanh(h)
    """
    model = network(src, input_shape=("B", 16), output_shape=("B", 3, 16, 16), device="cpu", initialization_seed=42).eval()
    x = torch.randn(2, 16)
    export_mod = prepare_for_export(model, (x,))
    assert isinstance(export_mod["dp"], nn.Identity)
    assert isinstance(export_mod["sg"], nn.Identity)
    assert isinstance(export_mod["s8_shared"].dropout, nn.Identity)
    assert export_mod.export_metadata["nodes.n_g_rgb"]["op"] == "linear"

    ep = _export_dynamic(export_mod, x)
    _assert_hygienic(ep, forbid_trig_arange=True)
    for bs in (1, 3):
        xt = torch.randn(bs, 16)
        with torch.no_grad():
            torch.testing.assert_close(ep.module()(xt), model(xt), atol=1e-5, rtol=1e-5)


@pytest.mark.cuda
def test_prepare_for_export_cuda_parity():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    src = """
    b = attention(x, 2, rope=True, spatial_shape=(8, 8), window_size=3, window_mode="2d", name="attn")
    h = add(x, b)
    out = add(h, moe(h, 4, 24, top_k=2, scoring="sigmoid", name="moe"))
    """
    model = network(src, input_shape=("B", 64, 16), output_shape=("B", 64, 16), device="cuda:0", initialization_seed=7).eval()
    x = torch.randn(2, 64, 16, device="cuda:0")
    export_mod = prepare_for_export(model, (x,))
    ep = _export_dynamic(export_mod, x)
    _assert_hygienic(ep, forbid_trig_arange=True)
    for bs in (1, 3):
        xt = torch.randn(bs, 64, 16, device="cuda:0")
        with torch.no_grad():
            torch.testing.assert_close(ep.module()(xt), model(xt), atol=1e-5, rtol=1e-5)
