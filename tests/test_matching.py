"""Comprehensive unit tests for HNDL name-then-structure IR weight matching."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest
import torch
from torch import nn

import hndl
from hndl import NodeMatch, PlanAlignment, Registry, ResolvedPlan, align_plans, ops, resolve, resolve_callable
from hndl.torch import (
    KeyMatch,
    WeightMatchReceipt,
    build,
    load_matched_state_dict,
    match_state_dict,
    network,
)


def _fill_distinct_weights(model: nn.Module, offset: float = 1.0) -> None:
    """Populate every unique parameter with distinct deterministic values."""
    with torch.no_grad():
        seen = set()
        idx = 0
        for param in model.parameters():
            if id(param) in seen:
                continue
            seen.add(id(param))
            numel = param.numel()
            vals = torch.linspace(offset + idx * 0.1, offset + idx * 0.1 + 0.05, numel, dtype=param.dtype)
            param.copy_(vals.reshape(param.shape))
            idx += 1


# ------------------------------------------------------------------------------
# 1. Lazy import, public exports & semantic_digest backward compatibility
# ------------------------------------------------------------------------------


def test_matching_imports_without_torch():
    cmd = (
        "import sys\n"
        "assert 'torch' not in sys.modules\n"
        "import hndl\n"
        "from hndl import NodeMatch, PlanAlignment, align_plans\n"
        "from hndl.matching import align_plans as ap\n"
        "assert ap is align_plans\n"
        "assert 'torch' not in sys.modules, 'torch was imported by hndl.matching!'\n"
    )
    res = subprocess.run([sys.executable, "-c", cmd], capture_output=True, text=True)
    assert res.returncode == 0, f"torch-free import check failed:\n{res.stderr}"


def test_public_exports_present():
    for name in ("NodeMatch", "PlanAlignment", "align_plans"):
        assert name in hndl.__all__
        assert hasattr(hndl, name)
    for name in ("KeyMatch", "WeightMatchReceipt", "match_state_dict", "load_matched_state_dict"):
        assert name in hndl.torch.__all__
        assert hasattr(hndl.torch, name)


def test_semantic_digest_unchanged_with_capture_hints():
    """Capture hints in node.source are strictly excluded from semantic_digest."""
    src = """\
def block(h, c):
    b = conv(h, c, kernel_size=3, padding=1, name="c1")
    b = relu(b)
    b = conv(b, c, kernel_size=1)
    return add(h, b)

h = conv(x, 8, kernel_size=3, padding=1, name="stem")
for _ in range(2):
    h = block(h, 8, name="blk")
out = conv(h, 4, kernel_size=1, name="head")
"""
    plan = resolve(src, input_shape=("B", 3, 8, 8), output_shape=("B", 4, 8, 8))
    # Verify capture hints exist on macro nodes
    blk_nodes = [n for n in plan.nodes if n.id.startswith("blk_")]
    assert any(n.source.get("explicit_name") is True and n.source.get("local_name") == "c1" for n in blk_nodes)
    assert any(n.source.get("explicit_name") is False and n.source.get("macro_body_index") == 2 for n in blk_nodes)

    # Strip new capture hints from JSON and verify semantic_digest is identical
    data = json.loads(plan.to_json())
    for node_dict in data["nodes"]:
        node_dict["source"].pop("explicit_name", None)
        node_dict["source"].pop("local_name", None)
        node_dict["source"].pop("macro_body_index", None)
    data.pop("artifact_digest")
    from hndl.types import canonical, digest

    data["artifact_digest"] = digest(data)
    legacy_plan = ResolvedPlan.from_json(canonical(data))
    assert legacy_plan.semantic_digest == plan.semantic_digest


# ------------------------------------------------------------------------------
# 2. Tier 0: Identical plan fast-path
# ------------------------------------------------------------------------------


def test_tier0_identical_plan_fast_path():
    source = """\
h = linear(x, 32)
h = relu(h)
h = linear(h, 16)
h = layer_norm(h)
out = linear(h, 8)
"""
    plan_s = resolve(source, input_shape=("B", 12), output_shape=("B", 8))
    plan_t = resolve(source, input_shape=("B", 12), output_shape=("B", 8))

    alignment = plan_s.align(plan_t)
    assert isinstance(alignment, PlanAlignment)
    assert alignment.semantic_identical is True
    assert alignment.unmatched_target == ()
    assert alignment.unmatched_source == ()
    assert alignment.ambiguous == ()
    # Stateless relu node is excluded from alignment
    assert [m.target_node for m in alignment.matches] == ["n0", "n2", "n3", "n4"]
    assert all(m.tier == 0 and m.score == 1.0 for m in alignment.matches)

    # Verify JSON-serializable to_dict() and target_to_source()
    encoded = json.dumps(alignment.to_dict())
    decoded = json.loads(encoded)
    assert decoded["semantic_identical"] is True
    assert isinstance(decoded["matches"], list)
    assert set(alignment.target_to_source().keys()) == {"n0", "n2", "n3", "n4"}

    # Full weight transfer preserves exact numeric output
    src_model = build(plan_s, device="cpu", initialization_seed=11)
    tgt_model = build(plan_t, device="cpu", initialization_seed=99)
    x = torch.randn(4, 12)
    assert not torch.allclose(src_model(x=x)["output"], tgt_model(x=x)["output"])

    receipt = load_matched_state_dict(tgt_model, src_model.state_dict(), source_plan=plan_s)
    assert all(isinstance(m, KeyMatch) for m in receipt.matched)
    assert receipt.unmatched_target == ()
    assert receipt.unmatched_source == ()
    assert receipt.new_param_count == 0
    assert receipt.dropped_source_param_count == 0
    assert receipt.matched_param_count == receipt.total_target_param_count
    assert torch.equal(src_model(x=x)["output"], tgt_model(x=x)["output"])


# ------------------------------------------------------------------------------
# 3. Adding a parallel branch (appended AND prepended) — explicit AND unnamed
# ------------------------------------------------------------------------------


@pytest.mark.parametrize("prepend", [False, True])
def test_parallel_branch_added_explicit_names(prepend):
    src_code = """\
stem = conv(x, 8, kernel_size=3, padding=1, name="stem")
h = relu(stem)
b1 = conv(h, 8, kernel_size=3, padding=1, name="branch_a")
b1 = relu(b1)
out = conv(b1, 4, kernel_size=1, name="head")
"""
    if prepend:
        tgt_code = """\
stem = conv(x, 8, kernel_size=3, padding=1, name="stem")
h = relu(stem)
b_new = conv(h, 8, kernel_size=5, padding=2, name="branch_b")
b_new = relu(b_new)
b1 = conv(h, 8, kernel_size=3, padding=1, name="branch_a")
b1 = relu(b1)
merged = add(b_new, b1)
out = conv(merged, 4, kernel_size=1, name="head")
"""
    else:
        tgt_code = """\
stem = conv(x, 8, kernel_size=3, padding=1, name="stem")
h = relu(stem)
b1 = conv(h, 8, kernel_size=3, padding=1, name="branch_a")
b1 = relu(b1)
b_new = conv(h, 8, kernel_size=5, padding=2, name="branch_b")
b_new = relu(b_new)
merged = add(b1, b_new)
out = conv(merged, 4, kernel_size=1, name="head")
"""
    shapes = {"input_shape": ("B", 3, 8, 8), "output_shape": ("B", 4, 8, 8)}
    plan_s = resolve(src_code, **shapes)
    plan_t = resolve(tgt_code, **shapes)

    alignment = align_plans(plan_s, plan_t)
    t2s = alignment.target_to_source()
    assert set(t2s.keys()) == {"stem", "branch_a", "head"}
    assert all(m.tier == 1 and m.source_node == m.target_node for m in t2s.values())
    assert alignment.unmatched_target == ("branch_b",)
    assert alignment.unmatched_source == ()
    assert alignment.ambiguous == ()

    src_model = build(plan_s, device="cpu", initialization_seed=1)
    tgt_model = build(plan_t, device="cpu", initialization_seed=2)
    receipt = load_matched_state_dict(tgt_model, src_model.state_dict(), source_plan=plan_s)
    assert receipt.unmatched_source == ()
    assert set(receipt.unmatched_target) == {"nodes.n_branch_b.weight", "nodes.n_branch_b.bias"}
    # Zeroing the new branch makes target output match source output bit-for-bit
    with torch.no_grad():
        tgt_model["branch_b"].weight.zero_()
        tgt_model["branch_b"].bias.zero_()
    x = torch.randn(2, 3, 8, 8)
    assert torch.allclose(src_model(x=x)["output"], tgt_model(x=x)["output"], atol=1e-6)


@pytest.mark.parametrize("prepend", [False, True])
def test_parallel_branch_added_unnamed_ops(prepend):
    src_code = """\
h = conv(x, 8, kernel_size=3, padding=1)
h = relu(h)
b1 = conv(h, 8, kernel_size=3, padding=1)
b1 = relu(b1)
out = conv(b1, 4, kernel_size=1)
"""
    if prepend:
        tgt_code = """\
h = conv(x, 8, kernel_size=3, padding=1)
h = relu(h)
b_new = conv(h, 4, kernel_size=3, padding=1)
b_new = relu(b_new)
b_new = conv(b_new, 8, kernel_size=1)
b1 = conv(h, 8, kernel_size=3, padding=1)
b1 = relu(b1)
merged = add(b_new, b1)
out = conv(merged, 4, kernel_size=1)
"""
    else:
        tgt_code = """\
h = conv(x, 8, kernel_size=3, padding=1)
h = relu(h)
b1 = conv(h, 8, kernel_size=3, padding=1)
b1 = relu(b1)
b_new = conv(h, 4, kernel_size=3, padding=1)
b_new = relu(b_new)
b_new = conv(b_new, 8, kernel_size=1)
merged = add(b1, b_new)
out = conv(merged, 4, kernel_size=1)
"""
    shapes = {"input_shape": ("B", 8, 8, 8), "output_shape": ("B", 4, 8, 8)}
    plan_s = resolve(src_code, **shapes)
    plan_t = resolve(tgt_code, **shapes)

    alignment = align_plans(plan_s, plan_t)
    t2s = alignment.target_to_source()
    assert alignment.ambiguous == ()
    assert alignment.unmatched_source == ()
    # Source stateful nodes: n0 (stem 8->8), n2 (b1 8->8), n4 (head 8->4)
    if prepend:
        # Target stateful nodes: n0 (stem), n2 (b_new 8->4), n4 (b_new 4->8), n5 (b1 8->8), n8 (head 8->4)
        assert t2s["n0"].source_node == "n0"
        assert t2s["n5"].source_node == "n2"
        assert t2s["n8"].source_node == "n4"
        assert alignment.unmatched_target == ("n2", "n4")
    else:
        # Target stateful nodes: n0 (stem), n2 (b1), n4 (b_new 8->4), n6 (b_new 4->8), n8 (head)
        assert t2s["n0"].source_node == "n0"
        assert t2s["n2"].source_node == "n2"
        assert t2s["n8"].source_node == "n4"
        assert alignment.unmatched_target == ("n4", "n6")

    # Verify numerical equality when new branch is zeroed
    src_model = build(plan_s, device="cpu", initialization_seed=5)
    tgt_model = build(plan_t, device="cpu", initialization_seed=9)
    load_matched_state_dict(tgt_model, src_model.state_dict(), source_plan=plan_s)
    new_exit = "n4" if prepend else "n6"
    with torch.no_grad():
        tgt_model[new_exit].weight.zero_()
        tgt_model[new_exit].bias.zero_()
    x = torch.randn(2, 8, 8, 8)
    assert torch.allclose(src_model(x=x)["output"], tgt_model(x=x)["output"], atol=1e-6)


# ------------------------------------------------------------------------------
# 4. Growing a for _ in range(3) -> range(4) loop (named AND unnamed macro)
# ------------------------------------------------------------------------------


def test_grow_loop_named_macro():
    macro = """\
def res_unit(h, c):
    b = conv(h, c, kernel_size=3, padding=1, name="c1")
    b = relu(b)
    b = conv(b, c, kernel_size=1, name="c2")
    return add(h, b)
"""
    src_code = macro + """\
h = conv(x, 8, kernel_size=3, padding=1, name="stem")
for _ in range(3):
    h = res_unit(h, 8, name="blk")
out = conv(h, 4, kernel_size=1, name="head")
"""
    tgt_code = macro + """\
h = conv(x, 8, kernel_size=3, padding=1, name="stem")
for _ in range(4):
    h = res_unit(h, 8, name="blk")
out = conv(h, 4, kernel_size=1, name="head")
"""
    shapes = {"input_shape": ("B", 3, 8, 8), "output_shape": ("B", 4, 8, 8)}
    plan_s = resolve(src_code, **shapes)
    plan_t = resolve(tgt_code, **shapes)

    alignment = align_plans(plan_s, plan_t)
    t2s = alignment.target_to_source()
    assert alignment.unmatched_source == ()
    assert alignment.unmatched_target == ("blk_3_c1", "blk_3_c2")
    for i in range(3):
        assert t2s[f"blk_{i}_c1"].source_node == f"blk_{i}_c1"
        assert t2s[f"blk_{i}_c1"].tier == 1
        assert t2s[f"blk_{i}_c2"].source_node == f"blk_{i}_c2"
        assert t2s[f"blk_{i}_c2"].tier == 1
    assert t2s["stem"].source_node == "stem"
    assert t2s["head"].source_node == "head"


def test_grow_loop_unnamed_macro_and_unnamed_ops():
    macro = """\
def res_unit(h, c):
    b = conv(h, c, kernel_size=3, padding=1)
    b = relu(b)
    b = conv(b, c, kernel_size=1)
    return add(h, b)
"""
    src_code = macro + """\
h = conv(x, 8, kernel_size=3, padding=1)
for _ in range(3):
    h = res_unit(h, 8)
out = conv(h, 4, kernel_size=1)
"""
    tgt_code = macro + """\
h = conv(x, 8, kernel_size=3, padding=1)
for _ in range(4):
    h = res_unit(h, 8)
out = conv(h, 4, kernel_size=1)
"""
    shapes = {"input_shape": ("B", 3, 8, 8), "output_shape": ("B", 4, 8, 8)}
    plan_s = resolve(src_code, **shapes)
    plan_t = resolve(tgt_code, **shapes)

    alignment = align_plans(plan_s, plan_t)
    t2s = alignment.target_to_source()
    assert alignment.ambiguous == ()
    assert alignment.unmatched_source == ()

    # Iterations 0, 1, 2 inside unnamed macro match at Tier 2 via (macro_chain, iter_pos, body_idx)
    t_macro_conv = [n for n in plan_t.nodes if n.source.get("macros") and n.op == "conv2d@1"]
    s_macro_conv = [n for n in plan_s.nodes if n.source.get("macros") and n.op == "conv2d@1"]
    assert len(s_macro_conv) == 6
    assert len(t_macro_conv) == 8
    for s_n, t_n in zip(s_macro_conv, t_macro_conv[:6]):
        assert t2s[t_n.id].source_node == s_n.id
        assert t2s[t_n.id].tier == 2
    assert set(alignment.unmatched_target) == {t_macro_conv[6].id, t_macro_conv[7].id}

    # Stem and head match via Tier 3
    src_head = plan_s.nodes[-1].id
    tgt_head = plan_t.nodes[-1].id
    assert t2s[tgt_head].source_node == src_head

    # Numerical parity when new 4th residual block exit conv is zeroed
    src_model = build(plan_s, device="cpu", initialization_seed=10)
    tgt_model = build(plan_t, device="cpu", initialization_seed=20)
    load_matched_state_dict(tgt_model, src_model.state_dict(), source_plan=plan_s)
    with torch.no_grad():
        tgt_model[t_macro_conv[7].id].weight.zero_()
        tgt_model[t_macro_conv[7].id].bias.zero_()
    x = torch.randn(2, 3, 8, 8)
    assert torch.allclose(src_model(x=x)["output"], tgt_model(x=x)["output"], atol=1e-6)


def test_grow_loop_prepended_unnamed_macro_shifts_call_counter():
    """Prepending an unnamed macro call before a loop shifts res_unit_0 -> res_unit_1."""
    macro = """\
def res_unit(h, c):
    b = conv(h, c, kernel_size=3, padding=1, name="dw")
    b = relu(b)
    return add(h, b)
"""
    src_code = macro + """\
h = conv(x, 8, kernel_size=1, name="stem")
for _ in range(3):
    h = res_unit(h, 8)
out = conv(h, 4, kernel_size=1, name="head")
"""
    tgt_code = macro + """\
h = conv(x, 8, kernel_size=1, name="stem")
h = res_unit(h, 8)
for _ in range(4):
    h = res_unit(h, 8)
out = conv(h, 4, kernel_size=1, name="head")
"""
    shapes = {"input_shape": ("B", 3, 8, 8), "output_shape": ("B", 4, 8, 8)}
    plan_s = resolve(src_code, **shapes)
    plan_t = resolve(tgt_code, **shapes)

    alignment = align_plans(plan_s, plan_t)
    t2s = alignment.target_to_source()
    # Prepended call is res_unit_0_dw (iter_pos=()); loop iters 0,1,2 are res_unit_1_dw0..res_unit_3_dw2!
    # Auto-numbered res_unit_0_dw MUST NOT steal loop iter 0's weights!
    assert alignment.unmatched_target == ("res_unit_0_dw", "res_unit_4_dw3")
    assert t2s["res_unit_1_dw0"].source_node == "res_unit_0_dw0"
    assert t2s["res_unit_2_dw1"].source_node == "res_unit_1_dw1"
    assert t2s["res_unit_3_dw2"].source_node == "res_unit_2_dw2"
    assert all(t2s[k].tier == 2 for k in ("res_unit_1_dw0", "res_unit_2_dw1", "res_unit_3_dw2"))


# ------------------------------------------------------------------------------
# 5. Mid-graph & mid-macro insertion (auto-ID n0 MUST NOT steal shifted weights)
# ------------------------------------------------------------------------------


def test_prepend_layer_does_not_steal_n0_weights():
    """Prepending an identical-shape unnamed layer before n0 -> ln -> head shifts n0 -> n2."""
    src_code = """\
h = linear(x, 16)
h = layer_norm(h, name="ln")
h = relu(h)
out = linear(h, 8, name="head")
"""
    tgt_code = """\
h = linear(x, 16)
h = relu(h)
h = linear(h, 16)
h = layer_norm(h, name="ln")
h = relu(h)
out = linear(h, 8, name="head")
"""
    shapes = {"input_shape": ("B", 16), "output_shape": ("B", 8)}
    plan_s = resolve(src_code, **shapes)
    plan_t = resolve(tgt_code, **shapes)

    alignment = align_plans(plan_s, plan_t)
    t2s = alignment.target_to_source()
    assert t2s["ln"].source_node == "ln"
    assert t2s["head"].source_node == "head"
    # n0 in target is the NEW prepended layer; n2 in target is the OLD n0 feeding ln!
    assert "n0" in alignment.unmatched_target
    assert t2s["n2"].source_node == "n0"
    assert t2s["n2"].tier == 3


def test_mid_graph_insertion_unnamed_chain():
    src_code = """\
h = linear(x, 32)
h = relu(h)
out = linear(h, 8)
"""
    tgt_code = """\
h = linear(x, 32)
h = relu(h)
h = linear(h, 32)
h = relu(h)
out = linear(h, 8)
"""
    shapes = {"input_shape": ("B", 16), "output_shape": ("B", 8)}
    plan_s = resolve(src_code, **shapes)
    plan_t = resolve(tgt_code, **shapes)

    alignment = align_plans(plan_s, plan_t)
    t2s = alignment.target_to_source()
    assert t2s["n0"].source_node == "n0"
    assert t2s["n4"].source_node == "n2"
    assert alignment.unmatched_target == ("n2",)
    assert alignment.unmatched_source == ()


def test_mid_macro_insertion():
    src_code = """\
def mlp_block(h):
    h = linear(h, 32)
    h = relu(h)
    h = linear(h, 16)
    return h

out = mlp_block(x, name="b0")
"""
    tgt_code = """\
def mlp_block(h):
    h = linear(h, 32)
    h = layer_norm(h)
    h = relu(h)
    h = linear(h, 32)
    h = relu(h)
    h = linear(h, 16)
    return h

out = mlp_block(x, name="b0")
"""
    shapes = {"input_shape": ("B", 16), "output_shape": ("B", 16)}
    plan_s = resolve(src_code, **shapes)
    plan_t = resolve(tgt_code, **shapes)

    alignment = align_plans(plan_s, plan_t)
    t2s = alignment.target_to_source()
    # b0_n0 (16->32) matches at Tier 2; b0_n5 (32->16, shifted from b0_n2) matches at Tier 3!
    assert t2s["b0_n0"].source_node == "b0_n0"
    assert t2s["b0_n0"].tier == 2
    assert t2s["b0_n5"].source_node == "b0_n2"
    assert t2s["b0_n5"].tier == 3
    assert set(alignment.unmatched_target) == {"b0_n1", "b0_n3"}
    assert alignment.unmatched_source == ()


# ------------------------------------------------------------------------------
# 6. Parameter ties, partial-node matches (bias=False -> True), shape mismatches
# ------------------------------------------------------------------------------


def test_parameter_ties_not_double_counted_or_mismatched():
    code = """\
a = linear(x, 16, name="a")
h = relu(a)
out = linear(h, 16, name="b", tie={"weight": "a.weight"})
"""
    shapes = {"input_shape": ("B", 16), "output_shape": ("B", 16)}
    plan_s = resolve(code, **shapes)
    plan_t = resolve(code, **shapes)
    src_model = build(plan_s, device="cpu", initialization_seed=3)
    tgt_model = build(plan_t, device="cpu", initialization_seed=7)

    assert tgt_model["b"].weight is tgt_model["a"].weight
    a_weight_id = id(tgt_model["a"].weight)

    receipt = load_matched_state_dict(tgt_model, src_model.state_dict(), source_plan=plan_s)
    unique_target_params = sum(p.numel() for p in tgt_model.parameters())
    assert receipt.total_target_param_count == unique_target_params
    assert receipt.matched_param_count == unique_target_params
    assert receipt.new_param_count == 0
    assert receipt.dropped_source_param_count == 0
    assert receipt.unmatched_target == ()
    assert receipt.unmatched_source == ()
    assert id(tgt_model["a"].weight) == a_weight_id
    assert tgt_model["b"].weight is tgt_model["a"].weight

    x = torch.randn(3, 16)
    assert torch.equal(src_model(x=x)["output"], tgt_model(x=x)["output"])


def test_partial_node_match_bias_false_to_true():
    src_code = 'h = linear(x, 16, bias=False, name="fc")\nout = relu(h)\n'
    tgt_code = 'h = linear(x, 16, bias=True, name="fc")\nout = relu(h)\n'
    shapes = {"input_shape": ("B", 8), "output_shape": ("B", 16)}
    plan_s = resolve(src_code, **shapes)
    plan_t = resolve(tgt_code, **shapes)

    src_model = build(plan_s, device="cpu", initialization_seed=1)
    tgt_model = build(plan_t, device="cpu", initialization_seed=2)
    orig_bias = tgt_model["fc"].bias.detach().clone()

    receipt = load_matched_state_dict(tgt_model, src_model.state_dict(), source_plan=plan_s)
    assert [m.target_key for m in receipt.matched] == ["nodes.n_fc.weight"]
    assert receipt.unmatched_target == ("nodes.n_fc.bias",)
    assert receipt.unmatched_source == ()
    assert receipt.matched_param_count == 8 * 16
    assert receipt.new_param_count == 16
    assert receipt.total_target_param_count == 8 * 16 + 16
    assert torch.equal(tgt_model["fc"].weight, src_model["fc"].weight)
    assert torch.equal(tgt_model["fc"].bias, orig_bias)


def test_shape_and_kernel_mismatch_rejected():
    src_code = 'h = conv(x, 8, kernel_size=3, padding=1, name="c")\nout = relu(h)\n'
    tgt_code_k = 'h = conv(x, 8, kernel_size=5, padding=2, name="c")\nout = relu(h)\n'
    tgt_code_w = 'h = conv(x, 16, kernel_size=3, padding=1, name="c")\nout = relu(h)\n'

    plan_s = resolve(src_code, input_shape=("B", 4, 8, 8), output_shape=("B", 8, 8, 8))
    plan_tk = resolve(tgt_code_k, input_shape=("B", 4, 8, 8), output_shape=("B", 8, 8, 8))
    plan_tw = resolve(tgt_code_w, input_shape=("B", 4, 8, 8), output_shape=("B", 16, 8, 8))

    # Same I/O shapes [B, 4, 8, 8] -> [B, 8, 8, 8], but kernel 3x3 vs 5x5 -> MUST reject!
    align_k = align_plans(plan_s, plan_tk)
    assert align_k.matches == ()
    assert align_k.unmatched_target == ("c",)
    assert align_k.unmatched_source == ("c",)

    # Channel mismatch 8 -> 16 -> MUST reject!
    align_w = align_plans(plan_s, plan_tw)
    assert align_w.matches == ()
    assert align_w.unmatched_target == ("c",)
    assert align_w.unmatched_source == ("c",)

    # Also test dtype mismatch rejection (int tensor cannot load into float param)
    tgt_model = build(plan_s, device="cpu", initialization_seed=1)
    bad_sd = {k: torch.zeros_like(v, dtype=torch.int64) for k, v in tgt_model.state_dict().items()}
    receipt = load_matched_state_dict(tgt_model, bad_sd, source_plan=plan_s)
    assert receipt.matched == ()
    assert set(receipt.unmatched_target) == {"nodes.n_c.weight", "nodes.n_c.bias"}


# ------------------------------------------------------------------------------
# 7. Ambiguity guard (identical unnamed parallel branches)
# ------------------------------------------------------------------------------


def test_ambiguous_identical_unnamed_parallel_branches():
    # Inline unnamed parallel branches (no distinct bindings, no explicit names)
    src_code = "out = concat(linear(x, 16), linear(x, 16), axis=1)\n"
    tgt_code = "out = concat(linear(x, 16), linear(x, 16), linear(x, 16), axis=1)\n"
    plan_s = resolve(src_code, input_shape=("B", 8), output_shape=("B", 32))
    plan_t = resolve(tgt_code, input_shape=("B", 8), output_shape=("B", 48))

    # Default strict_ambiguous=False skips ambiguous branches safely and records hints
    alignment = align_plans(plan_s, plan_t, strict_ambiguous=False)
    assert alignment.matches == ()
    assert len(alignment.ambiguous) > 0
    assert all('name="..."' in entry["hint"] for entry in alignment.ambiguous)
    assert set(alignment.unmatched_target) == {"n0", "n1", "n2"}
    assert set(alignment.unmatched_source) == {"n0", "n1"}

    # strict_ambiguous=True raises ValueError
    with pytest.raises(ValueError, match="Ambiguous"):
        align_plans(plan_s, plan_t, strict_ambiguous=True)

    # load_matched_state_dict propagates strict_ambiguous=True
    src_model = build(plan_s, device="cpu", initialization_seed=1)
    tgt_model = build(plan_t, device="cpu", initialization_seed=2)
    with pytest.raises(ValueError, match="Ambiguous"):
        load_matched_state_dict(tgt_model, src_model.state_dict(), source_plan=plan_s, strict_ambiguous=True)

    receipt = load_matched_state_dict(tgt_model, src_model.state_dict(), source_plan=plan_s, strict_ambiguous=False)
    assert receipt.matched == ()
    assert len(receipt.ambiguous) > 0


def test_ambiguous_callable_parallel_branches():
    def src_fn(x):
        return ops.add(ops.linear(x, 16), ops.linear(x, 16))

    def tgt_fn(x):
        a = ops.linear(x, 16)
        b = ops.linear(x, 16)
        c = ops.linear(x, 16)
        return ops.concat(a, b, c, axis=1)

    ps = resolve_callable(src_fn, input_shape=("B", 8), output_shape=("B", 16))
    pt = resolve_callable(tgt_fn, input_shape=("B", 8), output_shape=("B", 48))
    alignment = align_plans(ps, pt, strict_ambiguous=False)
    assert alignment.matches == ()
    assert len(alignment.ambiguous) > 0
    with pytest.raises(ValueError, match="Ambiguous"):
        align_plans(ps, pt, strict_ambiguous=True)


def test_distinct_bindings_disambiguate_parallel_branches():
    src_code = """\
a = linear(x, 16)
b = linear(x, 16)
out = concat(a, b, axis=1)
"""
    tgt_code = """\
a = linear(x, 16)
b = linear(x, 16)
c = linear(x, 16)
out = concat(a, b, c, axis=1)
"""
    plan_s = resolve(src_code, input_shape=("B", 8), output_shape=("B", 32))
    plan_t = resolve(tgt_code, input_shape=("B", 8), output_shape=("B", 48))
    alignment = align_plans(plan_s, plan_t)
    t2s = alignment.target_to_source()
    assert t2s["n0"].source_node == "n0"
    assert t2s["n1"].source_node == "n1"
    assert alignment.unmatched_target == ("n2",)
    assert alignment.ambiguous == ()


# ------------------------------------------------------------------------------
# 8. In-place id(p) preservation, optimizer refs, read-only match_state_dict,
#    GraphModule watch/cache invalidation & numeric parity
# ------------------------------------------------------------------------------


def test_inplace_id_preservation_and_optimizer_refs():
    src_code = """\
h = conv(x, 8, kernel_size=3, padding=1, name="stem")
h = batch_norm(h, name="bn")
h = relu(h)
out = conv(h, 4, kernel_size=1, name="head")
"""
    tgt_code = """\
h = conv(x, 8, kernel_size=3, padding=1, name="stem")
h = batch_norm(h, name="bn")
h = relu(h)
skip = conv(h, 8, kernel_size=1, name="extra")
h = add(h, skip)
out = conv(h, 4, kernel_size=1, name="head")
"""
    shapes = {"input_shape": ("B", 3, 8, 8), "output_shape": ("B", 4, 8, 8)}
    plan_s = resolve(src_code, **shapes)
    plan_t = resolve(tgt_code, **shapes)

    src_model = build(plan_s, device="cpu", initialization_seed=12)
    tgt_model = build(plan_t, device="cpu", initialization_seed=34)

    # Update BN running stats on source
    src_model.train()
    _ = src_model(x=torch.randn(4, 3, 8, 8))
    src_model.eval()
    tgt_model.eval()

    # Warm target GraphModule validated cache & bind an optimizer to live parameters
    x_test = torch.randn(2, 3, 8, 8)
    _ = tgt_model(x=x_test)
    opt = torch.optim.SGD(tgt_model.parameters(), lr=0.01)
    param_ids_before = {name: id(p) for name, p in tgt_model.named_parameters()}
    buf_ids_before = {name: id(b) for name, b in tgt_model.named_buffers()}
    opt_param_ids_before = [id(p) for g in opt.param_groups for p in g["params"]]

    # match_state_dict must NOT mutate model weights
    stem_before = tgt_model["stem"].weight.detach().clone()
    preview = match_state_dict(tgt_model, src_model.state_dict(), source_plan=plan_s)
    assert isinstance(preview, WeightMatchReceipt)
    assert torch.equal(tgt_model["stem"].weight, stem_before)
    assert len(preview.buffers_loaded) == 3  # running_mean, running_var, num_batches_tracked

    # load_matched_state_dict copies in-place, preserving every id(p) and id(buf)
    receipt = load_matched_state_dict(tgt_model, src_model.state_dict(), source_plan=plan_s)
    param_ids_after = {name: id(p) for name, p in tgt_model.named_parameters()}
    buf_ids_after = {name: id(b) for name, b in tgt_model.named_buffers()}
    opt_param_ids_after = [id(p) for g in opt.param_groups for p in g["params"]]

    assert param_ids_after == param_ids_before
    assert buf_ids_after == buf_ids_before
    assert opt_param_ids_after == opt_param_ids_before

    # Verify JSON-serializability of receipt.to_dict()
    receipt_json = json.dumps(receipt.to_dict())
    parsed = json.loads(receipt_json)
    assert parsed["matched_param_count"] == receipt.matched_param_count
    assert parsed["total_target_param_count"] == receipt.matched_param_count + receipt.new_param_count

    # Zero extra branch and check exact numerical equality in eval mode (BN buffers transferred!)
    with torch.no_grad():
        tgt_model["extra"].weight.zero_()
        tgt_model["extra"].bias.zero_()
    assert torch.allclose(src_model(x=x_test)["output"], tgt_model(x=x_test)["output"], atol=1e-6)


@pytest.mark.parametrize("name", ["", ', name="time"'])
def test_sinusoidal_embed_buffer_matching_requires_same_period(name):
    shapes = dict(input_shape=("B", 1), output_shape=("B", 64), device="cpu")
    source = network(f"sinusoidal_embed(64{name})", **shapes)
    target = network(f"sinusoidal_embed(64, max_period=100.0{name})", **shapes)
    x = torch.tensor([[1.0], [2.0]])
    before = target(x)
    freqs = target[0].freqs.clone()
    assert not torch.equal(source[0].freqs, freqs)
    assert align_plans(source.plan, target.plan).matches == ()
    receipt = load_matched_state_dict(target, source.state_dict(), source_plan=source.plan)
    assert receipt.buffers_loaded == ()
    assert torch.equal(target[0].freqs, freqs)
    assert torch.equal(target(x), before)

    compatible = network(f"sinusoidal_embed(64, max_period=10000.0{name})", **shapes)
    receipt = load_matched_state_dict(compatible, source.state_dict(), source_plan=source.plan)
    assert receipt.buffers_loaded == (f"nodes.n_{compatible.plan.nodes[0].id}.freqs",)


def test_copy_buffers_false_and_separate_source_buffers():
    code = """\
h = fourier_features(x, 8, name="ff")
out = linear(h, 4, name="head")
"""
    plan = resolve(code, input_shape=("B", 4, 2), output_shape=("B", 4, 4))
    src_model = build(plan, device="cpu", initialization_seed=1)
    tgt_model = build(plan, device="cpu", initialization_seed=2)
    orig_freq = tgt_model["ff"].frequencies.detach().clone()

    # copy_buffers=False leaves frequencies untouched
    r_no_buf = load_matched_state_dict(
        tgt_model, src_model.state_dict(), source_plan=plan, copy_buffers=False
    )
    assert r_no_buf.buffers_loaded == ()
    assert r_no_buf.buffers_unmatched_target == ("nodes.n_ff.frequencies",)
    assert torch.equal(tgt_model["ff"].frequencies, orig_freq)

    # Separate source_buffers dict loads frequencies cleanly
    r_sep = load_matched_state_dict(
        tgt_model,
        dict(src_model.named_parameters()),
        source_plan=plan,
        source_buffers=dict(src_model.named_buffers()),
        copy_buffers=True,
    )
    assert r_sep.buffers_loaded == ("nodes.n_ff.frequencies",)
    assert r_sep.buffers_unmatched_target == ()
    assert torch.equal(tgt_model["ff"].frequencies, src_model["ff"].frequencies)


# ------------------------------------------------------------------------------
# 9. State-dict-only Tier 4 fallback (source_plan=None) & prefix normalization
# ------------------------------------------------------------------------------


def test_tier4_fallback_without_source_plan():
    src_code = """\
h = linear(x, 16, name="stem")
h = relu(h)
h = linear(h, 24)
h = relu(h)
out = linear(h, 8, name="head")
"""
    tgt_code = """\
h = linear(x, 16, name="stem")
h = relu(h)
h = linear(h, 16)
h = relu(h)
h = linear(h, 24)
h = relu(h)
out = linear(h, 8, name="head")
"""
    shapes = {"input_shape": ("B", 12), "output_shape": ("B", 8)}
    src_model = network(src_code, device="cpu", initialization_seed=1, **shapes)
    tgt_model = network(tgt_code, device="cpu", initialization_seed=2, **shapes)

    # Prefix source state_dict with "network." wrapper prefix to verify normalization
    wrapped_sd = {f"network.{k}": v for k, v in src_model.state_dict().items()}

    receipt = load_matched_state_dict(tgt_model, wrapped_sd, source_plan=None)
    assert receipt.alignment is None
    assert all(m.tier == 4 for m in receipt.matched)

    t2s_keys = {m.target_key: m.source_key for m in receipt.matched}
    # Exact normalized matches: stem, head
    assert t2s_keys["nodes.n_stem.weight"] == "network.nodes.n_stem.weight"
    assert t2s_keys["nodes.n_head.weight"] == "network.nodes.n_head.weight"
    # Unique stripped-auto-ID match: source n2 (16->24) matches target n4 (16->24)!
    assert t2s_keys["nodes.n_n4.weight"] == "network.nodes.n_n2.weight"
    assert t2s_keys["nodes.n_n4.bias"] == "network.nodes.n_n2.bias"
    # Target n2 (16->16) is unmatched (shape mismatch with source n2 16->24)
    assert set(receipt.unmatched_target) == {"nodes.n_n2.weight", "nodes.n_n2.bias"}
    assert receipt.unmatched_source == ()
    assert torch.equal(tgt_model["n4"].weight, src_model["n2"].weight)


# ------------------------------------------------------------------------------
# 10. Pretrained hard gate, ops.scope, and cross-dtype transfer
# ------------------------------------------------------------------------------


def test_pretrained_hard_gate_provider_and_readout(tmp_path):
    import hashlib

    class TinyTrunk(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(8, 8)
            self.l2 = nn.Linear(8, 8)

        def forward(self, x):
            return self.l2(torch.relu(self.l1(x)))

    ckpt = tmp_path / "trunk.pth"
    torch.save(TinyTrunk().state_dict(), ckpt)
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()

    reg = Registry.builtins()
    reg.pretrained_provider(
        "tiny_a",
        TinyTrunk,
        readouts={"r1": lambda m, x: m.l1(x), "r2": lambda m, x: m.l2(m.l1(x))},
    )
    reg.pretrained_provider("tiny_b", TinyTrunk, readouts={"r1": lambda m, x: m.l1(x)})

    p1 = resolve(
        f'pretrained("{ckpt}", provider="tiny_a", sha256="{sha}", readout="r1", name="trunk")',
        input_shape=("B", 8),
        output_shape=("B", 8),
        registry=reg,
    )
    p_same = resolve(
        f'h = pretrained("{ckpt}", provider="tiny_a", sha256="{sha}", readout="r1", name="trunk")\nlinear(h, 4, name="head")',
        input_shape=("B", 8),
        output_shape=("B", 4),
        registry=reg,
    )
    p_diff_readout = resolve(
        f'pretrained("{ckpt}", provider="tiny_a", sha256="{sha}", readout="r2", name="trunk")',
        input_shape=("B", 8),
        output_shape=("B", 8),
        registry=reg,
    )
    p_diff_provider = resolve(
        f'pretrained("{ckpt}", provider="tiny_b", sha256="{sha}", readout="r1", name="trunk")',
        input_shape=("B", 8),
        output_shape=("B", 8),
        registry=reg,
    )

    assert align_plans(p1, p_same).target_to_source()["trunk"].source_node == "trunk"
    assert align_plans(p1, p_diff_readout).matches == ()
    assert align_plans(p1, p_diff_provider).matches == ()


def test_python_callable_ops_scope_and_cross_dtype_transfer():
    def src_fn(x):
        with ops.scope("enc"):
            h = ops.linear(x, 16)
            h = ops.relu(h)
        with ops.scope("head"):
            return ops.linear(h, 4, name="out")

    def tgt_fn(x):
        h = ops.linear(x, 8)
        h = ops.relu(h)
        with ops.scope("enc"):
            h = ops.linear(h, 16)
            h = ops.relu(h)
        with ops.scope("head"):
            return ops.linear(h, 4, name="out")

    plan_s = resolve_callable(src_fn, input_shape=("B", 8), output_shape=("B", 4), dtype="float32")
    plan_t = resolve_callable(tgt_fn, input_shape=("B", 8), output_shape=("B", 4), dtype="bfloat16")

    # enc_n0 in source shifted to enc_n2 in target; Tier 2 matches via scope chain!
    alignment = align_plans(plan_s, plan_t)
    t2s = alignment.target_to_source()
    assert t2s["enc_n2"].source_node == "enc_n0"
    assert t2s["enc_n2"].tier == 2
    assert t2s["head_out"].source_node == "head_out"
    assert t2s["head_out"].tier == 1
    assert alignment.unmatched_target == ("n0",)

    # Cross-dtype float32 -> bfloat16 in-place copy succeeds cleanly
    src_model = build(plan_s, device="cpu", initialization_seed=1)
    tgt_model = build(plan_t, device="cpu", initialization_seed=2)
    receipt = load_matched_state_dict(tgt_model, src_model.state_dict(), source_plan=plan_s)
    assert receipt.matched_param_count == (8 * 16 + 16) + (16 * 4 + 4)
    assert tgt_model["enc_n2"].weight.dtype == torch.bfloat16
    assert torch.equal(tgt_model["enc_n2"].weight, src_model["enc_n0"].weight.to(torch.bfloat16))


def test_deterministic_repeated_alignment():
    src = """\
h = linear(x, 16)
h = relu(h)
h = linear(h, 16)
h = gelu(h)
out = linear(h, 8)
"""
    tgt = """\
h = linear(x, 16)
h = relu(h)
h = linear(h, 16)
h = silu(h)
h = linear(h, 16)
h = gelu(h)
out = linear(h, 8)
"""
    ps = resolve(src, input_shape=("B", 16), output_shape=("B", 8))
    pt = resolve(tgt, input_shape=("B", 16), output_shape=("B", 8))
    first = align_plans(ps, pt).to_dict()
    for _ in range(5):
        assert align_plans(ps, pt).to_dict() == first


def test_prepared_network_and_latent_attention_cache_refresh():
    code = """\
h = latent_attention(x, 2, kv_lora_rank=4, bias=False, name="mla")
out = linear(h, 8, name="head")
"""
    plan = resolve(code, input_shape=("B", 4, 8), output_shape=("B", 4, 8))
    src_model = build(plan, device="cpu", initialization_seed=1)
    tgt_model = build(plan, device="cpu", initialization_seed=2)
    src_model.eval()
    tgt_model.eval()

    tgt_model["mla"].absorb_weights()
    prepared = tgt_model.prepare()
    x = torch.randn(2, 4, 8)
    before_out = prepared(x=x)["output"].clone()

    ids_before = [id(p) for p in tgt_model.parameters()]
    load_matched_state_dict(tgt_model, src_model.state_dict(), source_plan=plan)
    assert [id(p) for p in tgt_model.parameters()] == ids_before

    after_out = prepared(x=x)["output"]
    ref_out = src_model(x=x)["output"]
    assert not torch.allclose(before_out, after_out)
    assert torch.allclose(after_out, ref_out, atol=1e-5)


def test_parameter_tie_transitions_tied_to_untied_and_untied_to_tied():
    tied_code = """\
a = linear(x, 16, name="a")
h = relu(a)
out = linear(h, 16, name="b", tie={"weight": "a.weight"})
"""
    untied_code = """\
a = linear(x, 16, name="a")
h = relu(a)
out = linear(h, 16, name="b")
"""
    shapes = {"input_shape": ("B", 16), "output_shape": ("B", 16)}
    p_tied = resolve(tied_code, **shapes)
    p_untied = resolve(untied_code, **shapes)

    # 1. Tied -> Untied (even using deduplicated named_parameters dict!)
    m_tied = build(p_tied, device="cpu", initialization_seed=1)
    m_untied = build(p_untied, device="cpu", initialization_seed=2)
    dedup_sd = dict(m_tied.named_parameters())
    assert "nodes.n_b.weight" not in dedup_sd
    r1 = load_matched_state_dict(m_untied, dedup_sd, source_plan=p_tied)
    assert r1.unmatched_target == ()
    assert r1.new_param_count == 0
    assert torch.equal(m_untied["a"].weight, m_tied["a"].weight)
    assert torch.equal(m_untied["b"].weight, m_tied["a"].weight)

    # 2. Untied -> Tied (b.weight stays tied to a.weight, not overwritten by src b.weight!)
    m_src_untied = build(p_untied, device="cpu", initialization_seed=5)
    m_tgt_tied = build(p_tied, device="cpu", initialization_seed=9)
    r2 = load_matched_state_dict(m_tgt_tied, m_src_untied.state_dict(), source_plan=p_untied)
    assert m_tgt_tied["b"].weight is m_tgt_tied["a"].weight
    assert torch.equal(m_tgt_tied["a"].weight, m_src_untied["a"].weight)
    assert r2.total_target_param_count == sum(p.numel() for p in m_tgt_tied.parameters())
    assert r2.matched_param_count == r2.total_target_param_count
    assert r2.unmatched_source == ("nodes.n_b.weight",)
    assert r2.dropped_source_param_count == 16 * 16


def test_ambiguity_one_to_two_and_two_to_one():
    one = resolve("out = linear(x, 16)\n", input_shape=("B", 8), output_shape=("B", 16))
    two = resolve("out = concat(linear(x, 16), linear(x, 16), axis=1)\n", input_shape=("B", 8), output_shape=("B", 32))

    # 1 -> 2 split is ambiguous
    a12 = align_plans(one, two, strict_ambiguous=False)
    assert a12.matches == ()
    assert len(a12.ambiguous) == 1
    assert a12.ambiguous[0]["side"] == "source"
    with pytest.raises(ValueError, match="Ambiguous"):
        align_plans(one, two, strict_ambiguous=True)

    # 2 -> 1 merge is ambiguous
    a21 = align_plans(two, one, strict_ambiguous=False)
    assert a21.matches == ()
    assert len(a21.ambiguous) == 1
    assert a21.ambiguous[0]["side"] == "target"
    with pytest.raises(ValueError, match="Ambiguous"):
        align_plans(two, one, strict_ambiguous=True)


def test_legacy_saved_plan_without_capture_hints_aligns_cleanly():
    from hndl.types import canonical, digest

    macro = """\
def unit(h, c):
    b = conv(h, c, kernel_size=3, padding=1)
    b = relu(b)
    return add(h, b)
"""
    src_plan = resolve(
        macro + "h = conv(x, 8, kernel_size=1, name='stem')\nfor _ in range(3):\n    h = unit(h, 8)\nout = conv(h, 4, kernel_size=1, name='head')\n",
        input_shape=("B", 3, 8, 8),
        output_shape=("B", 4, 8, 8),
    )
    tgt_plan = resolve(
        macro + "h = conv(x, 8, kernel_size=1, name='stem')\nfor _ in range(4):\n    h = unit(h, 8)\nout = conv(h, 4, kernel_size=1, name='head')\n",
        input_shape=("B", 3, 8, 8),
        output_shape=("B", 4, 8, 8),
    )

    # Simulate a saved 0.15.0 plan without explicit_name/local_name/macro_body_index
    data = json.loads(src_plan.to_json())
    for nd in data["nodes"]:
        nd["source"].pop("explicit_name", None)
        nd["source"].pop("local_name", None)
        nd["source"].pop("macro_body_index", None)
    data.pop("artifact_digest")
    data["artifact_digest"] = digest(data)
    legacy_src = ResolvedPlan.from_json(canonical(data))

    alignment = align_plans(legacy_src, tgt_plan)
    t2s = alignment.target_to_source()
    assert len(alignment.matches) == 5  # stem, 3 loop units, head
    assert len(alignment.unmatched_target) == 1  # 4th loop unit
    assert alignment.unmatched_source == ()
    assert t2s["stem"].tier == 1
    assert t2s["head"].tier == 1


def test_convnext_nested_stage_macro_growth_and_resolution_change():
    block = """\
def convnext(h, c):
    b = conv(h, c, kernel_size=3, padding=1, groups=c, name="dw")
    b = group_norm(b, 1, affine=False, name="ln")
    b = conv(b, c * 2, kernel_size=1, name="pw1")
    b = gelu(b)
    b = conv(b, c, kernel_size=1, name="pw2")
    return add(h, b)

def stage(h, c, n):
    for _ in range(n):
        h = convnext(h, c, name="blk")
    return h
"""
    src_code = block + """\
h = conv(x, 8, kernel_size=3, padding=1, name="stem")
h = stage(h, 8, 2, name="s0")
out = conv(h, 4, kernel_size=1, name="head")
"""
    tgt_code = block + """\
h = conv(x, 8, kernel_size=3, padding=1, name="stem")
h = stage(h, 8, 3, name="s0")
out = conv(h, 4, kernel_size=1, name="head")
"""
    # Also change spatial resolution 8x8 -> 16x16!
    ps = resolve(src_code, input_shape=("B", 3, 8, 8), output_shape=("B", 4, 8, 8))
    pt = resolve(tgt_code, input_shape=("B", 3, 16, 16), output_shape=("B", 4, 16, 16))
    alignment = align_plans(ps, pt)
    t2s = alignment.target_to_source()
    # Parameterless group_norm(affine=False) must NOT appear in alignment
    assert all(not m.target_node.endswith("_ln") for m in alignment.matches)
    assert all(not nid.endswith("_ln") for nid in alignment.unmatched_target)
    assert alignment.unmatched_source == ()
    assert set(alignment.unmatched_target) == {"s0_blk_2_dw", "s0_blk_2_pw1", "s0_blk_2_pw2"}
    assert len(t2s) == 2 + 2 * 3  # stem, head, and 2 blocks x 3 convs


def test_explicit_n0_name_and_min_similarity_validation():
    ps = resolve('h = linear(x, 16, name="n0")\nout = relu(h)\n', input_shape=("B", 8), output_shape=("B", 16))
    pt = resolve('h = linear(x, 16, name="n0")\nout = gelu(h)\n', input_shape=("B", 8), output_shape=("B", 16))
    assert ps.nodes[0].source.get("explicit_name") is True
    alignment = align_plans(ps, pt)
    assert alignment.matches == (
        NodeMatch(source_node="n0", target_node="n0", tier=1, score=1.0, reason="explicit node id"),
    )

    with pytest.raises(ValueError, match="min_similarity"):
        align_plans(ps, pt, min_similarity=1.5)
    with pytest.raises(ValueError, match="min_similarity"):
        align_plans(ps, pt, min_similarity=-0.1)

