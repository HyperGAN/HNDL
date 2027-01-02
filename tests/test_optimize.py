"""Comprehensive tests for HNDL's training-safe ResolvedPlan IR optimizer."""

from __future__ import annotations

import copy
import json
import pathlib

import pytest
import torch
from torch import nn

import hndl
from hndl.errors import HNDLError
from hndl.optimize import (
    AlgebraicSimplificationPass,
    ChunkVectorizationPass,
    CrossNodeFusionPass,
    DerivedTableHoistingPass,
    HorizontalLinearFusionPass,
    OptimizationReport,
    PassManager,
    analyze_plan,
)
from hndl.prepared import PreparedNetwork
from hndl.torch import DTYPES, InferenceCache, build


def _prepare_opt(model, **options):
    return PreparedNetwork(model, optimize=options if options else True)

NETWORKS_DIR = pathlib.Path(__file__).resolve().parent.parent / "examples" / "networks"
TARGET_RECIPES = (
    "qwen3_next_tiny",
    "llama_tiny",
    "dit_tiny",
    "mamba3_tiny",
    "deepseek_moe_tiny",
)


def _contract_value(value):
    if isinstance(value, dict):
        return {k: tuple(v) for k, v in value.items()}
    return tuple(value)


def _load_recipe(name: str, *, dtype: str | None = None, device: str = "cpu", seed: int = 123):
    path = NETWORKS_DIR / f"{name}.hndl"
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    kwargs = {k: meta[k] for k in ("input_dtype", "dtype") if k in meta}
    if dtype is not None:
        kwargs["dtype"] = dtype
    plan = hndl.resolve(
        path.read_text(encoding="utf-8"),
        input_shape=_contract_value(meta["input_shape"]),
        output_shape=_contract_value(meta["output_shape"]),
        **kwargs,
    )
    torch.manual_seed(seed)
    model = build(plan, device=device)
    return plan, model


def _make_inputs(plan, *, batch: int = 2, device: str = "cpu", seed: int = 7, requires_grad: bool = True):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    inputs = {}
    for name, entry in plan.inputs.items():
        shape = tuple(batch if isinstance(d, str) else int(d) for d in entry["shape"])
        dt = DTYPES[entry["dtype"]]
        if dt in (torch.int64, torch.int32):
            inputs[name] = torch.randint(0, 64, shape, generator=gen, dtype=dt).to(device)
        elif dt == torch.bool:
            inputs[name] = torch.randint(0, 2, shape, generator=gen, dtype=dt).to(device)
        else:
            t = torch.randn(shape, generator=gen, dtype=torch.float32).to(device=device, dtype=dt)
            inputs[name] = t.requires_grad_(requires_grad)
    return inputs


def _clone_inputs(inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in inputs.items():
        c = v.detach().clone()
        if v.is_floating_point() and v.requires_grad:
            c.requires_grad_(True)
        out[k] = c
    return out


def _loss_from_output(out) -> torch.Tensor:
    if isinstance(out, dict):
        return sum(v.float().square().mean() for v in out.values())
    return out.float().square().mean()


def _build_cpu(plan, **kwargs):
    return build(plan, device="cpu", **kwargs)


def _assert_fwd_bwd_parity(
    ref_model: nn.Module,
    opt_model: nn.Module,
    inputs: dict[str, torch.Tensor],
    *,
    rtol: float = 1e-4,
    atol: float = 1e-4,
    grad_rtol: float | None = None,
    grad_atol: float | None = None,
):
    grtol = rtol if grad_rtol is None else grad_rtol
    gatol = atol if grad_atol is None else grad_atol
    ref_in = _clone_inputs(inputs)
    opt_in = _clone_inputs(inputs)

    ref_model.zero_grad(set_to_none=True)
    opt_model.zero_grad(set_to_none=True)

    y_ref = ref_model(**ref_in)
    y_opt = opt_model(**opt_in)

    if isinstance(y_ref, dict):
        assert isinstance(y_opt, dict) and set(y_ref) == set(y_opt)
        for k in y_ref:
            torch.testing.assert_close(y_opt[k], y_ref[k], rtol=rtol, atol=atol)
    else:
        torch.testing.assert_close(y_opt, y_ref, rtol=rtol, atol=atol)

    _loss_from_output(y_ref).backward()
    _loss_from_output(y_opt).backward()

    for k in inputs:
        if ref_in[k].requires_grad:
            assert opt_in[k].grad is not None, f"missing input grad for {k}"
            torch.testing.assert_close(opt_in[k].grad, ref_in[k].grad, rtol=grtol, atol=gatol)

    opt_param_owner = getattr(opt_model, "_orig_mod", opt_model)
    ref_params = dict(ref_model.named_parameters())
    opt_params = dict(opt_param_owner.named_parameters())
    assert list(ref_params.keys()) == list(opt_params.keys())
    for pname in ref_params:
        g_ref = ref_params[pname].grad
        g_opt = opt_params[pname].grad
        assert (g_ref is None) == (g_opt is None), f"grad presence mismatch on {pname}"
        if g_ref is not None:
            torch.testing.assert_close(g_opt, g_ref, rtol=grtol, atol=gatol, msg=f"param grad mismatch on {pname}")


# ---------------------------------------------------------------------------
# 1. API, Static Plan Analysis & OptimizationReport
# ---------------------------------------------------------------------------


def test_public_api_and_static_analyze_plan():
    plan, model = _load_recipe("qwen3_next_tiny")
    static_report = analyze_plan(plan)
    assert isinstance(static_report, OptimizationReport)
    assert static_report.original_node_count == 82
    assert static_report.optimized_node_count < 45
    assert static_report.node_reduction_pct >= 45.0
    assert static_report.plan_semantic_digest == plan.semantic_digest
    for expected_pass in ("vectorize_chunks", "horizontal_linear", "cross_node_fusion", "hoist_tables"):
        assert expected_pass in static_report.passes_applied

    # Unified single prepare(optimize=True) API; no competing model._prepare_opt() or hndl.optimize.
    assert not hasattr(model, "optimize")
    assert "optimize" not in hndl.__all__

    opt1 = copy.deepcopy(model).prepare(optimize=True)
    opt2 = PreparedNetwork(copy.deepcopy(model), optimize=True)
    for opt in (opt1, opt2):
        assert isinstance(opt, PreparedNetwork)
        assert opt.optimization_report == opt.plan_report
        assert opt.optimization_report.original_node_count == static_report.original_node_count
        assert opt.optimization_report.optimized_node_count == static_report.optimized_node_count
        assert opt.optimization_report.passes_applied == static_report.passes_applied
        assert "OptimizationReport:" in opt.optimization_report.summary()
        d = opt.optimization_report.to_dict()
        assert d["original_node_count"] == 82
        assert isinstance(opt._export_module.source_code, str) and "def forward(" in opt._export_module.source_code

    # Custom pass list and error handling.
    opt_only_vec = copy.deepcopy(model).prepare(optimize={"passes": ["vectorize_chunks"]})
    assert opt_only_vec.optimization_report.passes_applied == ("vectorize_chunks",)
    assert opt_only_vec.optimization_report.optimized_node_count == 82 - 26

    pm = PassManager([
        AlgebraicSimplificationPass(),
        ChunkVectorizationPass(),
        HorizontalLinearFusionPass(),
        CrossNodeFusionPass(),
        DerivedTableHoistingPass(),
    ])
    assert len(pm.passes) == 5
    opt_pm = copy.deepcopy(model).prepare(optimize={"passes": pm.passes})
    assert opt_pm.optimization_report.optimized_node_count == static_report.optimized_node_count

    with pytest.raises(HNDLError, match="Unknown optimization pass"):
        copy.deepcopy(model).prepare(optimize={"passes": ["nonexistent_pass"]})
    with pytest.raises(HNDLError):
        PreparedNetwork(nn.Linear(4, 4), optimize=True)
    with pytest.raises(HNDLError):
        analyze_plan("not_a_plan")  # type: ignore[arg-type]


def test_prepared_network_optimize_integration():
    plan, ref = _load_recipe("qwen3_next_tiny")
    src = copy.deepcopy(ref)
    prep = src.prepare(optimize=True)
    assert prep.optimization_report is not None
    assert prep.plan_report is prep.optimization_report
    assert prep.optimization_report.nodes_eliminated >= 40

    inputs = _make_inputs(plan, batch=2)
    _assert_fwd_bwd_parity(ref, prep, inputs, rtol=1e-4, atol=1e-4, grad_rtol=1e-3, grad_atol=1e-3)

    # deepcopy & copy preserve optimize flag.
    prep_copy = copy.deepcopy(prep)
    assert prep_copy.optimization_report is not None
    _assert_fwd_bwd_parity(ref, prep_copy, inputs, rtol=1e-4, atol=1e-4, grad_rtol=1e-3, grad_atol=1e-3)


# ---------------------------------------------------------------------------
# 2. Pass 1: Cross-Node Horizontal Sibling-Linear Fusion
# ---------------------------------------------------------------------------


def test_pass1_horizontal_sibling_linear_variants():
    src = """
    q = linear(x, 32, bias=True, name="q_proj")
    k = linear(x, 16, bias=True, name="k_proj")
    v = linear(x, 16, bias=True, name="v_proj")
    a = linear(x, 24, bias=False, name="nb_a")
    b = linear(x, 24, bias=False, name="nb_b")
    e1 = linear(x, 16, bias=False, equalized=True, name="eq1")
    e2 = linear(x, 16, bias=False, equalized=True, name="eq2")
    concat(q, k, v, a, b, e1, e2, axis=2)
    """
    plan = hndl.resolve(src, input_shape=("B", 8, 32), output_shape=("B", 8, 144))
    ref = _build_cpu(plan)
    opt = _prepare_opt(copy.deepcopy(ref))
    hl_records = [f for f in opt.optimization_report.fusions if f.kind == "horizontal_linear"]
    assert len(hl_records) == 3  # (q,k,v), (nb_a,nb_b), (eq1,eq2)
    assert opt.optimization_report.nodes_eliminated == 4

    inputs = _make_inputs(plan, batch=3)
    _assert_fwd_bwd_parity(ref, opt, inputs)

    # Verify eval cache works and invalidates when parameters update in-place.
    ref.eval()
    opt.eval()
    with torch.no_grad():
        y_eval_1 = opt(**inputs)
        y_ref_1 = ref(**inputs)
        torch.testing.assert_close(y_eval_1, y_ref_1, rtol=1e-5, atol=1e-5)
        # Mutate a parameter in place; eval packed cache must detect _version change.
        opt.source.nodes["n_q_proj"].weight.add_(0.25)
        ref.nodes["n_q_proj"].weight.add_(0.25)
        y_eval_2 = opt(**inputs)
        y_ref_2 = ref(**inputs)
        torch.testing.assert_close(y_eval_2, y_ref_2, rtol=1e-5, atol=1e-5)


def test_pass1_horizontal_tied_and_mixed_trainable_and_unsafe_skips():
    # Tied siblings + mixed trainable=False/True must preserve exact gradients.
    src_tied = """
    a = linear(x, 16, bias=False, name="lin_a")
    b = linear(x, 16, bias=False, name="lin_b", tie={"weight": "lin_a.weight"})
    c = linear(x, 16, bias=False, name="lin_c", trainable={"weight": False})
    concat(a, b, c, axis=2)
    """
    plan = hndl.resolve(src_tied, input_shape=("B", 6, 16), output_shape=("B", 6, 48))
    ref = _build_cpu(plan)
    opt = _prepare_opt(copy.deepcopy(ref))
    assert any(f.kind == "horizontal_linear" for f in opt.optimization_report.fusions)
    inputs = _make_inputs(plan, batch=2)
    _assert_fwd_bwd_parity(ref, opt, inputs)
    assert opt.source.nodes["n_lin_c"].weight.grad is None
    assert opt.source.nodes["n_lin_a"].weight is opt.source.nodes["n_lin_b"].weight

    # spectral_norm, weight_norm, weight_quant must NOT be merged into plain linear GEMMs.
    src_special = """
    a = linear(x, 16, bias=False, weight_norm="l2_in", name="wn1")
    b = linear(x, 16, bias=False, weight_norm="l2_in", name="wn2")
    c = linear(x, 16, bias=False, weight_quant="ternary_absmean", name="wq1")
    d = linear(x, 16, bias=False, weight_quant="ternary_absmean", name="wq2")
    e = linear(x, 16, bias=False, spectral_norm=True, name="sn1")
    f = linear(x, 16, bias=False, spectral_norm=True, name="sn2")
    concat(a, b, c, d, e, f, axis=2)
    """
    plan_s = hndl.resolve(src_special, input_shape=("B", 4, 16), output_shape=("B", 4, 96))
    ref_s = _build_cpu(plan_s)
    opt_s = _prepare_opt(copy.deepcopy(ref_s))
    assert not any(f.kind == "horizontal_linear" for f in opt_s.optimization_report.fusions)
    _assert_fwd_bwd_parity(ref_s, opt_s, _make_inputs(plan_s, batch=2))


def test_pass1_horizontal_linear_swiglu_alignment():
    # Aligned linear (16) + SwiGLU (hidden=32) fuses cleanly.
    src_aligned = """
    g = linear(x, 16, bias=False, name="aux_lin")
    s = swiglu(x, 32, bias=False, name="ffn")
    concat(g, s, axis=2)
    """
    plan = hndl.resolve(src_aligned, input_shape=("B", 6, 32), output_shape=("B", 6, 48))
    ref = _build_cpu(plan)
    opt = _prepare_opt(copy.deepcopy(ref))
    assert any(f.kind == "horizontal_linear_swiglu" for f in opt.optimization_report.fusions)
    _assert_fwd_bwd_parity(ref, opt, _make_inputs(plan, batch=2))

    # Unaligned linear (1) + aligned SwiGLU (hidden=32) does NOT create N=65 GEMM; SwiGLU still fuses gate+up.
    src_unaligned = """
    g = linear(x, 1, bias=False, name="scalar_gate")
    s = swiglu(x, 32, bias=False, name="ffn")
    broadcast_mul(s, sigmoid(g))
    """
    plan_u = hndl.resolve(src_unaligned, input_shape=("B", 6, 32), output_shape=("B", 6, 32))
    ref_u = _build_cpu(plan_u)
    opt_u = _prepare_opt(copy.deepcopy(ref_u))
    assert not any(f.kind == "horizontal_linear_swiglu" for f in opt_u.optimization_report.fusions)
    assert any(f.kind == "intra_swiglu_gate_up" for f in opt_u.optimization_report.fusions)
    _assert_fwd_bwd_parity(ref_u, opt_u, _make_inputs(plan_u, batch=2))


# ---------------------------------------------------------------------------
# 3. Pass 2: chunk -> N x tied_op -> concat Re-Vectorization
# ---------------------------------------------------------------------------


def test_pass2_vectorize_chunks_layer_norm_suffix_rope_and_linear():
    # Tied LayerNorm (wildcard tie) + suffix partial RoPE + tied linear + silu!
    src = """
    h0, h1, h2, h3 = chunk(x, 4, dim=2, name="ch")
    h0 = layer_norm(h0, name="ln0")
    h1 = layer_norm(h1, name="ln1", tie={"*": "ln0.*"})
    h2 = layer_norm(h2, name="ln2", tie={"*": "ln0.*"})
    h3 = layer_norm(h3, name="ln3", tie={"*": "ln0.*"})

    a0, b0 = split(h0, 8, dim=2); h0 = concat(a0, rope(b0, heads=1, skip_prefix=2), axis=2)
    a1, b1 = split(h1, 8, dim=2); h1 = concat(a1, rope(b1, heads=1, skip_prefix=2), axis=2)
    a2, b2 = split(h2, 8, dim=2); h2 = concat(a2, rope(b2, heads=1, skip_prefix=2), axis=2)
    a3, b3 = split(h3, 8, dim=2); h3 = concat(a3, rope(b3, heads=1, skip_prefix=2), axis=2)

    h0 = silu(linear(h0, 12, bias=True, name="l0"))
    h1 = silu(linear(h1, 12, bias=True, name="l1", tie={"*": "l0.*"}))
    h2 = silu(linear(h2, 12, bias=True, name="l2", tie={"*": "l0.*"}))
    h3 = silu(linear(h3, 12, bias=True, name="l3", tie={"*": "l0.*"}))
    concat(h0, h1, h2, h3, axis=2, name="merge")
    """
    plan = hndl.resolve(src, input_shape=("B", 10, 64), output_shape=("B", 10, 48))
    ref = _build_cpu(plan)
    opt = _prepare_opt(copy.deepcopy(ref))
    vc = [f for f in opt.optimization_report.fusions if f.kind == "vectorize_chunk_pipeline"]
    assert len(vc) == 1
    assert vc[0].details["stages"] == ["layer_norm", "partial_rope", "linear", "elementwise"]
    assert opt.optimization_report.optimized_node_count == 1

    inputs = _make_inputs(plan, batch=3)
    _assert_fwd_bwd_parity(ref, opt, inputs, rtol=1e-4, atol=1e-4, grad_rtol=1e-3, grad_atol=1e-3)


def test_pass2_untied_norms_are_not_vectorized():
    src = """
    h0, h1 = chunk(x, 2, dim=2)
    h0 = rms_norm(h0, name="rn0")
    h1 = rms_norm(h1, name="rn1")
    concat(h0, h1, axis=2)
    """
    plan = hndl.resolve(src, input_shape=("B", 6, 32), output_shape=("B", 6, 32))
    ref = _build_cpu(plan)
    # Give distinct weights so any accidental tying would fail parity immediately.
    with torch.no_grad():
        ref.nodes["n_rn0"].weight.fill_(1.5)
        ref.nodes["n_rn1"].weight.fill_(0.5)
    opt = _prepare_opt(copy.deepcopy(ref))
    assert not any(f.kind == "vectorize_chunk_pipeline" for f in opt.optimization_report.fusions)
    _assert_fwd_bwd_parity(ref, opt, _make_inputs(plan, batch=2))


# ---------------------------------------------------------------------------
# 4. Pass 3: Graph-Wide Derived-Table Hoisting & inference_mode Safety
# ---------------------------------------------------------------------------


def test_pass3_table_hoisting_and_inference_mode_to_training_safety():
    src = """
    h = linear(x, 32, bias=False)
    for _ in range(3):
        a = attention(rms_norm(h), 4, causal=True, rope=True, bias=False)
        h = add(h, a)
    q = linear(h, 32, bias=False)
    k = linear(h, 32, bias=False)
    v = linear(h, 32, bias=False)
    q = rope(q, heads=4)
    k = rope(k, heads=4)
    s1 = sdpa(q, k, v, 4, causal=True, window_size=4)
    s2 = sdpa(q, k, v, 4, causal=True, window_size=4)
    add(s1, s2)
    """
    plan = hndl.resolve(src, input_shape=("B", 12, 32), output_shape=("B", 12, 32))
    ref = _build_cpu(plan)
    src_copy = copy.deepcopy(ref)

    # Optimize AND run first forward strictly inside inference_mode!
    inputs = _make_inputs(plan, batch=2, requires_grad=True)
    with torch.inference_mode():
        opt = _prepare_opt(src_copy)
        opt.eval()
        _ = opt(**{k: v.detach() for k, v in inputs.items()})

    # Report should record hoisted RoPE table & hoisted window mask.
    assert opt.optimization_report.hoisted_tables >= 2
    assert opt.optimization_report.table_reuses >= 4

    # Leaf caches should be shared across identical modules.
    attns = [m for m in opt.source.nodes.values() if m.__class__.__name__ == "Attention"]
    sdpas = [m for m in opt.source.nodes.values() if m.__class__.__name__ == "SDPA"]
    assert attns[0]._rope_cache is attns[1]._rope_cache is attns[2]._rope_cache
    assert sdpas[0]._mask_cache is sdpas[1]._mask_cache

    # Now switch to train mode and run full autograd backward — cached tables must NOT be inference tensors!
    ref.train()
    opt.train()
    _assert_fwd_bwd_parity(ref, opt, inputs, rtol=1e-4, atol=1e-4, grad_rtol=1e-3, grad_atol=1e-3)


# ---------------------------------------------------------------------------
# 5. Pass 4: Algebraic Simplification & Cross-Node Fusion
# ---------------------------------------------------------------------------


def test_pass4_algebraic_simplification_and_lossy_cast_guard():
    src = """
    h = identity(x, name="id0")
    h = cast(h, "compute", name="noop_cast")
    h = transpose(h, 1, 1, name="noop_t")
    h = transpose(h, 1, 2, name="t1")
    h = transpose(h, 2, 1, name="t2")
    a, b = chunk(h, 2, dim=2, name="ch_noop")
    h = concat(a, b, axis=2, name="cat_noop")
    h = linear(h, 16, name="proj")
    h = identity(h, name="id_out")
    """
    plan = hndl.resolve(src, input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    ref = _build_cpu(plan)
    opt = _prepare_opt(copy.deepcopy(ref))
    assert opt.optimization_report.original_node_count == 9
    assert opt.optimization_report.optimized_node_count == 1
    assert "algebraic_simplification" in opt.optimization_report.passes_applied
    _assert_fwd_bwd_parity(ref, opt, _make_inputs(plan, batch=2))

    # Lossy cast chain float32 -> float16 -> float32 MUST NOT be folded!
    src_lossy = """
    h = cast(x, "float16", name="down")
    h = cast(h, "float32", name="up")
    linear(h, 16, name="proj")
    """
    plan_l = hndl.resolve(src_lossy, input_shape=("B", 4, 16), output_shape=("B", 4, 16), dtype="float32")
    ref_l = _build_cpu(plan_l)
    opt_l = _prepare_opt(copy.deepcopy(ref_l))
    assert not any(f.pass_name == "algebraic_simplification" for f in opt_l.optimization_report.fusions)
    _assert_fwd_bwd_parity(ref_l, opt_l, _make_inputs(plan_l, batch=2))


def test_pass4_residual_norm_and_adaln_rank2_and_rank3():
    # Residual + LayerNorm (both dual-consumer and single-consumer)
    src_ln = """
    b1 = linear(x, 16, name="b1")
    h1 = add(x, b1, name="res1")
    n1 = layer_norm(h1, name="ln1")
    b2 = linear(n1, 16, name="b2")
    h2 = add(h1, b2, name="res2")
    layer_norm(h2, name="ln2")
    """
    plan_ln = hndl.resolve(src_ln, input_shape=("B", 6, 16), output_shape=("B", 6, 16))
    ref_ln = _build_cpu(plan_ln)
    opt_ln = _prepare_opt(copy.deepcopy(ref_ln))
    rn_records = [f for f in opt_ln.optimization_report.fusions if f.kind == "residual_layer_norm"]
    assert len(rn_records) == 2
    assert rn_records[0].details["return_residual"] is True
    assert rn_records[1].details["return_residual"] is False
    _assert_fwd_bwd_parity(ref_ln, opt_ln, _make_inputs(plan_ln, batch=2))

    # Rank-3 per-token AdaLN-Zero + broadcast_mul + add
    src_adaln3 = """
    n1, g1 = adaln_zero(x, cond, name="ad1")
    a1 = linear(n1, 16, name="p1")
    h = add(x, broadcast_mul(a1, g1), name="r1")
    n2, g2 = adaln_zero(h, cond, name="ad2")
    a2 = linear(n2, 16, name="p2")
    add(h, broadcast_mul(a2, g2), name="r2")
    """
    plan_ad = hndl.resolve(
        src_adaln3,
        input_shape={"x": ("B", 8, 16), "cond": ("B", 8, 12)},
        output_shape=("B", 8, 16),
    )
    ref_ad = _build_cpu(plan_ad)
    # Give non-zero modulation weights so AdaLN shift/scale/gate gradients are nontrivial!
    with torch.no_grad():
        for name in ("n_ad1", "n_ad2"):
            ref_ad.nodes[name].modulation.weight.normal_(std=0.1)
            ref_ad.nodes[name].modulation.bias.normal_(std=0.1)
    opt_ad = _prepare_opt(copy.deepcopy(ref_ad))
    assert any(f.kind == "horizontal_adaln_modulation" for f in opt_ad.optimization_report.fusions)
    assert any(f.kind == "adaln_gated_residual" for f in opt_ad.optimization_report.fusions)
    assert any(f.kind == "gated_residual_adaln" for f in opt_ad.optimization_report.fusions)
    _assert_fwd_bwd_parity(ref_ad, opt_ad, _make_inputs(plan_ad, batch=2))


# ---------------------------------------------------------------------------
# 6. Full Training, AdamW Multi-Step, state_dict, Hook & Compile Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("recipe", TARGET_RECIPES)
def test_recipes_cpu_fwd_bwd_state_dict_and_adamw_parity(recipe: str):
    plan, ref = _load_recipe(recipe, device="cpu", seed=101)
    opt_src = copy.deepcopy(ref)
    opt = _prepare_opt(opt_src)

    # Exact parameter identity and state_dict key parity.
    assert list(opt.state_dict().keys()) == list(ref.state_dict().keys())
    for p_opt, p_src in zip(opt.parameters(), opt_src.parameters()):
        assert p_opt is p_src

    # Multi-step AdamW parity (5 steps on untrained random weights).
    optim_ref = torch.optim.AdamW(ref.parameters(), lr=1e-3, weight_decay=0.01)
    optim_opt = torch.optim.AdamW(opt.parameters(), lr=1e-3, weight_decay=0.01)

    for step_idx in range(5):
        inputs = _make_inputs(plan, batch=2, device="cpu", seed=200 + step_idx)
        in_ref = _clone_inputs(inputs)
        in_opt = _clone_inputs(inputs)

        optim_ref.zero_grad(set_to_none=True)
        optim_opt.zero_grad(set_to_none=True)

        y_ref = ref(**in_ref)
        y_opt = opt(**in_opt)
        loss_ref = _loss_from_output(y_ref)
        loss_opt = _loss_from_output(y_opt)
        torch.testing.assert_close(loss_opt, loss_ref, rtol=1e-4, atol=1e-4)

        loss_ref.backward()
        loss_opt.backward()
        optim_ref.step()
        optim_opt.step()

    # After 5 AdamW steps, every single weight matches closely!
    for (k1, p1), (k2, p2) in zip(ref.named_parameters(), opt.named_parameters()):
        assert k1 == k2
        torch.testing.assert_close(p2, p1, rtol=1e-3, atol=1e-3, msg=f"{recipe} AdamW weight drift on {k1}")

    # state_dict roundtrip: opt -> fresh unoptimized model, and ref -> fresh optimized model.
    fresh_unopt = build(plan, device="cpu")
    fresh_unopt.load_state_dict(opt.state_dict())
    fresh_opt = _prepare_opt(build(plan, device="cpu"))
    fresh_opt.load_state_dict(ref.state_dict())
    check_in = _make_inputs(plan, batch=2, device="cpu", seed=999)
    _assert_fwd_bwd_parity(fresh_unopt, fresh_opt, check_in, rtol=1e-3, atol=1e-3)


def test_hook_fallback_safety_across_all_passes():
    # Build a graph that exercises Pass 1, Pass 2, Pass 4a (eliminated), and Pass 4b.
    src = """
    h0 = identity(x, name="id_tap")
    q = linear(h0, 16, bias=False, name="q_proj")
    k = linear(h0, 16, bias=False, name="k_proj")
    q0, q1 = chunk(q, 2, dim=2, name="q_ch")
    q0 = rms_norm(q0, name="qn0")
    q1 = rms_norm(q1, name="qn1", tie={"weight": "qn0.weight"})
    q_m = concat(q0, q1, axis=2, name="q_cat")
    s = add(q_m, k, name="res_add")
    rms_norm(s, name="out_norm")
    """
    plan = hndl.resolve(src, input_shape=("B", 6, 16), output_shape=("B", 6, 16))
    ref = _build_cpu(plan)
    opt = _prepare_opt(copy.deepcopy(ref))
    assert opt.optimization_report.nodes_eliminated >= 6
    inputs = _make_inputs(plan, batch=2)

    # Warm fast path first.
    _assert_fwd_bwd_parity(ref, opt, inputs)

    # Dynamically attach forward & full backward hooks on each optimized category.
    for target_key in ("n_id_tap", "n_q_proj", "n_qn1", "n_res_add", "n_out_norm"):
        fwd_hits = []
        bwd_hits = []
        mod = opt.source.nodes[target_key]
        h_fwd = mod.register_forward_hook(lambda m, inp, out: fwd_hits.append(out.shape))
        h_bwd = mod.register_full_backward_hook(lambda m, gi, go: bwd_hits.append(len(go)))
        try:
            _assert_fwd_bwd_parity(ref, opt, inputs)
            assert len(fwd_hits) == 1, f"forward hook did not fire for {target_key}"
            assert len(bwd_hits) == 1, f"backward hook did not fire for {target_key}"
        finally:
            h_fwd.remove()
            h_bwd.remove()

    # Root hook on source also fires cleanly.
    root_hits = []
    h_root = opt.source.register_forward_hook(lambda m, inp, out: root_hits.append(True))
    try:
        _assert_fwd_bwd_parity(ref, opt, inputs)
        assert len(root_hits) == 1
    finally:
        h_root.remove()


def test_hook_input_shape_parity_for_unexpanded_adaln_gate():
    """Regression: forward hook on broadcast_mul downstream of adaln_zero sees exact [B, T, D] gate shape."""
    plan, ref = _load_recipe("dit_tiny", device="cpu", seed=17)
    opt = _prepare_opt(copy.deepcopy(ref))
    inputs = _make_inputs(plan, batch=2, device="cpu", seed=18)

    # Warm fast path first, then attach hooks dynamically to every broadcast_mul node.
    _assert_fwd_bwd_parity(ref, opt, inputs)

    bcast_nodes = [n.id for n in plan.nodes if plan._operation_name(n.op) == "broadcast_mul"]
    assert len(bcast_nodes) == 4
    for nid in bcast_nodes:
        ref_shapes: list[tuple[torch.Size, ...]] = []
        opt_shapes: list[tuple[torch.Size, ...]] = []
        h_ref = ref.nodes[f"n_{nid}"].register_forward_hook(
            lambda m, inp, out, buf=ref_shapes: buf.append(tuple(t.shape for t in inp))
        )
        h_opt = opt.source.nodes[f"n_{nid}"].register_forward_hook(
            lambda m, inp, out, buf=opt_shapes: buf.append(tuple(t.shape for t in inp))
        )
        try:
            _assert_fwd_bwd_parity(ref, opt, inputs)
            assert opt_shapes == ref_shapes and len(opt_shapes) == 1
            assert opt_shapes[0][0] == opt_shapes[0][1]
        finally:
            h_ref.remove()
            h_opt.remove()


def test_regression_sinusoidal_embed_cache_isolation_and_latent_attention_hoisting():
    """Regressions: SinusoidalEmbed cache isolation across (features, D_in, max_period),
    and LatentAttention qk_rope_head_dim RoPE table hoisting.
    """
    # 1. Two SinusoidalEmbed nodes with different max_period and different features must NOT corrupt each other!
    src_sin = """
    a = sinusoidal_embed(x, 16, max_period=10000.0, name="s1")
    b = sinusoidal_embed(x, 16, max_period=100.0, name="s2")
    c = sinusoidal_embed(x, 32, max_period=10000.0, name="s3")
    d = sinusoidal_embed(x, 16, max_period=10000.0, name="s4")
    concat(a, b, c, d, axis=1)
    """
    plan_s = hndl.resolve(src_sin, input_shape=("B", 1), output_shape=("B", 80), dtype="bfloat16")
    ref_s = _build_cpu(plan_s)
    opt_s = _prepare_opt(copy.deepcopy(ref_s))
    assert opt_s.source.nodes["n_s1"]._freq_cache is opt_s.source.nodes["n_s4"]._freq_cache
    assert opt_s.source.nodes["n_s1"]._freq_cache is not opt_s.source.nodes["n_s2"]._freq_cache
    assert opt_s.source.nodes["n_s1"]._freq_cache is not opt_s.source.nodes["n_s3"]._freq_cache
    _assert_fwd_bwd_parity(ref_s, opt_s, _make_inputs(plan_s, batch=4, device="cpu"), rtol=2e-2, atol=2e-2)

    # 2. LatentAttention uses qk_rope_head_dim (not rope_dim) -> must record RoPE table hoisting.
    src_mla = """
    h = latent_attention(x, 2, kv_lora_rank=8, qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=8, causal=True, name="mla0")
    latent_attention(h, 2, kv_lora_rank=8, qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=8, causal=True, name="mla1")
    """
    plan_m = hndl.resolve(src_mla, input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    ref_m = _build_cpu(plan_m)
    opt_m = _prepare_opt(copy.deepcopy(ref_m))
    assert any(f.kind == "hoist_rope_table" for f in opt_m.optimization_report.fusions)
    assert opt_m.source.nodes["n_mla0"]._cache is opt_m.source.nodes["n_mla1"]._cache
    _assert_fwd_bwd_parity(ref_m, opt_m, _make_inputs(plan_m, batch=2, device="cpu"))


def test_regression_multi_rope_vectorized_chunk_table_ordering():
    """Regression: multi-RoPE VectorizedChunkStep binds tables in stage order, not dict insertion order."""
    src = """
    # Earlier attention inserts (rdim=8, theta=50000.0) into rope_groups BEFORE the chunk pipeline's
    # stage-0 partial_rope (rdim=4, theta=10000.0) and stage-1 full rope (rdim=8, theta=50000.0).
    h = attention(x, 4, causal=True, rope=True, rope_theta=50000.0, bias=False, name="early_attn")
    c0, c1, c2, c3 = chunk(h, 4, dim=2, name="ch")
    a0, b0 = split(c0, 4, dim=2); c0 = concat(rope(a0, heads=1, theta=10000.0), b0, axis=2)
    a1, b1 = split(c1, 4, dim=2); c1 = concat(rope(a1, heads=1, theta=10000.0), b1, axis=2)
    a2, b2 = split(c2, 4, dim=2); c2 = concat(rope(a2, heads=1, theta=10000.0), b2, axis=2)
    a3, b3 = split(c3, 4, dim=2); c3 = concat(rope(a3, heads=1, theta=10000.0), b3, axis=2)
    c0 = rope(c0, heads=1, theta=50000.0)
    c1 = rope(c1, heads=1, theta=50000.0)
    c2 = rope(c2, heads=1, theta=50000.0)
    c3 = rope(c3, heads=1, theta=50000.0)
    concat(c0, c1, c2, c3, axis=2, name="merge")
    """
    plan = hndl.resolve(src, input_shape=("B", 10, 32), output_shape=("B", 10, 32))
    ref = _build_cpu(plan)
    opt = _prepare_opt(copy.deepcopy(ref))
    assert any(f.kind == "vectorize_chunk_pipeline" for f in opt.optimization_report.fusions)
    assert opt.optimization_report.hoisted_tables >= 2
    _assert_fwd_bwd_parity(ref, opt, _make_inputs(plan, batch=2, device="cpu"))


def test_checkpoint_nodes_and_streaming_cache_and_dynamic_batch():
    plan, ref = _load_recipe("llama_tiny", device="cpu", seed=55)
    # Activation checkpointing on selected nodes
    ref_cp = build(plan, device="cpu", checkpoint={"attn0", "ffn0"})
    ref_cp.load_state_dict(ref.state_dict())
    opt_cp = _prepare_opt(copy.deepcopy(ref_cp))
    inputs = _make_inputs(plan, batch=2, device="cpu")
    _assert_fwd_bwd_parity(ref_cp, opt_cp, inputs)

    # Dynamic batch sizes (B=1, B=3, B=2)
    opt = _prepare_opt(copy.deepcopy(ref))
    for b in (1, 3, 2):
        _assert_fwd_bwd_parity(ref, opt, _make_inputs(plan, batch=b, device="cpu"))

    # Incremental InferenceCache delegation
    ref.eval()
    opt.eval()
    x_seq = _make_inputs(plan, batch=2, device="cpu")["x"]
    with torch.no_grad():
        c_ref = InferenceCache(max_seq_len=x_seq.shape[1])
        c_opt = InferenceCache(max_seq_len=x_seq.shape[1])
        y_ref = ref(x_seq[:, :4], cache=c_ref)
        y_opt = opt(x_seq[:, :4], cache=c_opt)
        torch.testing.assert_close(y_opt, y_ref, rtol=1e-5, atol=1e-5)
        y_ref2 = ref(x_seq[:, 4:5], cache=c_ref)
        y_opt2 = opt(x_seq[:, 4:5], cache=c_opt)
        torch.testing.assert_close(y_opt2, y_ref2, rtol=1e-5, atol=1e-5)


def test_invalid_inputs_preserve_hndl_runtime_errors():
    plan, model = _load_recipe("llama_tiny", device="cpu")
    opt = _prepare_opt(model)
    bad_shape = torch.randint(0, 16, (2, 1), dtype=torch.int64)
    with pytest.raises(HNDLError):
        opt(bad_shape)
    bad_dtype = torch.randn(2, int(plan.input_shape[1]))
    with pytest.raises(HNDLError):
        opt(bad_dtype)


def test_dtype_cast_deepcopy_rebind_and_higher_order_ad():
    # 1. Dtype cast (.to(bfloat16)) + deepcopy independence
    plan, ref = _load_recipe("dit_tiny", device="cpu", seed=88)
    opt = _prepare_opt(copy.deepcopy(ref))
    opt_clone = copy.deepcopy(opt)
    ref_bf = copy.deepcopy(ref).to(dtype=torch.bfloat16)
    opt_bf = opt_clone.to(dtype=torch.bfloat16)
    inp_bf = {
        k: v.to(dtype=torch.bfloat16).detach().requires_grad_(True)
        for k, v in _make_inputs(plan, batch=2, device="cpu", seed=89).items()
    }
    _assert_fwd_bwd_parity(ref_bf, opt_bf, inp_bf, rtol=3e-2, atol=3e-2, grad_rtol=6e-2, grad_atol=6e-2)

    # 2. Breaking a weight tie via allow_state_mutation() triggers automatic re-optimization!
    src_tie = """
    h0, h1 = chunk(x, 2, dim=2)
    h0 = rms_norm(h0, name="rn0")
    h1 = rms_norm(h1, name="rn1", tie={"weight": "rn0.weight"})
    concat(h0, h1, axis=2)
    """
    p_tie = hndl.resolve(src_tie, input_shape=("B", 4, 16), output_shape=("B", 4, 16))
    m_tie = _build_cpu(p_tie)
    opt_tie = _prepare_opt(m_tie)
    assert any(f.kind == "vectorize_chunk_pipeline" for f in opt_tie.optimization_report.fusions)
    with m_tie.allow_state_mutation():
        m_tie.nodes["n_rn1"].weight = nn.Parameter(torch.full((8,), 2.0))
    # After rebind_state(), tie is broken -> Pass 2 must NOT vectorize!
    assert not any(f.kind == "vectorize_chunk_pipeline" for f in opt_tie.optimization_report.fusions)
    ref_untied = copy.deepcopy(m_tie)
    _assert_fwd_bwd_parity(ref_untied, opt_tie, _make_inputs(p_tie, batch=2, device="cpu"))

    # 3. Structured loop subgraph reporting + execution parity
    src_loop = """
    def step(h):
        a = linear(h, 16, name="l1")
        b = linear(h, 16, name="l2")
        return add(h, add(a, b))
    h = linear(x, 16, name="in_proj")
    h = loop(step, h, steps=2, name="rep")
    rms_norm(h, name="out_norm")
    """
    p_loop = hndl.resolve(src_loop, input_shape=("B", 4, 16), output_shape=("B", 4, 16))
    ref_loop = _build_cpu(p_loop)
    opt_loop = _prepare_opt(copy.deepcopy(ref_loop))
    assert "rep" in opt_loop.optimization_report.subgraphs
    assert any(f.kind == "horizontal_linear" for f in opt_loop.optimization_report.subgraphs["rep"].fusions)
    _assert_fwd_bwd_parity(ref_loop, opt_loop, _make_inputs(p_loop, batch=2, device="cpu"))

    # 4. Higher-order input_grad + jvp composability (double backward & forward AD!)
    src_ho = """
    def energy(z):
        a = linear(z, 16, name="e1")
        b = linear(z, 16, name="e2")
        s = add(a, b)
        return linear(rms_norm(s), 1)
    h = linear(x, 16, name="stem")
    e, g = input_grad(energy, h, name="ig")
    add(h, g)
    """
    p_ho = hndl.resolve(src_ho, input_shape=("B", 16), output_shape=("B", 16))
    ref_ho = _build_cpu(p_ho)
    opt_ho = _prepare_opt(copy.deepcopy(ref_ho))
    _assert_fwd_bwd_parity(ref_ho, opt_ho, _make_inputs(p_ho, batch=2, device="cpu"))

    # Forward-mode AD (dual tensors) through Pass 1 + Pass 2 + Pass 4
    src_fw = """
    a = linear(x, 16, bias=False, name="fa")
    b = linear(x, 16, bias=False, name="fb")
    s = add(a, b)
    rms_norm(s)
    """
    p_fw = hndl.resolve(src_fw, input_shape=("B", 4, 16), output_shape=("B", 4, 16))
    ref_fw = _build_cpu(p_fw)
    opt_fw = _prepare_opt(copy.deepcopy(ref_fw))
    x_primal = torch.randn(2, 4, 16)
    x_tangent = torch.randn(2, 4, 16)
    with torch.autograd.forward_ad.dual_level():
        dual_x = torch.autograd.forward_ad.make_dual(x_primal, x_tangent)
        d_ref = ref_fw(dual_x)
        d_opt = opt_fw(dual_x)
        pr_ref, tg_ref = torch.autograd.forward_ad.unpack_dual(d_ref)
        pr_opt, tg_opt = torch.autograd.forward_ad.unpack_dual(d_opt)
        torch.testing.assert_close(pr_opt, pr_ref, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(tg_opt, tg_ref, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 7. CUDA Precision Matrix (fp32 / bf16 / fp16), Compile & Zero-Sync Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("recipe", TARGET_RECIPES)
@pytest.mark.parametrize(
    "dtype,rtol,atol,grtol,gatol",
    [
        ("float32", 1e-4, 1e-4, 1e-3, 1e-3),
        ("bfloat16", 2.5e-2, 2.5e-2, 5e-2, 5e-2),
        ("float16", 1e-2, 1e-2, 3e-2, 3e-2),
    ],
)
def test_cuda_recipes_all_dtypes_fwd_bwd_parity(
    recipe: str, dtype: str, rtol: float, atol: float, grtol: float, gatol: float
):
    plan, ref = _load_recipe(recipe, dtype=dtype, device="cuda", seed=303)
    # Give DiT AdaLN non-zero init so modulation gradients are exercised in bf16/fp16 too.
    if recipe == "dit_tiny":
        with torch.no_grad():
            for m in ref.modules():
                if m.__class__.__name__ == "AdaLNZero":
                    m.modulation.weight.normal_(std=0.05)
                    m.modulation.bias.normal_(std=0.05)
    opt = _prepare_opt(copy.deepcopy(ref))
    inputs = _make_inputs(plan, batch=2, device="cuda", seed=404)
    _assert_fwd_bwd_parity(ref, opt, inputs, rtol=rtol, atol=atol, grad_rtol=grtol, grad_atol=gatol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", ("bfloat16", "float16", "float32"))
@pytest.mark.parametrize(
    "heads,kv_heads,d,qk_norm,rope,output_gate",
    [
        (4, 2, 32, "rms_norm", True, "head"),
        (12, 4, 768, "none", True, "head"),
        (4, 2, 32, "none", False, "head"),
        (4, 4, 24, "none", False, "none"),  # odd head_dim=6, non-8-aligned Q/K/V slices
    ],
)
def test_cuda_regression_fused_attention_alignment(
    dtype: str, heads: int, kv_heads: int, d: int, qk_norm: str, rope: bool, output_gate: str
):
    """Regression: _FusedAttentionStep must never trigger CUDA_ERROR_MISALIGNED_ADDRESS on SDPA."""
    src = (
        f'attention(x, {heads}, kv_heads={kv_heads}, qk_norm="{qk_norm}", '
        f'rope={rope}, causal=True, output_gate="{output_gate}", bias=False)'
    )
    plan = hndl.resolve(src, input_shape=("B", 16, d), output_shape=("B", 16, d), dtype=dtype)
    torch.manual_seed(11)
    ref = build(plan, device="cuda")
    opt = _prepare_opt(copy.deepcopy(ref))
    inputs = _make_inputs(plan, batch=2, device="cuda", seed=12)
    rtol = 1e-4 if dtype == "float32" else (2.5e-2 if dtype == "bfloat16" else 1e-2)
    grtol = 1e-3 if dtype == "float32" else (5e-2 if dtype == "bfloat16" else 3e-2)
    _assert_fwd_bwd_parity(ref, opt, inputs, rtol=rtol, atol=rtol, grad_rtol=grtol, grad_atol=grtol)
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("recipe", ("qwen3_next_tiny", "llama_tiny", "dit_tiny", "mamba3_tiny", "deepseek_moe_tiny"))
def test_cuda_torch_compile_fullgraph_training_and_adamw(recipe: str):
    torch._dynamo.reset()
    try:
        plan, ref = _load_recipe(recipe, dtype="float32", device="cuda", seed=505)
        opt = _prepare_opt(copy.deepcopy(ref))
        opt_compiled = torch.compile(opt, fullgraph=True)

        optim_ref = torch.optim.AdamW(ref.parameters(), lr=1e-3)
        optim_opt = torch.optim.AdamW(opt.parameters(), lr=1e-3)

        for step_idx in range(2):
            inputs = _make_inputs(plan, batch=2, device="cuda", seed=600 + step_idx)
            in_ref = _clone_inputs(inputs)
            in_opt = _clone_inputs(inputs)

            optim_ref.zero_grad(set_to_none=True)
            optim_opt.zero_grad(set_to_none=True)

            y_ref = ref(**in_ref)
            y_opt = opt_compiled(**in_opt)
            if isinstance(y_ref, dict):
                for k in y_ref:
                    torch.testing.assert_close(y_opt[k], y_ref[k], rtol=1e-3, atol=1e-3)
            else:
                torch.testing.assert_close(y_opt, y_ref, rtol=1e-3, atol=1e-3)

            _loss_from_output(y_ref).backward()
            _loss_from_output(y_opt).backward()
            optim_ref.step()
            optim_opt.step()

        for (k1, p1), (k2, p2) in zip(ref.named_parameters(), opt.named_parameters()):
            assert k1 == k2
            torch.testing.assert_close(p2, p1, rtol=2e-3, atol=2e-3, msg=f"compiled {recipe} AdamW mismatch on {k1}")
    finally:
        torch._dynamo.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_prepared_optimize_compile_fullgraph():
    torch._dynamo.reset()
    try:
        plan, ref = _load_recipe("llama_tiny", dtype="bfloat16", device="cuda", seed=707)
        prep = copy.deepcopy(ref).prepare(optimize=True)
        prep_c = torch.compile(prep, fullgraph=True)
        inputs = _make_inputs(plan, batch=2, device="cuda", seed=708)
        _assert_fwd_bwd_parity(ref, prep_c, inputs, rtol=2.5e-2, atol=2.5e-2, grad_rtol=5e-2, grad_atol=5e-2)
    finally:
        torch._dynamo.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_zero_sync_training_under_sync_debug_error():
    # Exercises all 4 passes (algebraic, vectorize_chunks, horizontal_linear, cross_node_fusion, hoist_tables)
    # plus llama_tiny and dit_tiny under strict CUDA sync_debug_mode("error").
    src = """
    h = identity(x)
    q = linear(h, 64, bias=False, name="q_proj")
    k = linear(h, 32, bias=False, name="k_proj")
    v = linear(h, 32, bias=False, name="v_proj")
    q0, q1, q2, q3 = chunk(q, 4, dim=2)
    q0 = rms_norm(q0, zero_centered=True, name="qn0")
    q1 = rms_norm(q1, zero_centered=True, name="qn1", tie={"weight": "qn0.weight"})
    q2 = rms_norm(q2, zero_centered=True, name="qn2", tie={"weight": "qn0.weight"})
    q3 = rms_norm(q3, zero_centered=True, name="qn3", tie={"weight": "qn0.weight"})
    q0r, q0p = split(q0, 4, dim=2); q0 = concat(rope(q0r, heads=1), q0p, axis=2)
    q1r, q1p = split(q1, 4, dim=2); q1 = concat(rope(q1r, heads=1), q1p, axis=2)
    q2r, q2p = split(q2, 4, dim=2); q2 = concat(rope(q2r, heads=1), q2p, axis=2)
    q3r, q3p = split(q3, 4, dim=2); q3 = concat(rope(q3r, heads=1), q3p, axis=2)
    qf = concat(q0, q1, q2, q3, axis=2)
    k0, k1 = chunk(k, 2, dim=2)
    k0 = rms_norm(k0, zero_centered=True, name="kn0")
    k1 = rms_norm(k1, zero_centered=True, name="kn1", tie={"weight": "kn0.weight"})
    k0r, k0p = split(k0, 4, dim=2); k0 = concat(rope(k0r, heads=1), k0p, axis=2)
    k1r, k1p = split(k1, 4, dim=2); k1 = concat(rope(k1r, heads=1), k1p, axis=2)
    kf = concat(k0, k1, axis=2)
    a = sdpa(qf, kf, v, 4, kv_heads=2, causal=True)
    h = add(h, a)
    rms_norm(h)
    """
    plan_syn = hndl.resolve(src, input_shape=("B", 16, 64), output_shape=("B", 16, 64), dtype="bfloat16")
    workloads = [
        (plan_syn, build(plan_syn, device="cuda")),
        _load_recipe("llama_tiny", dtype="bfloat16", device="cuda"),
        _load_recipe("dit_tiny", dtype="bfloat16", device="cuda"),
    ]
    for plan, model in workloads:
        opt = _prepare_opt(model)
        inputs = _make_inputs(plan, batch=2, device="cuda")
        # Warmup once so lazy CUDA/cuBLAS init happens before strict sync error check.
        _loss_from_output(opt(**inputs)).backward()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            y = opt(**inputs)
            _loss_from_output(y).backward()
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()
