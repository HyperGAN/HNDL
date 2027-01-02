"""Comprehensive tests for direct FX lowering and regional block compilation (`hndl.compile`)."""

from __future__ import annotations

import copy
import inspect
import subprocess
import sys

import pytest
import torch
from torch import nn
import torch.fx as fx

import hndl
from hndl import HNDLError, Registry, resolve
from hndl.compile import (
    COMPILE_MODES,
    CompileStats,
    RegionInfo,
    detect_regions,
    lower_to_fx,
)
from hndl.prepared import PreparedNetwork
from hndl.torch import GraphModule, Network, build, network
from tests._network_examples import DEVICES, load, names, random_inputs


def _compile_model(
    model,
    *,
    mode="default",
    regional=True,
    fullgraph=True,
    dynamic=None,
    backend="inductor",
    options=None,
    fallback=True,
    warn_on_fallback=True,
):
    return PreparedNetwork(
        model,
        backend="compile",
        compile_mode=mode,
        regional=regional,
        fullgraph=fullgraph,
        dynamic=dynamic,
        compile_backend=backend,
        compile_options=options,
        fallback=fallback,
        warn_on_fallback=warn_on_fallback,
    )

CUDA_AVAILABLE = torch.cuda.is_available()
CUDA_DTYPES = (
    [torch.float32, torch.bfloat16, torch.float16]
    if CUDA_AVAILABLE
    else []
)


@pytest.fixture(scope="module", autouse=True)
def _reset_dynamo_after_module():
    yield
    torch.compiler.reset()


def _tolerances(dtype: torch.dtype, *, is_grad: bool = False) -> tuple[float, float]:
    if dtype == torch.float32:
        return (5e-3, 5e-3) if is_grad else (5e-3, 5e-3)
    if dtype == torch.bfloat16:
        return (8e-2, 8e-2) if is_grad else (5e-2, 5e-2)
    # float16
    return (8e-2, 8e-2) if is_grad else (5e-2, 5e-2)


def _make_inputs(plan, *, device: str, batch_size: int = 2, seed: int = 101, requires_grad: bool = True):
    gen = torch.Generator(device=device).manual_seed(seed)
    return random_inputs(plan, device=device, batch_size=batch_size, generator=gen, requires_grad=requires_grad)


def _clone_inputs(inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        k: (v.detach().clone().requires_grad_(v.requires_grad) if v.is_floating_point() else v.detach().clone())
        for k, v in inputs.items()
    }


def _assert_fwd_bwd_parity(
    compiled: PreparedNetwork,
    ref_model: nn.Module,
    plan,
    *,
    device: str,
    dtype: torch.dtype = torch.float32,
    batch_size: int = 2,
    seed: int = 101,
    steps: int = 1,
    lr: float = 1e-3,
    loop_steps: int | None = None,
) -> None:
    """Assert exact forward, input-gradient, parameter-gradient, and multi-step AdamW parity."""
    atol_f, rtol_f = _tolerances(dtype, is_grad=False)
    atol_g, rtol_g = _tolerances(dtype, is_grad=True)

    # Avoid amplifying benign ~1e-5..1e-7 Inductor reduction/ReLU-kink rounding
    # differences into full +/-lr jumps on near-zero gradients.
    adam_eps = 1e-4
    opt_c = torch.optim.AdamW(compiled.parameters(), lr=lr, eps=adam_eps) if steps > 1 else None
    opt_r = torch.optim.AdamW(ref_model.parameters(), lr=lr, eps=adam_eps) if steps > 1 else None

    for step in range(steps):
        if opt_c is not None:
            opt_c.zero_grad(set_to_none=True)
            opt_r.zero_grad(set_to_none=True)
        else:
            compiled.zero_grad(set_to_none=True)
            ref_model.zero_grad(set_to_none=True)

        inps_c = _make_inputs(plan, device=device, batch_size=batch_size, seed=seed + step, requires_grad=True)
        for k, v in inps_c.items():
            if v.is_floating_point() and v.dtype != dtype:
                inps_c[k] = v.to(dtype).detach().requires_grad_(True)
        inps_r = _clone_inputs(inps_c)

        call_kw = {"loop_steps": loop_steps} if loop_steps is not None else {}
        out_c = compiled(**inps_c, **call_kw)
        out_r = ref_model(**inps_r, **call_kw)
        if isinstance(out_c, torch.Tensor):
            out_c = {"output": out_c}
            out_r = {"output": out_r}

        assert set(out_c) == set(out_r)
        for k in out_c:
            assert out_c[k].isfinite().all(), f"step {step}: non-finite output {k}"
            torch.testing.assert_close(out_c[k].float(), out_r[k].float(), atol=atol_f, rtol=rtol_f)

        loss_c = sum(v.float().square().mean() for v in out_c.values())
        loss_r = sum(v.float().square().mean() for v in out_r.values())
        loss_c.backward()
        loss_r.backward()

        for k in inps_c:
            if inps_c[k].requires_grad and inps_r[k].grad is not None:
                assert inps_c[k].grad is not None, f"step {step}: missing input grad for {k}"
                torch.testing.assert_close(
                    inps_c[k].grad.float(), inps_r[k].grad.float(), atol=atol_g, rtol=rtol_g
                )

        for (pname, p1), (_, p2) in zip(compiled.named_parameters(), ref_model.named_parameters()):
            if p2.grad is not None:
                assert p1.grad is not None, f"step {step}: missing param grad for {pname}"
                torch.testing.assert_close(
                    p1.grad.float(), p2.grad.float(), atol=atol_g, rtol=rtol_g
                )

        if opt_c is not None:
            opt_c.step()
            opt_r.step()

    if steps > 1:
        for (k, v1), (_, v2) in zip(compiled.state_dict().items(), ref_model.state_dict().items()):
            torch.testing.assert_close(v1.float(), v2.float(), atol=atol_g, rtol=rtol_g)


# ---------------------------------------------------------------------------
# 1. API surface, Torch-free import, Direct FX lowering, and contract guards
# ---------------------------------------------------------------------------


def test_import_hndl_stays_torch_free_and_native_module_compile_unshadowed():
    code = (
        "import sys, hndl\n"
        "assert 'torch' not in sys.modules, 'import hndl imported torch!'\n"
        "assert 'triton' not in sys.modules, 'import hndl imported triton!'\n"
        "assert 'compile' not in hndl.__all__\n"
        "assert not hasattr(hndl, 'compile')\n"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    assert GraphModule.compile is nn.Module.compile
    assert Network.compile is nn.Module.compile
    sig = inspect.signature(GraphModule.prepare)
    for param in ("backend", "compile_mode", "regional", "fullgraph", "dynamic", "compile_backend"):
        assert param in sig.parameters


def test_direct_fx_lowering_structure_and_live_parameter_sharing():
    src = """
    a, b = split(x, 4)
    a = gelu(linear(a, 6, name="left"))
    b = silu(linear(b, 6, name="right"))
    out = add(a, b, name="merged")
    skip = a
    """
    model = network(
        src,
        input_shape=("B", 8),
        output_shape={"out": ("B", 6), "skip": ("B", 6)},
        device="cpu",
        initialization_seed=3,
    )
    fx_gm = lower_to_fx(model)
    assert isinstance(fx_gm, fx.GraphModule)
    # Every plan node becomes a direct call_module in the FX graph.
    call_targets = [n.target for n in fx_gm.graph.nodes if n.op == "call_module"]
    assert call_targets == [f"n_{n.id}" for n in model.plan.nodes]
    # Live submodule & parameter identity preserved.
    assert fx_gm.get_submodule("n_left") is model["left"]
    assert fx_gm.get_submodule("n_right").weight is model["right"].weight

    x = torch.randn(3, 8, requires_grad=True)
    xr = x.detach().clone().requires_grad_(True)
    out_fx, skip_fx = fx_gm(x)
    ref = model(xr)
    torch.testing.assert_close(out_fx, ref["out"])
    torch.testing.assert_close(skip_fx, ref["skip"])


def test_input_contract_enforced_once_per_signature_and_api_validation():
    plan = resolve("linear(6)", input_shape={"features": ("B", 4)}, output_shape=("B", 6))
    graph = build(plan, device="cpu", initialization_seed=1)

    with pytest.raises(ValueError, match="compile_mode must be one of"):
        graph.prepare(backend="compile", compile_mode="bogus")
    with pytest.raises(ValueError, match="regional must be a boolean"):
        graph.prepare(backend="compile", regional="yes")  # type: ignore[arg-type]
    with pytest.raises(HNDLError, match="built HNDL"):
        PreparedNetwork(nn.Linear(4, 6), backend="compile")  # type: ignore[arg-type]

    compiled = graph.prepare(backend="compile", compile_backend="eager", regional=False)
    assert isinstance(compiled, PreparedNetwork)
    assert compiled.plan is graph.plan
    assert list(compiled.parameters()) == list(graph.parameters())
    assert compiled.state_dict().keys() == graph.state_dict().keys()
    assert len(compiled.param_groups()) == len(graph.param_groups())

    x = torch.randn(2, 4)
    # GraphModule positional vs keyword output formatting matches eager.
    assert isinstance(compiled(x), torch.Tensor)
    assert isinstance(compiled(features=x), dict)

    # Wrong shape, dtype, batch=0, or binding raises HNDLError before entering compiled execution.
    with pytest.raises(HNDLError, match="expected shape"):
        compiled(torch.randn(2, 5))
    with pytest.raises(HNDLError, match="expected dtype"):
        compiled(torch.randn(2, 4, dtype=torch.float64))
    with pytest.raises(HNDLError, match="batch size must be positive"):
        compiled(torch.randn(0, 4))
    with pytest.raises(HNDLError, match="external tensor inputs"):
        compiled(wrong_name=x)


def test_cast_rebind_train_eval_load_state_dict_and_deepcopy():
    model = network(
        "for _ in range(3): x = add(x, relu(linear(x, 8)))",
        input_shape=("B", 8),
        output_shape=("B", 8),
        device="cpu",
        initialization_seed=4,
    )
    compiled = _compile_model(model, backend="eager", regional=True)
    x = torch.randn(2, 8)
    torch.testing.assert_close(compiled(x), model(x))

    # Cast via .double() invalidates and stays exact.
    compiled.double()
    assert model._runtime_dtype == torch.float64
    torch.testing.assert_close(compiled(x.double()), model(x.double()))

    # Rebind after submodule swap updates compiled graph cleanly.
    compiled.float()
    replacement = nn.Linear(8, 8)
    with torch.no_grad():
        replacement.weight.zero_()
        replacement.bias.fill_(2.5)
    model.nodes._modules["n_n0"] = replacement
    model.rebind_state()
    torch.testing.assert_close(compiled(x), model(x))

    # Train / eval sync preserves Dropout behavior without stale mode.
    drop_model = network("dropout(0.5); linear(4)", input_shape=("B", 4), output_shape=("B", 4), device="cpu")
    drop_cmp = _compile_model(drop_model, backend="eager")
    drop_cmp.eval()
    assert drop_model.training is False
    xd = torch.ones(3, 4)
    torch.testing.assert_close(drop_cmp(xd), drop_model(xd))

    # Deepcopy creates independent live weights with identical output.
    cloned = copy.deepcopy(compiled)
    torch.testing.assert_close(cloned(x), compiled(x))
    with torch.no_grad():
        cloned.source.nodes["n_n0"].bias.zero_()
    assert not torch.equal(cloned(x), compiled(x))

    # load_state_dict round-trip refreshes live references.
    saved = copy.deepcopy(compiled.state_dict())
    with torch.no_grad():
        for p in compiled.parameters():
            p.zero_()
    compiled.load_state_dict(saved)
    torch.testing.assert_close(compiled(x), model(x))


# ---------------------------------------------------------------------------
# 2. Structural isomorphism detection & O(1) region compression
# ---------------------------------------------------------------------------


def test_region_detection_atomic_period_and_architecture_coverage():
    # 12-layer LLaMA: must detect 1 unique 6-node region x 12 instances (NOT 6x 12-node double-blocks!).
    llama12_src = """
    h = embedding(64, 32, name="tok_emb")
    for _ in range(12):
        a = attention(rms_norm(h, name="attn_norm"), 4, causal=True, rope=True, bias=False, name="attn")
        h = add(h, a, name="attn_res")
        f = swiglu(rms_norm(h, name="ffn_norm"), 64, bias=False, name="ffn")
        h = add(h, f, name="ffn_res")
    rms_norm(h, name="final_norm")
    linear(bias=False, name="lm_head")
    """
    plan12 = resolve(llama12_src, input_shape=("B", 16), output_shape=("B", 16, 64), input_dtype="int64")
    m12 = build(plan12, device="cpu", initialization_seed=0)
    regs12 = detect_regions(m12)
    assert len(regs12) == 1
    assert isinstance(regs12[0], RegionInfo)
    assert regs12[0].node_count == 6
    assert regs12[0].instances == 12
    assert regs12[0].op_sequence == ("rms_norm", "attention", "add", "rms_norm", "swiglu", "add")

    # Saved JSON round-trip (no source metadata) still detects exact same regions structurally.
    plan12_json = hndl.ResolvedPlan.from_json(plan12.to_json())
    m12_json = build(plan12_json, device="cpu", initialization_seed=0)
    regs_json = detect_regions(m12_json)
    assert len(regs_json) == 1 and regs_json[0].instances == 12 and regs_json[0].node_count == 6

    # Check representative recipes detect their repeated blocks and loop bodies.
    expected_min = {
        "llama_tiny": (1, 4),
        "dit_tiny": (1, 2),
        "mamba3_tiny": (1, 4),
        "qwen3_next_tiny": (2, 7),
        "deepseek_moe_tiny": (1, 2),
        "convnext_tiny": (1, 2),
        "resnet18": (1, 2),
        "looped_transformer_tiny": (2, 6),
        "mot_tiny": (1, 2),
    }
    for name, (min_unique, min_blocks) in expected_min.items():
        src, _, kw = load(name)
        plan = resolve(src, **kw)
        m = build(plan, device="cpu", initialization_seed=1)
        regs = detect_regions(m)
        assert len(regs) >= min_unique, f"{name}: expected >= {min_unique} regions, got {regs}"
        assert sum(r.instances for r in regs) >= min_blocks, f"{name}: expected >= {min_blocks} blocks, got {regs}"


# ---------------------------------------------------------------------------
# 3. Forward + backward + gradient + multi-step AdamW parity (CPU & CUDA)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("regional", [False, True])
@pytest.mark.parametrize(
    "recipe",
    [
        "llama_tiny",
        "dit_tiny",
        "mamba3_tiny",
        "qwen3_next_tiny",
        "deepseek_moe_tiny",
        "convnext_tiny",
        "resnet18",
        "looped_transformer_tiny",
        "mot_tiny",
    ],
)
def test_representative_recipes_training_and_adamw_parity(device, regional, recipe):
    src, _, kw = load(recipe)
    plan = resolve(src, **kw)
    model = build(plan, device=device, initialization_seed=13)
    ref = copy.deepcopy(model)

    torch.compiler.reset()
    # Use eager backend on CPU to keep unit tests fast while exercising full FX & regional lowering,
    # and full Inductor compilation on CUDA.
    backend = "inductor" if device.startswith("cuda") else "eager"
    compiled = _compile_model(model, mode="default", regional=regional, fullgraph=True, backend=backend)

    # Disable TF32 during strict fp32 CUDA parity checks so Conv/GEMM rounding matches eager tightly.
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        _assert_fwd_bwd_parity(compiled, ref, plan, device=device, dtype=torch.float32, steps=2, lr=1e-3)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    stats = compiled.compile_stats
    assert isinstance(stats, CompileStats)
    assert stats.graph_breaks == 0
    assert stats.fallback_count == 0
    assert stats.cold_compile_time_s is not None and stats.cold_compile_time_s >= 0.0
    if regional:
        assert stats.unique_regions >= 1
        assert stats.total_blocks >= 2
    else:
        assert stats.unique_regions == 0
        assert stats.compiled_segments == 1
    assert isinstance(stats.to_dict(), dict)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("dtype", CUDA_DTYPES)
@pytest.mark.parametrize("mode", ["default", "reduce-overhead"])
def test_cuda_dtypes_and_presets_multi_step_adamw_parity(dtype, mode):
    src, _, kw = load("llama_tiny")
    dtype_name = {torch.float32: "float32", torch.bfloat16: "bfloat16", torch.float16: "float16"}[dtype]
    kw = dict(kw, dtype=dtype_name)
    plan = resolve(src, **kw)
    model = build(plan, device="cuda:0", initialization_seed=21)
    ref = copy.deepcopy(model)

    torch.compiler.reset()
    compiled = _compile_model(model, mode=mode, regional=True, fullgraph=True)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        _assert_fwd_bwd_parity(compiled, ref, plan, device="cuda:0", dtype=dtype, steps=3, lr=5e-4)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    assert compiled.compile_stats.unique_regions == 1
    assert compiled.compile_stats.total_blocks == 4
    assert compiled.compile_stats.graph_breaks == 0


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_cuda_amp_autocast_training_parity():
    """Verify fp32 weights under torch.autocast('cuda', bfloat16) match eager FX fwd+bwd+AdamW."""
    src, _, kw = load("llama_tiny")
    plan = resolve(src, **kw)
    model = build(plan, device="cuda:0", initialization_seed=31)
    ref = copy.deepcopy(model)
    ref_fx = lower_to_fx(ref)

    torch.compiler.reset()
    compiled = _compile_model(model, mode="default", regional=True, fullgraph=True)
    opt_c = torch.optim.AdamW(compiled.parameters(), lr=1e-3)
    opt_r = torch.optim.AdamW(ref.parameters(), lr=1e-3)

    for step in range(2):
        opt_c.zero_grad(set_to_none=True)
        opt_r.zero_grad(set_to_none=True)
        x = _make_inputs(plan, device="cuda:0", batch_size=2, seed=200 + step, requires_grad=False)["x"]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            yc = compiled(x)
            yr = ref_fx(x)
            loss_c = yc.float().square().mean()
            loss_r = yr.float().square().mean()
        torch.testing.assert_close(yc.float(), yr.float(), atol=5e-2, rtol=5e-2)
        loss_c.backward()
        loss_r.backward()
        for p1, p2 in zip(compiled.parameters(), ref.parameters()):
            torch.testing.assert_close(p1.grad.float(), p2.grad.float(), atol=5e-2, rtol=5e-2)
        opt_c.step()
        opt_r.step()
    assert compiled.compile_stats.graph_breaks == 0


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
@pytest.mark.parametrize("mode", ["max-autotune-no-cudagraphs", "max-autotune"])
def test_cuda_max_autotune_presets_work_cleanly(mode):
    model = network(
        "for _ in range(3): x = add(x, silu(linear(rms_norm(x), 32)))",
        input_shape=("B", 8, 32),
        output_shape=("B", 8, 32),
        device="cuda:0",
        dtype="bfloat16",
        initialization_seed=5,
    )
    ref = copy.deepcopy(model)
    torch.compiler.reset()
    compiled = _compile_model(model, mode=mode, regional=True, fullgraph=True)
    _assert_fwd_bwd_parity(compiled, ref, model.plan, device="cuda:0", dtype=torch.bfloat16, steps=2)
    assert compiled.compile_stats.mode == mode
    assert compiled.compile_stats.graph_breaks == 0


def test_cpu_inductor_compilation_and_bf16_parity():
    model = network(
        "for _ in range(3): x = add(x, gelu(linear(rms_norm(x), 16)))",
        input_shape=("B", 8, 16),
        output_shape=("B", 8, 16),
        device="cpu",
        initialization_seed=9,
    )
    ref = copy.deepcopy(model)
    torch.compiler.reset()
    compiled = _compile_model(model, mode="default", regional=True, fullgraph=True, backend="inductor")
    _assert_fwd_bwd_parity(compiled, ref, model.plan, device="cpu", dtype=torch.float32, steps=2)
    assert compiled.compile_stats.unique_regions == 1
    assert compiled.compile_stats.total_blocks == 3
    assert compiled.compile_stats.graph_breaks == 0


# ---------------------------------------------------------------------------
# 4. Parity against handwritten PyTorch nn.Module (fwd + bwd + AdamW)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_parity_against_handwritten_pytorch_module(device):
    """Verify untrained random-weight fwd+bwd+AdamW parity against a handwritten PyTorch nn.Module."""
    d_model = 32
    ffn = 64
    num_layers = 4

    class HandwrittenBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.RMSNorm(d_model)
            self.w1 = nn.Linear(d_model, ffn)
            self.w2 = nn.Linear(ffn, d_model)

        def forward(self, x):
            return x + self.w2(torch.nn.functional.silu(self.w1(self.norm(x))))

    class HandwrittenNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Linear(d_model, d_model)
            self.blocks = nn.ModuleList([HandwrittenBlock() for _ in range(num_layers)])
            self.head = nn.Linear(d_model, 16)

        def forward(self, x):
            h = self.stem(x)
            for b in self.blocks:
                h = b(h)
            return self.head(h)

    hndl_src = f"""
    h = linear(x, {d_model}, name="stem")
    for _ in range({num_layers}):
        y = linear(silu(linear(rms_norm(h, name="norm"), {ffn}, name="w1")), {d_model}, name="w2")
        h = add(h, y, name="res")
    out = linear(h, 16, name="head")
    """
    hndl_model = network(
        hndl_src,
        input_shape=("B", 8, d_model),
        output_shape=("B", 8, 16),
        device=device,
        initialization_seed=77,
    )
    pt_model = HandwrittenNet().to(device)
    # Copy exact random weights from HNDL model to handwritten PyTorch model.
    with torch.no_grad():
        pt_model.stem.weight.copy_(hndl_model["stem"].weight)
        pt_model.stem.bias.copy_(hndl_model["stem"].bias)
        for i in range(num_layers):
            pt_model.blocks[i].norm.weight.copy_(hndl_model[f"norm{i}"].weight)
            pt_model.blocks[i].w1.weight.copy_(hndl_model[f"w1_{i}"].weight)
            pt_model.blocks[i].w1.bias.copy_(hndl_model[f"w1_{i}"].bias)
            pt_model.blocks[i].w2.weight.copy_(hndl_model[f"w2_{i}"].weight)
            pt_model.blocks[i].w2.bias.copy_(hndl_model[f"w2_{i}"].bias)
        pt_model.head.weight.copy_(hndl_model["head"].weight)
        pt_model.head.bias.copy_(hndl_model["head"].bias)

    torch.compiler.reset()
    backend = "inductor" if device.startswith("cuda") else "eager"
    compiled_hndl = _compile_model(hndl_model, mode="default", regional=True, fullgraph=True, backend=backend)
    compiled_pt = torch.compile(pt_model, mode="default", fullgraph=True, backend=backend)

    opt_h = torch.optim.AdamW(compiled_hndl.parameters(), lr=1e-3)
    opt_p = torch.optim.AdamW(pt_model.parameters(), lr=1e-3)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for step in range(3):
            opt_h.zero_grad(set_to_none=True)
            opt_p.zero_grad(set_to_none=True)
            gen = torch.Generator(device=device).manual_seed(500 + step)
            xh = torch.randn(2, 8, d_model, device=device, generator=gen, requires_grad=True)
            xp = xh.detach().clone().requires_grad_(True)
            yh = compiled_hndl(xh)
            yp = compiled_pt(xp)
            torch.testing.assert_close(yh, yp, atol=1e-4, rtol=1e-4)
            yh.square().mean().backward()
            yp.square().mean().backward()
            torch.testing.assert_close(xh.grad, xp.grad, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(hndl_model["head"].weight.grad, pt_model.head.weight.grad, atol=1e-4, rtol=1e-4)
            for i in range(num_layers):
                torch.testing.assert_close(
                    hndl_model[f"w1_{i}"].weight.grad, pt_model.blocks[i].w1.weight.grad, atol=1e-4, rtol=1e-4
                )
            opt_h.step()
            opt_p.step()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    assert compiled_hndl.compile_stats.unique_regions == 1
    assert compiled_hndl.compile_stats.total_blocks == num_layers


# ---------------------------------------------------------------------------
# 5. Structured ops (loop, moe_block, route_block), ties, checkpointing, BN
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_loop_dynamic_steps_and_moe_block_regional_parity(device):
    backend = "inductor" if device.startswith("cuda") else "eager"

    # 1) Looped transformer with runtime loop_steps override without recompiling.
    src, _, kw = load("looped_transformer_tiny")
    plan = resolve(src, **kw)
    model = build(plan, device=device, initialization_seed=6)
    ref = copy.deepcopy(model)
    torch.compiler.reset()
    compiled = _compile_model(model, mode="default", regional=True, fullgraph=True, backend=backend)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for lsteps in (None, 6, 2):
            _assert_fwd_bwd_parity(compiled, ref, plan, device=device, loop_steps=lsteps, steps=1)
        assert any(r.source == "loop" for r in compiled.compile_stats.regions)

        # 2) Stacked moe_block (3 identical blocks -> 1 regional template).
        moe_src = """
        def expert(h):
            return linear(silu(linear(h, 32)), 16)
        h = x
        for _ in range(3):
            h = add(h, moe(expert, rms_norm(h), experts=3, top_k=2, granularity="token"))
        out = linear(h, 8)
        """
        plan_moe = resolve(moe_src, input_shape=("B", 8, 16), output_shape=("B", 8, 8))
        m_moe = build(plan_moe, device=device, initialization_seed=7)
        r_moe = copy.deepcopy(m_moe)
        torch.compiler.reset()
        c_moe = _compile_model(m_moe, mode="default", regional=True, fullgraph=True, backend=backend)
        _assert_fwd_bwd_parity(c_moe, r_moe, plan_moe, device=device, steps=2)
        assert c_moe.compile_stats.unique_regions == 1
        assert c_moe.compile_stats.total_blocks == 3
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("regional", [False, True])
def test_activation_checkpointing_and_weight_ties_parity(device, regional):
    backend = "inductor" if device.startswith("cuda") else "eager"

    # Activation checkpointing inside repeated blocks.
    ckpt_src = """
    for _ in range(3):
        h = gelu(linear(rms_norm(x), 16, name="fc"))
        x = add(x, h)
    out = linear(x, 8, name="head")
    """
    plan_ckpt = resolve(ckpt_src, input_shape=("B", 16), output_shape=("B", 8))
    m_ckpt = build(plan_ckpt, checkpoint=["fc0", "fc1", "fc2"], device=device, initialization_seed=15)
    r_ckpt = copy.deepcopy(m_ckpt)
    torch.compiler.reset()
    c_ckpt = _compile_model(m_ckpt, regional=regional, fullgraph=True, backend=backend)
    _assert_fwd_bwd_parity(c_ckpt, r_ckpt, plan_ckpt, device=device, steps=2)

    # Intra-block + cross-block + input/output embedding weight ties.
    tie_src = """
    h = embedding(x, 32, 16, name="tok_emb")
    for _ in range(3):
        a = rms_norm(h, name="n0")
        b = linear(a, 16, name="l0")
        c = rms_norm(b, name="n1")
        h = add(h, linear(c, 16, name="l1"))
    out = linear(h, 32, bias=False, name="lm_head", tie={"weight": "tok_emb.weight"})
    """
    plan_tie = resolve(tie_src, input_shape=("B", 8), output_shape=("B", 8, 32), input_dtype="int64")
    m_tie = build(plan_tie, device=device, initialization_seed=19)
    r_tie = copy.deepcopy(m_tie)
    for m in (m_tie, r_tie):
        for i in range(3):
            m[f"n1_{i}"].weight = m[f"n0_{i}"].weight  # intra-block tie
        m["l0_1"].weight = m["l0_0"].weight            # cross-block tie
        m.rebind_state()

    torch.compiler.reset()
    c_tie = _compile_model(m_tie, regional=regional, fullgraph=True, backend=backend)
    assert m_tie["lm_head"].weight is m_tie["tok_emb"].weight
    assert m_tie["l0_1"].weight is m_tie["l0_0"].weight
    _assert_fwd_bwd_parity(c_tie, r_tie, plan_tie, device=device, steps=3)
    if regional:
        assert c_tie.compile_stats.unique_regions == 1
        assert c_tie.compile_stats.total_blocks == 3


@pytest.mark.parametrize("device", DEVICES)
def test_batchnorm_in_place_running_stats_and_spectral_norm_regional_parity(device):
    """Meta-device template must never alias Instance 0's BatchNorm or spectral_norm buffers."""
    backend = "inductor" if device.startswith("cuda") else "eager"

    bn_plan = resolve(
        "for _ in range(3): x = relu(batch_norm(conv(x, 8, kernel_size=3, padding=1)))",
        input_shape=("B", 8, 6, 6),
        output_shape=("B", 8, 6, 6),
    )
    m_bn = build(bn_plan, device=device, initialization_seed=7).train()
    r_bn = copy.deepcopy(m_bn)
    torch.compiler.reset()
    c_bn = _compile_model(m_bn, regional=True, fullgraph=True, backend=backend)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        _assert_fwd_bwd_parity(c_bn, r_bn, bn_plan, device=device, steps=2)
        # Verify every BatchNorm layer incremented num_batches_tracked to 2 (never 6 on layer 0 / 0 on layers 1-2!).
        for nid in ("n1", "n4", "n7"):
            assert int(m_bn[nid].num_batches_tracked.item()) == 2
            torch.testing.assert_close(m_bn[nid].running_mean, r_bn[nid].running_mean, atol=5e-4, rtol=5e-4)
            torch.testing.assert_close(m_bn[nid].running_var, r_bn[nid].running_var, atol=5e-4, rtol=5e-4)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


# ---------------------------------------------------------------------------
# 6. Hooks preservation, graph-break fallback diagnostics, dynamic, zero-sync
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_hooks_preserved_pre_and_post_compile_and_root_hooks(device):
    backend = "inductor" if device.startswith("cuda") else "eager"
    src = """
    h = linear(x, 16, name="stem")
    for _ in range(3):
        h = add(h, gelu(linear(h, 16, name="fc")))
    out = linear(h, 8, name="head")
    """
    plan = resolve(src, input_shape=("B", 16), output_shape=("B", 8))
    m_cmp = build(plan, device=device, initialization_seed=22)
    m_ref = copy.deepcopy(m_cmp)

    torch.compiler.reset()
    compiled = _compile_model(m_cmp, regional=True, fullgraph=True, backend=backend, warn_on_fallback=False)
    x0 = torch.randn(2, 16, device=device)
    compiled(x0)  # Compile first before attaching hooks!

    fwd_c, fwd_r, bwd_c, bwd_r = [], [], [], []
    h1 = m_cmp["fc0"].register_forward_hook(lambda mod, inp, out: (fwd_c.append(out.detach().clone()), out * 1.3)[1])
    h2 = m_ref["fc0"].register_forward_hook(lambda mod, inp, out: (fwd_r.append(out.detach().clone()), out * 1.3)[1])
    h3 = m_cmp["fc0"].register_full_backward_hook(lambda mod, gi, go: bwd_c.append(go[0].detach().clone()))
    h4 = m_ref["fc0"].register_full_backward_hook(lambda mod, gi, go: bwd_r.append(go[0].detach().clone()))
    try:
        _assert_fwd_bwd_parity(compiled, m_ref, plan, device=device, steps=1)
        assert len(fwd_c) == 1 and len(bwd_c) == 1
        torch.testing.assert_close(fwd_c[0], fwd_r[0], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(bwd_c[0], bwd_r[0], atol=1e-4, rtol=1e-4)
        assert compiled.compile_stats.fallback_count >= 1
        assert any("hooks" in r for r in compiled.compile_stats.fallback_reasons)
    finally:
        for h in (h1, h2, h3, h4):
            h.remove()

    # Root hooks on source also execute faithfully.
    root_calls = []
    hr = m_cmp.register_forward_hook(lambda mod, inp, out: (root_calls.append(1), out * 0.5)[1])
    try:
        torch.testing.assert_close(compiled(x0), m_cmp(x0))
        assert len(root_calls) == 2
    finally:
        hr.remove()


def test_graph_break_safe_fallback_diagnostics_and_strict_mode():
    reg = Registry.builtins()

    @reg.operator("breaker", identity="test.compile_breaker", shape="x[B, D] -> out[B, D]", summary="Graph break.")
    class Breaker(nn.Module):
        def forward(self, x):
            torch._dynamo.graph_break()
            return x * 1.5 + 0.25

    model = network(
        "linear(12); breaker(); linear(6)",
        input_shape=("B", 12),
        output_shape=("B", 6),
        registry=reg,
        device="cpu",
        initialization_seed=3,
    )
    x = torch.randn(2, 12, requires_grad=True)

    torch.compiler.reset()
    with pytest.warns(RuntimeWarning, match="hndl.compile fallback"):
        compiled_fb = _compile_model(model, fullgraph=True, fallback=True, backend="eager")
        y = compiled_fb(x)
    torch.testing.assert_close(y, model(x), atol=1e-5, rtol=1e-5)
    assert compiled_fb.compile_stats.fallback_count >= 1
    assert compiled_fb.compile_stats.graph_breaks >= 1
    assert compiled_fb.compile_stats.effective_fullgraph is False
    assert compiled_fb.compile_stats.fallback_reasons

    torch.compiler.reset()
    compiled_strict = _compile_model(model, fullgraph=True, fallback=False, backend="eager")
    with pytest.raises(Exception):
        compiled_strict(x)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")
def test_cuda_dynamic_batch_zero_sync_and_higher_order_ad_fallback():
    # 1) dynamic=True across varying batch sizes without extra recompiles.
    src, _, kw = load("llama_tiny")
    plan = resolve(src, **kw)
    model = build(plan, device="cuda:0", initialization_seed=2)
    ref = copy.deepcopy(model)
    torch.compiler.reset()
    compiled = _compile_model(model, mode="default", regional=True, fullgraph=True, dynamic=True)
    for b in (2, 4, 6):
        _assert_fwd_bwd_parity(compiled, ref, plan, device="cuda:0", batch_size=b, steps=1)
    assert compiled.compile_stats.compile_count == compiled.compile_stats.compiled_segments

    # 2) Zero CUDA stream syncs during steady-state compiled fwd+bwd+AdamW.
    for regional in (False, True):
        for mode in ("default", "reduce-overhead"):
            torch.compiler.reset()
            m_sync = build(plan, device="cuda:0", initialization_seed=2)
            c_sync = _compile_model(m_sync, mode=mode, regional=regional, fullgraph=True)
            opt = torch.optim.AdamW(c_sync.parameters(), lr=1e-3)
            xi = _make_inputs(plan, device="cuda:0", batch_size=2, requires_grad=False)["x"]
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                c_sync(xi).square().mean().backward()
                opt.step()
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
            try:
                opt.zero_grad(set_to_none=True)
                c_sync(xi).square().mean().backward()
                opt.step()
            finally:
                torch.cuda.set_sync_debug_mode("default")

    # 3) Higher-order AD / vmap recipes (ebt_tiny, meanflow_tiny, titans_mag_tiny) isolate cleanly with exact parity.
    for recipe in ("ebt_tiny", "meanflow_tiny", "titans_mag_tiny"):
        rsrc, _, rkw = load(recipe)
        rplan = resolve(rsrc, **rkw)
        rm = build(rplan, device="cuda:0", initialization_seed=4)
        rref = copy.deepcopy(rm)
        torch.compiler.reset()
        rc = _compile_model(rm, mode="default", regional=True, fullgraph=True, warn_on_fallback=False)
        _assert_fwd_bwd_parity(rc, rref, rplan, device="cuda:0", steps=1)
        assert rc.compile_stats.fallback_count >= 1
        assert rc.compile_stats.fallback_reasons


@pytest.mark.parametrize("device", DEVICES)
def test_runtime_config_signature_and_post_compile_staleness(device):
    """Mutable runtime configs (ArkAttention routing, MesaScan cg_steps, LatentAttention absorption)
    must prevent false region merging AND invalidate compiled plans when mutated post-compile."""
    backend = "inductor" if device.startswith("cuda") else "eager"

    # 1) ArkAttention: distinct configure_routing modes must NOT merge, and post-compile change must refresh.
    ark_src = """
    h = x
    h = add(h, ark_attention(h, 4, head_dim=8, kv_heads=2, target_kv_ratio=0.5, name="a0"))
    h = add(h, ark_attention(h, 4, head_dim=8, kv_heads=2, target_kv_ratio=0.5, name="a1"))
    out = h
    """
    ark_plan = resolve(ark_src, input_shape=("B", 8, 32), output_shape=("B", 8, 32))
    m_ark = build(ark_plan, device=device, initialization_seed=11).eval()
    r_ark = copy.deepcopy(m_ark)
    m_ark["a0"].configure_routing("all_recurrent")
    m_ark["a1"].configure_routing("all_kv")
    r_ark["a0"].configure_routing("all_recurrent")
    r_ark["a1"].configure_routing("all_kv")
    assert len(detect_regions(m_ark)) == 0

    torch.compiler.reset()
    c_ark = _compile_model(m_ark, regional=True, fullgraph=True, backend=backend)
    assert c_ark.compile_stats.unique_regions == 0
    xa = torch.randn(2, 8, 32, device=device)
    with torch.no_grad():
        torch.testing.assert_close(c_ark(xa), r_ark(xa), atol=1e-4, rtol=1e-4)

    # Mutate routing AFTER compile (making a0 == a1, then flipping a1) — must refresh with exact parity!
    m_ark["a0"].configure_routing("all_kv")
    r_ark["a0"].configure_routing("all_kv")
    with torch.no_grad():
        torch.testing.assert_close(c_ark(xa), r_ark(xa), atol=1e-4, rtol=1e-4)
    assert c_ark.compile_stats.unique_regions == 1

    m_ark["a1"].configure_routing("all_recurrent")
    r_ark["a1"].configure_routing("all_recurrent")
    with torch.no_grad():
        torch.testing.assert_close(c_ark(xa), r_ark(xa), atol=1e-4, rtol=1e-4)
    assert c_ark.compile_stats.unique_regions == 0

    # 2) MesaScan: distinct cg_steps must NOT merge, and post-compile configure_cg_steps must refresh.
    mesa_src = """
    h = x
    for _ in range(2):
        q = linear(h, 16, bias=False)
        k = linear(h, 16, bias=False)
        v = linear(h, 16, bias=False)
        forget = sigmoid(linear(h, 2))
        beta = sigmoid(linear(h, 2))
        h = add(h, mesa_scan(q, k, v, forget, beta, 2, cg_steps=2, chunk_size=4, name="ms"))
    out = h
    """
    mesa_plan = resolve(mesa_src, input_shape=("B", 8, 16), output_shape=("B", 8, 16))
    m_ms = build(mesa_plan, device=device, initialization_seed=17)
    r_ms = copy.deepcopy(m_ms)
    m_ms["ms0"].configure_cg_steps(1)
    m_ms["ms1"].configure_cg_steps(6)
    r_ms["ms0"].configure_cg_steps(1)
    r_ms["ms1"].configure_cg_steps(6)
    ms_regs = detect_regions(m_ms)
    assert not any("ms0" in ids or "ms1" in ids for reg in ms_regs for ids in reg.node_ids_per_instance)

    torch.compiler.reset()
    c_ms = _compile_model(m_ms, regional=True, fullgraph=True, backend=backend)
    assert not any("ms0" in ids or "ms1" in ids for reg in c_ms.compile_stats.regions for ids in reg.node_ids_per_instance)
    _assert_fwd_bwd_parity(c_ms, r_ms, mesa_plan, device=device, steps=1)

    m_ms["ms0"].configure_cg_steps(6)
    r_ms["ms0"].configure_cg_steps(6)
    _assert_fwd_bwd_parity(c_ms, r_ms, mesa_plan, device=device, steps=1)
    assert c_ms.compile_stats.unique_regions == 1
    assert c_ms.compile_stats.regions[0].node_count == 9
    assert any("ms0" in ids for ids in c_ms.compile_stats.regions[0].node_ids_per_instance)
    assert any("ms1" in ids for ids in c_ms.compile_stats.regions[0].node_ids_per_instance)

    # 3) LatentAttention: absorb_weights() post-compile refreshes and keeps exact eval parity.
    mla_src = """
    h = x
    for _ in range(2):
        h = add(h, latent_attention(rms_norm(h), 4, kv_lora_rank=8, qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=8, causal=True, name="mla"))
    out = h
    """
    mla_plan = resolve(mla_src, input_shape=("B", 8, 32), output_shape=("B", 8, 32))
    m_mla = build(mla_plan, device=device, initialization_seed=19).eval()
    r_mla = copy.deepcopy(m_mla)
    torch.compiler.reset()
    c_mla = _compile_model(m_mla, regional=True, fullgraph=True, backend=backend)
    assert c_mla.compile_stats.unique_regions == 1
    xm = torch.randn(2, 8, 32, device=device)
    with torch.no_grad():
        torch.testing.assert_close(c_mla(xm), r_mla(xm), atol=1e-4, rtol=1e-4)
    m_mla["mla0"].absorb_weights()
    r_mla["mla0"].absorb_weights()
    with torch.no_grad():
        torch.testing.assert_close(c_mla(xm), r_mla(xm), atol=1e-4, rtol=1e-4)
    assert c_mla.compile_stats.unique_regions == 0


@pytest.mark.parametrize("device", DEVICES)
def test_packed_prepared_network_meta_template_retains_zero_live_tensors(device):
    """Compiling a packed PreparedNetwork must not leak live device tensors onto regional meta templates."""
    src, _, kw = load("llama_tiny")
    plan = resolve(src, **kw)
    model = build(plan, device=device, initialization_seed=23)
    ref = copy.deepcopy(model)
    prep = model.prepare(pack=True)
    x = _make_inputs(plan, device=device, batch_size=2, requires_grad=False)["x"]
    prep(x)  # Materialize _hndl_packed_layouts on Attention & SwiGLU modules.

    torch.compiler.reset()
    backend = "inductor" if device.startswith("cuda") else "eager"
    compiled = _compile_model(prep, regional=True, fullgraph=True, backend=backend)
    assert compiled.compile_stats.unique_regions == 1

    # Walk every object reachable from every regional meta template and assert ZERO live non-meta tensors.
    leaked: list[tuple[str, str, tuple[int, ...]]] = []
    seen: set[int] = set()

    def _walk(obj, path: str) -> None:
        oid = id(obj)
        if oid in seen:
            return
        seen.add(oid)
        if isinstance(obj, torch.Tensor):
            if obj.device.type != "meta":
                leaked.append((path, str(obj.device), tuple(obj.shape)))
            return
        if isinstance(obj, nn.Module):
            for k, v in obj.__dict__.items():
                if k in {"_modules", "_parameters", "_buffers"}:
                    for ck, cv in v.items():
                        _walk(cv, f"{path}.{k}[{ck!r}]")
                else:
                    _walk(v, f"{path}.{k}")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _walk(v, f"{path}[{k!r}]")
        elif isinstance(obj, (list, tuple, set, frozenset)):
            for i, v in enumerate(obj):
                _walk(v, f"{path}[{i}]")
        elif hasattr(obj, "__dict__") and not isinstance(obj, type):
            for k, v in obj.__dict__.items():
                _walk(v, f"{path}.{k}")

    # Only inspect cloned meta templates (identified by having meta parameters).
    meta_templates = [
        sub for sub in compiled._compiled_executor._trainable_submodules
        if any(p.device.type == "meta" for p in sub.parameters())
    ]
    assert len(meta_templates) == 1
    _walk(meta_templates[0], "template_0")
    assert leaked == [], f"Meta template retained live device tensors: {leaked}"

    _assert_fwd_bwd_parity(compiled, ref, plan, device=device, steps=2)


@pytest.mark.parametrize("device", DEVICES)
def test_flat_fullgraph_loop_steps_override_zero_graph_breaks(device):
    """Runtime loop_steps overrides with regional=False, fullgraph=True must compile with 0 graph breaks."""
    src, _, kw = load("looped_transformer_tiny")
    plan = resolve(src, **kw)
    model = build(plan, device=device, initialization_seed=29)
    ref = copy.deepcopy(model)

    torch.compiler.reset()
    backend = "inductor" if device.startswith("cuda") else "eager"
    compiled = _compile_model(model, regional=False, fullgraph=True, fallback=False, backend=backend)

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for lsteps in (2, 5, None):
            _assert_fwd_bwd_parity(compiled, ref, plan, device=device, loop_steps=lsteps, steps=1)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    assert compiled.compile_stats.graph_breaks == 0
    assert compiled.compile_stats.fallback_count == 0
    assert compiled.compile_stats.effective_fullgraph is True


# ---------------------------------------------------------------------------
# 7. Broad recipe-catalog compile compatibility across all bundled networks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("recipe", names())
def test_recipe_catalog_direct_fx_and_regional_compile_compat(recipe):
    """Every bundled network recipe lowers to FX and compiles with exact fwd+bwd parity."""
    src, _, kw = load(recipe)
    plan = resolve(src, **kw)
    model = build(plan, device="cpu", initialization_seed=7)
    has_stoch = any(
        type(m).__name__ in ("Dropout", "DropPath") and getattr(m, "p", 0) > 0
        for m in model.modules()
    )
    if has_stoch:
        model.eval()
    ref = copy.deepcopy(model)

    # Verify direct FX lowering works on every single recipe.
    fx_gm = lower_to_fx(model)
    assert isinstance(fx_gm, fx.GraphModule)

    # Verify regional compiled execution + backward parity using eager backend (fast catalog sweep).
    torch.compiler.reset()
    compiled = _compile_model(model, regional=True, fullgraph=True, backend="eager", warn_on_fallback=False)
    _assert_fwd_bwd_parity(compiled, ref, plan, device="cpu", batch_size=2, steps=1)
    assert compiled.compile_stats.cold_compile_time_s is not None
    assert compiled.compile_stats.mode in COMPILE_MODES
