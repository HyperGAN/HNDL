"""Unified integration tests for the standardized ``model.prepare(...)`` & ``hndl.kernels`` API."""

from __future__ import annotations

import copy
import json
import pathlib
import subprocess
import sys

import pytest
import torch
from torch import nn

from hndl import HNDLError, deployment, prepare_for_export, resolve
from hndl.compile import CompileStats, RegionInfo, detect_regions, lower_to_fx
from hndl.kernels import (
    ProviderTier,
    available_providers,
    configure_kernels,
    get_provider,
    kernel_diagnostics,
)
from hndl.optimize import OptimizationReport, analyze_plan
from hndl.operators.delta_scan import DeltaScan
from hndl.operators.gated_delta_attention import GatedDeltaAttention
from hndl.operators.mamba2 import Mamba2
from hndl.operators.mamba3 import Mamba3
from hndl.operators.moe import MixtureOfExperts
from hndl.prepared import PreparedNetwork
from hndl.torch import GraphModule, Network, build, network

NETWORKS_DIR = pathlib.Path(__file__).resolve().parent.parent / "examples" / "networks"
CUDA_AVAILABLE = torch.cuda.is_available()
NEED_CUDA = pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required")

STACKED_RECIPES = (
    "llama_tiny",
    "dit_tiny",
    "mamba3_tiny",
    "qwen3_next_tiny",
    "deepseek_moe_tiny",
)


def _contract_value(value):
    if isinstance(value, dict):
        return {k: tuple(v) for k, v in value.items()}
    return tuple(value)


def _load_recipe(name: str, *, dtype: str | None = None, device: str = "cpu", seed: int = 42):
    path = NETWORKS_DIR / f"{name}.hndl"
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    kwargs = {k: meta[k] for k in ("input_dtype", "dtype") if k in meta}
    if dtype is not None:
        kwargs["dtype"] = dtype
    plan = resolve(
        path.read_text(encoding="utf-8"),
        input_shape=_contract_value(meta["input_shape"]),
        output_shape=_contract_value(meta["output_shape"]),
        **kwargs,
    )
    model = build(plan, device=device, initialization_seed=seed)
    return plan, model


def _make_inputs(plan, *, batch: int = 2, device: str = "cpu", seed: int = 101):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out = {}
    for name, spec in plan.inputs.items():
        shape = tuple(batch if s == "B" else int(s) for s in spec["shape"])
        dt_name = spec["dtype"]
        if dt_name in ("int64", "int32"):
            t = torch.randint(0, 16, shape, generator=gen, dtype=getattr(torch, dt_name)).to(device)
            out[name] = t
        else:
            dt = getattr(torch, dt_name)
            t = torch.randn(shape, generator=gen, dtype=torch.float32).to(device=device, dtype=dt)
            out[name] = t.detach().requires_grad_(True)
    return out


def _clone_inputs(inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        k: (v.detach().clone().requires_grad_(True) if v.is_floating_point() else v.detach().clone())
        for k, v in inputs.items()
    }


def _primary_tensor(out):
    return next(iter(out.values())) if isinstance(out, dict) else out


# ---------------------------------------------------------------------------
# 1. Strict Public API Standardization & Unshadowed nn.Module.compile
# ---------------------------------------------------------------------------


def test_standardized_public_api_and_unshadowed_nn_module_compile():
    # Cold import hndl must import neither torch nor triton and expose no competing optimize/compile.
    code = (
        "import sys, hndl\n"
        "assert 'torch' not in sys.modules, 'import hndl imported torch'\n"
        "assert 'triton' not in sys.modules, 'import hndl imported triton'\n"
        "assert 'optimize' not in hndl.__all__\n"
        "assert 'compile' not in hndl.__all__\n"
        "assert not hasattr(hndl, 'optimize')\n"
        "assert not hasattr(hndl, 'compile')\n"
        "assert 'kernels' in hndl.__all__\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    # GraphModule.compile must NOT shadow nn.Module.compile; GraphModule.optimize must NOT exist.
    assert GraphModule.compile is nn.Module.compile
    assert Network.compile is nn.Module.compile
    assert not hasattr(GraphModule, "optimize")
    assert not hasattr(Network, "optimize")

    # Actually invoke native PyTorch nn.Module.compile on a built Network!
    model = network("linear(16); silu(); linear(8)", input_shape=("B", 8), output_shape=("B", 8), device="cpu")
    ref = copy.deepcopy(model)
    model.compile(backend="eager")
    assert model._compiled_call_impl is not None
    x = torch.randn(3, 8, requires_grad=True)
    xr = x.detach().clone().requires_grad_(True)
    y = model(x)
    yr = ref(xr)
    torch.testing.assert_close(y, yr)
    y.square().mean().backward()
    yr.square().mean().backward()
    torch.testing.assert_close(x.grad, xr.grad)

    # Low-level inspection helpers remain importable from hndl.optimize / hndl.compile.
    assert callable(analyze_plan) and OptimizationReport is not None
    assert callable(lower_to_fx) and callable(detect_regions)
    assert CompileStats is not None and RegionInfo is not None

    # No leftover duplicate scan backend APIs anywhere.
    import hndl.kernels as hk

    for removed in ("configure_scan_backend", "get_scan_backend", "prepare_fused_scans"):
        assert not hasattr(hk, removed)
    for cls in (Mamba2, Mamba3, DeltaScan, GatedDeltaAttention):
        assert not hasattr(cls, "configure_scan_backend")

    # Built-in Triton providers registered at ProviderTier.BUILTIN_TRITON.
    reg_all = available_providers(include_unavailable=True)
    assert "triton_scans" in reg_all and "triton_moe" in reg_all
    p_scans = get_provider("triton_scans")
    p_moe = get_provider("triton_moe")
    assert p_scans is not None and p_scans.tier == int(ProviderTier.BUILTIN_TRITON)
    assert p_moe is not None and p_moe.tier == int(ProviderTier.BUILTIN_TRITON)
    assert {"mamba2", "mamba3", "delta_scan", "gated_delta_attention"}.issubset(p_scans.supported_ops)
    assert "moe" in p_moe.supported_ops


def test_prepare_argument_validation_and_incompatibilities():
    model = network("linear(16); silu(); linear(8)", input_shape=("B", 8), output_shape=("B", 8), device="cpu")

    with pytest.raises(ValueError, match="backend must be"):
        model.prepare(backend="unknown")
    with pytest.raises(ValueError, match="verify must be"):
        model.prepare(verify="bogus")
    with pytest.raises(ValueError, match="Unknown kernel backend"):
        model.prepare(kernels="nonexistent_provider")
    with pytest.raises(ValueError, match="compile_mode must be"):
        model.prepare(backend="compile", compile_mode="bogus")

    # Compile-only arguments rejected cleanly when backend != "compile".
    with pytest.raises(ValueError, match="require backend='compile'"):
        model.prepare(backend="generated", compile_mode="reduce-overhead")
    with pytest.raises(ValueError, match="require backend='compile'"):
        model.prepare(backend="generated", regional=False)
    with pytest.raises(ValueError, match="require backend='compile'"):
        model.prepare(backend="generated", fullgraph=False)
    with pytest.raises(ValueError, match="require backend='compile'"):
        model.prepare(backend="generated", dynamic=True)
    with pytest.raises(ValueError, match="require backend='compile'"):
        model.prepare(backend="generated", compile_backend="eager")
    with pytest.raises(ValueError, match="require backend='compile'"):
        model.prepare(backend="generated", compile_options={})
    with pytest.raises(ValueError, match="require backend='compile'"):
        model.prepare(backend="generated", fallback=False)
    with pytest.raises(ValueError, match="require backend='compile'"):
        model.prepare(backend="generated", warn_on_fallback=False)

    # CUDA graph execution in training mode raises clear HNDLError.
    x = torch.randn(2, 8)
    with pytest.raises(HNDLError, match="eval"):
        model.prepare((x,), backend="cuda_graph")


# ---------------------------------------------------------------------------
# 2. Single model.prepare(...) Matrix Across Backends & Options
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"backend": "generated", "optimize": False, "kernels": "reference", "verify": "strict"},
        {"backend": "generated", "optimize": True, "kernels": "auto", "verify": "epoch"},
        {"backend": "generated", "optimize": True, "pack": True, "verify": "epoch"},
        {"backend": "compile", "optimize": False, "compile_backend": "eager", "regional": True},
        {"backend": "compile", "optimize": True, "compile_backend": "eager", "regional": True, "verify": "epoch"},
        {"backend": "compile", "optimize": True, "compile_backend": "eager", "regional": False},
        {"backend": "compile", "optimize": True, "pack": True, "compile_backend": "eager", "regional": True},
    ],
)
def test_prepare_all_option_combinations_cpu(kwargs):
    plan, ref = _load_recipe("llama_tiny", device="cpu", seed=19)
    configure_kernels(ref, "reference")
    model = copy.deepcopy(ref)
    fast = model.prepare(**kwargs)
    assert isinstance(fast, PreparedNetwork)
    assert list(fast.state_dict().keys()) == list(ref.state_dict().keys())

    if kwargs.get("optimize"):
        assert isinstance(fast.optimization_report, OptimizationReport)
        assert fast.optimization_report.nodes_eliminated > 0
    else:
        assert fast.optimization_report is None

    if kwargs["backend"] == "compile":
        assert isinstance(fast.compile_stats, CompileStats)
        assert fast.fx_graph is not None
        if kwargs.get("regional", True):
            assert fast.compile_stats.unique_regions >= 1
    else:
        assert fast.compile_stats is None
        assert fast.fx_graph is None

    inputs = _make_inputs(plan, batch=2, device="cpu", seed=20)
    in_ref = _clone_inputs(inputs)
    in_fast = _clone_inputs(inputs)

    y_ref = _primary_tensor(ref(**in_ref))
    y_fast = _primary_tensor(fast(**in_fast))
    torch.testing.assert_close(y_fast, y_ref, atol=2e-4, rtol=2e-4)

    y_ref.square().mean().backward()
    y_fast.square().mean().backward()
    for (n1, p1), (n2, p2) in zip(ref.named_parameters(), model.named_parameters(), strict=True):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        torch.testing.assert_close(p2.grad, p1.grad, atol=5e-4, rtol=5e-4, msg=n1)

    # Copy / deepcopy preserve standardized prepare options cleanly.
    cloned = copy.deepcopy(fast)
    assert isinstance(cloned, PreparedNetwork)
    assert cloned.backend == fast.backend
    assert cloned.verify == fast.verify
    assert (cloned.optimization_report is not None) == (fast.optimization_report is not None)
    assert (cloned.compile_stats is not None) == (fast.compile_stats is not None)


@NEED_CUDA
def test_prepare_cuda_graph_with_optimize_and_kernels():
    plan, ref = _load_recipe("llama_tiny", device="cuda:0", seed=31)
    ref.eval()
    configure_kernels(ref, "reference")
    model = copy.deepcopy(ref).eval()
    inputs = _make_inputs(plan, batch=2, device="cuda:0", seed=32)
    with torch.no_grad():
        fast = model.prepare(inputs, backend="cuda_graph", optimize=True, kernels="auto", verify="epoch")
        assert isinstance(fast, PreparedNetwork)
        assert fast.optimization_report is not None
        assert fast.cache_info["graphs"] == 1
        y_ref = _primary_tensor(ref(**inputs))
        y_fast = _primary_tensor(fast(**inputs))
        torch.testing.assert_close(y_fast, y_ref, atol=5e-4, rtol=5e-4)


# ---------------------------------------------------------------------------
# 3. Full Stacked RTX A6000 Parity, AdamW, Zero-Sync, Export & Deployment
# ---------------------------------------------------------------------------


@NEED_CUDA
@pytest.mark.parametrize("recipe", STACKED_RECIPES)
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_unified_stacked_prepare_fwd_bwd_adamw_zero_sync_and_export(recipe: str, dtype: str):
    torch._dynamo.reset()
    try:
        plan, ref = _load_recipe(recipe, dtype=dtype, device="cuda:0", seed=55)
        configure_kernels(ref, "reference")

        model = copy.deepcopy(ref)
        digest_before = deployment._implementation(model)

        fast = model.prepare(
            optimize=True,
            backend="compile",
            compile_mode="reduce-overhead",
            kernels="auto",
            verify="epoch",
        )
        assert isinstance(fast, PreparedNetwork)
        assert fast.optimization_report is not None
        assert fast.compile_stats is not None
        assert fast.fx_graph is not None
        assert fast.compile_stats.fallback_count == 0
        assert list(fast.state_dict().keys()) == list(ref.state_dict().keys())

        # Tolerances for fp32 vs bf16 untrained random-weight parity.
        if dtype == "float32":
            out_atol, out_rtol, grad_atol, grad_rtol = 2e-3, 2e-3, 5e-3, 5e-3
        else:
            out_atol, out_rtol, grad_atol, grad_rtol = 8e-2, 8e-2, 1.5e-1, 1.5e-1

        # eps=1e-4 prevents AdamW from amplifying 1e-10 rounding sign-flips on zero-initialized AdaLNZero weights.
        opt_ref = torch.optim.AdamW(ref.parameters(), lr=1e-3, eps=1e-4)
        opt_fast = torch.optim.AdamW(fast.parameters(), lr=1e-3, eps=1e-4)

        # Multi-step AdamW parity (forward + ALL parameter & floating input gradients).
        for step in range(2):
            inputs = _make_inputs(plan, batch=2, device="cuda:0", seed=200 + step)
            in_ref = _clone_inputs(inputs)
            in_fast = _clone_inputs(inputs)

            opt_ref.zero_grad(set_to_none=True)
            opt_fast.zero_grad(set_to_none=True)

            y_ref = _primary_tensor(ref(**in_ref))
            y_fast = _primary_tensor(fast(**in_fast))
            assert y_fast.isfinite().all()
            torch.testing.assert_close(
                y_fast.float(), y_ref.float(), atol=out_atol, rtol=out_rtol, msg=f"{recipe}/{dtype} step {step} out"
            )

            y_ref.float().square().mean().backward()
            y_fast.float().square().mean().backward()

            for k in inputs:
                if inputs[k].is_floating_point():
                    torch.testing.assert_close(
                        in_fast[k].grad.float(),
                        in_ref[k].grad.float(),
                        atol=grad_atol,
                        rtol=grad_rtol,
                        msg=f"{recipe}/{dtype} step {step} input grad {k}",
                    )
            for (n1, p1), (n2, p2) in zip(ref.named_parameters(), model.named_parameters(), strict=True):
                assert n1 == n2
                assert (p1.grad is None) == (p2.grad is None), f"{recipe}/{dtype} None grad mismatch on {n1}"
                if p1.grad is not None:
                    torch.testing.assert_close(
                        p2.grad.float(),
                        p1.grad.float(),
                        atol=grad_atol,
                        rtol=grad_rtol,
                        msg=f"{recipe}/{dtype} step {step} param grad {n1}",
                    )

            opt_ref.step()
            opt_fast.step()

        # state_dict roundtrip parity after multi-step AdamW updates.
        sd = fast.state_dict()
        fresh = build(plan, device="cuda:0", initialization_seed=999)
        fresh.load_state_dict(sd, strict=True)
        for (n1, p1), (n2, p2) in zip(ref.named_parameters(), fresh.named_parameters(), strict=True):
            assert n1 == n2
            torch.testing.assert_close(p2.float(), p1.float(), atol=grad_atol, rtol=grad_rtol, msg=f"sd {n1}")

        # Strict zero-CUDA-host-sync verification on warmed stacked forward + backward.
        sync_inputs = _make_inputs(plan, batch=2, device="cuda:0", seed=300)
        fast.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            out_sync = _primary_tensor(fast(**sync_inputs))
            out_sync.float().square().mean().backward()
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()

        # deployment._implementation(model) must stay strictly invariant across prepare + CUDA runs.
        assert deployment._implementation(model) == digest_before

        # prepare_for_export produces pure ATen ops (zero hndl:: / hndl_triton:: custom ops).
        if dtype == "float32":
            exp_inputs = tuple(
                v.detach() for v in _make_inputs(plan, batch=2, device="cuda:0", seed=400).values()
            )
            exported = prepare_for_export(model, exp_inputs)
            ep = torch.export.export(exported, exp_inputs)
            graph_text = str(ep.graph)
            assert "hndl_triton" not in graph_text, f"{recipe} leaked hndl_triton into torch.export"
            assert "hndl::" not in graph_text, f"{recipe} leaked hndl:: custom op into torch.export"
    finally:
        torch._dynamo.reset()


@NEED_CUDA
def test_unified_prepare_kernels_triton_and_diagnostics_on_scans_and_moe():
    # Mamba-3 + MoE model controlled solely via model.prepare(kernels=...)
    src = """
    h = mamba3(x, d_state=16, expand=2, heads=4, mimo_rank=2, rotary_state=True, chunk_size=16, name="m3")
    out = moe(h, 4, 64, top_k=2, expert_kind="swiglu", bias=False, name="moe")
    """
    plan = resolve(src, input_shape=("B", 32, 32), output_shape=("B", 32, 32))
    model = build(plan, device="cuda:0", initialization_seed=71)
    x = torch.randn(2, 32, 32, device="cuda:0", requires_grad=True)

    p_ref = model.prepare(kernels="reference")
    y_ref = p_ref(x)
    assert model["m3"]._hndl_kernel_provider == "reference"
    assert model["moe"]._hndl_kernel_provider == "reference"

    p_tri = model.prepare(kernels="triton")
    y_tri = p_tri(x)
    assert model["m3"]._hndl_kernel_provider == "triton_scans"
    assert model["moe"]._hndl_kernel_provider == "triton_moe"
    torch.testing.assert_close(y_tri, y_ref, atol=5e-4, rtol=5e-4)

    diag = kernel_diagnostics(model)
    assert diag["nodes.n_m3"]["provider"] == "triton_scans"
    assert diag["nodes.n_moe"]["provider"] == "triton_moe"


@NEED_CUDA
def test_unified_stacked_prepare_higher_order_ad_fallback_safety():
    torch._dynamo.reset()
    try:
        src = """
        def energy(z):
            h = moe(z, 4, 32, top_k=2, expert_kind="swiglu", bias=True)
            return mean(mul(h, h), dim=2, keepdim=True)

        h = linear(x, 16, name="stem")
        e, g = input_grad(energy, h, name="ig")
        out = add(h, g)
        """
        plan = resolve(src, input_shape=("B", 8, 16), output_shape=("B", 8, 16))
        ref = build(plan, device="cuda:0", initialization_seed=11)
        configure_kernels(ref, "reference")
        for m in ref.modules():
            if isinstance(m, MixtureOfExperts):
                m.configure_dispatch("dense")

        model = copy.deepcopy(ref)
        fast = model.prepare(
            optimize=True,
            backend="compile",
            kernels="auto",
            warn_on_fallback=False,
        )
        assert fast.compile_stats is not None
        assert fast.compile_stats.fallback_count >= 1

        x1 = torch.randn(2, 8, 16, device="cuda:0", requires_grad=True)
        x2 = x1.detach().clone().requires_grad_(True)
        y1 = fast(x1)
        y2 = ref(x2)
        torch.testing.assert_close(y1, y2, atol=5e-4, rtol=5e-4)
        y1.square().mean().backward()
        y2.square().mean().backward()
        torch.testing.assert_close(x1.grad, x2.grad, atol=1e-3, rtol=1e-3)
    finally:
        torch._dynamo.reset()
