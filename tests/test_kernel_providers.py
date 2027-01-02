"""Comprehensive tests for HNDL's unified pluggable kernel provider registry.

Verifies:
1. Public API, ``KernelProvider`` protocol, registration/unregistration, and Torch-free ``import hndl``.
2. Priority & precedence chain: ``explicit -> external SOTA -> built-in triton -> reference``.
3. Every optional SOTA adapter (``fla``, ``liger``, ``quack``, ``helion``, ``flash_attn``,
   ``flashinfer``) without requiring third-party packages to be installed:
   - graceful dormancy when absent
   - strict capability checks (device, SM capability, dtype, head_dim, hooks, fwAD,
     ``create_graph``/``grad_block``, ``jvp_block``, ``functorch``, ``torch.compile``)
   - exact tensor layout translation and forward + backward gradient parity via fake packages
   - actual Helion tile-kernel execution (forward + backward) via a tile-executing mock
4. Real PyTorch / CUDA integration: zero-sync execution, ``torch.compile(fullgraph=True)``,
   ``prepare_for_export`` / ``deployment`` metadata hygiene, and full diagnostics reporting.
"""

from __future__ import annotations

import math
import subprocess
import sys
import types

import pytest
import torch
from torch.nn import functional as F

from hndl import resolve
from hndl.export import prepare_for_export
from hndl.kernels import (
    BaseKernelProvider,
    KernelContext,
    KernelFallbackError,
    KernelProvider,
    ProviderTier,
    available_providers,
    build_kernel_context,
    clear_kernel_diagnostics,
    configure_kernels,
    get_provider,
    higher_order_grad_context,
    kernel_diagnostics,
    list_providers,
    register_provider,
    reset_helion_kernel_cache,
    reset_probe_cache,
    resolve_kernel,
    temporary_provider,
    unregister_provider,
)
from hndl.operators.attention import Attention
from hndl.operators.delta_scan import DeltaScan
from hndl.operators.gated_delta_attention import GatedDeltaAttention
from hndl.operators.layer_norm import LayerNorm
from hndl.operators.linear_attention import LinearAttention
from hndl.operators.mamba2 import Mamba2
from hndl.operators.rms_norm import RMSNorm
from hndl.operators.rope import RoPE, _rotate_half
from hndl.operators.sdpa import SDPA
from hndl.operators.softmax import Softmax
from hndl.operators.swiglu import SwiGLU
from hndl.torch import InferenceCache, build


# ---------------------------------------------------------------------------
# Reference math helpers used inside realistic mock SOTA packages
# ---------------------------------------------------------------------------

def _ref_delta_rule_bthd(q, k, v, beta, g=None):
    """Exact sequential delta / gated-delta rule on [B, T, H, D] layout (scale=1.0)."""
    bsz, seq_len, heads, dk = q.shape
    dv = v.shape[-1]
    calc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    qf, kf, vf = q.to(calc_dtype), k.to(calc_dtype), v.to(calc_dtype)
    bf = beta.to(calc_dtype)
    gf = None if g is None else g.to(calc_dtype)
    state = torch.zeros((bsz, heads, dk, dv), device=q.device, dtype=calc_dtype)
    outs = []
    for t in range(seq_len):
        if gf is not None:
            decay = torch.exp(gf[:, t])
            if decay.ndim == 2:
                state = decay[:, :, None, None] * state
            else:
                state = decay[:, :, :, None] * state
        kt = kf[:, t]
        vt = vf[:, t]
        qt = qf[:, t]
        bt = bf[:, t]
        v_pred = torch.matmul(kt.unsqueeze(-2), state).squeeze(-2)
        err = vt - v_pred
        state = state + (bt.unsqueeze(-1) * kt).unsqueeze(-1) * err.unsqueeze(-2)
        outs.append(torch.matmul(qt.unsqueeze(-2), state).squeeze(-2))
    return torch.stack(outs, dim=1).to(q.dtype)


def _ref_gla_bthd(q, k, v, g):
    """Exact sequential simple_gla / gla recurrence on [B, T, H, D] layout (scale=1.0)."""
    bsz, seq_len, heads, dk = q.shape
    dv = v.shape[-1]
    calc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    qf, kf, vf = q.to(calc_dtype), k.to(calc_dtype), v.to(calc_dtype)
    gf = g.to(calc_dtype)
    state = torch.zeros((bsz, heads, dk, dv), device=q.device, dtype=calc_dtype)
    outs = []
    for t in range(seq_len):
        decay = torch.exp(gf[:, t])
        if decay.ndim == 2:
            state = decay[:, :, None, None] * state
        else:
            state = decay[:, :, :, None] * state
        state = state + kf[:, t].unsqueeze(-1) * vf[:, t].unsqueeze(-2)
        outs.append(torch.matmul(qf[:, t].unsqueeze(-2), state).squeeze(-2))
    return torch.stack(outs, dim=1).to(q.dtype)


def _ref_attention_bthd(q, k, v, *, causal=False, window_size=(-1, -1), softcap=0.0, softmax_scale=None):
    """Exact attention on [B, T, H, D] layout with GQA, bottom-right causal, window, softcap."""
    q_h = q.transpose(1, 2)  # [B, H_q, T_q, D]
    k_h = k.transpose(1, 2)  # [B, H_kv, T_kv, D]
    v_h = v.transpose(1, 2)
    b, h_q, t_q, d = q_h.shape
    h_kv = k_h.shape[1]
    t_kv = k_h.shape[2]
    scale = (1.0 / math.sqrt(d)) if softmax_scale is None else float(softmax_scale)
    if h_q != h_kv:
        repeats = h_q // h_kv
        k_h = k_h.repeat_interleave(repeats, dim=1)
        v_h = v_h.repeat_interleave(repeats, dim=1)
    scores = torch.matmul(q_h.float(), k_h.float().transpose(-2, -1)) * scale
    if softcap and softcap > 0.0:
        scores = softcap * torch.tanh(scores / softcap)
    offset = t_kv - t_q
    q_pos = torch.arange(t_q, device=q.device)[:, None] + offset
    k_pos = torch.arange(t_kv, device=q.device)[None, :]
    allowed = torch.ones((t_q, t_kv), device=q.device, dtype=torch.bool)
    if causal:
        allowed = allowed & (k_pos <= q_pos)
    left, right = window_size
    if left >= 0:
        allowed = allowed & (k_pos >= q_pos - left)
    if right >= 0:
        allowed = allowed & (k_pos <= q_pos + right)
    if not allowed.all():
        scores = scores.masked_fill(~allowed[None, None, :, :], float("-inf"))
    weights = torch.softmax(scores, dim=-1).to(v_h.dtype)
    out_h = torch.matmul(weights, v_h)
    return out_h.transpose(1, 2)


def _install_fake_package(monkeypatch, mapping: dict[str, types.ModuleType]):
    reset_probe_cache()
    for name, mod in mapping.items():
        monkeypatch.setitem(sys.modules, name, mod)


def _patch_cuda_capability(monkeypatch, provider, sm=(9, 0)):
    """Simulate a CUDA device with capability ``sm`` for CPU contract tests."""
    orig_supports = provider.supports
    orig_get_kernel = provider.get_kernel

    def _with_sm(ctx: KernelContext) -> KernelContext:
        return KernelContext(
            op_name=ctx.op_name,
            tensors=ctx.tensors,
            kwargs=ctx.kwargs,
            owner=ctx.owner,
            device=torch.device("cuda:0"),
            dtype=ctx.dtype,
            sm_capability=sm,
            grad_enabled=ctx.grad_enabled,
            requires_grad=ctx.requires_grad,
            is_compiling=ctx.is_compiling,
            has_hooks=ctx.has_hooks,
            forward_ad_active=ctx.forward_ad_active,
            higher_order_grad=ctx.higher_order_grad,
            functorch_active=ctx.functorch_active,
        )

    monkeypatch.setattr(provider, "supports", lambda op_name, ctx: orig_supports(op_name, _with_sm(ctx)))
    monkeypatch.setattr(provider, "get_kernel", lambda op_name, ctx: orig_get_kernel(op_name, _with_sm(ctx)))


def _make_fake_helion():
    """Tile-executing mock of Meta ``helion`` + ``helion.language``."""
    helion_mod = types.ModuleType("helion")
    hl_mod = types.ModuleType("helion.language")

    def kernel(*_args, **_kwargs):
        def _decorator(fn):
            return fn
        return _decorator

    def tile(sizes, block_size=4):
        if isinstance(sizes, int):
            for start in range(0, sizes, block_size):
                yield slice(start, min(start + block_size, sizes))
        else:
            m, n = sizes
            for sm in range(0, m, block_size):
                for sn in range(0, n, block_size):
                    yield (slice(sm, min(sm + block_size, m)), slice(sn, min(sn + block_size, n)))

    helion_mod.kernel = kernel
    hl_mod.tile = tile
    helion_mod.language = hl_mod
    return {"helion": helion_mod, "helion.language": hl_mod}


# ---------------------------------------------------------------------------
# 1. Public API, Protocol & Registration Tests
# ---------------------------------------------------------------------------

def test_hndl_import_remains_torch_free():
    code = (
        "import sys, hndl; "
        "assert 'torch' not in sys.modules, 'import hndl imported torch'; "
        "assert hasattr(hndl, 'kernels'); "
        "assert 'hndl.kernels' in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert proc.returncode == 0


def test_builtin_providers_registered_and_dormant_when_absent(monkeypatch):
    for pkg in (
        "fla",
        "liger_kernel",
        "quack",
        "helion",
        "flash_attn",
        "flash_attn_interface",
        "flashinfer",
        "triton",
    ):
        monkeypatch.setitem(sys.modules, pkg, None)
    reset_probe_cache()

    registered = available_providers(include_unavailable=True)
    for expected in (
        "fla",
        "liger",
        "quack",
        "helion",
        "flash_attn",
        "flashinfer",
        "triton_scans",
        "triton_moe",
    ):
        assert expected in registered
        prov = get_provider(expected)
        assert isinstance(prov, KernelProvider)
        assert not prov.is_available()

    assert available_providers() == ()
    rows = {row["name"]: row for row in list_providers()}
    assert rows["fla"]["available"] is False
    assert "not installed" in rows["fla"]["unavailable_reason"]
    assert rows["triton_scans"]["tier"] == int(ProviderTier.BUILTIN_TRITON)
    assert rows["triton_moe"]["tier"] == int(ProviderTier.BUILTIN_TRITON)
    assert rows["triton_scans"]["supports_compile"] is True
    assert rows["triton_moe"]["supports_compile"] is True


def test_register_provider_validation_and_temporary_provider():
    class NotAProvider:
        pass

    with pytest.raises(TypeError):
        register_provider(NotAProvider())  # type: ignore[arg-type]

    class BadNameProvider(BaseKernelProvider):
        name = "auto"
        supported_ops = frozenset({"rms_norm"})

    with pytest.raises(ValueError):
        register_provider(BadNameProvider())

    class CustomMockProvider(BaseKernelProvider):
        name = "test_custom_norm"
        tier = int(ProviderTier.BUILTIN_TRITON)
        priority = 110
        supported_ops = frozenset({"rms_norm"})

        def is_available(self) -> bool:
            return True

        def supports(self, op_name: str, ctx: KernelContext):
            return self.check_common(op_name, ctx, require_cuda=False)

        def get_kernel(self, op_name: str, ctx: KernelContext):
            return lambda x, weight, *, eps=1e-6, zero_centered=False, **_: F.rms_norm(
                x, (x.shape[-1],), (1.0 + weight) if (weight is not None and zero_centered) else weight, eps
            )

    p = CustomMockProvider()
    with temporary_provider(p):
        assert "test_custom_norm" in available_providers(op_name="rms_norm")
        with pytest.raises(ValueError):
            register_provider(p, replace=False)
        register_provider(p, replace=True)
    assert get_provider("test_custom_norm") is None
    assert unregister_provider("nonexistent_provider_xyz") is None


def test_configure_kernels_validation():
    mod = RMSNorm(eps=1e-6, affine=True, D=16)
    with pytest.raises(ValueError):
        configure_kernels(mod, backend="does_not_exist")
    with pytest.raises(ValueError):
        configure_kernels(mod, backend={"rms_norm": "auto"}, ops=["rms_norm"])
    with pytest.raises(ValueError):
        configure_kernels(mod, backend={"rms_norm": "does_not_exist"})

    # Direct resolve_kernel contract: reference, unknown, explicit unavailable (strict vs non-strict)
    res_ref = resolve_kernel("rms_norm", backend="reference")
    assert res_ref.is_reference and res_ref.provider_name == "reference" and res_ref.fallback_reason is None
    with pytest.raises(ValueError):
        resolve_kernel("rms_norm", backend="does_not_exist")
    res_unavail = resolve_kernel("rms_norm", backend="fla", strict=False)
    assert res_unavail.is_reference and "does not support" in (res_unavail.fallback_reason or "")
    with pytest.raises(RuntimeError, match="does not support"):
        resolve_kernel("rms_norm", backend="fla", strict=True)


# ---------------------------------------------------------------------------
# 2. Precedence Chain: explicit -> external SOTA -> built-in triton -> reference
# ---------------------------------------------------------------------------

def test_priority_precedence_chain_and_fallback_cascade():
    calls: list[str] = []

    class FakeTritonProvider(BaseKernelProvider):
        name = "test_builtin_triton"
        tier = int(ProviderTier.BUILTIN_TRITON)
        priority = 100
        supported_ops = frozenset({"rms_norm"})

        def is_available(self) -> bool:
            return True

        def supports(self, op_name: str, ctx: KernelContext):
            ok, reason = self.check_common(op_name, ctx, require_cuda=False)
            if not ok:
                return False, reason
            if ctx.tensors[0].shape[-1] == 7:
                return False, "triton rejects width 7"
            return True, None

        def get_kernel(self, op_name: str, ctx: KernelContext):
            def _fn(x, weight, *, eps=1e-6, zero_centered=False, **_):
                calls.append(self.name)
                w = (1.0 + weight) if (weight is not None and zero_centered) else weight
                return F.rms_norm(x, (x.shape[-1],), w, eps)
            return _fn

    class FakeExternalSotaProvider(BaseKernelProvider):
        name = "test_ext_sota"
        tier = int(ProviderTier.EXTERNAL_SOTA)
        priority = 200
        supported_ops = frozenset({"rms_norm"})

        def is_available(self) -> bool:
            return True

        def supports(self, op_name: str, ctx: KernelContext):
            ok, reason = self.check_common(op_name, ctx, require_cuda=False)
            if not ok:
                return False, reason
            if ctx.tensors[0].shape[-1] % 8 != 0:
                return False, "sota requires width % 8 == 0"
            return True, None

        def get_kernel(self, op_name: str, ctx: KernelContext):
            def _fn(x, weight, *, eps=1e-6, zero_centered=False, **_):
                calls.append(self.name)
                w = (1.0 + weight) if (weight is not None and zero_centered) else weight
                return F.rms_norm(x, (x.shape[-1],), w, eps)
            return _fn

    with temporary_provider(FakeTritonProvider()), temporary_provider(FakeExternalSotaProvider()):
        # 1. Auto prefers EXTERNAL_SOTA over BUILTIN_TRITON when eligible (D=16).
        mod16 = RMSNorm(eps=1e-6, affine=True, D=16)
        configure_kernels(mod16, backend="auto")
        x16 = torch.randn(2, 4, 16)
        _ = mod16(x16)
        assert calls[-1] == "test_ext_sota"
        assert mod16._hndl_kernel_provider == "test_ext_sota"
        assert mod16._hndl_kernel_fallback_reason is None

        # 2. When EXTERNAL_SOTA declines (D=12 not % 8), cascades to BUILTIN_TRITON!
        mod12 = RMSNorm(eps=1e-6, affine=True, D=12)
        configure_kernels(mod12, backend="auto")
        _ = mod12(torch.randn(2, 4, 12))
        assert calls[-1] == "test_builtin_triton"
        assert mod12._hndl_kernel_provider == "test_builtin_triton"
        assert mod12._hndl_kernel_fallback_reason is None

        # 3. When both decline (D=7), cascades to reference with diagnostic reason!
        mod7 = RMSNorm(eps=1e-6, affine=True, D=7)
        configure_kernels(mod7, backend="auto")
        _ = mod7(torch.randn(2, 4, 7))
        assert mod7._hndl_kernel_provider == "reference"
        assert "test_ext_sota" in (mod7._hndl_kernel_fallback_reason or "")
        assert "test_builtin_triton" in (mod7._hndl_kernel_fallback_reason or "")

        # 4. Explicit BUILTIN_TRITON overrides EXTERNAL_SOTA even when D=16!
        configure_kernels(mod16, backend="test_builtin_triton")
        _ = mod16(x16)
        assert calls[-1] == "test_builtin_triton"
        assert mod16._hndl_kernel_provider == "test_builtin_triton"

        # 4b. Tier selector backend="triton" skips EXTERNAL_SOTA and picks BUILTIN_TRITON!
        configure_kernels(mod16, backend="triton")
        _ = mod16(x16)
        assert calls[-1] == "test_builtin_triton"
        assert mod16._hndl_kernel_provider == "test_builtin_triton"

        # 5. Explicit reference bypasses all providers.
        before = len(calls)
        configure_kernels(mod16, backend="reference")
        _ = mod16(x16)
        assert len(calls) == before
        assert mod16._hndl_kernel_provider == "reference"
        assert mod16._hndl_kernel_fallback_reason is None

        # 6. Explicit provider on unsupported context raises RuntimeError and records diagnostics.
        configure_kernels(mod12, backend="test_ext_sota")
        with pytest.raises(RuntimeError, match="width % 8"):
            _ = mod12(torch.randn(2, 4, 12))
        assert mod12._hndl_kernel_provider == "reference"
        assert "width % 8" in (mod12._hndl_kernel_fallback_reason or "")

        # 7. Per-op backend mapping on a multi-op model.
        plan = resolve("rms_norm(name='n')\nswiglu(32, name='f')", input_shape=("B", 4, 16), output_shape=("B", 4, 16))
        net = build(plan, device="cpu", initialization_seed=1)
        configure_kernels(net, {"rms_norm": "test_builtin_triton", "swiglu": "reference"})
        _ = net(torch.randn(2, 4, 16))
        diag = kernel_diagnostics(net)
        assert diag["nodes.n_n"]["provider"] == "test_builtin_triton"
        assert diag["nodes.n_f"]["provider"] == "reference"
        clear_kernel_diagnostics(net)
        assert getattr(net.nodes.n_n, "_hndl_kernel_provider", None) is None


def test_runtime_kernel_fallback_error_recovery():
    class FlakyProvider(BaseKernelProvider):
        name = "test_flaky"
        tier = int(ProviderTier.EXTERNAL_SOTA)
        priority = 290
        supported_ops = frozenset({"rms_norm"})

        def is_available(self) -> bool:
            return True

        def supports(self, op_name: str, ctx: KernelContext):
            return self.check_common(op_name, ctx, require_cuda=False)

        def get_kernel(self, op_name: str, ctx: KernelContext):
            def _boom(*_args, **_kwargs):
                raise KernelFallbackError("synthetic runtime kernel reject")
            return _boom

    with temporary_provider(FlakyProvider()):
        mod = RMSNorm(eps=1e-6, affine=True, D=16)
        x = torch.randn(2, 4, 16)
        configure_kernels(mod, backend="auto")
        out = mod(x)
        assert out.shape == x.shape
        assert mod._hndl_kernel_provider == "reference"
        assert "synthetic runtime kernel reject" in (mod._hndl_kernel_fallback_reason or "")

        configure_kernels(mod, backend="test_flaky")
        with pytest.raises(RuntimeError, match="synthetic runtime kernel reject"):
            _ = mod(x)


# ---------------------------------------------------------------------------
# 3. Adapter Tests: FLA (delta_scan, gated_delta_attention, linear_attention, mamba2)
# ---------------------------------------------------------------------------

def test_fla_adapter_contracts_layouts_and_grad_parity(monkeypatch):
    recorded: list[tuple[str, tuple[int, ...]]] = []

    fla_mod = types.ModuleType("fla")
    fla_ops = types.ModuleType("fla.ops")
    fla_dr = types.ModuleType("fla.ops.delta_rule")
    fla_gdr = types.ModuleType("fla.ops.gated_delta_rule")
    fla_kda = types.ModuleType("fla.ops.kda")
    fla_la = types.ModuleType("fla.ops.linear_attn")
    fla_sgla = types.ModuleType("fla.ops.simple_gla")

    def chunk_delta_rule(q, k, v, beta, scale=1.0, output_final_state=False, head_first=False):
        assert head_first is False and scale == 1.0
        recorded.append(("chunk_delta_rule", tuple(q.shape)))
        return _ref_delta_rule_bthd(q, k, v, beta, g=None), None

    def chunk_gated_delta_rule(q, k, v, g, beta, scale=1.0, output_final_state=False, head_first=False):
        assert head_first is False and scale == 1.0
        recorded.append(("chunk_gated_delta_rule", tuple(q.shape)))
        return _ref_delta_rule_bthd(q, k, v, beta, g=g), None

    def chunk_kda(q, k, v, g, beta, scale=1.0, output_final_state=False, head_first=False):
        assert head_first is False and scale == 1.0
        recorded.append(("chunk_kda", tuple(q.shape)))
        return _ref_delta_rule_bthd(q, k, v, beta, g=g), None

    def chunk_linear_attn(q, k, v, scale=1.0, normalize=False, output_final_state=False, head_first=False):
        assert head_first is False and scale == 1.0 and normalize is False
        recorded.append(("chunk_linear_attn", tuple(q.shape)))
        return _ref_gla_bthd(q, k, v, g=torch.zeros(q.shape[:3], device=q.device, dtype=q.dtype)), None

    def chunk_simple_gla(q, k, v, g, scale=1.0, output_final_state=False, head_first=False):
        assert head_first is False and scale == 1.0
        recorded.append(("chunk_simple_gla", tuple(q.shape)))
        return _ref_gla_bthd(q, k, v, g=g), None

    fla_dr.chunk_delta_rule = chunk_delta_rule
    fla_gdr.chunk_gated_delta_rule = chunk_gated_delta_rule
    fla_kda.chunk_kda = chunk_kda
    fla_la.chunk_linear_attn = chunk_linear_attn
    fla_sgla.chunk_simple_gla = chunk_simple_gla
    fla_mod.ops = fla_ops

    _install_fake_package(monkeypatch, {
        "fla": fla_mod,
        "fla.ops": fla_ops,
        "fla.ops.delta_rule": fla_dr,
        "fla.ops.gated_delta_rule": fla_gdr,
        "fla.ops.kda": fla_kda,
        "fla.ops.linear_attn": fla_la,
        "fla.ops.simple_gla": fla_sgla,
    })

    fla_provider = get_provider("fla")
    assert fla_provider is not None and fla_provider.is_available()
    _patch_cuda_capability(monkeypatch, fla_provider, sm=(8, 6))

    torch.manual_seed(0)

    # (a) DeltaScan: no decay, head decay, channel decay (with decoupled v_head_dim)
    for decay_kind in ("none", "head", "channel"):
        op = DeltaScan(heads=2, head_dim=8, v_head_dim=12, chunk_size=4)
        q = torch.randn(2, 6, 16, requires_grad=True)
        k = F.normalize(torch.randn(2, 6, 16), dim=-1).detach().requires_grad_(True)
        v = torch.randn(2, 6, 24, requires_grad=True)
        beta = torch.sigmoid(torch.randn(2, 6, 2)).detach().requires_grad_(True)
        if decay_kind == "none":
            ld = None
        elif decay_kind == "head":
            ld = (-F.softplus(torch.randn(2, 6, 2))).detach().requires_grad_(True)
        else:
            ld = (-F.softplus(torch.randn(2, 6, 16))).detach().requires_grad_(True)

        configure_kernels(op, backend="reference")
        ref_out = op(q, k, v, beta, ld)
        ref_inputs = [t for t in (q, k, v, beta, ld) if t is not None]
        ref_grads = torch.autograd.grad(ref_out.sum(), ref_inputs)

        configure_kernels(op, backend="fla")
        fla_out = op(q, k, v, beta, ld)
        fla_grads = torch.autograd.grad(fla_out.sum(), ref_inputs)

        assert op._hndl_kernel_provider == "fla"
        torch.testing.assert_close(fla_out, ref_out, rtol=1e-4, atol=1e-5)
        for g_fla, g_ref in zip(fla_grads, ref_grads):
            torch.testing.assert_close(g_fla, g_ref, rtol=1e-4, atol=1e-5)

    # (b) GatedDeltaAttention: asymmetric v_heads, silu output gate, dt_bias + DPLR fallback
    gdn = GatedDeltaAttention(
        heads=2, v_heads=4, head_dim=8, decay_kind="head", output_gate_act="silu",
        dt_bias=True, conv_size=4, chunk_size=4, bias=False, D=32,
    )
    x = torch.randn(2, 8, 32, requires_grad=True)
    configure_kernels(gdn, backend="reference")
    ref_out = gdn(x)
    ref_grads = torch.autograd.grad(ref_out.sum(), [x, *gdn.parameters()])

    configure_kernels(gdn, backend="fla")
    fla_out = gdn(x)
    fla_grads = torch.autograd.grad(fla_out.sum(), [x, *gdn.parameters()])
    assert gdn._hndl_kernel_provider == "fla"
    torch.testing.assert_close(fla_out, ref_out, rtol=1e-4, atol=1e-5)
    for g_fla, g_ref in zip(fla_grads, ref_grads):
        torch.testing.assert_close(g_fla, g_ref, rtol=1e-4, atol=1e-5)

    # DPLR rule must fall back cleanly under auto and raise under explicit fla.
    dplr = GatedDeltaAttention(heads=2, head_dim=8, rule="dplr", chunk_size=4, D=16)
    configure_kernels(dplr, backend="auto")
    _ = dplr(torch.randn(2, 6, 16))
    assert dplr._hndl_kernel_provider == "reference"
    assert "dplr" in (dplr._hndl_kernel_fallback_reason or "")

    # (c) LinearAttention: causal GQA across all 3 feature maps + non-causal fallback
    for fmap in ("relu", "elu_plus_one", "silu"):
        la = LinearAttention(heads=4, kv_heads=2, head_dim=8, feature_map=fmap, causal=True, D=32)
        x_la = torch.randn(2, 8, 32, requires_grad=True)
        configure_kernels(la, backend="reference")
        ref_out = la(x_la)
        ref_grads = torch.autograd.grad(ref_out.sum(), [x_la, *la.parameters()])

        configure_kernels(la, backend="fla")
        fla_out = la(x_la)
        fla_grads = torch.autograd.grad(fla_out.sum(), [x_la, *la.parameters()])
        assert la._hndl_kernel_provider == "fla"
        torch.testing.assert_close(fla_out, ref_out, rtol=1e-4, atol=1e-5)
        for g_fla, g_ref in zip(fla_grads, ref_grads):
            torch.testing.assert_close(g_fla, g_ref, rtol=1e-4, atol=1e-5)

    la_noncausal = LinearAttention(heads=4, head_dim=8, causal=False, D=32)
    configure_kernels(la_noncausal, backend="auto")
    _ = la_noncausal(torch.randn(2, 8, 32))
    assert la_noncausal._hndl_kernel_provider == "reference"
    assert "non-causal" in (la_noncausal._hndl_kernel_fallback_reason or "")

    # (d) Mamba2 SSD forward + backward gradient parity
    m2 = Mamba2(d_model=32, d_state=8, d_conv=4, expand=2, heads=4, head_dim=16, chunk_size=4)
    x_m2 = torch.randn(2, 9, 32, requires_grad=True)
    configure_kernels(m2, backend="reference")
    ref_out = m2(x_m2)
    ref_grads = torch.autograd.grad(ref_out.sum(), [x_m2, *m2.parameters()])

    configure_kernels(m2, backend="fla")
    fla_out = m2(x_m2)
    fla_grads = torch.autograd.grad(fla_out.sum(), [x_m2, *m2.parameters()])
    assert m2._hndl_kernel_provider == "fla"
    torch.testing.assert_close(fla_out, ref_out, rtol=1e-4, atol=1e-5)
    for g_fla, g_ref in zip(fla_grads, ref_grads):
        torch.testing.assert_close(g_fla, g_ref, rtol=1e-4, atol=1e-5)

    called_names = {entry[0] for entry in recorded}
    assert {"chunk_delta_rule", "chunk_gated_delta_rule", "chunk_kda", "chunk_linear_attn", "chunk_simple_gla"} <= called_names


# ---------------------------------------------------------------------------
# 4. Adapter Tests: Liger (rms_norm, layer_norm, swiglu, rope)
# ---------------------------------------------------------------------------

def test_liger_adapter_contracts_layouts_and_grad_parity(monkeypatch):
    calls: list[str] = []

    liger_mod = types.ModuleType("liger_kernel")
    liger_tf = types.ModuleType("liger_kernel.transformers")
    liger_func = types.ModuleType("liger_kernel.transformers.functional")

    def liger_rms_norm(x, weight, eps=1e-6, offset=0.0, casting_mode="llama", in_place=False):
        calls.append("rms_norm")
        assert casting_mode == "llama" and in_place is False
        calc = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        normed = (calc * torch.rsqrt(calc.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)
        return normed * (weight + offset)

    def liger_layer_norm(x, weight, bias, eps=1e-5):
        calls.append("layer_norm")
        return F.layer_norm(x, (x.shape[-1],), weight, bias, eps)

    def liger_swiglu(a, b):
        calls.append("swiglu")
        return F.silu(a) * b

    def liger_rotary_pos_emb(q, k, cos, sin):
        calls.append("rope")
        assert torch.isfinite(k).all() and torch.all(k == 0), "dummy_k must be zero-initialized"
        # Deliberately test in-place mutation safety (clone guard in adapter).
        cos_4d = cos.unsqueeze(1)
        sin_4d = sin.unsqueeze(1)
        q_rot = q * cos_4d + _rotate_half(q) * sin_4d
        k_rot = k * cos_4d + _rotate_half(k) * sin_4d
        return q_rot, k_rot

    liger_func.liger_rms_norm = liger_rms_norm
    liger_func.liger_layer_norm = liger_layer_norm
    liger_func.liger_swiglu = liger_swiglu
    liger_func.liger_rotary_pos_emb = liger_rotary_pos_emb

    _install_fake_package(monkeypatch, {
        "liger_kernel": liger_mod,
        "liger_kernel.transformers": liger_tf,
        "liger_kernel.transformers.functional": liger_func,
    })

    liger = get_provider("liger")
    assert liger is not None and liger.is_available()
    _patch_cuda_capability(monkeypatch, liger, sm=(8, 6))

    torch.manual_seed(1)

    # RMSNorm (standard + zero_centered + affine=False fallback + channel_first fallback)
    for zc in (False, True):
        rn = RMSNorm(eps=1e-6, affine=True, D=24, zero_centered=zc)
        x = torch.randn(2, 5, 24, requires_grad=True)
        configure_kernels(rn, backend="reference")
        ref_out = rn(x)
        ref_grads = torch.autograd.grad(ref_out.sum(), [x, rn.weight])

        configure_kernels(rn, backend="liger")
        out = rn(x)
        grads = torch.autograd.grad(out.sum(), [x, rn.weight])
        assert rn._hndl_kernel_provider == "liger"
        torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-6)
        for g1, g2 in zip(grads, ref_grads):
            torch.testing.assert_close(g1, g2, rtol=1e-5, atol=1e-6)

    rn_no_affine = RMSNorm(eps=1e-6, affine=False, D=24)
    configure_kernels(rn_no_affine, backend="auto")
    _ = rn_no_affine(torch.randn(2, 5, 24))
    assert rn_no_affine._hndl_kernel_provider == "reference"

    rn_cf = RMSNorm(eps=1e-6, affine=True, D=8, channel_first=True, input_shapes={"x": ("B", 8, 4, 4)})
    configure_kernels(rn_cf, backend="auto")
    _ = rn_cf(torch.randn(2, 8, 4, 4))
    assert rn_cf._hndl_kernel_provider == "reference"

    # LayerNorm (bias=True + bias=False fallback)
    ln = LayerNorm(eps=1e-5, affine=True, D=24, bias=True)
    x_ln = torch.randn(2, 5, 24, requires_grad=True)
    configure_kernels(ln, backend="reference")
    ref_out = ln(x_ln)
    ref_grads = torch.autograd.grad(ref_out.sum(), [x_ln, ln.weight, ln.bias])

    configure_kernels(ln, backend="liger")
    out = ln(x_ln)
    grads = torch.autograd.grad(out.sum(), [x_ln, ln.weight, ln.bias])
    assert ln._hndl_kernel_provider == "liger"
    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-6)
    for g1, g2 in zip(grads, ref_grads):
        torch.testing.assert_close(g1, g2, rtol=1e-5, atol=1e-6)

    ln_nobias = LayerNorm(eps=1e-5, affine=True, D=24, bias=False)
    configure_kernels(ln_nobias, backend="auto")
    _ = ln_nobias(torch.randn(2, 5, 24))
    assert ln_nobias._hndl_kernel_provider == "reference"

    # SwiGLU
    sg = SwiGLU(hidden=48, bias=True, D=24)
    x_sg = torch.randn(2, 5, 24, requires_grad=True)
    configure_kernels(sg, backend="reference")
    ref_out = sg(x_sg)
    ref_grads = torch.autograd.grad(ref_out.sum(), [x_sg, *sg.parameters()])

    configure_kernels(sg, backend="liger")
    out = sg(x_sg)
    grads = torch.autograd.grad(out.sum(), [x_sg, *sg.parameters()])
    assert sg._hndl_kernel_provider == "liger"
    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-6)
    for g1, g2 in zip(grads, ref_grads):
        torch.testing.assert_close(g1, g2, rtol=1e-5, atol=1e-6)

    # RoPE (3D and 4D) + partial_rotary_factor fallback
    rope_op = RoPE(heads=4)
    for x_rope in (
        torch.randn(2, 6, 32, requires_grad=True),
        torch.randn(2, 4, 6, 8, requires_grad=True),
    ):
        configure_kernels(rope_op, backend="reference")
        ref_out = rope_op(x_rope)
        (ref_gx,) = torch.autograd.grad(ref_out.sum(), [x_rope])

        configure_kernels(rope_op, backend="liger")
        out = rope_op(x_rope)
        (gx,) = torch.autograd.grad(out.sum(), [x_rope])
        assert rope_op._hndl_kernel_provider == "liger"
        torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(gx, ref_gx, rtol=1e-5, atol=1e-6)

    rope_partial = RoPE(heads=4, partial_rotary_factor=0.5)
    configure_kernels(rope_partial, backend="auto")
    _ = rope_partial(torch.randn(2, 6, 32))
    assert rope_partial._hndl_kernel_provider == "reference"
    assert "partial_rotary_factor" in (rope_partial._hndl_kernel_fallback_reason or "")
    assert set(calls) == {"rms_norm", "layer_norm", "swiglu", "rope"}


# ---------------------------------------------------------------------------
# 5. Adapter Tests: Quack (CuTe-DSL rms_norm, layer_norm, softmax + SM90 guard)
# ---------------------------------------------------------------------------

def test_quack_adapter_sm_guard_layouts_and_grad_parity(monkeypatch):
    seen_shapes: list[tuple[str, tuple[int, ...]]] = []

    quack_mod = types.ModuleType("quack")
    quack_rms = types.ModuleType("quack.rmsnorm")
    quack_ln = types.ModuleType("quack.layernorm")
    quack_sm = types.ModuleType("quack.softmax")

    def rmsnorm(x, weight, eps=1e-6):
        assert x.ndim == 2
        seen_shapes.append(("rmsnorm", tuple(x.shape)))
        return F.rms_norm(x, (x.shape[-1],), weight, eps)

    def layernorm(x, weight, bias=None, eps=1e-5):
        assert x.ndim == 2
        seen_shapes.append(("layernorm", tuple(x.shape)))
        return F.layer_norm(x, (x.shape[-1],), weight, bias, eps)

    def softmax(x):
        assert x.ndim == 2
        seen_shapes.append(("softmax", tuple(x.shape)))
        return torch.softmax(x, dim=-1)

    quack_rms.rmsnorm = rmsnorm
    quack_ln.layernorm = layernorm
    quack_sm.softmax = softmax

    _install_fake_package(monkeypatch, {
        "quack": quack_mod,
        "quack.rmsnorm": quack_rms,
        "quack.layernorm": quack_ln,
        "quack.softmax": quack_sm,
    })

    quack = get_provider("quack")
    assert quack is not None and quack.is_available()

    # SM86 (Ampere) must be rejected by Quack's SM90+ guard.
    ctx_sm86 = build_kernel_context(
        "rms_norm",
        tensors=(torch.randn(2, 4, 16), torch.ones(16)),
        kwargs={"eps": 1e-6},
        device="cuda:0",
        sm_capability=(8, 6),
    )
    ok_sm86, reason_sm86 = quack.supports("rms_norm", ctx_sm86)
    assert not ok_sm86 and "SM90" in (reason_sm86 or "")

    # SM90 (Hopper) succeeds and flattens 3D -> 2D cleanly.
    _patch_cuda_capability(monkeypatch, quack, sm=(9, 0))
    torch.manual_seed(2)

    rn = RMSNorm(eps=1e-6, affine=True, D=16, zero_centered=True)
    x = torch.randn(2, 5, 16, requires_grad=True)
    configure_kernels(rn, backend="reference")
    ref_out = rn(x)
    ref_grads = torch.autograd.grad(ref_out.sum(), [x, rn.weight])

    configure_kernels(rn, backend="quack")
    out = rn(x)
    grads = torch.autograd.grad(out.sum(), [x, rn.weight])
    assert rn._hndl_kernel_provider == "quack"
    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-6)
    for g1, g2 in zip(grads, ref_grads):
        torch.testing.assert_close(g1, g2, rtol=1e-5, atol=1e-6)

    # Non-8-divisible hidden dim falls back cleanly.
    rn_odd = RMSNorm(eps=1e-6, affine=True, D=13)
    configure_kernels(rn_odd, backend="auto")
    _ = rn_odd(torch.randn(2, 5, 13))
    assert rn_odd._hndl_kernel_provider == "reference"
    assert "divisible by 8" in (rn_odd._hndl_kernel_fallback_reason or "")

    ln = LayerNorm(eps=1e-5, affine=True, D=16, bias=False)
    x_ln = torch.randn(2, 5, 16, requires_grad=True)
    configure_kernels(ln, backend="reference")
    ref_out = ln(x_ln)
    ref_grads = torch.autograd.grad(ref_out.sum(), [x_ln, ln.weight])
    configure_kernels(ln, backend="quack")
    out = ln(x_ln)
    grads = torch.autograd.grad(out.sum(), [x_ln, ln.weight])
    assert ln._hndl_kernel_provider == "quack"
    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-6)
    for g1, g2 in zip(grads, ref_grads):
        torch.testing.assert_close(g1, g2, rtol=1e-5, atol=1e-6)

    sm_last = Softmax(dim=-1)
    x_sm = torch.randn(2, 5, 16, requires_grad=True)
    configure_kernels(sm_last, backend="reference")
    ref_out = sm_last(x_sm)
    (ref_gx,) = torch.autograd.grad((ref_out * torch.arange(16, dtype=x_sm.dtype)).sum(), [x_sm])
    configure_kernels(sm_last, backend="quack")
    out = sm_last(x_sm)
    (gx,) = torch.autograd.grad((out * torch.arange(16, dtype=x_sm.dtype)).sum(), [x_sm])
    assert sm_last._hndl_kernel_provider == "quack"
    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(gx, ref_gx, rtol=1e-5, atol=1e-6)

    # Non-last-axis softmax must fall back cleanly.
    sm_mid = Softmax(dim=1)
    configure_kernels(sm_mid, backend="auto")
    _ = sm_mid(torch.randn(2, 5, 16))
    assert sm_mid._hndl_kernel_provider == "reference"
    assert "last-axis" in (sm_mid._hndl_kernel_fallback_reason or "")
    assert ("rmsnorm", (10, 16)) in seen_shapes
    assert ("layernorm", (10, 16)) in seen_shapes
    assert ("softmax", (10, 16)) in seen_shapes


# ---------------------------------------------------------------------------
# 6. Adapter Tests: Helion (real Helion tile kernels fwd + bwd execution!)
# ---------------------------------------------------------------------------

def test_helion_real_tile_kernels_fwd_and_bwd_parity(monkeypatch):
    reset_helion_kernel_cache()
    _install_fake_package(monkeypatch, _make_fake_helion())

    helion_provider = get_provider("helion")
    assert helion_provider is not None and helion_provider.is_available()
    _patch_cuda_capability(monkeypatch, helion_provider, sm=(8, 6))

    torch.manual_seed(3)

    # Test real Helion RMSNorm forward + backward across standard, zero_centered, affine=False, odd D=63
    for d_model, affine, zc in ((32, True, False), (63, True, True), (19, False, False)):
        rn = RMSNorm(eps=1e-6, affine=affine, D=d_model, zero_centered=zc)
        if affine:
            with torch.no_grad():
                rn.weight.copy_(torch.randn_like(rn.weight) * 0.25)
        x = torch.randn(3, 5, d_model, requires_grad=True)
        grad_out = torch.randn_like(x)

        configure_kernels(rn, backend="reference")
        ref_out = rn(x)
        ref_targets = [x, rn.weight] if affine else [x]
        ref_grads = torch.autograd.grad(ref_out, ref_targets, grad_outputs=grad_out)

        configure_kernels(rn, backend="helion")
        out = rn(x)
        grads = torch.autograd.grad(out, ref_targets, grad_outputs=grad_out)

        assert rn._hndl_kernel_provider == "helion"
        torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-5)
        for g_h, g_r in zip(grads, ref_grads):
            torch.testing.assert_close(g_h, g_r, rtol=1e-5, atol=1e-5)

    # Test real Helion SwiGLU forward + backward (odd hidden=37)
    sg = SwiGLU(hidden=37, bias=False, D=23)
    x_sg = torch.randn(2, 6, 23, requires_grad=True)
    grad_out = torch.randn_like(x_sg)

    configure_kernels(sg, backend="reference")
    ref_out = sg(x_sg)
    ref_grads = torch.autograd.grad(ref_out, [x_sg, *sg.parameters()], grad_outputs=grad_out)

    configure_kernels(sg, backend="helion")
    out = sg(x_sg)
    grads = torch.autograd.grad(out, [x_sg, *sg.parameters()], grad_outputs=grad_out)

    assert sg._hndl_kernel_provider == "helion"
    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-5)
    for g_h, g_r in zip(grads, ref_grads):
        torch.testing.assert_close(g_h, g_r, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 7. Adapter Tests: FlashAttention (FA2/FA3/FA4) & FlashInfer
# ---------------------------------------------------------------------------

def test_flash_attn_adapter_variants_window_softcap_and_grad_parity(monkeypatch):
    fa_calls: list[dict] = []

    fa_mod = types.ModuleType("flash_attn")
    fa_cute = types.ModuleType("flash_attn.cute")
    fa_cute_iface = types.ModuleType("flash_attn.cute.interface")
    fa3_mod = types.ModuleType("flash_attn_interface")

    def _make_fa_fn(tag):
        def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False,
                            window_size=(-1, -1), softcap=0.0):
            fa_calls.append({"tag": tag, "q_shape": tuple(q.shape), "causal": causal,
                             "window_size": window_size, "softcap": softcap})
            return _ref_attention_bthd(
                q, k, v, causal=causal, window_size=window_size,
                softcap=softcap, softmax_scale=softmax_scale,
            )
        return flash_attn_func

    fa_mod.flash_attn_func = _make_fa_fn("fa2")
    fa3_mod.flash_attn_func = _make_fa_fn("fa3")
    fa_cute_iface.flash_attn_func = _make_fa_fn("fa4")

    _install_fake_package(monkeypatch, {
        "flash_attn": fa_mod,
        "flash_attn.cute": fa_cute,
        "flash_attn.cute.interface": fa_cute_iface,
        "flash_attn_interface": fa3_mod,
    })

    fa_provider = get_provider("flash_attn")
    assert fa_provider is not None and fa_provider.is_available()
    assert fa_provider.detected_variant((8, 6)) == "fa2"
    assert fa_provider.detected_variant((9, 0)) == "fa4"

    _patch_cuda_capability(monkeypatch, fa_provider, sm=(8, 6))
    torch.manual_seed(4)

    # Attention: GQA + causal + sliding window + logit softcap in bf16
    attn = Attention(
        heads=4, dropout=0.0, rope=True, causal=True, kv_heads=2, window_size=4,
        logit_softcap=15.0, bias=False, D=64,
    ).to(dtype=torch.bfloat16)
    x = torch.randn(2, 8, 64, dtype=torch.bfloat16, requires_grad=True)

    configure_kernels(attn, backend="reference")
    ref_out = attn(x)
    ref_grads = torch.autograd.grad(ref_out.float().mean(), [x, *attn.parameters()])

    configure_kernels(attn, backend="flash_attn")
    out = attn(x)
    grads = torch.autograd.grad(out.float().mean(), [x, *attn.parameters()])

    assert attn._hndl_kernel_provider == "flash_attn"
    assert fa_calls[-1]["tag"] == "fa2"
    assert fa_calls[-1]["window_size"] == (3, 0)
    assert fa_calls[-1]["softcap"] == 15.0
    torch.testing.assert_close(out, ref_out, rtol=2e-2, atol=2e-2)
    for g1, g2 in zip(grads, ref_grads):
        torch.testing.assert_close(g1, g2, rtol=5e-2, atol=5e-2)

    # Non-causal sliding window maps window_size=4 -> (3, 3)
    sdpa = SDPA(heads=4, kv_heads=2, causal=False, window_size=4, logit_softcap=10.0)
    q = torch.randn(2, 8, 64, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(2, 8, 32, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(2, 8, 32, dtype=torch.bfloat16, requires_grad=True)

    configure_kernels(sdpa, backend="reference")
    ref_s = sdpa(q, k, v)
    configure_kernels(sdpa, backend="flash_attn")
    out_s = sdpa(q, k, v)
    assert sdpa._hndl_kernel_provider == "flash_attn"
    assert fa_calls[-1]["window_size"] == (3, 3)
    torch.testing.assert_close(out_s, ref_s, rtol=2e-2, atol=2e-2)

    # fp32 must fall back cleanly under auto.
    attn_fp32 = Attention(heads=4, dropout=0.0, rope=False, causal=True, bias=False, D=64)
    configure_kernels(attn_fp32, backend="auto")
    _ = attn_fp32(torch.randn(2, 8, 64))
    assert attn_fp32._hndl_kernel_provider == "reference"
    assert "dtype" in (attn_fp32._hndl_kernel_fallback_reason or "")


def test_flashinfer_adapter_prefill_decode_and_precedence_vs_flash_attn(monkeypatch):
    fi_calls: list[str] = []
    fa_calls: list[str] = []

    fi_mod = types.ModuleType("flashinfer")
    fa_mod = types.ModuleType("flash_attn")

    def single_prefill_with_kv_cache(q, k, v, causal=False, kv_layout="NHD",
                                     pos_encoding_mode="NONE", logits_soft_cap=0.0,
                                     window_left=-1, sm_scale=None):
        assert kv_layout == "NHD"
        fi_calls.append("prefill")
        win = (window_left, 0) if (window_left >= 0 and causal) else (window_left, window_left)
        out = _ref_attention_bthd(
            q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
            causal=causal, window_size=win, softcap=logits_soft_cap, softmax_scale=sm_scale,
        )
        return out.squeeze(0)

    def single_decode_with_kv_cache(q, k, v, kv_layout="NHD", pos_encoding_mode="NONE",
                                    logits_soft_cap=0.0, window_left=-1, sm_scale=None):
        assert kv_layout == "NHD" and q.ndim == 2
        fi_calls.append("decode")
        win = (window_left, 0) if window_left >= 0 else (-1, -1)
        out = _ref_attention_bthd(
            q.unsqueeze(0).unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
            causal=False, window_size=win, softcap=logits_soft_cap, softmax_scale=sm_scale,
        )
        return out.squeeze(0).squeeze(0)

    def flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False,
                        window_size=(-1, -1), softcap=0.0):
        fa_calls.append("fa")
        return _ref_attention_bthd(
            q, k, v, causal=causal, window_size=window_size, softcap=softcap, softmax_scale=softmax_scale
        )

    fi_mod.single_prefill_with_kv_cache = single_prefill_with_kv_cache
    fi_mod.single_decode_with_kv_cache = single_decode_with_kv_cache
    fa_mod.flash_attn_func = flash_attn_func

    _install_fake_package(monkeypatch, {"flashinfer": fi_mod, "flash_attn": fa_mod})
    fi_provider = get_provider("flashinfer")
    fa_provider = get_provider("flash_attn")
    _patch_cuda_capability(monkeypatch, fi_provider, sm=(8, 6))
    _patch_cuda_capability(monkeypatch, fa_provider, sm=(8, 6))

    torch.manual_seed(5)

    # Head dim 64 (valid for FlashInfer), bf16, GQA 4:2, causal + softcap
    attn = Attention(
        heads=4, dropout=0.0, rope=False, kv_heads=2, causal=True,
        logit_softcap=20.0, bias=False, D=256,
    ).to(dtype=torch.bfloat16)
    x = torch.randn(2, 6, 256, dtype=torch.bfloat16)

    # Prefill with no_grad: FlashAttn wins auto priority (250 > 240); explicit FlashInfer runs prefill.
    with torch.no_grad():
        configure_kernels(attn, backend="reference")
        ref_out = attn(x)

        configure_kernels(attn, backend="auto")
        out_auto = attn(x)
        assert attn._hndl_kernel_provider == "flash_attn"
        assert fa_calls[-1] == "fa"

        configure_kernels(attn, backend="flashinfer")
        out_fi = attn(x)
        assert attn._hndl_kernel_provider == "flashinfer"
        assert "prefill" in fi_calls
        torch.testing.assert_close(out_fi, ref_out, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(out_auto, ref_out, rtol=2e-2, atol=2e-2)

        # Single-token cached decode under auto: FlashInfer dynamically wins priority (260 > 230)!
        plan = resolve(
            "attention(4, kv_heads=2, causal=True, logit_softcap=20.0, bias=False, name='a')",
            input_shape=("B", 6, 256),
            output_shape=("B", 6, 256),
            dtype="bfloat16",
        )
        net = build(plan, device="cpu", initialization_seed=5).eval()
        configure_kernels(net, backend="auto")
        cache = InferenceCache(max_seq_len=16)
        _ = net(x[:, :4], cache=cache)
        assert net.nodes.n_a._hndl_kernel_provider == "flash_attn"  # prefill (T_q=4)
        _ = net(x[:, 4:5], cache=cache)
        assert net.nodes.n_a._hndl_kernel_provider == "flashinfer"  # decode (T_q=1)
        assert "decode" in fi_calls

    # Training (requires_grad=True) must reject FlashInfer cleanly.
    x_grad = torch.randn(2, 6, 256, dtype=torch.bfloat16, requires_grad=True)
    configure_kernels(attn, backend="flashinfer")
    with pytest.raises(RuntimeError, match="autograd"):
        _ = attn(x_grad)
    assert attn._hndl_kernel_provider == "reference"


# ---------------------------------------------------------------------------
# 8. Capability Fallback Safety: hooks, fwAD, create_graph, functorch, compile
# ---------------------------------------------------------------------------

def test_safety_fallbacks_hooks_fwad_higher_order_functorch_compile():
    invocations = 0

    class AlwaysOnMockProvider(BaseKernelProvider):
        name = "test_safety_mock"
        tier = int(ProviderTier.EXTERNAL_SOTA)
        priority = 300
        supported_ops = frozenset({"rms_norm", "swiglu"})

        def is_available(self) -> bool:
            return True

        def supports(self, op_name: str, ctx: KernelContext):
            return self.check_common(op_name, ctx, require_cuda=False)

        def get_kernel(self, op_name: str, ctx: KernelContext):
            def _run(*args, **kwargs):
                nonlocal invocations
                invocations += 1
                if op_name == "rms_norm":
                    x, weight = args[0], args[1]
                    w = (1.0 + weight) if (weight is not None and kwargs.get("zero_centered")) else weight
                    return F.rms_norm(x, (x.shape[-1],), w, kwargs.get("eps", 1e-6))
                return F.silu(args[0]) * args[1]
            return _run

    with temporary_provider(AlwaysOnMockProvider()):
        rn = RMSNorm(eps=1e-6, affine=True, D=16)
        configure_kernels(rn, backend="auto")
        x = torch.randn(2, 4, 16, requires_grad=True)

        # Baseline: mock provider runs.
        _ = rn(x)
        assert invocations == 1
        assert rn._hndl_kernel_provider == "test_safety_mock"

        # 1. Forward hook on module triggers fallback.
        hook_called = []
        handle = rn.register_forward_hook(lambda m, inp, out: hook_called.append(True))
        try:
            _ = rn(x)
            assert invocations == 1
            assert hook_called == [True]
            assert rn._hndl_kernel_provider == "reference"
            assert "hooks" in (rn._hndl_kernel_fallback_reason or "")
        finally:
            handle.remove()

        # 2. Submodule hook on SwiGLU.gate triggers fallback.
        sg = SwiGLU(hidden=32, bias=False, D=16)
        configure_kernels(sg, backend="auto")
        handle_sg = sg.gate.register_forward_hook(lambda m, inp, out: None)
        try:
            _ = sg(x)
            assert sg._hndl_kernel_provider == "reference"
            assert "hooks" in (sg._hndl_kernel_fallback_reason or "")
        finally:
            handle_sg.remove()

        # 3. Forward-mode AD (fwAD) triggers fallback.
        with torch.autograd.forward_ad.dual_level():
            dual_x = torch.autograd.forward_ad.make_dual(x.detach(), torch.ones_like(x))
            dual_y = rn(dual_x)
            assert torch.autograd.forward_ad.unpack_dual(dual_y).tangent is not None
            assert rn._hndl_kernel_provider == "reference"
            assert "forward-mode AD" in (rn._hndl_kernel_fallback_reason or "")

        # 4. Higher-order autograd context & HNDL input_grad / jvp blocks trigger fallback.
        with higher_order_grad_context():
            _ = rn(x)
            assert rn._hndl_kernel_provider == "reference"
            assert "higher-order autograd" in (rn._hndl_kernel_fallback_reason or "")

        plan_grad = resolve(
            "def energy(z):\n    return rms_norm(z, name='rn')\nout, grad_x = input_grad(energy, x, create_graph='always', name='gb')",
            input_shape=("B", 4, 16),
            output_shape={"out": ("B", 4, 16), "grad_x": ("B", 4, 16)},
        )
        net_grad = build(plan_grad, device="cpu", initialization_seed=1)
        configure_kernels(net_grad, backend="auto")
        before = invocations
        res_g = net_grad(x)
        (res_g["out"].sum() + res_g["grad_x"].sum()).backward()
        assert invocations == before
        assert net_grad.nodes.n_gb.fn.nodes.n_rn._hndl_kernel_provider == "reference"

        plan_jvp = resolve(
            "def fn(z):\n    return rms_norm(z, name='rn')\nout, dout = jvp(fn, x, tx, stop_tangent_grad=True, name='jb')",
            input_shape={"x": ("B", 4, 16), "tx": ("B", 4, 16)},
            output_shape={"out": ("B", 4, 16), "dout": ("B", 4, 16)},
        )
        net_jvp = build(plan_jvp, device="cpu", initialization_seed=1)
        configure_kernels(net_jvp, backend="auto")
        before = invocations
        _ = net_jvp(x=x.detach(), tx=torch.ones_like(x))
        assert invocations == before
        assert net_jvp.nodes.n_jb.fn.nodes.n_rn._hndl_kernel_provider == "reference"

        # 5. functorch.vmap triggers fallback cleanly.
        before = invocations
        batched = torch.func.vmap(rn)(torch.randn(3, 2, 4, 16))
        assert batched.shape == (3, 2, 4, 16)
        assert invocations == before

        # 6. torch.compile(fullgraph=True) traces with 0 graph breaks and falls back cleanly.
        before = invocations
        compiled_rn = torch.compile(rn, fullgraph=True)
        out_c = compiled_rn(x)
        out_c.sum().backward()
        assert invocations == before


def test_export_resets_kernels_to_reference():
    plan = resolve("rms_norm(name='rn')\nswiglu(32, name='sg')", input_shape=("B", 4, 16), output_shape=("B", 4, 16))
    net = build(plan, device="cpu", initialization_seed=1)
    configure_kernels(net, backend="auto")
    exported = prepare_for_export(net)
    assert exported.nodes.n_rn._hndl_kernel_requested == "reference"
    assert exported.nodes.n_sg._hndl_kernel_requested == "reference"


def test_compile_safe_builtin_provider_dispatches_under_torch_compile():
    @torch.library.custom_op("hndl_test_kernels::identity_scale", mutates_args=())
    def _identity_scale(x: torch.Tensor) -> torch.Tensor:
        return x * 1.0

    @_identity_scale.register_fake
    def _identity_scale_fake(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    def _setup(ctx, inputs, output):
        pass

    def _bwd(ctx, grad):
        return grad * 1.0

    _identity_scale.register_autograd(_bwd, setup_context=_setup)

    class CompileSafeMockProvider(BaseKernelProvider):
        name = "test_compile_safe_triton"
        tier = int(ProviderTier.BUILTIN_TRITON)
        priority = 120
        supported_ops = frozenset({"softmax"})
        supports_compile = True

        def is_available(self) -> bool:
            return True

        def supports(self, op_name: str, ctx: KernelContext):
            return self.check_common(op_name, ctx, require_cuda=False)

        def get_kernel(self, op_name: str, ctx: KernelContext):
            return lambda x, *, dim=-1, **_: _identity_scale(torch.softmax(x, dim=dim))

    with temporary_provider(CompileSafeMockProvider()):
        sm = Softmax(dim=-1)
        configure_kernels(sm, backend="auto")
        x = torch.randn(2, 4, 16, requires_grad=True)
        compiled = torch.compile(sm, fullgraph=True)
        out = compiled(x)
        out.sum().backward()
        assert x.grad is not None and x.grad.isfinite().all()
        torch.testing.assert_close(out, torch.softmax(x, dim=-1))


# ---------------------------------------------------------------------------
# 9. Real CUDA Integration Tests (RTX A6000)
# ---------------------------------------------------------------------------

@pytest.mark.cuda
def test_cuda_real_device_capability_zero_sync_and_compile_training(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    device = torch.device("cuda:0")
    reset_helion_kernel_cache()
    _install_fake_package(monkeypatch, _make_fake_helion())

    # Build a small transformer-style HNDL graph on real CUDA in bf16.
    source = """
    h = rms_norm(x, name="rn")
    h = add(x, swiglu(h, 64, bias=False, name="ffn"), name="res")
    out = rms_norm(h, zero_centered=True, name="final_rn")
    """
    plan = resolve(source, input_shape=("B", 16, 32), output_shape=("B", 16, 32), dtype="bfloat16")
    net = build(plan, device=device, initialization_seed=7)
    x = torch.randn(2, 16, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
    target = torch.randn(2, 16, 32, device=device, dtype=torch.bfloat16)

    # 1. Reference training step
    configure_kernels(net, backend="reference")
    ref_out = net(x)
    ref_loss = (ref_out.float() * target.float()).mean()
    ref_grads = torch.autograd.grad(ref_loss, [x, *net.parameters()])

    # 2. Auto -> dispatches to real CUDA HelionProvider (executing real tile kernels on GPU!)
    configure_kernels(net, backend="auto")
    torch.cuda.synchronize(device)
    torch.cuda.set_sync_debug_mode("error")
    try:
        out_h = net(x)
        loss_h = (out_h.float() * target.float()).mean()
        grads_h = torch.autograd.grad(loss_h, [x, *net.parameters()])
    finally:
        torch.cuda.set_sync_debug_mode("default")

    assert net.nodes.n_rn._hndl_kernel_provider == "helion"
    assert net.nodes.n_ffn._hndl_kernel_provider == "helion"
    assert net.nodes.n_final_rn._hndl_kernel_provider == "helion"
    torch.testing.assert_close(out_h, ref_out, rtol=2e-2, atol=2e-2)
    for g1, g2 in zip(grads_h, ref_grads):
        torch.testing.assert_close(g1, g2, rtol=3e-2, atol=3e-2)

    # 3. torch.compile(fullgraph=True) training step on CUDA with provider active -> 0 graph breaks!
    compiled_net = torch.compile(net, fullgraph=True)
    out_c = compiled_net(x)
    loss_c = (out_c.float() * target.float()).mean()
    grads_c = torch.autograd.grad(loss_c, [x, *net.parameters()])
    torch.testing.assert_close(out_c, ref_out, rtol=2e-2, atol=2e-2)
    for g1, g2 in zip(grads_c, ref_grads):
        torch.testing.assert_close(g1, g2, rtol=3e-2, atol=3e-2)

    # 4. Real CUDA SM capability check: on Ampere SM86, Quack (SM90+) is rejected cleanly.
    sm = torch.cuda.get_device_capability(device)
    if sm < (9, 0):
        ctx_real = build_kernel_context("rms_norm", tensors=(x, net.nodes.n_rn.weight), kwargs={"eps": 1e-6})
        ok, reason = get_provider("quack").supports("rms_norm", ctx_real)
        assert not ok and "SM90" in (reason or "")

    # 5. Real CUDA AMP autocast (both bf16+fp32 AND bf16+bf16) cleanly falls back with exact dtype & value parity!
    for w_dtype in (torch.float32, torch.bfloat16):
        rn_amp = RMSNorm(eps=1e-6, affine=True, D=32).to(device=device, dtype=w_dtype)
        x_bf16 = torch.randn(2, 8, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
        configure_kernels(rn_amp, backend="reference")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ref_amp = rn_amp(x_bf16)
        configure_kernels(rn_amp, backend="auto")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            auto_amp = rn_amp(x_bf16)
        assert rn_amp._hndl_kernel_provider == "reference"
        assert auto_amp.dtype == ref_amp.dtype == torch.float32
        torch.testing.assert_close(auto_amp, ref_amp)


# ---------------------------------------------------------------------------
# 10. Regression Tests for Adversarial Review Findings
# ---------------------------------------------------------------------------

def test_rope_dispatch_learnable_coords_and_cache(monkeypatch):
    # (a) Custom provider supporting mode="mixed" must have its return value used (not discarded!).
    sentinel = torch.full((2, 6, 16), 42.0)

    class MixedRoPEProvider(BaseKernelProvider):
        name = "test_mixed_rope"
        tier = int(ProviderTier.EXTERNAL_SOTA)
        priority = 290
        supported_ops = frozenset({"rope"})

        def is_available(self) -> bool:
            return True

        def supports(self, op_name: str, ctx: KernelContext):
            ok, reason = self.check_common(op_name, ctx, require_cuda=False)
            if not ok:
                return False, reason
            return (ctx.arg("mode") == "mixed"), "only mixed"

        def get_kernel(self, op_name: str, ctx: KernelContext):
            return lambda x, **_: sentinel.to(device=x.device, dtype=x.dtype)

    rope_mixed = RoPE(heads=2, mode="mixed", input_shapes={"x": ("B", 6, 16)})
    with temporary_provider(MixedRoPEProvider()):
        configure_kernels(rope_mixed, backend="test_mixed_rope")
        out = rope_mixed(torch.randn(2, 6, 16))
        assert rope_mixed._hndl_kernel_provider == "test_mixed_rope"
        torch.testing.assert_close(out, sentinel)

    # (b) Axial RoPE with dynamic coords or InferenceCache invokes dispatch_kernel cleanly.
    liger_mod = types.ModuleType("liger_kernel")
    liger_tf = types.ModuleType("liger_kernel.transformers")
    liger_func = types.ModuleType("liger_kernel.transformers.functional")
    liger_func.liger_rotary_pos_emb = lambda q, k, cos, sin: (q, k)
    _install_fake_package(monkeypatch, {
        "liger_kernel": liger_mod,
        "liger_kernel.transformers": liger_tf,
        "liger_kernel.transformers.functional": liger_func,
    })
    liger = get_provider("liger")
    _patch_cuda_capability(monkeypatch, liger, sm=(8, 6))

    rope_axial = RoPE(heads=2)
    x = torch.randn(2, 6, 16)
    coords = torch.arange(6, dtype=torch.float32).view(1, 6, 1).expand(2, 6, 1)

    configure_kernels(rope_axial, backend="auto")
    _ = rope_axial(x, coords=coords)
    assert rope_axial._hndl_kernel_provider == "reference"
    assert "coords" in (rope_axial._hndl_kernel_fallback_reason or "")

    configure_kernels(rope_axial, backend="liger")
    with pytest.raises(RuntimeError, match="coords"):
        _ = rope_axial(x, coords=coords)

    # Cache path under auto + explicit liger
    plan = resolve("rope(heads=2, name='r')", input_shape=("B", 6, 16), output_shape=("B", 6, 16))
    net = build(plan, device="cpu", initialization_seed=1).eval()
    configure_kernels(net, backend="auto")
    cache_auto = InferenceCache(max_seq_len=16)
    with torch.no_grad():
        _ = net(x[:, :2], cache=cache_auto)
    assert net.nodes.n_r._hndl_kernel_provider == "reference"
    assert "cache" in (net.nodes.n_r._hndl_kernel_fallback_reason or "")

    configure_kernels(net, backend="liger")
    cache_strict = InferenceCache(max_seq_len=16)
    with torch.no_grad(), pytest.raises(RuntimeError, match="cache"):
        _ = net(x[:, :2], cache=cache_strict)


def test_optional_kwarg_guards_prevent_silent_drops(monkeypatch):
    # 1. FlashAttn lacking softmax_scale must NOT silently drop SDPA(qk_scale=0.5).
    fa_mod = types.ModuleType("flash_attn")
    fa_mod.flash_attn_func = lambda q, k, v, causal=False: _ref_attention_bthd(q, k, v, causal=causal)
    _install_fake_package(monkeypatch, {
        "flash_attn": fa_mod,
        "flash_attn.cute": None,
        "flash_attn.cute.interface": None,
        "flash_attn_interface": None,
        "flashinfer": None,
    })
    fa_provider = get_provider("flash_attn")
    _patch_cuda_capability(monkeypatch, fa_provider, sm=(8, 6))

    sdpa_scaled = SDPA(heads=4, kv_heads=2, causal=True, qk_scale=0.5)
    q = torch.randn(2, 6, 64, dtype=torch.bfloat16)
    k = torch.randn(2, 6, 32, dtype=torch.bfloat16)
    v = torch.randn(2, 6, 32, dtype=torch.bfloat16)
    configure_kernels(sdpa_scaled, backend="reference")
    ref_scaled = sdpa_scaled(q, k, v)
    configure_kernels(sdpa_scaled, backend="auto")
    auto_scaled = sdpa_scaled(q, k, v)
    assert sdpa_scaled._hndl_kernel_provider == "reference"
    assert "softmax_scale" in (sdpa_scaled._hndl_kernel_fallback_reason or "")
    torch.testing.assert_close(auto_scaled, ref_scaled)

    configure_kernels(sdpa_scaled, backend="flash_attn")
    with pytest.raises(RuntimeError, match="softmax_scale"):
        _ = sdpa_scaled(q, k, v)

    # 2. FlashInfer lacking logits_soft_cap / window_left / sm_scale must fall back cleanly.
    fi_mod = types.ModuleType("flashinfer")
    fi_mod.single_prefill_with_kv_cache = lambda q, k, v, causal=False: _ref_attention_bthd(
        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), causal=causal
    ).squeeze(0)
    _install_fake_package(monkeypatch, {"flashinfer": fi_mod, "flash_attn": None})
    fi_provider = get_provider("flashinfer")
    _patch_cuda_capability(monkeypatch, fi_provider, sm=(8, 6))

    q64 = torch.randn(2, 6, 256, dtype=torch.bfloat16)
    k64 = torch.randn(2, 6, 128, dtype=torch.bfloat16)
    v64 = torch.randn(2, 6, 128, dtype=torch.bfloat16)
    for sdpa_case, expected_kw in (
        (SDPA(heads=4, kv_heads=2, causal=True, logit_softcap=5.0), "logits_soft_cap"),
        (SDPA(heads=4, kv_heads=2, causal=True, window_size=4), "window_left"),
        (SDPA(heads=4, kv_heads=2, causal=True, qk_scale=0.5), "sm_scale"),
    ):
        with torch.no_grad():
            configure_kernels(sdpa_case, backend="reference")
            ref_val = sdpa_case(q64, k64, v64)
            configure_kernels(sdpa_case, backend="auto")
            auto_val = sdpa_case(q64, k64, v64)
            assert sdpa_case._hndl_kernel_provider == "reference"
            assert expected_kw in (sdpa_case._hndl_kernel_fallback_reason or "")
            torch.testing.assert_close(auto_val, ref_val)
            configure_kernels(sdpa_case, backend="flashinfer")
            with pytest.raises(RuntimeError, match=expected_kw):
                _ = sdpa_case(q64, k64, v64)

    # 3. FLA lacking normalize=False or scale=1.0 must NOT silently double-normalize or mis-scale!
    fla_mod = types.ModuleType("fla")
    fla_ops = types.ModuleType("fla.ops")
    fla_la = types.ModuleType("fla.ops.linear_attn")
    fla_dr = types.ModuleType("fla.ops.delta_rule")
    fla_la.chunk_linear_attn = lambda q, k, v: q  # missing scale & normalize kwargs!
    fla_dr.chunk_delta_rule = lambda q, k, v, beta: q  # missing scale kwarg!
    _install_fake_package(monkeypatch, {
        "fla": fla_mod,
        "fla.ops": fla_ops,
        "fla.ops.linear_attn": fla_la,
        "fla.ops.delta_rule": fla_dr,
        "fla.ops.gla": None,
    })
    fla_provider = get_provider("fla")
    _patch_cuda_capability(monkeypatch, fla_provider, sm=(8, 6))

    la = LinearAttention(heads=4, head_dim=8, causal=True, D=32)
    x_la = torch.randn(2, 6, 32)
    configure_kernels(la, backend="reference")
    ref_la = la(x_la)
    configure_kernels(la, backend="auto")
    auto_la = la(x_la)
    assert la._hndl_kernel_provider == "reference"
    assert "normalize" in (la._hndl_kernel_fallback_reason or "")
    torch.testing.assert_close(auto_la, ref_la)

    ds = DeltaScan(heads=2, head_dim=8, chunk_size=4)
    configure_kernels(ds, backend="auto")
    _ = ds(torch.randn(2, 6, 16), torch.randn(2, 6, 16), torch.randn(2, 6, 16), torch.sigmoid(torch.randn(2, 6, 2)))
    assert ds._hndl_kernel_provider == "reference"
    assert "scale" in (ds._hndl_kernel_fallback_reason or "")


def test_helion_once_differentiable_parallel_tile_order_and_mixed_dtype_guards(monkeypatch):
    # (a) Reversed tile order verifies parallel CTA grid independence in rms_norm_bwd_dw.
    reset_helion_kernel_cache()
    helion_pkgs = _make_fake_helion()
    orig_tile = helion_pkgs["helion.language"].tile
    helion_pkgs["helion.language"].tile = lambda sizes, block_size=3: reversed(list(orig_tile(sizes, block_size=block_size)))
    _install_fake_package(monkeypatch, helion_pkgs)

    helion_provider = get_provider("helion")
    _patch_cuda_capability(monkeypatch, helion_provider, sm=(8, 6))

    rn = RMSNorm(eps=1e-6, affine=True, D=19, zero_centered=True)
    x = torch.randn(3, 5, 19, requires_grad=True)
    configure_kernels(rn, backend="reference")
    ref_out = rn(x)
    ref_gx, ref_gw = torch.autograd.grad(ref_out.square().mean(), [x, rn.weight])

    configure_kernels(rn, backend="helion")
    out = rn(x)
    gx, gw = torch.autograd.grad(out.square().mean(), [x, rn.weight])
    assert rn._hndl_kernel_provider == "helion"
    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gx, ref_gx, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gw, ref_gw, rtol=1e-5, atol=1e-5)

    # (b) @once_differentiable: raw create_graph=True fails loudly instead of silently detaching.
    out_2nd = rn(x)
    (gx_2nd,) = torch.autograd.grad(out_2nd.square().mean(), [x], create_graph=True)
    with pytest.raises(RuntimeError):
        torch.autograd.grad(gx_2nd.sum(), [x])

    sg = SwiGLU(hidden=24, bias=False, D=19)
    configure_kernels(sg, backend="helion")
    out_sg = sg(x)
    (gx_sg,) = torch.autograd.grad(out_sg.square().mean(), [x], create_graph=True)
    with pytest.raises(RuntimeError):
        torch.autograd.grad(gx_sg.sum(), [x])

    # (c) Mixed input/weight dtypes (e.g. bf16 x + fp32 weight) fall back across Helion, Liger, Quack.
    rn_fp32 = RMSNorm(eps=1e-6, affine=True, D=16)  # fp32 weight
    x_bf16 = torch.randn(2, 4, 16, dtype=torch.bfloat16)
    configure_kernels(rn_fp32, backend="reference")
    ref_mixed = rn_fp32(x_bf16)
    configure_kernels(rn_fp32, backend="auto")
    out_mixed = rn_fp32(x_bf16)
    assert rn_fp32._hndl_kernel_provider == "reference"
    assert "matching" in (rn_fp32._hndl_kernel_fallback_reason or "")
    assert out_mixed.dtype == ref_mixed.dtype
    torch.testing.assert_close(out_mixed, ref_mixed)

    ln_fp32 = LayerNorm(eps=1e-5, affine=True, D=16, bias=True)
    ctx_ln_mixed = build_kernel_context(
        "layer_norm",
        tensors=(x_bf16, ln_fp32.weight, ln_fp32.bias),
        kwargs={"eps": 1e-5},
        device="cuda:0",
        sm_capability=(9, 0),
    )
    ok_l, reason_l = get_provider("liger").supports("layer_norm", ctx_ln_mixed)
    assert not ok_l and "matching" in (reason_l or "")
    ok_q, reason_q = get_provider("quack").supports("layer_norm", ctx_ln_mixed)
    assert not ok_q and "matching" in (reason_q or "")
