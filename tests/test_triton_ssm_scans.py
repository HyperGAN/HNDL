"""Exhaustive training parity, edge-case, fallback, compile, and zero-sync suite
for built-in Triton 3.9 fused chunked SSM/linear-attention scans:

- ``mamba2`` (SSD chunkwise fused scan)
- ``mamba3`` (exponential-trapezoidal + 2x2 rotational + rank-R MIMO scan)
- ``delta_scan`` (chunkwise WY scan: none/head/channel decay, decoupled dims)
- ``gated_delta_attention`` (GDN head decay & KDA channel decay)
"""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch
from torch.autograd import forward_ad
from torch.nn import functional as F

from hndl import resolve, resolve_file
from hndl.kernels import configure_scan_backend, get_scan_backend, prepare_fused_scans
from hndl.operators.delta_scan import DeltaScan, _reference as delta_scan_ref
from hndl.operators.gated_delta_attention import (
    GatedDeltaAttention,
    _reference as gda_ref,
)
from hndl.operators.mamba2 import Mamba2, _reference as mamba2_ref
from hndl.operators.mamba3 import Mamba3, _reference as mamba3_ref
from hndl.torch import InferenceCache, build

CUDA_AVAILABLE = torch.cuda.is_available()
NEED_CUDA = pytest.mark.skipif(not CUDA_AVAILABLE, reason="Triton fused scans require CUDA")


@pytest.fixture(autouse=True)
def _restore_scan_backend():
    prev = configure_scan_backend("auto")
    try:
        yield
    finally:
        configure_scan_backend(prev)


def _tols(dtype: torch.dtype, *, grad: bool = False, param: bool = False) -> tuple[float, float]:
    if dtype == torch.float32:
        if param:
            return 5e-4, 5e-4
        if grad:
            return 3e-4, 3e-4
        return 1e-4, 1e-4
    if dtype == torch.float16:
        if param:
            return 4e-2, 4e-2
        if grad:
            return 2e-2, 2e-2
        return 1.5e-2, 1.5e-2
    # bfloat16
    if param:
        return 8e-2, 8e-2
    if grad:
        return 5e-2, 5e-2
    return 4e-2, 4e-2


def _assert_all_param_grads_close(mod_tri, mod_ref, dtype: torch.dtype, label: str = ""):
    atol, rtol = _tols(dtype, param=True)
    for (n1, p1), (n2, p2) in zip(mod_tri.named_parameters(), mod_ref.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None, f"{label} missing grad on {n1}"
        assert p1.grad.isfinite().all(), f"{label} non-finite grad on {n1}"
        torch.testing.assert_close(p1.grad, p2.grad, atol=atol, rtol=rtol, msg=f"{label} grad mismatch in {n1}")


# ---------------------------------------------------------------------------
# 1. Torch-free import & Backend Configuration API
# ---------------------------------------------------------------------------


def test_import_hndl_remains_torch_and_triton_free():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, hndl; assert 'torch' not in sys.modules and 'triton' not in sys.modules",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


def test_backend_configuration_api_and_cpu_fallback():
    assert get_scan_backend() == "auto"
    prev = configure_scan_backend("reference")
    assert prev == "auto"
    assert get_scan_backend() == "reference"

    with pytest.raises(ValueError, match="scan backend"):
        configure_scan_backend("invalid_backend")

    m2 = Mamba2(d_model=16, d_state=8, heads=2, head_dim=16, chunk_size=8)
    m3 = Mamba3(d_model=16, d_state=8, heads=2, mimo_rank=2, rotary_state=True, chunk_size=8)
    ds = DeltaScan(heads=2, head_dim=8, v_head_dim=8, chunk_size=8)
    gda = GatedDeltaAttention(heads=2, head_dim=8, decay_kind="head", chunk_size=8, D=16)

    container = torch.nn.Sequential(m2, m3, gda)
    prepare_fused_scans(container, backend="auto")
    assert m2._hndl_scan_backend == "auto"
    assert m3._hndl_scan_backend == "auto"
    assert gda._hndl_scan_backend == "auto"

    # CPU always transparently falls back under "auto"
    x = torch.randn(2, 9, 16, requires_grad=True)
    for mod in (m2, m3, gda):
        y = mod(x)
        assert y.shape == (2, 9, 16) and y.isfinite().all()
        assert mod._hndl_scan_backend_used == "reference"
        assert "non-CUDA" in mod._hndl_scan_fallback_reason

    q = torch.randn(2, 9, 16)
    k = torch.randn(2, 9, 16)
    v = torch.randn(2, 9, 16)
    beta = torch.sigmoid(torch.randn(2, 9, 2))
    out_ds = ds(q, k, v, beta)
    assert out_ds.shape == (2, 9, 16)
    assert ds._hndl_scan_backend_used == "reference"

    # Explicit "triton" raises cleanly on CPU
    m2.configure_scan_backend("triton")
    with pytest.raises(RuntimeError, match="Triton fused scan kernel is unavailable"):
        m2(x)

    # Invalid backend rejected on module method
    with pytest.raises(ValueError, match="scan backend"):
        ds.configure_scan_backend("bogus")


# ---------------------------------------------------------------------------
# 2. Mamba-2 Forward + ALL Input/Param Gradient Parity vs _reference
# ---------------------------------------------------------------------------


@NEED_CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("T", [1, 7, 16, 33, 64, 130, 256])
def test_mamba2_triton_parity_vs_reference(dtype, T):
    torch.manual_seed(100 + T)
    mod_tri = Mamba2(d_model=32, d_state=16, heads=4, head_dim=16, chunk_size=32).to("cuda", dtype=dtype)
    mod_ref = Mamba2(d_model=32, d_state=16, heads=4, head_dim=16, chunk_size=32).to("cuda", dtype=dtype)
    mod_ref.load_state_dict(mod_tri.state_dict())

    x1 = torch.randn(2, T, 32, device="cuda", dtype=dtype, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    y1 = mod_tri(x1)
    y2 = mamba2_ref(mod_ref)(x2)

    expected_backend = "reference" if T == 1 else "triton"
    assert mod_tri._hndl_scan_backend_used == expected_backend
    assert y1.dtype == dtype and y1.isfinite().all()

    atol, rtol = _tols(dtype)
    torch.testing.assert_close(y1, y2, atol=atol, rtol=rtol)

    g = torch.randn_like(y1) / (y1.numel() ** 0.5)
    y1.backward(g)
    y2.backward(g)

    gatol, grtol = _tols(dtype, grad=True)
    torch.testing.assert_close(x1.grad, x2.grad, atol=gatol, rtol=grtol)
    _assert_all_param_grads_close(mod_tri, mod_ref, dtype, f"mamba2 {dtype} T={T}")


@NEED_CUDA
@pytest.mark.parametrize("head_dim,d_state,d_conv,bias", [(15, 15, 4, True), (63, 33, 0, False)])
def test_mamba2_triton_odd_dims_and_extreme_decay(head_dim, d_state, d_conv, bias):
    torch.manual_seed(202)
    heads = 2
    d_model = (heads * head_dim) // 2
    mod_tri = Mamba2(
        d_model=d_model, d_state=d_state, d_conv=d_conv, expand=2, heads=heads, head_dim=head_dim, chunk_size=16, bias=bias
    ).to("cuda")
    mod_ref = Mamba2(
        d_model=d_model, d_state=d_state, d_conv=d_conv, expand=2, heads=heads, head_dim=head_dim, chunk_size=16, bias=bias
    ).to("cuda")
    mod_ref.load_state_dict(mod_tri.state_dict())

    x1 = torch.randn(2, 71, d_model, device="cuda", requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1 = mod_tri(x1)
    y2 = mamba2_ref(mod_ref)(x2)
    assert mod_tri._hndl_scan_backend_used == "triton"
    torch.testing.assert_close(y1, y2, atol=2e-4, rtol=2e-4)

    g = torch.randn_like(y1) / (y1.numel() ** 0.5)
    y1.backward(g)
    y2.backward(g)
    torch.testing.assert_close(x1.grad, x2.grad, atol=4e-4, rtol=4e-4)
    _assert_all_param_grads_close(mod_tri, mod_ref, torch.float32, "mamba2 odd")

    # Extreme decay stability (A_log = 50.0)
    with torch.no_grad():
        mod_tri.A_log.fill_(50.0)
    mod_tri.zero_grad()
    x_ext = torch.randn(2, 67, d_model, device="cuda", requires_grad=True)
    y_ext = mod_tri(x_ext)
    assert y_ext.isfinite().all()
    y_ext.square().mean().backward()
    assert x_ext.grad.isfinite().all()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in mod_tri.parameters())


# ---------------------------------------------------------------------------
# 3. Mamba-3 Forward + ALL Input/Param Gradient Parity vs _reference
# ---------------------------------------------------------------------------


@NEED_CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("mimo_rank", [1, 2])
@pytest.mark.parametrize("rotary_state", [True, False])
@pytest.mark.parametrize("T", [1, 7, 16, 33, 64, 130])
def test_mamba3_triton_parity_vs_reference(dtype, mimo_rank, rotary_state, T):
    torch.manual_seed(300 + T + 17 * mimo_rank)
    mod_tri = Mamba3(
        d_model=32,
        d_state=16,
        expand=2,
        heads=4,
        mimo_rank=mimo_rank,
        rotary_state=rotary_state,
        chunk_size=16,
    ).to("cuda", dtype=dtype)
    mod_ref = Mamba3(
        d_model=32,
        d_state=16,
        expand=2,
        heads=4,
        mimo_rank=mimo_rank,
        rotary_state=rotary_state,
        chunk_size=16,
    ).to("cuda", dtype=dtype)
    mod_ref.load_state_dict(mod_tri.state_dict())

    x1 = torch.randn(2, T, 32, device="cuda", dtype=dtype, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    y1 = mod_tri(x1)
    y2 = mamba3_ref(mod_ref)(x2)

    expected_backend = "reference" if T == 1 else "triton"
    assert mod_tri._hndl_scan_backend_used == expected_backend
    assert y1.dtype == dtype and y1.isfinite().all()

    atol, rtol = _tols(dtype)
    torch.testing.assert_close(y1, y2, atol=atol, rtol=rtol)

    g = torch.randn_like(y1) / (y1.numel() ** 0.5)
    y1.backward(g)
    y2.backward(g)

    gatol, grtol = _tols(dtype, grad=True)
    torch.testing.assert_close(x1.grad, x2.grad, atol=gatol, rtol=grtol)
    _assert_all_param_grads_close(mod_tri, mod_ref, dtype, f"mamba3 {dtype} R={mimo_rank} rot={rotary_state} T={T}")


@NEED_CUDA
def test_mamba3_triton_t256_rank4_odd_dims_and_extreme_decay():
    torch.manual_seed(355)
    # T=256 with mimo_rank=2 rotary
    m1 = Mamba3(d_model=32, d_state=16, expand=2, heads=4, mimo_rank=2, rotary_state=True, chunk_size=32).to(
        "cuda", dtype=torch.bfloat16
    )
    m2 = Mamba3(d_model=32, d_state=16, expand=2, heads=4, mimo_rank=2, rotary_state=True, chunk_size=32).to(
        "cuda", dtype=torch.bfloat16
    )
    m2.load_state_dict(m1.state_dict())
    x1 = torch.randn(2, 256, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1 = m1(x1)
    y2 = mamba3_ref(m2)(x2)
    assert m1._hndl_scan_backend_used == "triton"
    torch.testing.assert_close(y1, y2, atol=4e-2, rtol=4e-2)
    g = torch.randn_like(y1) / (y1.numel() ** 0.5)
    y1.backward(g)
    y2.backward(g)
    torch.testing.assert_close(x1.grad, x2.grad, atol=6e-2, rtol=6e-2)
    _assert_all_param_grads_close(m1, m2, torch.bfloat16, "mamba3 T=256 bf16")

    # Odd head_dim=15, odd d_state=15 (non-rotary), mimo_rank=4
    mo1 = Mamba3(d_model=30, d_state=15, heads=2, head_dim=15, mimo_rank=4, rotary_state=False, chunk_size=16).to("cuda")
    mo2 = Mamba3(d_model=30, d_state=15, heads=2, head_dim=15, mimo_rank=4, rotary_state=False, chunk_size=16).to("cuda")
    mo2.load_state_dict(mo1.state_dict())
    xo1 = torch.randn(2, 37, 30, device="cuda", requires_grad=True)
    xo2 = xo1.detach().clone().requires_grad_(True)
    yo1 = mo1(xo1)
    yo2 = mamba3_ref(mo2)(xo2)
    assert mo1._hndl_scan_backend_used == "triton"
    torch.testing.assert_close(yo1, yo2, atol=2e-4, rtol=2e-4)
    go = torch.randn_like(yo1) / (yo1.numel() ** 0.5)
    yo1.backward(go)
    yo2.backward(go)
    torch.testing.assert_close(xo1.grad, xo2.grad, atol=4e-4, rtol=4e-4)
    _assert_all_param_grads_close(mo1, mo2, torch.float32, "mamba3 odd R=4")

    # Extreme decay stability A_log = 50.0
    with torch.no_grad():
        mo1.A_log.fill_(50.0)
    mo1.zero_grad()
    x_ext = torch.randn(2, 67, 30, device="cuda", requires_grad=True)
    y_ext = mo1(x_ext)
    assert y_ext.isfinite().all()
    y_ext.square().mean().backward()
    assert x_ext.grad.isfinite().all()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in mo1.parameters())


# ---------------------------------------------------------------------------
# 4. DeltaScan Forward + ALL Input Gradient Parity vs _reference
# ---------------------------------------------------------------------------


@NEED_CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("decay_mode", ["none", "head", "channel"])
@pytest.mark.parametrize("T", [1, 7, 16, 33, 64, 130, 256])
def test_delta_scan_triton_parity_vs_reference_decoupled_dims(dtype, decay_mode, T):
    torch.manual_seed(400 + T)
    b, h, d_k, d_v = 2, 3, 24, 40  # Decoupled non-power-of-2 head_dim != v_head_dim
    mod = DeltaScan(heads=h, head_dim=d_k, v_head_dim=d_v, chunk_size=32).to("cuda")
    ref = delta_scan_ref(mod)

    q0 = F.normalize(torch.randn(b, T, h, d_k, device="cuda", dtype=dtype), p=2.0, dim=-1).reshape(b, T, h * d_k)
    k0 = F.normalize(torch.randn(b, T, h, d_k, device="cuda", dtype=dtype), p=2.0, dim=-1).reshape(b, T, h * d_k)
    v0 = torch.randn(b, T, h * d_v, device="cuda", dtype=dtype)
    beta0 = (2.0 * torch.sigmoid(torch.randn(b, T, h, device="cuda", dtype=dtype))).to(dtype)
    if decay_mode == "head":
        ld0 = (-F.softplus(torch.randn(b, T, h, device="cuda", dtype=dtype))).to(dtype)
    elif decay_mode == "channel":
        ld0 = (-F.softplus(torch.randn(b, T, h * d_k, device="cuda", dtype=dtype))).to(dtype)
    else:
        ld0 = None

    q1, k1, v1, b1 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, beta0)]
    q2, k2, v2, b2 = [t.clone().requires_grad_(True) for t in (q0, k0, v0, beta0)]
    ld1 = ld0.clone().requires_grad_(True) if ld0 is not None else None
    ld2 = ld0.clone().requires_grad_(True) if ld0 is not None else None

    y1 = mod(q1, k1, v1, b1, ld1)
    y2 = ref(q2, k2, v2, b2, ld2)

    expected_backend = "reference" if T == 1 else "triton"
    assert mod._hndl_scan_backend_used == expected_backend
    assert y1.dtype == dtype and y1.isfinite().all()

    atol, rtol = _tols(dtype)
    torch.testing.assert_close(y1, y2, atol=atol, rtol=rtol)

    g = torch.randn_like(y1) / (y1.numel() ** 0.5)
    y1.backward(g)
    y2.backward(g)

    gatol, grtol = _tols(dtype, grad=True)
    for name, g1, g2 in (("q", q1.grad, q2.grad), ("k", k1.grad, k2.grad), ("v", v1.grad, v2.grad), ("beta", b1.grad, b2.grad)):
        torch.testing.assert_close(g1, g2, atol=gatol, rtol=grtol, msg=f"delta_scan {dtype} {decay_mode} T={T} {name}")
    if ld1 is not None:
        torch.testing.assert_close(ld1.grad, ld2.grad, atol=gatol, rtol=grtol, msg=f"delta_scan {dtype} {decay_mode} T={T} ld")


@NEED_CUDA
@pytest.mark.parametrize("d_k,d_v", [(15, 23), (63, 130), (128, 64)])
def test_delta_scan_odd_and_large_decoupled_dims_and_extreme_channel_span(d_k, d_v):
    torch.manual_seed(455)
    b, t, h = 2, 70, 2
    mod = DeltaScan(heads=h, head_dim=d_k, v_head_dim=d_v, chunk_size=32).to("cuda")
    ref = delta_scan_ref(mod)

    q0 = F.normalize(torch.randn(b, t, h, d_k, device="cuda"), dim=-1).reshape(b, t, h * d_k)
    k0 = F.normalize(torch.randn(b, t, h, d_k, device="cuda"), dim=-1).reshape(b, t, h * d_k)
    v0 = torch.randn(b, t, h * d_v, device="cuda")
    b0 = 2.0 * torch.sigmoid(torch.randn(b, t, h, device="cuda"))
    # Mix normal and extreme negative decay (span > 150 within a 64-token chunk!) to exercise on-device overflow-safe path.
    ld0 = -F.softplus(torch.randn(b, t, h * d_k, device="cuda")) * 4.0

    q1, k1, v1, bt1, ld1 = [x.clone().requires_grad_(True) for x in (q0, k0, v0, b0, ld0)]
    q2, k2, v2, bt2, ld2 = [x.clone().requires_grad_(True) for x in (q0, k0, v0, b0, ld0)]

    y1 = mod(q1, k1, v1, bt1, ld1)
    y2 = ref(q2, k2, v2, bt2, ld2)
    assert mod._hndl_scan_backend_used == "triton"
    torch.testing.assert_close(y1, y2, atol=2e-4, rtol=2e-4)

    g = torch.randn_like(y1) / (y1.numel() ** 0.5)
    y1.backward(g)
    y2.backward(g)
    for t1, t2 in ((q1, q2), (k1, k2), (v1, v2), (bt1, bt2), (ld1, ld2)):
        assert t1.grad.isfinite().all()
        torch.testing.assert_close(t1.grad, t2.grad, atol=5e-4, rtol=5e-4)


@NEED_CUDA
def test_delta_scan_unnormalized_fp32_on_device_fp64_fallback_zero_sync():
    """Unnormalized fp32 inputs with |beta|*||k||^2 > 2.5 trigger on-device fp64 without host sync."""
    torch.manual_seed(488)
    mod = DeltaScan(heads=2, head_dim=16, v_head_dim=16, chunk_size=8).to("cuda")
    ref = delta_scan_ref(mod)
    q1 = torch.randn(2, 16, 32, device="cuda", requires_grad=True)
    k1 = torch.randn(2, 16, 32, device="cuda", requires_grad=True)
    v1 = torch.randn(2, 16, 32, device="cuda", requires_grad=True)
    b1 = torch.randn(2, 16, 2, device="cuda", requires_grad=True)
    ld1 = torch.randn(2, 16, 32, device="cuda", requires_grad=True)
    q2, k2, v2, b2, ld2 = [t.detach().clone().requires_grad_(True) for t in (q1, k1, v1, b1, ld1)]

    # Warmup JIT before enabling sync error mode
    y_w = mod(q1, k1, v1, b1, ld1)
    y_w.square().mean().backward()
    for t in (q1, k1, v1, b1, ld1):
        t.grad = None

    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        y1 = mod(q1, k1, v1, b1, ld1)
        y1.square().mean().backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")

    y2 = ref(q2, k2, v2, b2, ld2)
    y2.square().mean().backward()
    torch.testing.assert_close(y1, y2, atol=1e-4, rtol=1e-4)
    for t1, t2 in ((q1, q2), (k1, k2), (v1, v2), (b1, b2), (ld1, ld2)):
        torch.testing.assert_close(t1.grad, t2.grad, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 5. GatedDeltaAttention (GDN / KDA) Forward + ALL Param Gradient Parity
# ---------------------------------------------------------------------------


@NEED_CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("decay_kind", ["head", "channel"])
@pytest.mark.parametrize("T", [1, 7, 16, 33, 64, 130, 256])
def test_gated_delta_attention_triton_parity_vs_reference(dtype, decay_kind, T):
    torch.manual_seed(500 + T)
    mod_tri = GatedDeltaAttention(
        heads=2,
        v_heads=4,
        head_dim=16,
        decay_kind=decay_kind,
        output_gate_act="silu",
        dt_bias=True,
        conv_size=4,
        chunk_size=32,
        D=64,
    ).to("cuda", dtype=dtype)
    mod_ref = GatedDeltaAttention(
        heads=2,
        v_heads=4,
        head_dim=16,
        decay_kind=decay_kind,
        output_gate_act="silu",
        dt_bias=True,
        conv_size=4,
        chunk_size=32,
        D=64,
    ).to("cuda", dtype=dtype)
    mod_ref.load_state_dict(mod_tri.state_dict())

    x1 = torch.randn(2, T, 64, device="cuda", dtype=dtype, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    y1 = mod_tri(x1)
    y2 = gda_ref(mod_ref)(x2)

    expected_backend = "reference" if T == 1 else "triton"
    assert mod_tri._hndl_scan_backend_used == expected_backend
    assert y1.dtype == dtype and y1.isfinite().all()

    atol, rtol = _tols(dtype)
    torch.testing.assert_close(y1, y2, atol=atol, rtol=rtol)

    g = torch.randn_like(y1) / (y1.numel() ** 0.5)
    y1.backward(g)
    y2.backward(g)

    gatol, grtol = _tols(dtype, grad=True)
    torch.testing.assert_close(x1.grad, x2.grad, atol=gatol, rtol=grtol)
    _assert_all_param_grads_close(mod_tri, mod_ref, dtype, f"gda {dtype} {decay_kind} T={T}")


@NEED_CUDA
@pytest.mark.parametrize("decay_kind", ["head", "channel"])
def test_gated_delta_attention_odd_head_dim_and_extreme_decay(decay_kind):
    torch.manual_seed(555)
    mod_tri = GatedDeltaAttention(heads=2, head_dim=63, decay_kind=decay_kind, conv_size=0, chunk_size=32, D=126).to("cuda")
    mod_ref = GatedDeltaAttention(heads=2, head_dim=63, decay_kind=decay_kind, conv_size=0, chunk_size=32, D=126).to("cuda")
    mod_ref.load_state_dict(mod_tri.state_dict())

    x1 = torch.randn(2, 69, 126, device="cuda", requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1 = mod_tri(x1)
    y2 = gda_ref(mod_ref)(x2)
    assert mod_tri._hndl_scan_backend_used == "triton"
    torch.testing.assert_close(y1, y2, atol=2e-4, rtol=2e-4)
    g = torch.randn_like(y1) / (y1.numel() ** 0.5)
    y1.backward(g)
    y2.backward(g)
    torch.testing.assert_close(x1.grad, x2.grad, atol=4e-4, rtol=4e-4)
    _assert_all_param_grads_close(mod_tri, mod_ref, torch.float32, f"gda odd {decay_kind}")

    # Extreme decay A_log = 50.0 (both head & channel span > 70 -> on-device overflow-safe path, zero host sync!)
    with torch.no_grad():
        mod_tri.A_log.fill_(50.0)
    mod_tri.zero_grad()
    x_ext = torch.randn(2, 70, 126, device="cuda", requires_grad=True)
    # Warmup
    mod_tri(x_ext).square().mean().backward()
    mod_tri.zero_grad()
    x_ext.grad = None
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        y_ext = mod_tri(x_ext)
        y_ext.square().mean().backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert y_ext.isfinite().all()
    assert x_ext.grad.isfinite().all()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in mod_tri.parameters())


# ---------------------------------------------------------------------------
# 6. Zero-Sync CUDA Verification Across All 4 Operators
# ---------------------------------------------------------------------------


@NEED_CUDA
def test_all_four_operators_zero_host_sync_training():
    torch.manual_seed(600)
    m2 = Mamba2(d_model=64, d_state=32, heads=4, head_dim=32, chunk_size=64).to("cuda", dtype=torch.bfloat16)
    m3 = Mamba3(d_model=64, d_state=16, expand=2, heads=4, mimo_rank=2, rotary_state=True, chunk_size=64).to(
        "cuda", dtype=torch.bfloat16
    )
    gda_h = GatedDeltaAttention(heads=4, head_dim=16, decay_kind="head", chunk_size=64, D=64).to(
        "cuda", dtype=torch.bfloat16
    )
    gda_c = GatedDeltaAttention(heads=4, head_dim=16, decay_kind="channel", chunk_size=64, D=64).to(
        "cuda", dtype=torch.bfloat16
    )
    ds = DeltaScan(heads=4, head_dim=16, v_head_dim=24, chunk_size=64).to("cuda")

    x = torch.randn(2, 130, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q = F.normalize(torch.randn(2, 130, 4, 16, device="cuda"), dim=-1).reshape(2, 130, 64).requires_grad_(True)
    k = F.normalize(torch.randn(2, 130, 4, 16, device="cuda"), dim=-1).reshape(2, 130, 64).requires_grad_(True)
    v = torch.randn(2, 130, 96, device="cuda", requires_grad=True)
    beta = (2.0 * torch.sigmoid(torch.randn(2, 130, 4, device="cuda"))).requires_grad_(True)
    ld = (-F.softplus(torch.randn(2, 130, 64, device="cuda"))).requires_grad_(True)

    # Warmup JIT compilations
    for mod in (m2, m3, gda_h, gda_c):
        mod(x).float().square().mean().backward()
        mod.zero_grad()
        x.grad = None
    ds(q, k, v, beta, ld).square().mean().backward()
    for t in (q, k, v, beta, ld):
        t.grad = None

    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for mod in (m2, m3, gda_h, gda_c):
            y = mod(x)
            y.float().square().mean().backward()
            mod.zero_grad()
            x.grad = None
        y_ds = ds(q, k, v, beta, ld)
        y_ds.square().mean().backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")


# ---------------------------------------------------------------------------
# 7. torch.compile(fullgraph=True) Training Parity + Recipes + AdamW
# ---------------------------------------------------------------------------


@NEED_CUDA
@pytest.mark.parametrize("op_name", ["mamba2", "mamba3_rot_mimo", "mamba3_real", "delta_scan_channel", "gda_head", "gda_channel"])
def test_torch_compile_fullgraph_training_parity(op_name):
    torch.manual_seed(700)
    try:
        torch._dynamo.reset()
        if op_name == "mamba2":
            m_tri = Mamba2(d_model=64, d_state=16, heads=4, head_dim=32, chunk_size=32).to("cuda", dtype=torch.bfloat16)
            m_ref = Mamba2(d_model=64, d_state=16, heads=4, head_dim=32, chunk_size=32).to("cuda", dtype=torch.bfloat16)
            m_ref.load_state_dict(m_tri.state_dict())
            m_ref.configure_scan_backend("reference")
            ins1 = (torch.randn(2, 130, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True),)
        elif op_name == "mamba3_rot_mimo":
            m_tri = Mamba3(d_model=64, d_state=16, expand=2, heads=4, mimo_rank=2, rotary_state=True, chunk_size=32).to(
                "cuda", dtype=torch.bfloat16
            )
            m_ref = Mamba3(d_model=64, d_state=16, expand=2, heads=4, mimo_rank=2, rotary_state=True, chunk_size=32).to(
                "cuda", dtype=torch.bfloat16
            )
            m_ref.load_state_dict(m_tri.state_dict())
            m_ref.configure_scan_backend("reference")
            ins1 = (torch.randn(2, 130, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True),)
        elif op_name == "mamba3_real":
            m_tri = Mamba3(d_model=64, d_state=16, expand=2, heads=4, mimo_rank=1, rotary_state=False, chunk_size=32).to(
                "cuda", dtype=torch.bfloat16
            )
            m_ref = Mamba3(d_model=64, d_state=16, expand=2, heads=4, mimo_rank=1, rotary_state=False, chunk_size=32).to(
                "cuda", dtype=torch.bfloat16
            )
            m_ref.load_state_dict(m_tri.state_dict())
            m_ref.configure_scan_backend("reference")
            ins1 = (torch.randn(2, 130, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True),)
        elif op_name == "delta_scan_channel":
            m_tri = DeltaScan(heads=4, head_dim=16, v_head_dim=24, chunk_size=32).to("cuda")
            m_ref = DeltaScan(heads=4, head_dim=16, v_head_dim=24, chunk_size=32).to("cuda").configure_scan_backend("reference")
            q = F.normalize(torch.randn(2, 130, 4, 16, device="cuda", dtype=torch.bfloat16), dim=-1).reshape(2, 130, 64)
            k = F.normalize(torch.randn(2, 130, 4, 16, device="cuda", dtype=torch.bfloat16), dim=-1).reshape(2, 130, 64)
            v = torch.randn(2, 130, 96, device="cuda", dtype=torch.bfloat16)
            beta = (2.0 * torch.sigmoid(torch.randn(2, 130, 4, device="cuda", dtype=torch.bfloat16))).to(torch.bfloat16)
            ld = (-F.softplus(torch.randn(2, 130, 64, device="cuda", dtype=torch.bfloat16))).to(torch.bfloat16)
            ins1 = tuple(t.clone().requires_grad_(True) for t in (q, k, v, beta, ld))
        else:
            dk = "head" if op_name == "gda_head" else "channel"
            m_tri = GatedDeltaAttention(heads=4, head_dim=16, decay_kind=dk, chunk_size=32, D=64).to(
                "cuda", dtype=torch.bfloat16
            )
            m_ref = GatedDeltaAttention(heads=4, head_dim=16, decay_kind=dk, chunk_size=32, D=64).to(
                "cuda", dtype=torch.bfloat16
            )
            m_ref.load_state_dict(m_tri.state_dict())
            m_ref.configure_scan_backend("reference")
            ins1 = (torch.randn(2, 130, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True),)

        ins2 = tuple(t.detach().clone().requires_grad_(True) for t in ins1)
        compiled = torch.compile(m_tri, fullgraph=True)

        y1 = compiled(*ins1)
        y2 = m_ref(*ins2)
        torch.testing.assert_close(y1, y2, atol=4e-2, rtol=4e-2)

        g = torch.randn_like(y1) / (y1.numel() ** 0.5)
        y1.backward(g)
        y2.backward(g)
        for t1, t2 in zip(ins1, ins2):
            torch.testing.assert_close(t1.grad, t2.grad, atol=6e-2, rtol=6e-2)
        _assert_all_param_grads_close(m_tri, m_ref, torch.bfloat16, f"compile {op_name}")
    finally:
        torch._dynamo.reset()


@NEED_CUDA
@pytest.mark.parametrize("recipe", ["examples/networks/mamba3_tiny.hndl", "examples/networks/qwen3_next_tiny.hndl"])
def test_recipe_full_training_and_compile_parity(recipe):
    torch.manual_seed(777)
    try:
        torch._dynamo.reset()
        plan = resolve_file(recipe, input_shape=("B", 69), output_shape=("B", 69, 256), input_dtype="int64")
        model_tri = build(plan, device="cuda", initialization_seed=17)
        model_ref = build(plan, device="cuda", initialization_seed=17)
        model_ref.load_state_dict(model_tri.state_dict())
        prepare_fused_scans(model_tri, backend="triton")
        prepare_fused_scans(model_ref, backend="reference")

        tokens = torch.randint(0, 256, (2, 69), device="cuda", dtype=torch.int64)
        opt_tri = torch.optim.AdamW(model_tri.parameters(), lr=1e-3)
        opt_ref = torch.optim.AdamW(model_ref.parameters(), lr=1e-3)

        compiled_tri = torch.compile(model_tri, fullgraph=True)
        for step in range(2):
            opt_tri.zero_grad()
            opt_ref.zero_grad()
            y1 = compiled_tri(tokens)
            y2 = model_ref(tokens)
            torch.testing.assert_close(y1, y2, atol=5e-4, rtol=5e-4, msg=f"{recipe} step {step} out")
            y1.square().mean().backward()
            y2.square().mean().backward()
            _assert_all_param_grads_close(model_tri, model_ref, torch.float32, f"{recipe} step {step}")
            opt_tri.step()
            opt_ref.step()
    finally:
        torch._dynamo.reset()


# ---------------------------------------------------------------------------
# 8. Higher-Order AD (create_graph=True, grad_block, jvp_block, fwAD),
#    CUDA Graph Capture, Non-Contiguous Inputs, Fallback & VRAM Checks
# ---------------------------------------------------------------------------


@NEED_CUDA
@pytest.mark.parametrize("op_kind", ["mamba2", "mamba3", "delta_scan_head", "delta_scan_channel", "gda_head", "gda_channel"])
def test_double_backward_create_graph_exact_2nd_order_parity(op_kind):
    """Verify raw create_graph=True produces exact 2nd-order gradients on BOTH x AND ALL parameters."""
    torch.manual_seed(800)
    if op_kind == "mamba2":
        m1 = Mamba2(d_model=16, d_state=8, heads=2, head_dim=16, chunk_size=8).to("cuda")
        m2 = Mamba2(d_model=16, d_state=8, heads=2, head_dim=16, chunk_size=8).to("cuda")
        m2.load_state_dict(m1.state_dict())
        m2.configure_scan_backend("reference")
        ins1 = (torch.randn(2, 13, 16, device="cuda", requires_grad=True),)
    elif op_kind == "mamba3":
        m1 = Mamba3(d_model=16, d_state=8, expand=2, heads=2, mimo_rank=2, rotary_state=True, chunk_size=8).to("cuda")
        m2 = Mamba3(d_model=16, d_state=8, expand=2, heads=2, mimo_rank=2, rotary_state=True, chunk_size=8).to("cuda")
        m2.load_state_dict(m1.state_dict())
        m2.configure_scan_backend("reference")
        ins1 = (torch.randn(2, 13, 16, device="cuda", requires_grad=True),)
    elif op_kind.startswith("delta_scan"):
        dk = "head" if op_kind.endswith("head") else "channel"
        m1 = DeltaScan(heads=2, head_dim=8, v_head_dim=12, chunk_size=8).to("cuda")
        m2 = DeltaScan(heads=2, head_dim=8, v_head_dim=12, chunk_size=8).to("cuda").configure_scan_backend("reference")
        q = F.normalize(torch.randn(2, 13, 2, 8, device="cuda"), dim=-1).reshape(2, 13, 16)
        k = F.normalize(torch.randn(2, 13, 2, 8, device="cuda"), dim=-1).reshape(2, 13, 16)
        v = torch.randn(2, 13, 24, device="cuda")
        b = 2.0 * torch.sigmoid(torch.randn(2, 13, 2, device="cuda"))
        ld = -F.softplus(torch.randn(2, 13, 2 if dk == "head" else 16, device="cuda"))
        ins1 = tuple(t.clone().requires_grad_(True) for t in (q, k, v, b, ld))
    else:
        dk = "head" if op_kind.endswith("head") else "channel"
        m1 = GatedDeltaAttention(heads=2, head_dim=8, decay_kind=dk, conv_size=0, chunk_size=8, D=16).to("cuda")
        m2 = GatedDeltaAttention(heads=2, head_dim=8, decay_kind=dk, conv_size=0, chunk_size=8, D=16).to("cuda")
        m2.load_state_dict(m1.state_dict())
        m2.configure_scan_backend("reference")
        ins1 = (torch.randn(2, 13, 16, device="cuda", requires_grad=True),)

    ins2 = tuple(t.detach().clone().requires_grad_(True) for t in ins1)
    y1 = m1(*ins1)
    y2 = m2(*ins2)
    w = torch.randn_like(y1)
    g1 = torch.autograd.grad((y1 * w).sum(), ins1, create_graph=True)
    g2 = torch.autograd.grad((y2 * w).sum(), ins2, create_graph=True)
    loss1 = sum(g.square().mean() for g in g1)
    loss2 = sum(g.square().mean() for g in g2)

    all1 = (*ins1, *m1.parameters())
    all2 = (*ins2, *m2.parameters())
    h1 = torch.autograd.grad(loss1, all1, allow_unused=True)
    h2 = torch.autograd.grad(loss2, all2, allow_unused=True)
    for idx, (a, b) in enumerate(zip(h1, h2)):
        if a is None and b is None:
            continue
        assert a is not None and b is not None, f"{op_kind} 2nd-order grad None mismatch at idx {idx}"
        torch.testing.assert_close(a, b, atol=2e-3, rtol=2e-3, msg=f"{op_kind} 2nd-order grad mismatch idx {idx}")


@NEED_CUDA
def test_hndl_grad_block_jvp_block_and_fwad_fallback():
    torch.manual_seed(850)
    plan_gb = resolve(
        "def energy(h):\n"
        "    return mamba3(h, d_state=8, expand=2, heads=2, mimo_rank=2, rotary_state=True, chunk_size=8)\n"
        "val, gx = input_grad(energy, x)\n"
        "add(val, gx)",
        input_shape=("B", 13, 16),
        output_shape=("B", 13, 16),
    )
    m_gb = build(plan_gb, device="cuda", initialization_seed=5)
    m_gb_ref = build(plan_gb, device="cuda", initialization_seed=5)
    m_gb_ref.load_state_dict(m_gb.state_dict())
    prepare_fused_scans(m_gb_ref, backend="reference")

    x1 = torch.randn(2, 13, 16, device="cuda", requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1 = m_gb(x1)
    y2 = m_gb_ref(x2)
    assert m_gb["n0"].fn[0]._hndl_scan_backend_used == "reference"
    torch.testing.assert_close(y1, y2, atol=2e-4, rtol=2e-4)
    y1.square().mean().backward()
    y2.square().mean().backward()
    torch.testing.assert_close(x1.grad, x2.grad, atol=5e-4, rtol=5e-4)
    _assert_all_param_grads_close(m_gb, m_gb_ref, torch.float32, "grad_block mamba3")

    # jvp_block fallback
    plan_jvp = resolve(
        "def body(h):\n"
        "    return mamba2(h, d_state=8, heads=2, head_dim=16, chunk_size=8)\n"
        "t = zeros_like(x)\n"
        "val, dout = jvp(body, x, t)\n"
        "add(val, dout)",
        input_shape=("B", 13, 16),
        output_shape=("B", 13, 16),
    )
    m_jvp = build(plan_jvp, device="cuda", initialization_seed=7)
    x_j = torch.randn(2, 13, 16, device="cuda", requires_grad=True)
    y_j = m_jvp(x_j)
    assert y_j.isfinite().all()
    y_j.square().mean().backward()
    assert x_j.grad.isfinite().all()

    # Direct forward_ad dual_level on CUDA fp32
    mod = GatedDeltaAttention(heads=2, head_dim=8, decay_kind="channel", conv_size=0, chunk_size=8, D=16).to("cuda")
    primal = torch.randn(2, 13, 16, device="cuda")
    tangent = torch.randn_like(primal)
    with forward_ad.dual_level():
        dual_out = mod(forward_ad.make_dual(primal, tangent))
        p_out, t_out = forward_ad.unpack_dual(dual_out)
    assert mod._hndl_scan_backend_used == "reference"
    assert p_out.isfinite().all() and t_out.isfinite().all()


@NEED_CUDA
def test_cuda_graph_capture_and_non_contiguous_inputs():
    torch.manual_seed(900)
    # Non-contiguous inputs & non-contiguous grad_output
    m2 = Mamba2(d_model=32, d_state=16, heads=4, head_dim=16, chunk_size=16).to("cuda")
    m2_ref = Mamba2(d_model=32, d_state=16, heads=4, head_dim=16, chunk_size=16).to("cuda").configure_scan_backend("reference")
    m2_ref.load_state_dict(m2.state_dict())

    x_base = torch.randn(2, 32, 35, device="cuda")
    x1 = x_base.transpose(1, 2).detach().requires_grad_(True)
    x2 = x1.detach().contiguous().requires_grad_(True)
    assert not x1.is_contiguous()
    y1 = m2(x1)
    y2 = m2_ref(x2)
    torch.testing.assert_close(y1, y2, atol=1e-4, rtol=1e-4)
    dy_nc = torch.randn(2, 32, 35, device="cuda").transpose(1, 2)
    assert not dy_nc.is_contiguous()
    y1.backward(dy_nc)
    y2.backward(dy_nc.contiguous())
    torch.testing.assert_close(x1.grad, x2.grad, atol=3e-4, rtol=3e-4)

    # CUDA Graph training capture + replay on Mamba3 & GDA
    m3 = Mamba3(d_model=32, d_state=16, expand=2, heads=4, mimo_rank=2, rotary_state=True, chunk_size=16).to(
        "cuda", dtype=torch.bfloat16
    )
    gda = GatedDeltaAttention(heads=4, head_dim=8, decay_kind="head", chunk_size=16, D=32).to("cuda", dtype=torch.bfloat16)
    static_x = torch.randn(2, 64, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    # Warmup on side stream before capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            m3.zero_grad()
            gda.zero_grad()
            static_x.grad = None
            out = gda(m3(static_x))
            out.float().square().mean().backward()
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    m3.zero_grad()
    gda.zero_grad()
    static_x.grad = None
    with torch.cuda.graph(g):
        static_out = gda(m3(static_x))
        static_out.float().square().mean().backward()
    g.replay()
    torch.cuda.synchronize()
    assert static_out.isfinite().all()
    assert static_x.grad is not None and static_x.grad.isfinite().all()


@NEED_CUDA
def test_fallbacks_fp64_cache_unsupported_dims_and_vram_savings():
    # fp64 fallback
    m2 = Mamba2(d_model=16, d_state=8, heads=2, head_dim=16, chunk_size=8).to("cuda", dtype=torch.float64)
    x64 = torch.randn(2, 16, 16, device="cuda", dtype=torch.float64)
    assert m2(x64).dtype == torch.float64
    assert m2._hndl_scan_backend_used == "reference"

    # InferenceCache fallback + exact streaming parity vs Triton full pass
    m3_plan = resolve(
        "mamba3(d_model=32, d_state=16, expand=2, heads=4, mimo_rank=2, rotary_state=True, chunk_size=16)",
        input_shape=("B", 35, 32),
        output_shape=("B", 35, 32),
    )
    m3_net = build(m3_plan, device="cuda", initialization_seed=9).eval()
    x_s = torch.randn(2, 35, 32, device="cuda")
    with torch.no_grad():
        full_tri = m3_net(x_s)
        assert m3_net[0]._hndl_scan_backend_used == "triton"
        cache = InferenceCache(max_seq_len=64)
        streamed = torch.cat([m3_net(chunk, cache=cache) for chunk in x_s.split((11, 1, 23), dim=1)], dim=1)
        assert m3_net[0]._hndl_scan_backend_used == "reference"
        torch.testing.assert_close(streamed, full_tri, atol=2e-4, rtol=2e-4)

    # Unsupported head_dim > 256 fallback on DeltaScan
    ds_big = DeltaScan(heads=1, head_dim=320, v_head_dim=16, chunk_size=16).to("cuda")
    qb = F.normalize(torch.randn(1, 17, 320, device="cuda", dtype=torch.bfloat16), dim=-1)
    kb = F.normalize(torch.randn(1, 17, 320, device="cuda", dtype=torch.bfloat16), dim=-1)
    vb = torch.randn(1, 17, 16, device="cuda", dtype=torch.bfloat16)
    bb = torch.sigmoid(torch.randn(1, 17, 1, device="cuda", dtype=torch.bfloat16))
    assert ds_big(qb, kb, vb, bb).isfinite().all()
    assert ds_big._hndl_scan_backend_used == "reference"

    # Activation VRAM reduction verification (Triton saves significantly less VRAM than reference at T=512)
    torch.cuda.empty_cache()
    x_v = torch.randn(4, 512, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    m_v = Mamba3(d_model=256, d_state=32, expand=2, heads=8, mimo_rank=2, rotary_state=True, chunk_size=64).to(
        "cuda", dtype=torch.bfloat16
    )

    m_v.configure_scan_backend("reference")
    m_v(x_v).float().square().mean().backward()
    m_v.zero_grad()
    x_v.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    m_v(x_v).float().square().mean().backward()
    peak_ref = torch.cuda.max_memory_allocated()

    m_v.configure_scan_backend("triton")
    m_v.zero_grad()
    x_v.grad = None
    m_v(x_v).float().square().mean().backward()
    m_v.zero_grad()
    x_v.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    m_v(x_v).float().square().mean().backward()
    peak_tri = torch.cuda.max_memory_allocated()

    assert peak_tri < peak_ref * 0.75, f"Expected >=25% VRAM reduction, got ref={peak_ref/1e6:.1f}MB vs tri={peak_tri/1e6:.1f}MB"


@NEED_CUDA
def test_torch_library_opcheck_all_custom_ops():
    from torch.library import opcheck

    from hndl.kernels._triton_scans import (
        _delta_scan_fwd_op,
        _mamba2_scan_fwd_op,
        _mamba3_scan_fwd_op,
    )

    tests = ("test_schema", "test_autograd_registration", "test_faketensor")

    x2 = torch.randn(2, 19, 2, 16, device="cuda", requires_grad=True)
    b2 = torch.randn(2, 19, 2, 8, device="cuda", requires_grad=True)
    c2 = torch.randn(2, 19, 2, 8, device="cuda", requires_grad=True)
    la2 = -torch.rand(2, 19, 2, device="cuda", requires_grad=True)
    D2 = torch.ones(2, device="cuda", requires_grad=True)
    opcheck(_mamba2_scan_fwd_op, (x2, b2, c2, la2, D2), test_utils=tests)

    q = F.normalize(torch.randn(2, 2, 19, 16, device="cuda"), dim=-1).requires_grad_(True)
    k = F.normalize(torch.randn(2, 2, 19, 16, device="cuda"), dim=-1).requires_grad_(True)
    v = torch.randn(2, 2, 19, 24, device="cuda", requires_grad=True)
    beta = torch.sigmoid(torch.randn(2, 2, 19, device="cuda")).requires_grad_(True)
    ld = (-torch.rand(2, 2, 19, 16, device="cuda")).requires_grad_(True)
    opcheck(_delta_scan_fwd_op, (q, k, v, beta, ld, 2, False, False), test_utils=tests)

    x3 = torch.randn(2, 19, 2, 16, 2, device="cuda", requires_grad=True)
    b3 = torch.randn(2, 19, 2, 8, 2, device="cuda", requires_grad=True)
    c3 = torch.randn(2, 19, 2, 8, 2, device="cuda", requires_grad=True)
    la3 = -torch.rand(2, 19, 2, device="cuda", requires_grad=True)
    gam3 = torch.rand(2, 19, 2, device="cuda", requires_grad=True)
    bp3 = torch.rand(2, 19, 2, device="cuda", requires_grad=True)
    dphi3 = torch.randn(2, 19, 2, 4, device="cuda", requires_grad=True)
    D3 = torch.ones(2, device="cuda", requires_grad=True)
    mimo3 = torch.full((2, 16, 2), 0.5, device="cuda", requires_grad=True)
    opcheck(_mamba3_scan_fwd_op, (x3, b3, c3, la3, gam3, bp3, dphi3, D3, mimo3), test_utils=tests)


@NEED_CUDA
def test_prepare_for_export_excludes_hndl_triton_ops_and_preserves_live_model():
    from hndl import prepare_for_export, resolve
    from hndl.kernels import configure_scan_backend
    from hndl.torch import build

    torch.manual_seed(301)
    cases = [
        (
            "mamba2",
            "mamba2(d_model=32, d_state=16, expand=2, heads=4, head_dim=16, chunk_size=16)",
            ("B", 24, 32),
            ("B", 24, 32),
            lambda: (torch.randn(2, 24, 32, device="cuda"),),
        ),
        (
            "mamba3",
            "mamba3(d_model=32, d_state=16, expand=2, heads=4, mimo_rank=2, rotary_state=True, chunk_size=16)",
            ("B", 24, 32),
            ("B", 24, 32),
            lambda: (torch.randn(2, 24, 32, device="cuda"),),
        ),
        (
            "gda",
            "gated_delta_attention(heads=2, head_dim=16, decay_kind='head', chunk_size=16)",
            ("B", 24, 32),
            ("B", 24, 32),
            lambda: (torch.randn(2, 24, 32, device="cuda"),),
        ),
        (
            "delta_scan",
            "delta_scan(q, k, v, beta, log_decay, heads=2, head_dim=16, v_head_dim=16, chunk_size=16)",
            {"q": ("B", 24, 32), "k": ("B", 24, 32), "v": ("B", 24, 32), "beta": ("B", 24, 2), "log_decay": ("B", 24, 2)},
            ("B", 24, 32),
            lambda: (
                F.normalize(torch.randn(2, 24, 32, device="cuda"), dim=-1),
                F.normalize(torch.randn(2, 24, 32, device="cuda"), dim=-1),
                torch.randn(2, 24, 32, device="cuda"),
                torch.sigmoid(torch.randn(2, 24, 2, device="cuda")),
                -F.softplus(torch.randn(2, 24, 2, device="cuda")),
            ),
        ),
    ]

    prev = configure_scan_backend("triton")
    try:
        for name, expr, in_shape, out_shape, make_inputs in cases:
            plan = resolve(expr, input_shape=in_shape, output_shape=out_shape)
            net = build(plan, device="cuda", initialization_seed=17).eval()
            inputs = make_inputs()

            with torch.no_grad():
                y_live = net(*inputs)
                assert getattr(net["n0"], "_hndl_scan_backend_used", None) == "triton", name

            exported_mod = prepare_for_export(net, inputs)
            ep = torch.export.export(exported_mod, inputs)
            graph_text = str(ep.graph)
            assert "hndl_triton" not in graph_text, f"{name} leaked hndl_triton custom op into torch.export"

            with torch.no_grad():
                y_exp = ep.module()(*inputs)
                torch.testing.assert_close(y_exp, y_live, atol=2e-4, rtol=2e-4)
                # Verify live model was not mutated into reference mode.
                _ = net(*inputs)
                assert getattr(net["n0"], "_hndl_scan_backend_used", None) == "triton", name
    finally:
        configure_scan_backend(prev)


@NEED_CUDA
def test_deployment_implementation_digest_invariant_across_scan_execution_and_config():
    from hndl import deployment, resolve
    from hndl.kernels import prepare_fused_scans
    from hndl.torch import build

    torch.manual_seed(302)
    cases = [
        (
            "mamba2(d_model=32, d_state=16, expand=2, heads=4, head_dim=16, chunk_size=16)",
            ("B", 20, 32),
            ("B", 20, 32),
            lambda: (torch.randn(2, 20, 32, device="cuda"),),
        ),
        (
            "mamba3(d_model=32, d_state=16, expand=2, heads=4, mimo_rank=2, rotary_state=True, chunk_size=16)",
            ("B", 20, 32),
            ("B", 20, 32),
            lambda: (torch.randn(2, 20, 32, device="cuda"),),
        ),
        (
            "gated_delta_attention(heads=2, head_dim=16, decay_kind='head', chunk_size=16)",
            ("B", 20, 32),
            ("B", 20, 32),
            lambda: (torch.randn(2, 20, 32, device="cuda"),),
        ),
        (
            "delta_scan(q, k, v, beta, heads=2, head_dim=16, v_head_dim=16, chunk_size=16)",
            {"q": ("B", 20, 32), "k": ("B", 20, 32), "v": ("B", 20, 32), "beta": ("B", 20, 2)},
            ("B", 20, 32),
            lambda: (
                F.normalize(torch.randn(2, 20, 32, device="cuda"), dim=-1),
                F.normalize(torch.randn(2, 20, 32, device="cuda"), dim=-1),
                torch.randn(2, 20, 32, device="cuda"),
                torch.sigmoid(torch.randn(2, 20, 2, device="cuda")),
            ),
        ),
    ]

    for expr, in_shape, out_shape, make_inputs in cases:
        plan = resolve(expr, input_shape=in_shape, output_shape=out_shape)
        net = build(plan, device="cuda", initialization_seed=23).eval()
        inputs = make_inputs()

        before = deployment._implementation(net)
        with torch.no_grad():
            _ = net(*inputs)
        assert getattr(net["n0"], "_hndl_scan_backend_used", None) == "triton"
        after_triton = deployment._implementation(net)
        assert after_triton == before

        prepare_fused_scans(net, backend="reference")
        with torch.no_grad():
            _ = net(*inputs)
        assert getattr(net["n0"], "_hndl_scan_backend_used", None) == "reference"
        after_ref = deployment._implementation(net)
        assert after_ref == before


@NEED_CUDA
def test_double_backward_aliased_and_ancestor_inputs_exact_parity():
    from hndl.kernels._triton_scans import (
        _delta_scan_reference_pytorch,
        _mamba2_scan_reference_pytorch,
        _mamba3_scan_reference_pytorch,
        delta_triton_scan,
        mamba2_triton_scan,
        mamba3_triton_scan,
    )

    torch.manual_seed(303)

    # 1) Delta scan: aliased q is k, AND ancestor-descendant k = 2 * q
    for relation in ("alias", "ancestor"):
        q_base = F.normalize(torch.randn(2, 2, 19, 16, device="cuda"), dim=-1)
        v_base = torch.randn(2, 2, 19, 20, device="cuda")
        beta_base = torch.sigmoid(torch.randn(2, 2, 19, device="cuda"))
        la_base = -torch.rand(2, 2, 19, 1, device="cuda") * 0.5
        w_out = torch.randn(2, 19, 2, 20, device="cuda")
        u_q = torch.randn_like(q_base)

        def run_delta(fn):
            q = q_base.clone().detach().requires_grad_(True)
            k = q if relation == "alias" else (0.5 * q)
            v = v_base.clone().detach().requires_grad_(True)
            beta = beta_base.clone().detach().requires_grad_(True)
            la = la_base.clone().detach().requires_grad_(True)
            y = fn(q, k, v, beta, la)
            g_q, g_v, g_beta, g_la = torch.autograd.grad((y * w_out).sum(), (q, v, beta, la), create_graph=True)
            h_q, h_v, h_beta, h_la = torch.autograd.grad(
                (g_q * u_q).sum() + g_v.square().sum() + g_beta.square().sum() + g_la.square().sum(),
                (q, v, beta, la),
            )
            return (g_q, g_v, g_beta, g_la, h_q, h_v, h_beta, h_la)

        ref_res = run_delta(lambda q, k, v, b, la: _delta_scan_reference_pytorch(q, k, v, b, la, False))
        tri_res = run_delta(lambda q, k, v, b, la: delta_triton_scan(q, k, v, b, la, decay_kind="head", check_fp64=False, out_fp32=False))
        for r, t in zip(ref_res, tri_res):
            torch.testing.assert_close(t, r, atol=2e-4, rtol=2e-4)

    # 2) Mamba-2: aliased b is c, AND ancestor-descendant c = 0.5 * b
    for relation in ("alias", "ancestor"):
        x_base = torch.randn(2, 19, 2, 16, device="cuda")
        b_base = torch.randn(2, 19, 2, 8, device="cuda") * 0.5
        la_base = -torch.rand(2, 19, 2, device="cuda") * 0.5
        D_base = torch.ones(2, device="cuda")
        w_out = torch.randn_like(x_base)
        u_b = torch.randn_like(b_base)

        def run_m2(fn):
            x = x_base.clone().detach().requires_grad_(True)
            b = b_base.clone().detach().requires_grad_(True)
            c = b if relation == "alias" else (0.5 * b)
            la = la_base.clone().detach().requires_grad_(True)
            D = D_base.clone().detach().requires_grad_(True)
            y = fn(x, b, c, la, D)
            g_x, g_b, g_la, g_D = torch.autograd.grad((y * w_out).sum(), (x, b, la, D), create_graph=True)
            h_x, h_b, h_la, h_D = torch.autograd.grad(
                g_x.square().sum() + (g_b * u_b).sum() + g_la.square().sum() + g_D.square().sum(),
                (x, b, la, D),
            )
            return (g_x, g_b, g_la, g_D, h_x, h_b, h_la, h_D)

        ref_res = run_m2(_mamba2_scan_reference_pytorch)
        tri_res = run_m2(mamba2_triton_scan)
        for r, t in zip(ref_res, tri_res):
            torch.testing.assert_close(t, r, atol=2e-4, rtol=2e-4)

    # 3) Mamba-3: aliased b is c, AND ancestor-descendant c = 0.5 * b (with rotary + MIMO)
    for relation in ("alias", "ancestor"):
        x_base = torch.randn(2, 19, 2, 16, 2, device="cuda") * 0.5
        b_base = torch.randn(2, 19, 2, 8, 2, device="cuda") * 0.5
        la_base = -torch.rand(2, 19, 2, device="cuda") * 0.5
        gam_base = torch.rand(2, 19, 2, device="cuda") * 0.5
        bp_base = torch.rand(2, 19, 2, device="cuda") * 0.5
        dphi_base = torch.randn(2, 19, 2, 4, device="cuda") * 0.3
        D_base = torch.ones(2, device="cuda")
        mimo_base = torch.full((2, 16, 2), 0.5, device="cuda")
        w_out = torch.randn(2, 19, 2, 16, device="cuda")
        u_b = torch.randn_like(b_base)

        def run_m3(fn):
            x = x_base.clone().detach().requires_grad_(True)
            b = b_base.clone().detach().requires_grad_(True)
            c = b if relation == "alias" else (0.5 * b)
            la = la_base.clone().detach().requires_grad_(True)
            gam = gam_base.clone().detach().requires_grad_(True)
            bp = bp_base.clone().detach().requires_grad_(True)
            dphi = dphi_base.clone().detach().requires_grad_(True)
            D = D_base.clone().detach().requires_grad_(True)
            mimo = mimo_base.clone().detach().requires_grad_(True)
            y = fn(x, b, c, la, gam, bp, dphi, D, mimo)
            g_x, g_b, g_la, g_dphi = torch.autograd.grad((y * w_out).sum(), (x, b, la, dphi), create_graph=True)
            h_x, h_b, h_la, h_dphi = torch.autograd.grad(
                g_x.square().sum() + (g_b * u_b).sum() + g_la.square().sum() + g_dphi.square().sum(),
                (x, b, la, dphi),
            )
            return (g_x, g_b, g_la, g_dphi, h_x, h_b, h_la, h_dphi)

        ref_res = run_m3(_mamba3_scan_reference_pytorch)
        tri_res = run_m3(mamba3_triton_scan)
        for r, t in zip(ref_res, tri_res):
            torch.testing.assert_close(t, r, atol=2e-4, rtol=2e-4)
