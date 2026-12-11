"""Comprehensive CPU tests for ``icnr``, ``pixel_shuffle(..., blur=True)``, and ``attention(..., window_mode="2d")``."""

from __future__ import annotations

import json

import pytest
import torch
from torch import nn
from torch.autograd import forward_ad as fwAD
from torch.nn import functional as F

import hndl
from hndl import HNDLError, Registry, ResolvedPlan, icnr, ops, resolve, resolve_callable
from hndl._parser import parse as _parse
from hndl.operators.attention import Attention, _reference as attention_reference
from hndl.operators.pixel_shuffle import PixelShuffle, _reference as pixel_shuffle_reference
from hndl.settings import INITIALIZER_SCHEMES, initializer, validate_initialization
from hndl.torch import build, network


# ---------------------------------------------------------------------------
# 1. ICNR initializer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [2, 3, 4])
def test_icnr_conv_pixel_shuffle_has_exact_zero_intra_tile_variance(scale):
    out_ch = 3
    in_ch = 5
    h, w = 4, 5
    src = (
        f'conv({out_ch * scale * scale}, kernel_size=3, padding=1, '
        f'init={{"weight": icnr(scale={scale}), "bias": 0}})\n'
        f"pixel_shuffle({scale})"
    )
    model = network(
        src,
        input_shape=("B", in_ch, h, w),
        output_shape=("B", out_ch, h * scale, w * scale),
        device="cpu",
        initialization_seed=17 + scale,
    )
    x = torch.randn(2, in_ch, h, w)
    out = model(x)
    assert out.shape == (2, out_ch, h * scale, w * scale)
    # Every r x r tile must be spatially constant (exact nearest-neighbor upsampling).
    base_tile = out[:, :, 0::scale, 0::scale]
    assert base_tile.abs().max() > 0.0
    for i in range(scale):
        for j in range(scale):
            diff = (out[:, :, i::scale, j::scale] - base_tile).abs().max().item()
            assert diff < 1e-6


def test_icnr_linear_unpatchify_pixel_shuffle_has_zero_intra_tile_variance():
    scale = 2
    out_ch = 3
    h, w = 4, 4
    dim = 16
    src = (
        f'linear({out_ch * scale * scale}, init={{"weight": icnr(scale={scale}), "bias": 0}})\n'
        "transpose(1, 2)\n"
        f"reshape({out_ch * scale * scale}, {h}, {w})\n"
        f"pixel_shuffle({scale})"
    )
    model = network(
        src,
        input_shape=("B", h * w, dim),
        output_shape=("B", out_ch, h * scale, w * scale),
        device="cpu",
        initialization_seed=23,
    )
    x = torch.randn(2, h * w, dim)
    out = model(x)
    base_tile = out[:, :, 0::scale, 0::scale]
    assert base_tile.abs().max() > 0.0
    for i in range(scale):
        for j in range(scale):
            assert (out[:, :, i::scale, j::scale] - base_tile).abs().max().item() < 1e-6


@pytest.mark.parametrize(
    "base,kwargs,ref_fn",
    [
        ("kaiming_normal", {"a": 0.2, "mode": "fan_out", "nonlinearity": "leaky_relu"},
         lambda t: nn.init.kaiming_normal_(t, a=0.2, mode="fan_out", nonlinearity="leaky_relu")),
        ("kaiming_uniform", {"a": 0.0, "mode": "fan_in", "nonlinearity": "relu"},
         lambda t: nn.init.kaiming_uniform_(t, a=0.0, mode="fan_in", nonlinearity="relu")),
        ("xavier_normal", {"gain": 0.75}, lambda t: nn.init.xavier_normal_(t, gain=0.75)),
        ("xavier_uniform", {"gain": 1.25}, lambda t: nn.init.xavier_uniform_(t, gain=1.25)),
        ("orthogonal", {"gain": 1.5}, lambda t: nn.init.orthogonal_(t, gain=1.5)),
    ],
)
def test_icnr_all_base_modes_match_manual_subkernel_and_have_zero_checkerboard(base, kwargs, ref_fn):
    scale = 2
    kw_str = ", ".join(f"{k}={v!r}" for k, v in kwargs.items())
    src = (
        f'conv(12, kernel_size=3, padding=1, init={{"weight": icnr(scale={scale}, base={base!r}, {kw_str}), "bias": 0}})\n'
        f"pixel_shuffle({scale})"
    )
    model = network(
        src,
        input_shape=("B", 4, 4, 4),
        output_shape=("B", 3, 8, 8),
        device="cpu",
        initialization_seed=91,
    )
    # Reproduce exact construction RNG sequence: Conv2d default init, then icnr sub-kernel draw.
    torch.manual_seed(91)
    nn.Conv2d(4, 12, kernel_size=3, padding=1)
    with torch.no_grad():
        sub = torch.empty((3, 4, 3, 3), dtype=torch.float32)
        ref_fn(sub)
        expected_weight = sub.repeat_interleave(scale * scale, dim=0)
    assert torch.equal(model[0].weight, expected_weight)

    x = torch.randn(2, 4, 4, 4)
    out = model(x)
    base_tile = out[:, :, 0::2, 0::2]
    for i in range(2):
        for j in range(2):
            assert (out[:, :, i::2, j::2] - base_tile).abs().max().item() < 1e-6


def test_icnr_scale_one_works_as_direct_base_init():
    model = network(
        'conv(6, kernel_size=3, padding=1, init={"weight": icnr(scale=1, base="xavier_uniform", gain=0.5), "bias": 0})',
        input_shape=("B", 4, 4, 4),
        output_shape=("B", 6, 4, 4),
        device="cpu",
        initialization_seed=19,
    )
    torch.manual_seed(19)
    ref = nn.Conv2d(4, 6, kernel_size=3, padding=1)
    nn.init.xavier_uniform_(ref.weight, gain=0.5)
    assert torch.equal(model[0].weight, ref.weight)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_icnr_orthogonal_reduced_precision_uses_float32_qr_and_repeats_exact_blocks(dtype):
    torch_dtype = getattr(torch, dtype)
    model = network(
        'conv(12, kernel_size=3, padding=1, init={"weight": icnr(scale=2, base="orthogonal", gain=2.0), "bias": 0})\n'
        "pixel_shuffle(2)",
        input_shape=("B", 4, 4, 4),
        output_shape=("B", 3, 8, 8),
        dtype=dtype,
        device="cpu",
        initialization_seed=77,
    )
    weight = model[0].weight.detach()
    assert weight.dtype == torch_dtype
    assert torch.isfinite(weight).all()
    # Every 4-channel sub-pixel block must be bit-identical.
    for c in range(3):
        block = weight[c * 4 : (c + 1) * 4]
        for k in range(1, 4):
            assert torch.equal(block[0], block[k])
    # Unique sub-kernels reshaped to [3, 4*3*3] should be orthogonal with norm^2 == gain^2 = 4.
    sub_mat = weight[0::4].float().reshape(3, -1)
    torch.testing.assert_close(sub_mat @ sub_mat.T, torch.eye(3) * 4.0, rtol=0.02, atol=0.02)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_icnr_kaiming_reduced_precision_repeats_exact_blocks(dtype):
    torch_dtype = getattr(torch, dtype)
    model = network(
        'conv(12, kernel_size=3, padding=1, init={"weight": icnr(scale=2), "bias": 0})',
        input_shape=("B", 4, 4, 4),
        output_shape=("B", 12, 4, 4),
        dtype=dtype,
        device="cpu",
        initialization_seed=33,
    )
    weight = model[0].weight.detach()
    assert weight.dtype == torch_dtype
    assert torch.isfinite(weight).all()
    for c in range(3):
        for k in range(1, 4):
            assert torch.equal(weight[c * 4], weight[c * 4 + k])


def test_icnr_deterministic_seeding_and_caller_rng_preservation():
    plan = resolve(
        'conv(12, kernel_size=3, padding=1, init={"weight": icnr(scale=2, base="kaiming_normal"), "bias": 0})',
        input_shape=("B", 4, 4, 4),
        output_shape=("B", 12, 4, 4),
    )
    first = build(plan, device="cpu", initialization_seed=101)
    second = build(plan, device="cpu", initialization_seed=101)
    other = build(plan, device="cpu", initialization_seed=102)
    assert torch.equal(first[0].weight, second[0].weight)
    assert not torch.equal(first[0].weight, other[0].weight)

    before = torch.get_rng_state().clone()
    build(plan, device="cpu", initialization_seed=101)
    assert torch.equal(before, torch.get_rng_state())


def test_icnr_frontends_json_roundtrip_codegen_and_initialize_weights():
    src = (
        'conv(12, kernel_size=3, padding=1, '
        'init={"weight": icnr(scale=2, base="xavier_normal", gain=0.5), "bias": 0})\n'
        "pixel_shuffle(2)"
    )

    def author(x):
        ops.conv(12, kernel_size=3, padding=1, init={"weight": icnr(scale=2, base="xavier_normal", gain=0.5), "bias": 0})
        ops.pixel_shuffle(2)

    shape_kw = {"input_shape": ("B", 4, 4, 4), "output_shape": ("B", 3, 8, 8)}
    config_plan = resolve(src, **shape_kw)
    native_plan = resolve_callable(author, **shape_kw)
    assert config_plan.semantic_digest == native_plan.semantic_digest
    assert config_plan.nodes[0].initialization["kind"] == INITIALIZER_SCHEMES
    assert dict(config_plan.nodes[0].initialization["overrides"]["weight"]) == {
        "kind": "icnr",
        "scale": 2,
        "base": "xavier_normal",
        "a": 0.0,
        "mode": "fan_in",
        "nonlinearity": "leaky_relu",
        "gain": 0.5,
    }

    restored = ResolvedPlan.from_json(config_plan.to_json())
    assert restored.semantic_digest == config_plan.semantic_digest
    assert restored.to_json() == config_plan.to_json()

    # Standalone codegen parity under identical seed
    ns = {}
    exec(config_plan.to_python_source(class_name="ICNRModel"), ns)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(55)
        ref = build(config_plan, device="cpu").eval()
        torch.manual_seed(55)
        gen = ns["ICNRModel"]().eval()
    torch.testing.assert_close(gen.state_dict(), ref.state_dict(), rtol=0, atol=0)
    x = torch.randn(2, 4, 4, 4)
    torch.testing.assert_close(gen(x), ref(x))

    # initialize_weights API accepts hndl.icnr
    plain_net = network(
        "conv(12, kernel_size=3, padding=1)\npixel_shuffle(2)",
        **shape_kw,
        device="cpu",
        initialization_seed=1,
    )
    plain_net.initialize_weights(weight=hndl.icnr(scale=2, base="kaiming_uniform"), bias=0.0, seed=77)
    out = plain_net(x)
    base_tile = out[:, :, 0::2, 0::2]
    for i in range(2):
        for j in range(2):
            assert (out[:, :, i::2, j::2] - base_tile).abs().max().item() < 1e-6


def test_icnr_validation_errors_and_atomicity():
    # Non-divisible dim 0 fails before any earlier node is initialized
    created = []

    class Sentinel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(4, 4))
            created.append(self)

        def forward(self, x):
            return x

    reg = Registry.builtins()
    reg.operator("sentinel", identity="tests.sentinel", summary="Sentinel.", shape="x[B, ...] -> out[B, ...]")(
        Sentinel
    )
    with pytest.raises(HNDLError, match="E_INITIALIZATION.*divisible by scale\\*\\*2 = 4"):
        network(
            'sentinel(init={"weight": 0.5})\nconv(10, kernel_size=3, padding=1, init={"weight": icnr(scale=2)})',
            input_shape=("B", 4, 4, 4),
            output_shape=("B", 10, 4, 4),
            registry=reg,
            device="cpu",
        )
    real = [m for m in created if not m.weight.is_meta]
    assert len(real) == 1
    assert torch.equal(real[0].weight, torch.ones(4, 4))

    # Non-divisible dim 0 for scale=3
    with pytest.raises(HNDLError, match="E_INITIALIZATION.*scale\\*\\*2 = 9"):
        network(
            'conv(12, kernel_size=3, padding=1, init={"weight": icnr(scale=3)})',
            input_shape=("B", 4, 4, 4),
            output_shape=("B", 12, 4, 4),
            device="cpu",
        )

    # 1D bias parameter rejected
    with pytest.raises(HNDLError, match="E_INITIALIZATION.*at least two dimensions"):
        network(
            'conv(12, kernel_size=3, padding=1, init={"bias": icnr(scale=2)})',
            input_shape=("B", 4, 4, 4),
            output_shape=("B", 12, 4, 4),
            device="cpu",
        )

    # Bad scale / base / mode / nonlinearity in both frontends
    bad_calls = [
        ("icnr(scale=0)", lambda: icnr(scale=0)),
        ("icnr(scale=-2)", lambda: icnr(scale=-2)),
        ("icnr(scale=2.0)", lambda: icnr(scale=2.0)),
        ("icnr(scale=True)", lambda: icnr(scale=True)),
        ('icnr(scale="2")', lambda: icnr(scale="2")),
        ('icnr(base="normal")', lambda: icnr(base="normal")),
        ('icnr(base="unknown")', lambda: icnr(base="unknown")),
        ("icnr(base=1)", lambda: icnr(base=1)),
        ('icnr(mode="fan_avg")', lambda: icnr(mode="fan_avg")),
        ('icnr(nonlinearity="gelu")', lambda: icnr(nonlinearity="gelu")),
        ("icnr(gain=True)", lambda: icnr(gain=True)),
    ]
    for call, factory in bad_calls:
        with pytest.raises(HNDLError, match="E_INITIALIZATION"):
            factory()
        with pytest.raises(HNDLError, match="E_INITIALIZATION"):
            resolve(f'conv(12, kernel_size=3, padding=1, init={{"weight": {call}}})',
                    input_shape=("B", 4, 4, 4), output_shape=("B", 12, 4, 4))

    # Unknown keyword
    with pytest.raises(HNDLError, match="E_INITIALIZATION.*it takes"):
        resolve('conv(12, kernel_size=3, padding=1, init={"weight": icnr(r=2)})',
                input_shape=("B", 4, 4, 4), output_shape=("B", 12, 4, 4))
    with pytest.raises(TypeError):
        icnr(r=2)

    # Tampered saved scheme records rejected by validate_initialization
    valid = initializer("icnr")
    for patch in ({"scale": 0}, {"scale": 2.0}, {"scale": True}, {"base": "normal"}, {"gain": 1}):
        tampered = {**valid, **patch}
        with pytest.raises(HNDLError, match="E_INITIALIZATION"):
            validate_initialization({"kind": INITIALIZER_SCHEMES, "overrides": {"weight": tampered}})

    # Reserved alias name and syntax restriction
    with pytest.raises(HNDLError, match="E_REGISTRY.*reserved initializer scheme"):
        Registry.builtins().operator("icnr", identity="tests.icnr", summary="Bad.", shape="x[B, ...] -> out[B, ...]")(
            nn.Identity
        )
    with pytest.raises(HNDLError, match="E_NAME.*icnr"):
        _parse("relu()", ("relu", "icnr"))
    with pytest.raises(HNDLError, match="E_SYNTAX"):
        resolve("icnr()", input_shape=("B", 4), output_shape=("B", 4))


# ---------------------------------------------------------------------------
# 2. pixel_shuffle(..., blur=True)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("factor,channels,h,w", [(1, 3, 4, 4), (2, 3, 4, 5), (3, 2, 5, 3), (4, 1, 2, 3)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16, torch.float16])
def test_pixel_shuffle_blur_matches_reference_and_fastai_formula(factor, channels, h, w, dtype):
    module = PixelShuffle(factor, blur=True).eval()
    ref = pixel_shuffle_reference(module)
    x = torch.randn(2, channels * factor * factor, h, w, dtype=dtype)
    out = module(x)
    expected_ref = ref(x)
    expected_torch = F.avg_pool2d(F.pad(F.pixel_shuffle(x, factor), (1, 0, 1, 0), mode="replicate"), 2, 1)
    assert out.shape == (2, channels, h * factor, w * factor)
    assert out.dtype == dtype
    tol = {"rtol": 1e-2, "atol": 1e-2} if dtype in (torch.float16, torch.bfloat16) else {}
    torch.testing.assert_close(out, expected_ref, **tol)
    torch.testing.assert_close(out, expected_torch, **tol)


def test_pixel_shuffle_blur_suppresses_checkerboard_completely():
    # Build a pure 2x2 Nyquist checkerboard pattern through pixel_shuffle(2):
    # sub-pixel offsets (0,0)=+1, (0,1)=-1, (1,0)=-1, (1,1)=+1.
    x = torch.empty(1, 4, 4, 4)
    x[:, 0] = 1.0
    x[:, 1] = -1.0
    x[:, 2] = -1.0
    x[:, 3] = 1.0

    unblurred = PixelShuffle(2, blur=False)(x)
    blurred = PixelShuffle(2, blur=True)(x)

    # Unblurred retains full +/-1 checkerboard energy across interior pixels.
    assert unblurred[:, :, 1:, 1:].abs().min().item() == 1.0
    # 2x2 average blur cancels every interior 2x2 checkerboard tile to exact zero!
    assert blurred[:, :, 1:, 1:].abs().max().item() == 0.0
    assert blurred.std().item() < unblurred.std().item() * 0.4


def test_pixel_shuffle_blur_backward_double_backward_and_fwad_exact():
    # Backward parity against reference
    x = torch.randn(2, 12, 4, 4, dtype=torch.float64, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    mod = PixelShuffle(2, blur=True)
    loss = (mod(x) * 2.5).square().mean()
    loss.backward()
    loss_ref = (pixel_shuffle_reference(mod)(x_ref) * 2.5).square().mean()
    loss_ref.backward()
    torch.testing.assert_close(x.grad, x_ref.grad)

    # fwAD JVP exactness vs central finite differences in float64
    x64 = torch.randn(2, 12, 4, 4, dtype=torch.float64)
    v64 = torch.randn_like(x64)
    with fwAD.dual_level():
        p, tangent = fwAD.unpack_dual(mod(fwAD.make_dual(x64, v64)))
    eps = 1e-6
    fd = (mod(x64 + eps * v64) - mod(x64 - eps * v64)) / (2 * eps)
    torch.testing.assert_close(p, mod(x64))
    torch.testing.assert_close(tangent, fd, rtol=1e-7, atol=1e-7)

    # fwAD + backward (R1-style) through nonlinear conv -> silu -> pixel_shuffle(2, blur=True)
    net = network(
        'conv(12, kernel_size=3, padding=1, init={"weight": icnr(scale=2), "bias": 0})\n'
        "silu()\n"
        "pixel_shuffle(2, blur=True)",
        input_shape=("B", 4, 4, 4),
        output_shape=("B", 3, 8, 8),
        device="cpu",
        initialization_seed=12,
    )
    inp = torch.randn(2, 4, 4, 4, requires_grad=True)
    v = torch.randn_like(inp)
    with fwAD.dual_level():
        _, jvp = fwAD.unpack_dual(net(fwAD.make_dual(inp, v)))
    jvp.square().mean().backward()
    assert inp.grad is not None and torch.isfinite(inp.grad).all()
    assert net[0].weight.grad is not None and torch.isfinite(net[0].weight.grad).all()


def test_pixel_shuffle_blur_backward_compatibility_prepared_profile_and_codegen():
    shape_kw = {"input_shape": ("B", 12, 4, 4), "output_shape": ("B", 3, 8, 8)}
    default_plan = resolve("pixel_shuffle(2)", **shape_kw)
    explicit_false = resolve("pixel_shuffle(2, blur=False)", **shape_kw)
    blur_plan = resolve("pixel_shuffle(2, blur=True)", **shape_kw)
    native_blur = resolve_callable(lambda x: ops.pixel_shuffle(2, blur=True), **shape_kw)

    # Exact pre-change semantic digest preserved for blur=False / default
    assert default_plan.semantic_digest == "3dec3efa0ba4e69a70014d35d09ac03259ac3bea3d1c9bd79f0e54b5b2f6b823"
    assert explicit_false.semantic_digest == default_plan.semantic_digest
    assert "blur" not in default_plan.nodes[0].args
    assert blur_plan.semantic_digest != default_plan.semantic_digest
    assert blur_plan.semantic_digest == native_blur.semantic_digest
    assert blur_plan.nodes[0].args["blur"] is True
    assert ResolvedPlan.from_json(blur_plan.to_json()).semantic_digest == blur_plan.semantic_digest

    # Backward shape inference still works with blur=True
    inferred = resolve(
        "conv(kernel_size=3, padding=1)\npixel_shuffle(2, blur=True)",
        input_shape=("B", 4, 5, 6),
        output_shape=("B", 3, 10, 12),
    )
    assert inferred.nodes[0].args["out_channels"] == 12
    assert inferred.nodes[1].input_shapes["x"] == ("B", 12, 5, 6)

    # Zero parameters, extra_repr, profile FLOPs
    m_plain = build(default_plan, device="cpu").eval()
    m_blur = build(blur_plan, device="cpu").eval()
    assert sum(p.numel() for p in m_blur.parameters()) == 0
    assert list(m_blur.buffers()) == []
    assert "blur=True" in m_blur[0].extra_repr()
    assert "blur" not in m_plain[0].extra_repr()
    assert blur_plan.profile(batch_size=1).forward_flops > default_plan.profile(batch_size=1).forward_flops

    # PreparedNetwork parity
    prepared = m_blur.prepare()
    x = torch.randn(2, 12, 4, 4)
    torch.testing.assert_close(prepared(x=x)["output"], m_blur(x=x)["output"])

    # Standalone codegen parity for both blur=False and blur=True
    for plan, ref in ((default_plan, m_plain), (blur_plan, m_blur)):
        src = plan.to_python_source()
        ns = {}
        exec(src, ns)
        gen = ns["Model"]().eval()
        torch.testing.assert_close(gen(x), ref(x))
    assert "nn.PixelShuffle(2)" in default_plan.to_python_source()


# ---------------------------------------------------------------------------
# 3. attention(..., window_mode="2d")
# ---------------------------------------------------------------------------


def _manual_attention_weights(module: Attention, x: torch.Tensor) -> torch.Tensor:
    """Return softmax attention weights [B, H, T, T] for inspection."""
    batch, positions, _ = x.shape
    q = module.q_proj(x).view(batch, positions, module.heads, module.head_dim).transpose(1, 2)
    k = module.k_proj(x).view(batch, positions, module.kv_heads, module.head_dim).transpose(1, 2)
    if module.kv_heads != module.heads:
        k = k.repeat_interleave(module.heads // module.kv_heads, dim=1)
    scores = q @ k.transpose(-2, -1) / (module.head_dim ** 0.5)
    if module.window_size > 0:
        if module.window_mode == "2d":
            _, w = module.spatial_shape
            toks = torch.arange(positions, device=x.device)
            r, c = toks // w, toks % w
            blocked = ((r[:, None] - r[None, :]).abs() >= module.window_size) | (
                (c[:, None] - c[None, :]).abs() >= module.window_size
            )
        else:
            idx = torch.arange(positions, device=x.device)
            blocked = (idx[:, None] - idx[None, :]).abs() >= module.window_size
        scores = scores.masked_fill(blocked, float("-inf"))
    return scores.softmax(dim=-1)


def test_attention_2d_window_attends_vertical_neighbors_and_blocks_outside_chebyshev():
    h, w = 8, 8
    positions = h * w
    window_size = 4
    torch.manual_seed(10)
    attn_2d = Attention(
        heads=2, causal=False, dropout=0.0, bias=True, rope=False, D=16,
        spatial_shape=(h, w), window_size=window_size, window_mode="2d",
    ).eval()
    attn_1d = Attention(
        heads=2, causal=False, dropout=0.0, bias=True, rope=False, D=16,
        window_size=window_size, window_mode="1d",
    ).eval()
    attn_1d.load_state_dict(attn_2d.state_dict())

    x = torch.randn(1, positions, 16)
    weights_2d = _manual_attention_weights(attn_2d, x)[0]  # [heads, T, T]
    weights_1d = _manual_attention_weights(attn_1d, x)[0]

    # Query at (row=3, col=3) -> token 27; vertical neighbor (row=4, col=3) -> token 35 (1D dist = 8 >= 4).
    q_idx = 3 * w + 3
    v_idx = 4 * w + 3
    assert weights_2d[:, q_idx, v_idx].min().item() > 0.0
    assert weights_1d[:, q_idx, v_idx].abs().max().item() == 0.0

    # Check exact 0.0 for EVERY pair outside Chebyshev distance < window_size,
    # and strictly > 0 for EVERY pair inside Chebyshev distance < window_size.
    for i in range(positions):
        ri, ci = divmod(i, w)
        for j in range(positions):
            rj, cj = divmod(j, w)
            inside = max(abs(ri - rj), abs(ci - cj)) < window_size
            w_val = weights_2d[:, i, j]
            if inside:
                assert w_val.min().item() > 0.0
            else:
                assert w_val.abs().max().item() == 0.0

    # Also verify via actual forward pass input-gradient sensitivity (proving SDPA uses the exact 2D mask)!
    x_grad = x.detach().clone().requires_grad_()
    out_2d = attn_2d(x_grad)
    # Differentiate output at query token (3, 3) with respect to all input tokens.
    out_2d[0, q_idx].sum().backward()
    sens = x_grad.grad[0].abs().sum(dim=-1).reshape(h, w)
    # Vertical neighbor (4, 3) and (2, 3) MUST have nonzero sensitivity; (0, 7) -> (1, 0) wraparound must NOT.
    assert sens[4, 3].item() > 0.0
    assert sens[2, 3].item() > 0.0
    for r in range(h):
        for c in range(w):
            if max(abs(r - 3), abs(c - 3)) >= window_size:
                assert sens[r, c].item() == 0.0

    # Contrast with 1D window on the same query token (3, 3): vertical neighbor (4, 3) has exact 0.0 sensitivity.
    x_grad_1d = x.detach().clone().requires_grad_()
    attn_1d(x_grad_1d)[0, q_idx].sum().backward()
    sens_1d = x_grad_1d.grad[0].abs().sum(dim=-1).reshape(h, w)
    assert sens_1d[4, 3].item() == 0.0

    # Verify NO horizontal scanline wraparound across row boundary: query at (0, 7) must NOT see (1, 0).
    x_wrap = x.detach().clone().requires_grad_()
    attn_2d(x_wrap)[0, 0 * w + 7].sum().backward()
    assert x_wrap.grad[0, 1 * w + 0].abs().max().item() == 0.0


@pytest.mark.parametrize("shape", [(6, 6), (4, 6)])
def test_attention_2d_window_is_transpose_symmetric(shape):
    h, w = shape
    window_size = 2
    torch.manual_seed(31)
    attn_hw = Attention(
        heads=2, causal=False, dropout=0.0, bias=True, rope=False, D=16,
        spatial_shape=(h, w), window_size=window_size, window_mode="2d",
    ).eval()
    attn_wh = Attention(
        heads=2, causal=False, dropout=0.0, bias=True, rope=False, D=16,
        spatial_shape=(w, h), window_size=window_size, window_mode="2d",
    ).eval()
    attn_wh.load_state_dict(attn_hw.state_dict())

    grid = torch.randn(2, h, w, 16)
    y_hw = attn_hw(grid.reshape(2, h * w, 16)).reshape(2, h, w, 16)
    y_wh = attn_wh(grid.transpose(1, 2).contiguous().reshape(2, w * h, 16)).reshape(2, w, h, 16).transpose(1, 2)
    torch.testing.assert_close(y_hw, y_wh, rtol=1e-5, atol=1e-5)


def test_attention_2d_window_edge_window_sizes():
    h, w = 4, 5
    positions = h * w
    x = torch.randn(2, positions, 16)

    # window_size=1 -> diagonal (each token attends only to itself)
    attn_self = Attention(
        heads=2, causal=False, dropout=0.0, bias=True, rope=False, D=16,
        spatial_shape=(h, w), window_size=1, window_mode="2d",
    ).eval()
    # When each token attends solely to itself, attention weights are identity so output is o_proj(v_proj(x)).
    expected_self = attn_self.o_proj(attn_self.v_proj(x))
    torch.testing.assert_close(attn_self(x), expected_self, rtol=1e-5, atol=1e-5)

    # window_size >= max(H, W) -> matches full bidirectional attention
    attn_full_2d = Attention(
        heads=2, causal=False, dropout=0.0, bias=True, rope=False, D=16,
        spatial_shape=(h, w), window_size=max(h, w), window_mode="2d",
    ).eval()
    attn_full = Attention(
        heads=2, causal=False, dropout=0.0, bias=True, rope=False, D=16,
    ).eval()
    attn_full.load_state_dict(attn_full_2d.state_dict())
    torch.testing.assert_close(attn_full_2d(x), attn_full(x), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "extra_kw",
    [
        {},
        {"relative_position_bias": True},
        {"rope": True},
        {"kv_heads": 2, "qk_norm": "rms_norm", "logit_softcap": 15.0},
        {"qk_norm": "l2_norm", "logit_softcap": 10.0, "relative_position_bias": True},
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_attention_2d_window_matches_reference_across_variants(extra_kw, dtype):
    torch.manual_seed(42)
    h, w = 4, 4
    mod = Attention(
        heads=4, causal=False, dropout=0.0, bias=True,
        rope=extra_kw.get("rope", False),
        D=32,
        spatial_shape=(h, w),
        window_size=2,
        window_mode="2d",
        relative_position_bias=extra_kw.get("relative_position_bias", False),
        kv_heads=extra_kw.get("kv_heads", 0),
        qk_norm=extra_kw.get("qk_norm", "none"),
        logit_softcap=extra_kw.get("logit_softcap", 0.0),
    ).to(dtype=dtype).eval()
    if mod.relative_position_bias:
        with torch.no_grad():
            mod.relative_position_bias_table.normal_(std=0.2)
    x = torch.randn(2, h * w, 32, dtype=dtype)
    tol = {"rtol": 2e-2, "atol": 2e-2} if dtype == torch.bfloat16 else {"rtol": 1e-5, "atol": 1e-5}
    torch.testing.assert_close(mod(x), attention_reference(mod)(x), **tol)


def test_attention_2d_window_frontends_prepared_codegen_and_backward_compat():
    # Pre-change semantic digests stay 100% identical for default / window_mode="1d"
    p_base = resolve("attention(4)", input_shape=("B", 8, 32), output_shape=("B", 8, 32))
    p_w1d = resolve("attention(4, window_size=3)", input_shape=("B", 8, 32), output_shape=("B", 8, 32))
    p_w1d_explicit = resolve(
        'attention(4, window_size=3, window_mode="1d")',
        input_shape=("B", 8, 32),
        output_shape=("B", 8, 32),
    )
    assert p_base.semantic_digest == "ab242f536b9bacdcdb040d6a55c26879ec21cac9e59e4dcca85d69d74496d53e"
    assert p_w1d.semantic_digest == "f34420875b7662fc06e8fb7daa1280a52fa569333663b1f8b09fac887cb4a42e"
    assert p_w1d_explicit.semantic_digest == p_w1d.semantic_digest
    assert "window_mode" not in p_base.nodes[0].args
    assert "window_mode" not in p_w1d.nodes[0].args

    # 2D window plan: frontend parity, JSON roundtrip, extra_repr, PreparedNetwork & codegen parity
    src = 'attention(4, spatial_shape=(4, 4), window_size=2, window_mode="2d")'
    shape_kw = {"input_shape": ("B", 16, 32), "output_shape": ("B", 16, 32)}
    config_plan = resolve(src, **shape_kw)
    native_plan = resolve_callable(
        lambda x: ops.attention(4, spatial_shape=(4, 4), window_size=2, window_mode="2d"),
        **shape_kw,
    )
    assert config_plan.semantic_digest == native_plan.semantic_digest
    assert config_plan.nodes[0].args["window_mode"] == "2d"
    assert ResolvedPlan.from_json(config_plan.to_json()).semantic_digest == config_plan.semantic_digest

    # Integer shorthand spatial_shape=4 normalizes identically to (4, 4)
    shorthand_plan = resolve('attention(4, spatial_shape=4, window_size=2, window_mode="2d")', **shape_kw)
    assert shorthand_plan.semantic_digest == config_plan.semantic_digest

    # Eager, PreparedNetwork, and standalone codegen parity (forward + backward)
    model = build(config_plan, device="cpu", initialization_seed=64).eval()
    assert "window_mode='2d'" in model[0].extra_repr()
    assert "spatial_shape=(4, 4)" in model[0].extra_repr()

    prepared = model.prepare()
    x = torch.randn(2, 16, 32)
    torch.testing.assert_close(prepared(x=x)["output"], model(x=x)["output"])

    # Training backward through PreparedNetwork
    model.train()
    prepared_train = model.prepare()
    x1 = x.clone().requires_grad_()
    x2 = x.clone().requires_grad_()
    model(x=x1)["output"].square().mean().backward()
    grads_eager = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    prepared_train(x=x2)["output"].square().mean().backward()
    grads_prep = [p.grad.clone() for p in model.parameters()]
    torch.testing.assert_close(x1.grad, x2.grad)
    for g1, g2 in zip(grads_eager, grads_prep):
        torch.testing.assert_close(g1, g2)

    # Standalone codegen parity
    ns = {}
    exec(config_plan.to_python_source(class_name="Attn2DModel"), ns)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(64)
        ref = build(config_plan, device="cpu").eval()
        torch.manual_seed(64)
        gen = ns["Attn2DModel"]().eval()
    torch.testing.assert_close(gen.state_dict(), ref.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(gen(x), ref(x))


@pytest.mark.parametrize(
    "source,shape,code",
    [
        ('attention(4, window_size=2, window_mode="2d")', ("B", 16, 32), "E_ARGUMENT"),
        ('attention(4, spatial_shape=(4, 0), window_size=2, window_mode="2d")', ("B", 16, 32), "E_ARGUMENT"),
        ('attention(4, spatial_shape=(4, 4), window_mode="2d")', ("B", 16, 32), "E_ARGUMENT"),
        ('attention(4, spatial_shape=(4, 4), window_size=0, window_mode="2d")', ("B", 16, 32), "E_ARGUMENT"),
        ('attention(4, spatial_shape=(4, 4), window_size=2, window_mode="2d", causal=True)', ("B", 16, 32), "E_ARGUMENT"),
        ('attention(4, spatial_shape=(4, 4), window_size=2, window_mode="3d")', ("B", 16, 32), "E_ARGUMENT"),
        ('attention(4, spatial_shape=(4, 4), window_size=2, window_mode="2d")', ("B", 15, 32), "E_CONSTRAINT"),
        ('attention(4, spatial_shape=(4, 4), window_size=2, window_mode="1d")', ("B", 16, 32), "E_ARGUMENT"),
    ],
)
def test_attention_2d_window_validation_errors(source, shape, code):
    with pytest.raises(HNDLError, match=code):
        resolve(source, input_shape=shape, output_shape=shape)


def test_attention_2d_window_direct_constructor_and_runtime_guards():
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        Attention(heads=2, causal=False, dropout=0.0, bias=True, rope=False, D=16, window_size=2, window_mode="2d")
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        Attention(heads=2, causal=False, dropout=0.0, bias=True, rope=False, D=16, spatial_shape=(4, 4), window_mode="2d")
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        Attention(
            heads=2, causal=True, dropout=0.0, bias=True, rope=False, D=16,
            spatial_shape=(4, 4), window_size=2, window_mode="2d",
        )
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        Attention(
            heads=2, causal=False, dropout=0.0, bias=True, rope=False, D=16,
            spatial_shape=(4, 4), window_size=2, window_mode="3d",
        )
    mod = Attention(
        heads=2, causal=False, dropout=0.0, bias=True, rope=False, D=16,
        spatial_shape=(4, 4), window_size=2, window_mode="2d",
    )
    with pytest.raises(HNDLError, match="E_CONSTRAINT.*covers 16 tokens"):
        mod(torch.randn(1, 15, 16))


def test_attention_2d_window_json_schema_and_tampering():
    plan = resolve(
        'attention(4, spatial_shape=(4, 4), window_size=2, window_mode="2d")',
        input_shape=("B", 16, 32),
        output_shape=("B", 16, 32),
    )
    data = json.loads(plan.to_json())
    assert data["nodes"][0]["args"]["window_mode"] == "2d"
    assert data["schema_version"] == 1

    # Also test resolver T inference from spatial_shape under window_mode="2d"
    inferred = resolve(
        'linear(32)\nattention(4, spatial_shape=(4, 4), window_size=2, window_mode="2d")',
        input_shape=("B", 16, 8),
        output_shape=("B", 16, 32),
    )
    assert inferred.nodes[1].input_shapes["x"] == ("B", 16, 32)
    assert inferred.nodes[1].output_shapes["out"] == ("B", 16, 32)
