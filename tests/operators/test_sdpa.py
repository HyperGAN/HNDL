"""Tests for the standalone composable ``sdpa`` operator."""

import pytest
import torch

import hndl
from hndl import HNDLError, ResolvedPlan, align_plans, ops, prepare_for_export, resolve, resolve_callable
from hndl.operators.sdpa import SDPA, _reference
from hndl.torch import InferenceCache, build, network

from .conftest import DEVICES


def _precision(device):
    if device == "cpu":
        return torch.float64, {}
    return torch.float32, {"atol": 1e-5, "rtol": 1e-4}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("heads,kv_heads,head_dim,v_head_dim", [
    (4, 4, 8, 8),
    (4, 2, 8, 8),
    (4, 1, 8, 8),
    (2, 2, 4, 8),
    (4, 2, 8, 4),
])
def test_sdpa_matches_reference_forward_and_backward(device, causal, heads, kv_heads, head_dim, v_head_dim):
    dtype, tol = _precision(device)
    torch.manual_seed(11)
    t_q = 6
    t_kv = 6 if causal else 8
    mod = SDPA(heads=heads, kv_heads=kv_heads, head_dim=head_dim, v_head_dim=v_head_dim, causal=causal).to(device=device, dtype=dtype).eval()
    ref = _reference(mod)

    q = torch.randn(2, t_q, heads * head_dim, device=device, dtype=dtype)
    k = torch.randn(2, t_kv, kv_heads * head_dim, device=device, dtype=dtype)
    v = torch.randn(2, t_kv, kv_heads * v_head_dim, device=device, dtype=dtype)

    qa, ka, va = (t.clone().requires_grad_() for t in (q, k, v))
    qr, kr, vr = (t.clone().requires_grad_() for t in (q, k, v))

    out_a = mod(qa, ka, va)
    out_r = ref(qr, kr, vr)
    assert out_a.shape == (2, t_q, heads * v_head_dim)
    torch.testing.assert_close(out_a, out_r, **tol)

    w = torch.randn_like(out_a)
    (out_a * w).sum().backward()
    (out_r * w).sum().backward()
    for a, r in ((qa, qr), (ka, kr), (va, vr)):
        torch.testing.assert_close(a.grad, r.grad, **tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("qk_scale", [0.0, 1.0, 0.25])
@pytest.mark.parametrize("logit_softcap", [0.0, 15.0])
@pytest.mark.parametrize("window_size,causal", [(0, False), (0, True), (3, False), (3, True)])
def test_sdpa_scale_softcap_window_parity(device, qk_scale, logit_softcap, window_size, causal):
    dtype, tol = _precision(device)
    torch.manual_seed(23)
    heads, kv_heads, hd = 4, 2, 8
    mod = SDPA(
        heads=heads,
        kv_heads=kv_heads,
        head_dim=hd,
        v_head_dim=hd,
        causal=causal,
        window_size=window_size,
        qk_scale=qk_scale,
        logit_softcap=logit_softcap,
    ).to(device=device, dtype=dtype).eval()
    ref = _reference(mod)

    q = torch.randn(2, 7, heads * hd, device=device, dtype=dtype)
    k = torch.randn(2, 7, kv_heads * hd, device=device, dtype=dtype)
    v = torch.randn(2, 7, kv_heads * hd, device=device, dtype=dtype)

    qa, ka, va = (t.clone().requires_grad_() for t in (q, k, v))
    qr, kr, vr = (t.clone().requires_grad_() for t in (q, k, v))
    out_a = mod(qa, ka, va)
    out_r = ref(qr, kr, vr)
    torch.testing.assert_close(out_a, out_r, **tol)

    w = torch.randn_like(out_a)
    (out_a * w).sum().backward()
    (out_r * w).sum().backward()
    for a, r in ((qa, qr), (ka, kr), (va, vr)):
        torch.testing.assert_close(a.grad, r.grad, **tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bias_shape", [(2, 6, 6), (2, 1, 6, 6), (2, 4, 6, 6)])
@pytest.mark.parametrize("causal", [False, True])
def test_sdpa_attn_bias_parity_and_inf_safe_masking(device, bias_shape, causal):
    dtype, tol = _precision(device)
    torch.manual_seed(31)
    heads, kv_heads, hd = 4, 2, 8
    mod = SDPA(heads=heads, kv_heads=kv_heads, head_dim=hd, v_head_dim=hd, causal=causal).to(device=device, dtype=dtype).eval()
    ref = _reference(mod)

    q = torch.randn(2, 6, heads * hd, device=device, dtype=dtype)
    k = torch.randn(2, 6, kv_heads * hd, device=device, dtype=dtype)
    v = torch.randn(2, 6, kv_heads * hd, device=device, dtype=dtype)
    bias = torch.randn(bias_shape, device=device, dtype=dtype)

    qa, ka, va, ba = (t.clone().requires_grad_() for t in (q, k, v, bias))
    qr, kr, vr, br = (t.clone().requires_grad_() for t in (q, k, v, bias))

    out_a = mod(qa, ka, va, attn_bias=ba)
    out_r = ref(qr, kr, vr, attn_bias=br)
    torch.testing.assert_close(out_a, out_r, **tol)

    w = torch.randn_like(out_a)
    (out_a * w).sum().backward()
    (out_r * w).sum().backward()
    for a, r in ((qa, qr), (ka, kr), (va, vr), (ba, br)):
        torch.testing.assert_close(a.grad, r.grad, **tol)

    # +inf in strictly upper triangle must stay finite when causal=True.
    if causal:
        inf_bias = bias.clone()
        upper = torch.ones(6, 6, device=device, dtype=torch.bool).triu(1)
        inf_bias[..., upper] = float("inf")
        out_inf = mod(q, k, v, attn_bias=inf_bias)
        assert out_inf.isfinite().all()
        torch.testing.assert_close(out_inf, out_a.detach(), **tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("window_size", [0, 3])
@pytest.mark.parametrize("softcap", [0.0, 20.0])
def test_sdpa_log_decay_parity_forward_and_backward(device, window_size, softcap):
    dtype, tol = _precision(device)
    torch.manual_seed(41)
    heads, kv_heads, hd = 4, 2, 8
    mod = SDPA(
        heads=heads,
        kv_heads=kv_heads,
        head_dim=hd,
        v_head_dim=hd,
        causal=True,
        window_size=window_size,
        logit_softcap=softcap,
    ).to(device=device, dtype=dtype).eval()
    ref = _reference(mod)

    q = torch.randn(2, 8, heads * hd, device=device, dtype=dtype)
    k = torch.randn(2, 8, kv_heads * hd, device=device, dtype=dtype)
    v = torch.randn(2, 8, kv_heads * hd, device=device, dtype=dtype)
    log_decay = -torch.nn.functional.softplus(torch.randn(2, 8, heads, device=device, dtype=dtype))

    qa, ka, va, da = (t.clone().requires_grad_() for t in (q, k, v, log_decay))
    qr, kr, vr, dr = (t.clone().requires_grad_() for t in (q, k, v, log_decay))

    out_a = mod(qa, ka, va, log_decay=da)
    out_r = ref(qr, kr, vr, log_decay=dr)
    torch.testing.assert_close(out_a, out_r, **tol)

    w = torch.randn_like(out_a)
    (out_a * w).sum().backward()
    (out_r * w).sum().backward()
    for a, r in ((qa, qr), (ka, kr), (va, vr), (da, dr)):
        torch.testing.assert_close(a.grad, r.grad, **tol)


@pytest.mark.parametrize("device", DEVICES)
def test_sdpa_dropout_train_vs_eval_and_empty_inputs(device):
    mod = SDPA(heads=2, head_dim=8, v_head_dim=8, causal=True, dropout=0.5).to(device=device)
    q = torch.randn(2, 6, 16, device=device)
    k = torch.randn(2, 6, 16, device=device)
    v = torch.randn(2, 6, 16, device=device)
    mod.eval()
    torch.testing.assert_close(mod(q, k, v), mod(q, k, v))
    mod.train()
    torch.manual_seed(0)
    first = mod(q, k, v)
    torch.manual_seed(1)
    assert not torch.allclose(first, mod(q, k, v))

    empty_q = torch.empty(0, 6, 16, device=device)
    empty_k = torch.empty(0, 6, 16, device=device)
    empty_v = torch.empty(0, 6, 16, device=device)
    assert mod(empty_q, empty_k, empty_v).shape == (0, 6, 16)


def test_sdpa_bidirectional_shape_inference_and_native_python_parity():
    # Infer k, v, log_decay, and output widths automatically.
    src = """
    q = linear(x, 32, bias=False)
    k = linear(x, bias=False)
    v = linear(x, bias=False)
    f = linear(x)
    log_f = scale(softplus(scale(f, -1.0)), -1.0)
    sdpa(q, k, v, 4, kv_heads=2, log_decay=log_f, causal=True)
    """
    plan = resolve(src, input_shape=("B", 8, 16), output_shape=("B", 8, 24))
    assert plan.nodes[1].output_shapes["out"] == ("B", 8, 16)  # k: 2 * 8
    assert plan.nodes[2].output_shapes["out"] == ("B", 8, 12)  # v: 2 * 6
    assert plan.nodes[3].output_shapes["out"] == ("B", 8, 4)   # log_decay: heads=4

    # Native Python ops.sdpa with attn_bias=None and log_decay=... matches DSL digest.
    def fn(x):
        q = ops.linear(x, 32, bias=False)
        k = ops.linear(x, bias=False)
        v = ops.linear(x, bias=False)
        f = ops.linear(x)
        log_f = ops.scale(ops.softplus(ops.scale(f, -1.0)), -1.0)
        return ops.sdpa(q, k, v, 4, kv_heads=2, attn_bias=None, log_decay=log_f, causal=True)

    native = resolve_callable(fn, input_shape=("B", 8, 16), output_shape=("B", 8, 24))
    assert native.semantic_digest == plan.semantic_digest

    # 3D and 4D attn_bias shape inference.
    plan_bias = resolve(
        "sdpa(q, k, v, 4, kv_heads=2, attn_bias=b)",
        input_shape={"q": ("B", 5, 32), "k": ("B", 7, 16), "v": ("B", 7, 24), "b": ("B", 1, 5, 7)},
        output_shape=("B", 5, 48),
    )
    assert plan_bias.nodes[0].output_shapes["out"] == ("B", 5, 48)


@pytest.mark.parametrize("src,in_shape,out_shape,code", [
    ("sdpa(q, k, v, 4, kv_heads=3)", {"q": ("B", 4, 16), "k": ("B", 4, 12), "v": ("B", 4, 12)}, ("B", 4, 16), "E_CONSTRAINT"),
    ("sdpa(q, k, v, 4, log_decay=d, causal=False)", {"q": ("B", 4, 16), "k": ("B", 4, 16), "v": ("B", 4, 16), "d": ("B", 4, 4)}, ("B", 4, 16), "E_ARGUMENT"),
    ("sdpa(q, k, v, 4, causal=True)", {"q": ("B", 4, 16), "k": ("B", 6, 16), "v": ("B", 6, 16)}, ("B", 4, 16), "E_CONSTRAINT"),
    ("sdpa(q, k, v, 4, attn_bias=b)", {"q": ("B", 4, 16), "k": ("B", 4, 16), "v": ("B", 4, 16), "b": ("B", 4)}, ("B", 4, 16), "E_RANK"),
    ("sdpa(q, k, v, 4, attn_bias=b)", {"q": ("B", 4, 16), "k": ("B", 4, 16), "v": ("B", 4, 16), "b": ("B", 3, 4, 4)}, ("B", 4, 16), "E_CONSTRAINT"),
    ("sdpa(q, k, v, 4)", {"q": ("B", 4, 16), "k": ("B", 4, 24), "v": ("B", 4, 16)}, ("B", 4, 16), "E_CONSTRAINT"),
    ("sdpa(q, k, 4)", {"q": ("B", 4, 16), "k": ("B", 4, 16)}, ("B", 4, 16), "E_BINDING"),
])
def test_sdpa_validation_errors(src, in_shape, out_shape, code):
    with pytest.raises(HNDLError) as exc:
        resolve(src, input_shape=in_shape, output_shape=out_shape)
    assert exc.value.code == code


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize("variant", ["plain_gqa", "window", "log_decay", "log_decay_window_softcap", "decoupled_scale"])
def test_sdpa_inference_cache_streaming_parity(device, prepared, variant):
    sources = {
        "plain_gqa": (
            "q = linear(x, 32, bias=False)\nk = linear(x, 16, bias=False)\nv = linear(x, 16, bias=False)\n"
            "sdpa(q, k, v, 4, kv_heads=2, causal=True)"
        ),
        "window": (
            "q = linear(x, 32, bias=False)\nk = linear(x, 16, bias=False)\nv = linear(x, 16, bias=False)\n"
            "sdpa(q, k, v, 4, kv_heads=2, causal=True, window_size=3)"
        ),
        "log_decay": (
            "q = linear(x, 32, bias=False)\nk = linear(x, 16, bias=False)\nv = linear(x, 16, bias=False)\n"
            "f = linear(x, 4)\nlog_f = scale(softplus(scale(f, -1.0)), -1.0)\n"
            "sdpa(q, k, v, 4, kv_heads=2, log_decay=log_f, causal=True)"
        ),
        "log_decay_window_softcap": (
            "q = linear(x, 32, bias=False)\nk = linear(x, 16, bias=False)\nv = linear(x, 16, bias=False)\n"
            "f = linear(x, 4)\nlog_f = scale(softplus(scale(f, -1.0)), -1.0)\n"
            "sdpa(q, k, v, 4, kv_heads=2, log_decay=log_f, causal=True, window_size=4, logit_softcap=15.0)"
        ),
        "decoupled_scale": (
            "q = linear(x, 16, bias=False)\nk = linear(x, 8, bias=False)\nv = linear(x, 16, bias=False)\n"
            "sdpa(q, k, v, 4, kv_heads=2, causal=True, qk_scale=1.0)"
        ),
    }
    model = network(sources[variant], input_shape=("B", 9, 16), output_shape=("B", 9, 32), device=device, initialization_seed=5).eval()
    executor = model.prepare() if prepared else model
    x = torch.randn(2, 9, 16, device=device)
    with torch.no_grad():
        expected = model(x)
        cache = InferenceCache(max_seq_len=16)
        chunked = torch.cat([executor(part, cache=cache) for part in x.split((3, 1, 2, 1, 2), dim=1)], dim=1)
        torch.testing.assert_close(chunked, expected, atol=2e-5, rtol=2e-4)
        assert cache.allocated_bytes > 0
        cache.reset()
        tok_by_tok = torch.cat([executor(part, cache=cache) for part in x.split(1, dim=1)], dim=1)
        torch.testing.assert_close(tok_by_tok, expected, atol=2e-5, rtol=2e-4)


def test_sdpa_cache_rejects_noncausal_and_attn_bias():
    m_noncausal = network(
        "q = linear(x, 16)\nk = linear(x, 16)\nv = linear(x, 16)\nsdpa(q, k, v, 2, causal=False)",
        input_shape=("B", 4, 16), output_shape=("B", 4, 16), device="cpu",
    ).eval()
    with torch.no_grad(), pytest.raises(HNDLError, match="causal"):
        m_noncausal(torch.randn(1, 1, 16), cache=InferenceCache(8))

    m_bias = network(
        "sdpa(q, k, v, 2, attn_bias=b, causal=True)",
        input_shape={"q": ("B", 4, 16), "k": ("B", 4, 16), "v": ("B", 4, 16), "b": ("B", 1, 4, 4)},
        output_shape=("B", 4, 16), device="cpu",
    ).eval()
    with torch.no_grad(), pytest.raises(HNDLError, match="attn_bias|rank-2"):
        m_bias(torch.randn(1, 1, 16), torch.randn(1, 1, 16), torch.randn(1, 1, 16), torch.zeros(1, 1, 1, 1), cache=InferenceCache(8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_sdpa_reduced_precision_and_flex_on_cuda(dtype):
    src = (
        "q = linear(x, 64, bias=False)\nk = linear(x, 32, bias=False)\nv = linear(x, 32, bias=False)\n"
        "f = linear(x, 4)\nlog_f = scale(softplus(scale(f, -1.0)), -1.0)\n"
        "sdpa(q, k, v, 4, kv_heads=2, log_decay=log_f, causal=True)"
    )
    plan = resolve(src, input_shape=("B", 8, 32), output_shape=("B", 8, 64), dtype=dtype)
    model = build(plan, device="cuda:0", initialization_seed=7)
    td = getattr(torch, dtype)
    x = torch.randn(2, 8, 32, device="cuda:0", dtype=td, requires_grad=True)
    out = model(x=x)["output"]
    assert out.dtype == td and out.isfinite().all()
    out.float().square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()

    # Prepared FlexAttention on CUDA for window + softcap without bias/log_decay.
    src_flex = (
        "q = linear(x, 64, bias=False)\nk = linear(x, 32, bias=False)\nv = linear(x, 32, bias=False)\n"
        "sdpa(q, k, v, 4, kv_heads=2, causal=True, window_size=4, logit_softcap=20.0)"
    )
    m_flex = network(src_flex, input_shape=("B", 8, 32), output_shape=("B", 8, 64), device="cuda:0", initialization_seed=3).eval()
    prep = m_flex.prepare(attention_backend="auto")
    xf = torch.randn(2, 8, 32, device="cuda:0")
    with torch.no_grad():
        torch.testing.assert_close(prep(xf), m_flex(xf), atol=1e-4, rtol=1e-4)


def test_sdpa_profile_matching_export_and_standalone_codegen():
    src = (
        "q = linear(x, 32, bias=False)\nk = linear(x, 16, bias=False)\nv = linear(x, 24, bias=False)\n"
        "f = linear(x, 4)\nlog_f = scale(softplus(scale(f, -1.0)), -1.0)\n"
        "sdpa(q, k, v, 4, kv_heads=2, log_decay=log_f, causal=True, window_size=4, name='core')"
    )
    plan = resolve(src, input_shape=("B", 8, 16), output_shape=("B", 8, 48))
    prof = plan.profile(batch_size=2, cache_capacity=16)
    core_p = prof["core"]
    assert core_p.total_parameters == 0
    # 2*B*H*T*T*(hd + vhd) + 3*B*H*T*T + B*H*T*T
    assert core_p.forward_flops == 2 * 2 * 4 * 8 * 8 * (8 + 12) + 4 * 2 * 4 * 8 * 8
    # KV (window=4): B * kv_heads * (8+12) * 4 * 4 + log_decay: B * 4 * (4 + 1) * 4
    assert core_p.kv_cache_bytes == 2 * 2 * 20 * 4 * 4 + 2 * 4 * 5 * 4

    # Stateless alignment skips sdpa nodes.
    alignment = align_plans(plan, plan)
    assert all(m.target_node != "core" for m in alignment.matches)

    # Standalone Python export & prepare_for_export parity.
    model = build(plan, device="cpu", initialization_seed=9).eval()
    ns = {}
    exec(plan.to_python_source(), ns)
    gen = ns["Model"]().eval()
    gen.load_state_dict(model.state_dict())
    exp = prepare_for_export(model)
    x = torch.randn(2, 8, 16)
    with torch.no_grad():
        ref_out = model(x=x)["output"]
        torch.testing.assert_close(gen(x), ref_out)
        torch.testing.assert_close(exp(x), ref_out)
    assert ResolvedPlan.from_json(plan.to_json()).semantic_digest == plan.semantic_digest
    assert hndl.parameter_roles(model["core"]) == {}
