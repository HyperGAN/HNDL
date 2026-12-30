"""Comprehensive tests for Ark attention (arXiv:2612.06276) and router supervision."""

import math
import subprocess
import sys

import pytest
import torch
from torch import nn
from torch.nn import functional as F

import hndl
from hndl import HNDLError, Registry, resolve
from hndl._inspection import InspectionRegistry
from hndl.ark import ArkBudgetController, ark_router_supervision
from hndl.inference import InferenceCache
from hndl.operators.ark_attention import ArkAttention
from hndl.testing import available_devices, check_operator
from hndl.torch import build, network

REGISTRY = Registry.builtins()
DEVICES = available_devices()


def _independent_oracle(module: ArkAttention, x: torch.Tensor) -> torch.Tensor:
    """Independent scalar-loop Eq. (3) oracle (no chunking, packing, or branch merge)."""
    b, t, _ = x.shape
    if b == 0 or t == 0:
        return x * 0.0
    calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    h = module.heads
    g = module.kv_heads
    m = h // g
    d_k = module.head_dim
    d_v = module.v_head_dim

    q_base = F.linear(x, module.q_proj.weight, module.q_proj.bias)
    k_base = F.linear(x, module.k_proj.weight, module.k_proj.bias)
    v = F.linear(x, module.v_proj.weight, module.v_proj.bias).view(b, t, g, d_v).to(calc_dtype)

    q_exp = q_base.view(b, t, h, d_k)
    k_exp = k_base.view(b, t, g, d_k)
    if module.lora_rank > 0:
        q_lin = (q_base + module.lin_q_up(module.lin_q_down(x))).view(b, t, h, d_k)
        k_lin = (k_base + module.lin_k_up(module.lin_k_down(x))).view(b, t, g, d_k)
    else:
        q_lin = q_exp
        k_lin = k_exp

    if module.qk_norm:
        q_exp = module.exp_q_norm(q_exp)
        k_exp = module.exp_k_norm(k_exp)
        q_lin = module.lin_q_norm(q_lin)
        k_lin = module.lin_k_norm(k_lin)

    q_exp = q_exp.to(calc_dtype)
    k_exp = k_exp.to(calc_dtype)
    q_lin = q_lin.to(calc_dtype)
    k_lin = k_lin.to(calc_dtype)

    def log_phi(u):
        if module.feature_map == "elu":
            return torch.where(u > 0.0, torch.log1p(u.clamp(min=0.0)), u)
        if module.feature_map == "relu":
            return torch.log(F.relu(u) + module.eps)
        return u

    lq = log_phi(q_lin)
    lk = log_phi(k_lin)

    r_scores = torch.sigmoid(module.router_proj(x.detach()).to(calc_dtype))
    retain = module._compute_routing(r_scores, offset=0)

    if module.use_decay:
        log_f = F.logsigmoid(module.f_proj(x).to(calc_dtype))
        cum_l = torch.cumsum(log_f, dim=1)  # [B, T, G]
    else:
        cum_l = torch.zeros((b, t, g), device=x.device, dtype=calc_dtype)

    scale = 1.0 / math.sqrt(d_k)
    log_scale = math.log(scale)

    # Explicit causal hybrid scores [B, H, T, T].
    q_e = q_exp.permute(0, 2, 1, 3)  # [B, H, T, d_k]
    k_e = k_exp.repeat_interleave(m, dim=2).permute(0, 2, 1, 3)
    v_e = v.repeat_interleave(m, dim=2).permute(0, 2, 1, 3)
    lq_e = lq.permute(0, 2, 1, 3)
    lk_e = lk.repeat_interleave(m, dim=2).permute(0, 2, 1, 3)
    ret_e = retain.repeat_interleave(m, dim=2).permute(0, 2, 1)  # [B, H, T]
    cl_e = cum_l.repeat_interleave(m, dim=2).permute(0, 2, 1)   # [B, H, T]

    s_exp = torch.matmul(q_e, k_e.transpose(-2, -1)) * scale
    s_lin = torch.logsumexp(lq_e.unsqueeze(-2) + lk_e.unsqueeze(-3), dim=-1) + log_scale
    decay = (cl_e.unsqueeze(-1) - cl_e.unsqueeze(-2)).clamp(max=0.0)
    s_hybrid = torch.where(ret_e.unsqueeze(-2), s_exp + decay, s_lin + decay)

    idx = torch.arange(t, device=x.device)
    causal = (idx[:, None] >= idx[None, :]).view(1, 1, t, t)
    s_hybrid = torch.where(causal, s_hybrid, torch.full_like(s_hybrid, float("-inf")))
    w = torch.softmax(s_hybrid, dim=-1)
    o = torch.matmul(w, v_e).permute(0, 2, 1, 3).to(x.dtype)  # [B, T, H, d_v]

    gate = F.silu(module.g_proj(x)).view(b, t, h, d_v)
    return module.o_proj((module.o_norm(o) * gate).reshape(b, t, h * d_v))


def _randomize_lora(module: ArkAttention) -> None:
    if module.lora_rank > 0:
        with torch.no_grad():
            module.lin_q_up.weight.normal_(0.0, 0.2)
            module.lin_k_up.weight.normal_(0.0, 0.2)


def _tolerances(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float64:
        return 1e-10, 1e-10
    if dtype == torch.float32:
        return 1e-4, 1e-4
    if dtype == torch.bfloat16:
        return 3e-2, 3e-2
    return 1e-2, 1e-2


# ---------------------------------------------------------------------------
# 1. Standard HNDL operator harness & static inspection
# ---------------------------------------------------------------------------


def test_passes_standard_operator_checks():
    check_operator(REGISTRY, "ark_attention")


def test_static_inspection_and_parameter_roles():
    insp = InspectionRegistry()
    schema = insp.get("ark_attention")
    runtime = REGISTRY.get("ark_attention")
    for attr in ("key", "args", "inputs", "outputs", "init_symbols", "init_shapes", "examples"):
        assert getattr(schema, attr) == getattr(runtime, attr), attr

    # Verify cold InspectionRegistry does not import torch.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from hndl._inspection import InspectionRegistry; "
            "spec = InspectionRegistry().get('ark_attention'); "
            "assert spec.key == 'ark_attention@1'; assert 'torch' not in sys.modules",
        ],
        check=True,
    )

    # Verify parameter_roles covers 100% of parameters across configurations.
    for src in (
        "ark_attention(4, kv_heads=2, lora_rank=8, bias=True, router_bias=True)",
        'ark_attention(4, kv_heads=2, lora_rank=0, qk_norm=False, policy="nope")',
    ):
        plan = resolve(src, input_shape=("B", 8, 32), output_shape=("B", 8, 32))
        model = build(plan, device="cpu", initialization_seed=1)
        layer = model[0]
        roles = hndl.parameter_roles(layer)
        assert set(roles) == set(dict(layer.named_parameters(remove_duplicate=False)))


# ---------------------------------------------------------------------------
# 2. Forward & backward parity vs independent oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seq_len", [1, 7, 16, 17, 65])
@pytest.mark.parametrize("chunk_size", [4, 16, 64])
def test_forward_backward_parity_seq_and_chunk(device, seq_len, chunk_size):
    torch.manual_seed(10 + seq_len + chunk_size)
    layer = ArkAttention(
        heads=4,
        kv_heads=2,
        head_dim=8,
        lora_rank=8,
        feature_map="elu",
        qk_norm=True,
        use_decay=True,
        chunk_size=chunk_size,
        D=32,
    ).to(device)
    _randomize_lora(layer)

    x1 = torch.randn(2, seq_len, 32, device=device, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    y_actual = layer(x1)
    y_expected = _independent_oracle(layer, x2)
    torch.testing.assert_close(y_actual, y_expected, rtol=1e-4, atol=1e-4)

    grad_out = torch.randn_like(y_actual)
    layer.zero_grad()
    (y_actual * grad_out).sum().backward()
    actual_pgrads = {
        n: p.grad.detach().clone() for n, p in layer.named_parameters() if not n.startswith("router_proj")
    }
    assert torch.equal(layer.router_proj.weight.grad, torch.zeros_like(layer.router_proj.weight))

    layer.zero_grad()
    (y_expected * grad_out).sum().backward()
    torch.testing.assert_close(x1.grad, x2.grad, rtol=1e-4, atol=1e-4)
    for n, p in layer.named_parameters():
        if n.startswith("router_proj"):
            continue
        expected_g = torch.zeros_like(p) if p.grad is None else p.grad
        torch.testing.assert_close(actual_pgrads[n], expected_g, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("kv_heads", [1, 2, 4])
@pytest.mark.parametrize("feature_map", ["elu", "relu", "exp"])
@pytest.mark.parametrize("lora_rank", [0, 8])
@pytest.mark.parametrize("qk_norm", [False, True])
@pytest.mark.parametrize("use_decay", [False, True])
def test_forward_backward_parity_feature_matrix(
    kv_heads, feature_map, lora_rank, qk_norm, use_decay
):
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    layer = ArkAttention(
        heads=4,
        kv_heads=kv_heads,
        head_dim=8,
        v_head_dim=6,
        lora_rank=lora_rank,
        feature_map=feature_map,
        qk_norm=qk_norm,
        use_decay=use_decay,
        chunk_size=8,
        bias=True,
        router_bias=True,
        D=32,
    ).to(dev)
    _randomize_lora(layer)

    x1 = torch.randn(2, 17, 32, device=dev, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    y_actual = layer(x1)
    y_expected = _independent_oracle(layer, x2)
    torch.testing.assert_close(y_actual, y_expected, rtol=2e-4, atol=2e-4)

    grad_out = torch.randn_like(y_actual)
    (y_actual * grad_out).sum().backward()
    layer.zero_grad()
    (y_expected * grad_out).sum().backward()
    torch.testing.assert_close(x1.grad, x2.grad, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize(
    "dtype",
    [torch.float64, torch.float32, torch.bfloat16, torch.float16],
)
def test_forward_backward_parity_dtypes(device, dtype):
    if device == "cpu" and dtype == torch.float16:
        pytest.skip("float16 linear/norm backward is qualified on CUDA")
    torch.manual_seed(77)
    layer = ArkAttention(
        heads=4,
        kv_heads=2,
        head_dim=8,
        lora_rank=8,
        feature_map="elu",
        qk_norm=True,
        use_decay=True,
        chunk_size=8,
        D=32,
    ).to(device=device, dtype=dtype)
    _randomize_lora(layer)

    x1 = torch.randn(2, 17, 32, device=device, dtype=dtype, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    y_actual = layer(x1)
    y_expected = _independent_oracle(layer, x2)
    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(y_actual, y_expected, rtol=rtol, atol=atol)

    grad_out = torch.randn_like(y_actual)
    (y_actual * grad_out).sum().backward()
    layer.zero_grad()
    (y_expected * grad_out).sum().backward()
    assert x1.grad is not None and x1.grad.isfinite().all()
    torch.testing.assert_close(x1.grad, x2.grad, rtol=rtol, atol=atol)


# ---------------------------------------------------------------------------
# 3. torch.autograd.gradcheck in float64
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_decay", [True, False])
@pytest.mark.parametrize("feature_map", ["elu", "relu", "exp"])
def test_gradcheck_float64(use_decay, feature_map):
    torch.manual_seed(123)
    layer = ArkAttention(
        heads=4,
        kv_heads=2,
        head_dim=4,
        v_head_dim=4,
        lora_rank=4,
        feature_map=feature_map,
        qk_norm=True,
        use_decay=use_decay,
        chunk_size=4,
        router_bias=True,
        D=16,
    ).double()
    _randomize_lora(layer)
    # Push router logits comfortably away from threshold=0.5 so finite
    # differences never cross the hard routing step boundary while keeping
    # both retained (r=1) and compressed (r=0) tokens active.
    x = torch.randn(2, 7, 16, dtype=torch.float64)
    with torch.no_grad():
        layer.router_proj.weight.zero_()
        layer.router_proj.weight[0, 0] = 3.0
        layer.router_proj.weight[1, 1] = 3.0
        layer.router_proj.bias.zero_()
        x[:, :, 0] = torch.tensor(
            [[1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0], [-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0]],
            dtype=torch.float64,
        )
        x[:, :, 1] = torch.tensor(
            [[-1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0], [1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0]],
            dtype=torch.float64,
        )
        scores = torch.sigmoid(layer.router_proj(x))
        assert (scores - layer.threshold).abs().min().item() > 0.2
    x.requires_grad_(True)

    assert torch.autograd.gradcheck(layer, (x,), eps=1e-6, atol=1e-4)


# ---------------------------------------------------------------------------
# 4. Edge cases: empty shapes, all-exp/all-lin, ragged, extreme decay/acts,
#    exact threshold equality
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(0, 8, 16), (2, 0, 16)])
def test_empty_batch_or_seq(device, shape):
    layer = ArkAttention(heads=4, kv_heads=2, lora_rank=4, chunk_size=8, D=16).to(device)
    x = torch.randn(*shape, device=device, requires_grad=True)
    out = layer(x)
    assert out.shape == shape
    assert out.dtype == x.dtype
    out.sum().backward()
    assert x.grad is not None and x.grad.shape == shape


@pytest.mark.parametrize("mode", ["all_kv", "all_recurrent"])
def test_all_exp_and_all_lin_branches_and_param_grads(device, mode):
    torch.manual_seed(9)
    layer = ArkAttention(
        heads=4, kv_heads=2, lora_rank=8, chunk_size=8, bias=True, router_bias=True, D=32
    ).to(device)
    _randomize_lora(layer)
    layer.configure_routing(mode)

    x1 = torch.randn(2, 17, 32, device=device, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y_actual = layer(x1)
    y_expected = _independent_oracle(layer, x2)
    torch.testing.assert_close(y_actual, y_expected, rtol=1e-4, atol=1e-4)

    y_actual.square().mean().backward()
    assert x1.grad is not None and x1.grad.isfinite().all()
    # Every trainable parameter must receive a finite (non-None) gradient tensor
    # for DDP / test_network_examples safety, and router_proj must be exact 0.0.
    for name, p in layer.named_parameters():
        assert p.grad is not None, f"{name} missing grad under {mode}"
        assert p.grad.isfinite().all(), f"{name} non-finite grad under {mode}"
        if name.startswith("router_proj"):
            assert torch.equal(p.grad, torch.zeros_like(p)), f"{name} got nonzero lm grad"


def test_ragged_batch_0_1_all_alternating(device):
    """Ragged routing where each (b, g) has 0, 1, all, or alternating retained tokens."""
    torch.manual_seed(55)
    t = 12
    layer = ArkAttention(
        heads=4, kv_heads=2, lora_rank=8, chunk_size=5, router_bias=True, D=16
    ).to(device)
    _randomize_lora(layer)

    # Craft x and router_proj so we get exact desired per-(b, g) retain masks:
    # (b=0, g=0): 0 retained;      (b=0, g=1): 1 retained (at t=7)
    # (b=1, g=0): all retained;    (b=1, g=1): alternating retained
    x = torch.randn(2, t, 16, device=device)
    with torch.no_grad():
        layer.router_proj.weight.zero_()
        layer.router_proj.bias.zero_()
        # Use feature 0 for group 0 and feature 1 for group 1.
        layer.router_proj.weight[0, 0] = 10.0
        layer.router_proj.weight[1, 1] = 10.0
        x[0, :, 0] = -1.0  # 0 retained
        x[0, :, 1] = -1.0
        x[0, 7, 1] = 1.0   # 1 retained at t=7
        x[1, :, 0] = 1.0   # all retained
        x[1, :, 1] = torch.tensor(
            [1.0 if i % 2 == 0 else -1.0 for i in range(t)], device=device
        )  # alternating

    x1 = x.clone().requires_grad_(True)
    x2 = x.clone().requires_grad_(True)
    y_actual = layer(x1)
    y_expected = _independent_oracle(layer, x2)
    torch.testing.assert_close(y_actual, y_expected, rtol=1e-4, atol=1e-4)

    g_out = torch.randn_like(y_actual)
    (y_actual * g_out).sum().backward()
    layer.zero_grad()
    (y_expected * g_out).sum().backward()
    torch.testing.assert_close(x1.grad, x2.grad, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("feature_map", ["elu", "relu", "exp"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_extreme_decay_and_activations_reduced_precision(feature_map, dtype):
    if dtype == torch.float16 and not torch.cuda.is_available():
        pytest.skip("float16 test requires CUDA")
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(31)
    layer = ArkAttention(
        heads=4,
        kv_heads=2,
        lora_rank=4,
        feature_map=feature_map,
        qk_norm=False,
        use_decay=True,
        chunk_size=8,
        D=16,
    ).to(device=dev, dtype=dtype)
    with torch.no_grad():
        layer.f_proj.weight.zero_()
        layer.f_proj.bias.fill_(-50.0)
        # Keep projection outputs around -100 without overflowing fp16 GEMMs.
        layer.q_proj.weight.mul_(0.05)
        layer.k_proj.weight.mul_(0.05)
        layer.v_proj.weight.mul_(0.05)
        layer.o_proj.weight.mul_(0.05)
        layer.g_proj.weight.mul_(0.05)

    x = torch.full((2, 16, 16), -100.0, device=dev, dtype=dtype, requires_grad=True)
    out = layer(x)
    assert out.dtype == dtype
    assert out.isfinite().all(), f"non-finite output for {feature_map} / {dtype}"
    out.float().square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()
    for name, p in layer.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), f"non-finite grad in {name}"


def test_exact_threshold_equality_routes_to_linear(device):
    torch.manual_seed(88)
    layer = ArkAttention(
        heads=4, kv_heads=2, lora_rank=8, threshold=0.5, router_bias=False, D=16
    ).to(device)
    _randomize_lora(layer)
    with torch.no_grad():
        layer.router_proj.weight.zero_()  # sigmoid(0.0) == 0.5 == threshold exactly

    x = torch.randn(2, 12, 16, device=device)
    layer.configure_routing("learned")
    y_eq = layer(x)

    layer.configure_routing("all_recurrent")
    y_lin = layer(x)
    torch.testing.assert_close(y_eq, y_lin, rtol=0.0, atol=0.0)

    # Also verify InferenceCache retains 0 KV tokens and collector sees linear_fraction == 1.0.
    layer.configure_routing("learned")
    with ark_router_supervision(layer) as sup:
        layer(x)
        _, metrics = sup.loss()
    assert metrics["linear_fraction"] == pytest.approx(1.0)
    assert metrics["kv_fraction"] == pytest.approx(0.0)

    layer.eval()
    cache = InferenceCache(max_seq_len=16)
    with torch.no_grad():
        layer(x, cache=cache, node_id="ark")
    assert int(cache["ark"].tensors["kv_len"].max().item()) == 0


# ---------------------------------------------------------------------------
# 5. Router supervision (ark_router_supervision + ArkBudgetController)
# ---------------------------------------------------------------------------


def test_router_supervision_strict_gradient_isolation(device):
    torch.manual_seed(17)
    model = network(
        "ark_attention(4, kv_heads=2, lora_rank=8, chunk_size=8, router_bias=True)\n"
        "ark_attention(4, kv_heads=2, lora_rank=8, chunk_size=8, router_bias=True)",
        input_shape=("B", 16, 32),
        output_shape=("B", 16, 32),
        device=device,
    )
    for mod in model.modules():
        if isinstance(mod, ArkAttention):
            _randomize_lora(mod)

    x = torch.randn(2, 16, 32, device=device, requires_grad=True)

    # Pass 1: LM loss alone -> exact 0.0 on router_proj, nonzero on backbone.
    model.zero_grad()
    out = model(x)
    out.square().mean().backward()
    assert x.grad is not None and x.grad.abs().sum().item() > 0.0
    for name, p in model.named_parameters():
        assert p.grad is not None, f"{name} missing grad on lm_loss"
        if "router_proj" in name:
            assert torch.equal(p.grad, torch.zeros_like(p)), f"{name} received nonzero lm_loss grad"
    assert model[0].q_proj.weight.grad.abs().sum().item() > 0.0

    # Pass 2: Router loss alone -> nonzero on router_proj, None on backbone & x.
    model.zero_grad()
    x.grad = None
    with ark_router_supervision(model, num_queries=6, target_kv_ratio=0.1) as sup:
        _ = model(x)
        router_loss, metrics = sup.loss(lambda_approx=1.0, lambda_budget=1.0)
    assert set(metrics) == {
        "approx_loss",
        "budget_loss",
        "linear_fraction",
        "kv_fraction",
        "lambda_budget",
        "num_layers",
    }
    assert metrics["num_layers"] == 2
    assert metrics["approx_loss"] >= 0.0
    assert 0.0 <= metrics["linear_fraction"] <= 1.0
    assert metrics["kv_fraction"] == pytest.approx(1.0 - metrics["linear_fraction"])

    router_loss.backward()
    assert x.grad is None, "router_loss leaked gradient into input x"
    for name, p in model.named_parameters():
        if "router_proj" in name:
            assert p.grad is not None and p.grad.isfinite().all()
            assert p.grad.abs().sum().item() > 0.0, f"{name} got zero router_loss grad"
        else:
            assert p.grad is None, f"backbone param {name} received gradient from router_loss"


def test_cross_layer_pooling_and_ste_exact_gradient():
    """Verify cross-layer pooling allows uneven per-layer KV and STE matches analytical grad."""
    torch.manual_seed(202)
    b, t, d = 2, 10, 16
    layer1 = ArkAttention(heads=4, kv_heads=2, lora_rank=4, router_bias=True, D=d)
    layer2 = ArkAttention(heads=4, kv_heads=2, lora_rank=4, router_bias=True, D=d)
    model = nn.Sequential(layer1, layer2)

    # Case A: Layer 1 retains 4/20 (80% linear), Layer 2 retains 0/20 (100% linear)
    # -> pooled linear fraction = 90% == 1 - 0.1 -> budget_loss == 0.0!
    x = torch.randn(b, t, d)
    with torch.no_grad():
        layer1.router_proj.weight.zero_()
        layer1.router_proj.bias.fill_(-5.0)
        layer1.router_proj.weight[0, 0] = 20.0  # driven by x[..., 0]
        x[:, :, 0] = -1.0
        x[:, :4, 0] = 1.0  # 4 retained in group 0 of layer 1; 0 in group 1 -> 4/20 KV
        layer2.router_proj.weight.zero_()
        layer2.router_proj.bias.fill_(-5.0)  # 0/20 KV in layer 2

    with ark_router_supervision(model, num_queries=4, target_kv_ratio=0.1) as sup:
        _ = model(x)
        loss_a, metrics_a = sup.loss(lambda_approx=0.0, lambda_budget=1.0)
    assert metrics_a["linear_fraction"] == pytest.approx(0.9, abs=1e-6)
    assert metrics_a["budget_loss"] == pytest.approx(0.0, abs=1e-6)
    assert loss_a.item() == pytest.approx(0.0, abs=1e-6)

    # Case B: Both layers exceed KV budget (pooled linear < 0.9) -> exact STE gradient check.
    with torch.no_grad():
        layer1.router_proj.weight.normal_(0.0, 0.1)
        layer1.router_proj.bias.fill_(2.0)  # all > threshold -> linear_fraction = 0.0
        layer2.router_proj.weight.normal_(0.0, 0.1)
        layer2.router_proj.bias.fill_(2.0)

    model.zero_grad()
    with ark_router_supervision(model, num_queries=4, target_kv_ratio=0.1) as sup:
        h1 = layer1(x)
        _ = layer2(h1)
        budget_only, metrics_b = sup.loss(lambda_approx=0.0, lambda_budget=1.0)
    assert metrics_b["linear_fraction"] == pytest.approx(0.0, abs=1e-6)
    assert metrics_b["budget_loss"] == pytest.approx(0.9, abs=1e-6)
    budget_only.backward()

    # Analytical STE gradient for layer1.router_proj.bias:
    # budget_loss = (1/B) sum_b (0.9 - (1/N_total) sum_{l,t,g} (1 - r_tilde))
    # d(budget_loss)/d(r_tilde) = +1 / (B * N_total), and d(r_tilde)/d(z) = r_tilde * (1 - r_tilde).
    n_total = 2 * t * layer1.kv_heads
    with torch.no_grad():
        r1 = torch.sigmoid(layer1.router_proj(x))
        expected_bias_grad = (r1 * (1.0 - r1)).sum(dim=(0, 1)) / (b * n_total)
    torch.testing.assert_close(layer1.router_proj.bias.grad, expected_bias_grad, rtol=1e-5, atol=1e-6)


def test_budget_controller_ema_step_and_state_dict():
    ctrl = ArkBudgetController(
        target_kv_ratio=0.1, lambda_init=0.0, eta=0.5, ema_decay=0.8, lambda_max=2.0
    )
    # Target linear = 0.9. Realized = 0.5 -> deficit = +0.4
    # ema_1 = 0.8 * 0.0 + 0.2 * 0.4 = 0.08; lam_1 = 0.0 + 0.5 * 0.08 = 0.04
    lam1 = ctrl.step(0.5)
    assert ctrl.ema_deficit == pytest.approx(0.08)
    assert lam1 == pytest.approx(0.04)
    assert ctrl.lambda_budget == pytest.approx(0.04)

    # Sustained deficit pushes lambda up and clips at lambda_max=2.0.
    for _ in range(50):
        ctrl.step(0.0)
    assert ctrl.lambda_budget == pytest.approx(2.0)

    # State dict round-trip.
    sd = ctrl.state_dict()
    ctrl2 = ArkBudgetController()
    ctrl2.load_state_dict(sd)
    assert ctrl2.state_dict() == sd

    # Surplus (realized = 1.0 -> deficit = -0.1) drives lambda back down to floor 0.0.
    for _ in range(100):
        ctrl2.step(torch.tensor(1.0))
    assert ctrl2.lambda_budget == pytest.approx(0.0)

    # Controller integration with collector.loss(controller=ctrl).
    layer = ArkAttention(heads=4, kv_heads=2, lora_rank=4, D=16)
    ctrl3 = ArkBudgetController(target_kv_ratio=0.2, lambda_init=0.75)
    x = torch.randn(2, 8, 16)
    with ark_router_supervision(layer, num_queries=4) as sup:
        layer(x)
        _, metrics = sup.loss(controller=ctrl3)
    assert metrics["lambda_budget"] == pytest.approx(0.75)
    assert ctrl3.lambda_budget == pytest.approx(0.75)  # loss() does not mutate controller


NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize("name, value", [
    ("target_kv_ratio", NAN), ("target_kv_ratio", 2.0),
    ("lambda_init", NAN), ("lambda_init", -1.0), ("lambda_init", 10.5),
    ("eta", NAN), ("eta", INF), ("eta", -1.0),
    ("ema_decay", NAN), ("ema_decay", 1.0),
    ("lambda_max", NAN), ("lambda_max", INF), ("lambda_max", -1.0),
])
def test_budget_controller_rejects_invalid_settings(name, value):
    with pytest.raises(ValueError, match=f"{name} must be"):
        ArkBudgetController(**{name: value})


@pytest.mark.parametrize("value", [NAN, INF, -INF, -0.1, 1.1, torch.tensor(NAN)])
def test_budget_controller_step_rejects_an_invalid_fraction_and_recovers(value):
    ctrl = ArkBudgetController(target_kv_ratio=0.1, eta=0.5, ema_decay=0.8, lambda_max=2.0)
    before = ctrl.state_dict()
    with pytest.raises(ValueError, match=r"realized_linear_fraction must be in \[0.0, 1.0\]"):
        ctrl.step(value)
    assert ctrl.state_dict() == before
    assert ctrl.step(0.5) == pytest.approx(0.04)


@pytest.mark.parametrize("changes, message", [
    ({"target_kv_ratio": 2.0}, "target_kv_ratio must be"),
    ({"eta": -1.0}, "eta must be"),
    ({"eta": NAN}, "eta must be"),
    ({"ema_decay": 5.0}, "ema_decay must be"),
    ({"lambda_max": -1.0}, "lambda_max must be"),
    ({"lambda_max": 0.25}, "lambda_budget must be"),
    ({"lambda_budget": -0.5}, "lambda_budget must be"),
    ({"lambda_budget": NAN}, "lambda_budget must be"),
    ({"ema_deficit": NAN}, "ema_deficit must be"),
    ({"ema_deficit": -INF}, "ema_deficit must be"),
])
def test_budget_controller_load_rejects_an_invalid_state_unchanged(changes, message):
    ctrl = ArkBudgetController(target_kv_ratio=0.3, lambda_init=0.75, eta=0.2, ema_decay=0.7, lambda_max=3.0)
    ctrl.step(0.5)
    before = ctrl.state_dict()
    # Every other entry is valid and differs from ``ctrl``, so a partial load would show.
    state = {"target_kv_ratio": 0.1, "lambda_budget": 0.5, "ema_deficit": 0.1,
             "eta": 0.5, "ema_decay": 0.8, "lambda_max": 2.0}
    with pytest.raises(ValueError, match=message):
        ctrl.load_state_dict({**state, **changes})
    assert ctrl.state_dict() == before
    ctrl.load_state_dict(state)
    assert ctrl.state_dict() == state


@pytest.mark.parametrize("missing", ["lambda_budget", "ema_deficit"])
def test_budget_controller_load_names_a_missing_key_and_leaves_the_controller_unchanged(missing):
    ctrl = ArkBudgetController(target_kv_ratio=0.1)
    before = ctrl.state_dict()
    state = {"target_kv_ratio": 0.9, "lambda_budget": 0.5, "ema_deficit": 0.1}
    del state[missing]
    with pytest.raises(ValueError, match=f"missing {missing}"):
        ctrl.load_state_dict(state)
    assert ctrl.state_dict() == before


def test_budget_controller_load_keeps_settings_the_state_omits():
    ctrl = ArkBudgetController(target_kv_ratio=0.3, eta=0.2, ema_decay=0.7, lambda_max=3.0)
    ctrl.load_state_dict({"lambda_budget": 2.5, "ema_deficit": -0.1})
    assert ctrl.state_dict() == {"target_kv_ratio": 0.3, "lambda_budget": 2.5, "ema_deficit": -0.1,
                                 "eta": 0.2, "ema_decay": 0.7, "lambda_max": 3.0}
    # The restored budget is held to the controller's own lambda_max when the state has none.
    with pytest.raises(ValueError, match="lambda_budget must be"):
        ctrl.load_state_dict({"lambda_budget": 3.5, "ema_deficit": 0.0})


def test_router_supervision_cleanup_on_normal_and_exception_exit():
    layer = ArkAttention(heads=4, kv_heads=2, lora_rank=4, D=16)
    x = torch.randn(2, 8, 16)

    with ark_router_supervision(layer) as sup:
        assert getattr(layer, "_hndl_ark_collector", None) is sup
        layer(x)
        assert len(sup._records) == 1
    assert getattr(layer, "_hndl_ark_collector", None) is None
    assert len(sup._records) == 0

    with pytest.raises(RuntimeError, match="boom"):
        with ark_router_supervision(layer) as sup2:
            assert getattr(layer, "_hndl_ark_collector", None) is sup2
            layer(x)
            raise RuntimeError("boom")
    assert getattr(layer, "_hndl_ark_collector", None) is None
    assert len(sup2._records) == 0


# ---------------------------------------------------------------------------
# 6. Incremental decoding (InferenceCache)
# ---------------------------------------------------------------------------


def _stream_chunks(callable_fn, x, parts, *, is_layer=False, cache=None):
    cache = cache if cache is not None else InferenceCache(max_seq_len=x.shape[1])
    outs = []
    offset = 0
    for count in parts:
        chunk = x[:, offset : offset + count]
        if is_layer:
            outs.append(callable_fn(chunk, cache=cache, node_id="ark"))
        else:
            outs.append(callable_fn(chunk, cache=cache))
        offset += count
    assert offset == x.shape[1]
    return torch.cat(outs, dim=1), cache


@pytest.mark.parametrize(
    "source",
    [
        "ark_attention(4, kv_heads=2, lora_rank=8, chunk_size=4)",
        'ark_attention(4, kv_heads=2, lora_rank=8, chunk_size=4, policy="nope")',
        "ark_attention(4, kv_heads=1, head_dim=6, v_head_dim=4, lora_rank=0, chunk_size=4)",
    ],
)
@pytest.mark.parametrize("parts", [(1,) * 13, (5, 1, 3, 4), (1, 6, 2, 1, 3)])
@pytest.mark.parametrize("prepared", [False, True])
def test_incremental_decoding_matches_full(device, source, parts, prepared):
    torch.manual_seed(14)
    model = network(
        source,
        input_shape=("B", 13, 16),
        output_shape=("B", 13, 16),
        device=device,
    ).eval()
    _randomize_lora(model[0])
    runner = model.prepare(pack=True) if prepared else model

    x = torch.randn(2, 13, 16, device=device)
    with torch.no_grad():
        expected = runner(x)
        actual, cache = _stream_chunks(runner, x, parts)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
    assert cache.position(model.plan.nodes[0].id) == 13


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("use_decay", [True, False])
def test_incremental_decoding_dtypes(device, dtype, use_decay):
    if device == "cpu" and dtype == torch.float16:
        pytest.skip("float16 execution is qualified on CUDA")
    torch.manual_seed(29)
    layer = ArkAttention(
        heads=4,
        kv_heads=2,
        lora_rank=8,
        use_decay=use_decay,
        chunk_size=4,
        D=16,
    ).to(device=device, dtype=dtype).eval()
    _randomize_lora(layer)

    x = torch.randn(2, 11, 16, device=device, dtype=dtype)
    with torch.inference_mode():
        expected = layer(x)
        actual, cache = _stream_chunks(layer, x, (4, 1, 1, 5), is_layer=True)
    rtol, atol = _tolerances(dtype)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    assert cache.position("ark") == 11


def test_cache_budget_memory_savings_and_dynamic_growth(device):
    torch.manual_seed(61)
    max_seq = 128
    ark_budget = ArkAttention(
        heads=4, kv_heads=2, head_dim=8, target_kv_ratio=0.1, chunk_size=16, D=32
    ).to(device).eval()
    ark_full = ArkAttention(
        heads=4, kv_heads=2, head_dim=8, target_kv_ratio=1.0, chunk_size=16, D=32
    ).to(device).eval()

    x = torch.randn(2, 24, 32, device=device)

    # Under all_recurrent, kv_cap stays at ceil(0.1 * 128) = 13 -> far fewer bytes than full cap=128.
    ark_budget.configure_routing("all_recurrent")
    ark_full.configure_routing("all_recurrent")
    cache_small = InferenceCache(max_seq_len=max_seq)
    cache_large = InferenceCache(max_seq_len=max_seq)
    with torch.no_grad():
        ark_budget(x, cache=cache_small, node_id="a")
        ark_full(x, cache=cache_large, node_id="a")
    assert cache_small["a"].tensors["kv_k"].shape[2] == math.ceil(0.1 * max_seq)
    assert cache_large["a"].tensors["kv_k"].shape[2] == max_seq
    assert cache_small.allocated_bytes < cache_large.allocated_bytes // 2

    # Under all_kv, starting from initial cap=ceil(0.1 * 32)=4 must transparently grow
    # up to 32 while matching full forward bit-for-bit/within fp32 tolerance.
    ark_grow = ArkAttention(
        heads=4, kv_heads=2, head_dim=8, target_kv_ratio=0.1, chunk_size=8, D=32
    ).to(device).eval()
    ark_grow.configure_routing("all_kv")
    x_grow = torch.randn(2, 32, 32, device=device)
    with torch.no_grad():
        expected = ark_grow(x_grow)
        actual, cache_grow = _stream_chunks(ark_grow, x_grow, (5, 1, 1, 7, 1, 17), is_layer=True)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    assert cache_grow["ark"].tensors["kv_k"].shape[2] == 32
    assert (cache_grow["ark"].tensors["kv_len"] == 32).all()


def test_single_token_decode_skips_v_mean_when_retained(device):
    """Algorithm 7: when r == 1, v_mean is untouched (only log_z decays by log_f)."""
    torch.manual_seed(91)
    layer = ArkAttention(heads=4, kv_heads=2, head_dim=4, use_decay=True, D=16).to(device).eval()
    cache = InferenceCache(max_seq_len=8)
    x = torch.randn(2, 4, 16, device=device)

    with torch.no_grad():
        # Step 0..1: compress into recurrent state.
        layer.configure_routing("all_recurrent")
        layer(x[:, :2], cache=cache, node_id="ark")
        v_mean_before = cache["ark"].tensors["v_mean"].clone()
        log_z_before = cache["ark"].tensors["log_z"].clone()

        # Step 2: single token retained (r == 1) -> v_mean unchanged bit-for-bit, log_z decayed.
        layer.configure_routing("all_kv")
        layer(x[:, 2:3], cache=cache, node_id="ark")
        assert torch.equal(cache["ark"].tensors["v_mean"], v_mean_before)
        assert not torch.equal(cache["ark"].tensors["log_z"], log_z_before)


# ---------------------------------------------------------------------------
# 7. Runtime routing interventions & invalid argument error codes
# ---------------------------------------------------------------------------


def test_runtime_routing_interventions(device):
    torch.manual_seed(44)
    layer = ArkAttention(heads=4, kv_heads=2, lora_rank=4, chunk_size=8, D=16).to(device).eval()
    x = torch.randn(2, 16, 16, device=device)

    with torch.no_grad():
        # Periodic mode matches oracle AND matches incremental decoding!
        layer.configure_routing("periodic", period=4)
        y_full = layer(x)
        y_oracle = _independent_oracle(layer, x)
        torch.testing.assert_close(y_full, y_oracle, rtol=1e-4, atol=1e-4)
        y_cached, cache = _stream_chunks(layer, x, (5, 1, 3, 7), is_layer=True)
        torch.testing.assert_close(y_cached, y_full, rtol=1e-4, atol=1e-4)
        # Positions 0, 4, 8, 12 -> exactly 4 retained keys per (b, g).
        assert (cache["ark"].tensors["kv_len"] == 4).all()

        # Periodic via ratio=0.5 -> period=2 -> 8 retained keys.
        layer.configure_routing("periodic", ratio=0.5)
        cache_p = InferenceCache(max_seq_len=16)
        layer(x, cache=cache_p, node_id="ark")
        assert (cache_p["ark"].tensors["kv_len"] == 8).all()

        # Random with ratio=0.0 -> all_recurrent; ratio=1.0 -> all_kv.
        layer.configure_routing("random", ratio=0.0)
        y_r0 = layer(x)
        layer.configure_routing("all_recurrent")
        torch.testing.assert_close(y_r0, layer(x), rtol=0.0, atol=0.0)

        layer.configure_routing("random", ratio=1.0)
        y_r1 = layer(x)
        layer.configure_routing("all_kv")
        torch.testing.assert_close(y_r1, layer(x), rtol=0.0, atol=0.0)

        # Random intermediate ratio runs cleanly and produces finite output.
        layer.configure_routing("random", ratio=0.25)
        assert layer(x).isfinite().all()

        # Back to learned.
        layer.configure_routing("learned")
        torch.testing.assert_close(layer(x), _independent_oracle(layer, x), rtol=1e-4, atol=1e-4)

    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        layer.configure_routing("invalid_mode")
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        layer.configure_routing("random", ratio=1.5)
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        layer.configure_routing("periodic", period=0)
    with pytest.raises(HNDLError, match="E_ARGUMENT"):
        layer.configure_routing("periodic", period=2, ratio=0.5)


@pytest.mark.parametrize(
    "source,code",
    [
        ("ark_attention(4, kv_heads=3)", "E_CONSTRAINT"),
        ("ark_attention(5)", "E_CONSTRAINT"),
        ("ark_attention(0)", "E_ARGUMENT"),
        ("ark_attention(4, threshold=0.0)", "E_ARGUMENT"),
        ("ark_attention(4, threshold=1.0)", "E_ARGUMENT"),
        ("ark_attention(4, target_kv_ratio=-0.1)", "E_ARGUMENT"),
        ("ark_attention(4, target_kv_ratio=1.1)", "E_ARGUMENT"),
        ('ark_attention(4, feature_map="gelu")', "E_ARGUMENT"),
        ("ark_attention(4, chunk_size=0)", "E_ARGUMENT"),
        ("ark_attention(4, chunk_size=513)", "E_ARGUMENT"),
        ("ark_attention(4, eps=0.0)", "E_ARGUMENT"),
        ('ark_attention(4, policy="nope", use_decay=True)', "E_POLICY_CONFLICT"),
    ],
)
def test_invalid_arguments_report_expected_hndl_error(source, code):
    with pytest.raises(HNDLError) as caught:
        resolve(source, input_shape=("B", 8, 32), output_shape=("B", 8, 32))
    assert caught.value.code == code


# ---------------------------------------------------------------------------
# 8. Standalone export & CUDA graph / compiled static-shape parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        "ark_attention(4, kv_heads=2, lora_rank=8, chunk_size=16)",
        'ark_attention(4, kv_heads=2, lora_rank=0, qk_norm=False, policy="nope")',
    ],
)
def test_standalone_python_source_export_parity(source):
    plan = resolve(source, input_shape=("B", 16, 32), output_shape=("B", 16, 32))
    namespace = {}
    exec(plan.to_python_source(), namespace)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        reference = build(plan, device="cpu").eval()
        torch.manual_seed(7)
        generated = namespace["Model"]().eval()

    torch.testing.assert_close(generated.state_dict(), reference.state_dict(), rtol=0, atol=0)
    assert [p.requires_grad for p in generated.parameters()] == [
        p.requires_grad for p in reference.parameters()
    ]
    x = torch.randn(2, 16, 32)
    with torch.no_grad():
        torch.testing.assert_close(generated(x), reference(x=x)["output"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture requires CUDA")
def test_cuda_graph_capture_matches_eager():
    plan = resolve(
        "ark_attention(4, kv_heads=2, lora_rank=8, chunk_size=16)",
        input_shape=("B", 20, 32),
        output_shape=("B", 20, 32),
    )
    model = build(plan, device="cuda:0", initialization_seed=11).eval()
    _randomize_lora(model[0])
    x = torch.randn(2, 20, 32, device="cuda:0")

    with torch.no_grad():
        eager = model(x=x)["output"]
        prepared = model.prepare(backend="cuda_graph")
        replayed = prepared(x=x)["output"]
    torch.testing.assert_close(replayed, eager, rtol=1e-5, atol=1e-5)
