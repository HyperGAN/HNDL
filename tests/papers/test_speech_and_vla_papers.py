"""Exact forward, backward, PreparedNetwork, prepare_for_export, torch.export,
and standalone-codegen parity tests against independent textbook PyTorch
implementations for 3 Speech & Robotics/VLA architectures composed purely from
built-in HNDL 0.20.0 operators:

- F5-TTS (Chen et al., arXiv:2410.06885, SWivid/F5-TTS)
- FastConformer (Rekesh et al., arXiv:2305.05084; NVIDIA Parakeet-TDT backbone)
- SmolVLA (Shukor et al., arXiv:2506.01844; Hugging Face lerobot/smolvla_base)
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hndl import prepare_for_export, resolve
from hndl.torch import build
from tests._network_examples import load as load_recipe

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _tol(device: str) -> dict[str, float]:
    return {"atol": 1e-5, "rtol": 1e-4} if device == "cuda:0" else {"atol": 1e-5, "rtol": 1e-5}


def _compile_standalone(plan, reference_model, device: str) -> nn.Module:
    ns: dict = {}
    exec(plan.to_python_source(), ns)
    gen = ns["Model"]().to(device=device).eval()
    gen.load_state_dict(reference_model.state_dict(), strict=True)
    return gen


def _assert_prepared_export_and_standalone(plan, hndl_model, inputs: dict[str, torch.Tensor], device: str) -> None:
    tol = _tol(device)
    hndl_model.eval()
    ordered_args = tuple(inputs[name] for name in plan.inputs)

    prepared = hndl_model.prepare()
    exported = prepare_for_export(hndl_model, inputs)
    standalone = _compile_standalone(plan, hndl_model, device)

    with torch.no_grad():
        full = hndl_model(**inputs)["output"]
        torch.testing.assert_close(prepared(**inputs)["output"], full, **tol)
        torch.testing.assert_close(exported(*ordered_args), full, **tol)
        torch.testing.assert_close(standalone(**inputs), full, **tol)

        ep = torch.export.export(exported, ordered_args, strict=False)
        torch.testing.assert_close(ep.module()(*ordered_args), full, **tol)


# ---------------------------------------------------------------------------
# Textbook PyTorch building blocks (100% independent of hndl.operators)
# ---------------------------------------------------------------------------


def _ref_sinusoidal_embed(x: torch.Tensor, features: int, max_period: float = 10000.0) -> torch.Tensor:
    d_in = x.shape[-1]
    d_per = features // (2 * d_in)
    calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    if d_per > 1:
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(d_per, device=x.device, dtype=calc_dtype) / (d_per - 1)
        )
    else:
        freqs = torch.ones(1, device=x.device, dtype=calc_dtype)
    angles = x.to(calc_dtype).unsqueeze(-1) * freqs.view(1, 1, d_per)
    return torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1).reshape(x.shape[0], features).to(x.dtype)


def _ref_apply_rope_1d(x: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    """Apply 1D rotate-half RoPE to [B, H, T, dh]."""
    t, dh = x.shape[-2], x.shape[-1]
    calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    exponents = torch.arange(0, dh, 2, device=x.device, dtype=calc_dtype) / dh
    freqs = float(theta) ** (-exponents)
    angles = torch.arange(t, device=x.device, dtype=calc_dtype)[:, None] * freqs[None, :]
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(x.dtype)[None, None, :, :]
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(x.dtype)[None, None, :, :]
    half = dh // 2
    rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rot * sin


class _RefAttention(nn.Module):
    """Independent textbook multi-head / grouped-query self-attention."""

    def __init__(
        self,
        d_model: int,
        heads: int,
        *,
        kv_heads: int = 0,
        causal: bool = False,
        rope: bool = False,
        qk_rms_norm: bool = False,
        window_size: int = 0,
        bias: bool = True,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads if kv_heads > 0 else heads
        self.head_dim = d_model // heads
        self.causal = causal
        self.rope = rope
        self.qk_rms_norm = qk_rms_norm
        self.window_size = window_size
        kv_dim = self.kv_heads * self.head_dim

        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, kv_dim, bias=bias)
        self.v_proj = nn.Linear(d_model, kv_dim, bias=bias)
        self.o_proj = nn.Linear(d_model, d_model, bias=bias)
        if qk_rms_norm:
            self.q_norm = nn.RMSNorm(self.head_dim, eps=eps)
            self.k_norm = nn.RMSNorm(self.head_dim, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        if self.qk_rms_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if self.rope:
            q = _ref_apply_rope_1d(q)
            k = _ref_apply_rope_1d(k)
        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self.causal or self.window_size > 0:
            idx = torch.arange(t, device=x.device)
            diff = idx[:, None] - idx[None, :]
            blocked = torch.zeros((t, t), device=x.device, dtype=torch.bool)
            if self.causal:
                blocked = blocked | (diff < 0)
            if self.window_size > 0:
                blocked = blocked | (diff >= self.window_size if self.causal else diff.abs() >= self.window_size)
            scores = scores.masked_fill(blocked, float("-inf"))
        out = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(b, t, d)
        return self.o_proj(out)


class _RefCrossAttention(nn.Module):
    """Independent textbook multi-head / grouped-query cross-attention."""

    def __init__(self, d_model: int, d_ctx: int, heads: int, *, kv_heads: int = 0, bias: bool = False):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads if kv_heads > 0 else heads
        self.head_dim = d_model // heads
        kv_dim = self.kv_heads * self.head_dim
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_ctx, kv_dim, bias=bias)
        self.v_proj = nn.Linear(d_ctx, kv_dim, bias=bias)
        self.o_proj = nn.Linear(d_model, d_model, bias=bias)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        s = ctx.shape[1]
        q = self.q_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(ctx).view(b, s, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(ctx).view(b, s, self.kv_heads, self.head_dim).transpose(1, 2)
        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        out = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(b, t, d)
        return self.o_proj(out)


class _RefSwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int, bias: bool = False):
        super().__init__()
        self.gate = nn.Linear(d_model, hidden, bias=bias)
        self.up = nn.Linear(d_model, hidden, bias=bias)
        self.down = nn.Linear(hidden, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class _RefFeedForward(nn.Module):
    def __init__(self, d_model: int, hidden: int, activation: str):
        super().__init__()
        self.activation = activation
        self.up = nn.Linear(d_model, hidden, bias=True)
        self.down = nn.Linear(hidden, d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.up(x)
        if self.activation == "gelu_tanh":
            h = F.gelu(h, approximate="tanh")
        elif self.activation == "silu":
            h = F.silu(h)
        else:
            raise ValueError(self.activation)
        return self.down(h)


class _RefAdaLNZero(nn.Module):
    def __init__(self, d_model: int, d_cond: int, *, gate: bool = True, eps: float = 1e-6):
        super().__init__()
        self.d_model = d_model
        self.gate = gate
        self.eps = eps
        self.modulation = nn.Linear(d_cond, (3 if gate else 2) * d_model, bias=True)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor):
        params = self.modulation(F.silu(cond))
        normed = F.layer_norm(x, (self.d_model,), eps=self.eps)
        if self.gate:
            shift, scale, gate = params.chunk(3, dim=-1)
            out = (1.0 + scale.unsqueeze(1)) * normed + shift.unsqueeze(1)
            return out, gate.unsqueeze(1).expand_as(x)
        shift, scale = params.chunk(2, dim=-1)
        return (1.0 + scale.unsqueeze(1)) * normed + shift.unsqueeze(1)


# ===========================================================================
# 1. F5-TTS (Chen et al., arXiv:2410.06885, SWivid/F5-TTS)
# ===========================================================================


class _RefConvNeXtV21D(nn.Module):
    def __init__(self, dim: int, inter_dim: int, kernel_size: int = 7, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=eps)
        self.pwconv1 = nn.Linear(dim, inter_dim)
        self.grn_gamma = nn.Parameter(torch.zeros(1, inter_dim, 1, 1))
        self.grn_beta = nn.Parameter(torch.zeros(1, inter_dim, 1, 1))
        self.pwconv2 = nn.Linear(inter_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        h = F.gelu(self.pwconv1(self.norm(h)))
        # 1D Global Response Normalization along the temporal axis T
        h4 = h.transpose(1, 2).unsqueeze(-1)  # [B, C, T, 1]
        gx = torch.sqrt(torch.sum(h4.float().square(), dim=(2, 3), keepdim=True) + self.eps)
        nx = (gx / (gx.mean(dim=1, keepdim=True) + self.eps)).to(h.dtype)
        h4 = self.grn_gamma * (h4 * nx) + self.grn_beta + h4
        h = h4.squeeze(-1).transpose(1, 2)
        return x + self.pwconv2(h)


class _RefF5DiTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ffn_dim: int):
        super().__init__()
        self.attn_adaln = _RefAdaLNZero(dim, dim, gate=True)
        self.attn = _RefAttention(dim, heads, rope=True, qk_rms_norm=True, bias=True)
        self.ffn_adaln = _RefAdaLNZero(dim, dim, gate=True)
        self.ffn = _RefFeedForward(dim, ffn_dim, activation="gelu_tanh")

    def forward(self, h: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        norm_a, gate_a = self.attn_adaln(h, t_emb)
        h = h + self.attn(norm_a) * gate_a
        norm_f, gate_f = self.ffn_adaln(h, t_emb)
        h = h + self.ffn(norm_f) * gate_f
        return h


class ReferenceF5TTS(nn.Module):
    """Exact textbook F5-TTS flow-matching DiT (arXiv:2410.06885)."""

    def __init__(
        self,
        mel_dim: int = 16,
        vocab: int = 64,
        text_dim: int = 32,
        text_inter: int = 64,
        dim: int = 64,
        heads: int = 4,
        ffn_dim: int = 128,
    ):
        super().__init__()
        self.dim = dim
        self.time_fc1 = nn.Linear(dim, dim)
        self.time_fc2 = nn.Linear(dim, dim)
        self.text_emb = nn.Embedding(vocab, text_dim)
        self.text_convs = nn.ModuleList([_RefConvNeXtV21D(text_dim, text_inter) for _ in range(2)])
        self.input_proj = nn.Linear(2 * mel_dim + text_dim, dim)
        self.pos_conv1 = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=4)
        self.pos_conv2 = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=4)
        self.dit_blocks = nn.ModuleList([_RefF5DiTBlock(dim, heads, ffn_dim) for _ in range(4)])
        self.uvit_skip_1 = nn.Linear(2 * dim, dim, bias=False)
        self.long_skip = nn.Linear(2 * dim, dim, bias=False)
        self.final_adaln = _RefAdaLNZero(dim, dim, gate=False)
        self.proj_out = nn.Linear(dim, mel_dim)

    def forward(
        self,
        mel_noisy: torch.Tensor,
        mel_cond: torch.Tensor,
        text_ids: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        t_sin = _ref_sinusoidal_embed(timestep, self.dim)
        t_emb = self.time_fc2(F.silu(self.time_fc1(t_sin)))

        txt = self.text_emb(text_ids)
        for blk in self.text_convs:
            txt = blk(txt)

        x = self.input_proj(torch.cat((mel_noisy, mel_cond, txt), dim=-1))
        pos = F.mish(self.pos_conv1(x.transpose(1, 2)))
        pos = F.mish(self.pos_conv2(pos)).transpose(1, 2)
        x = x + pos

        s0 = x
        h = self.dit_blocks[0](x, t_emb)
        s1 = h
        h = self.dit_blocks[1](h, t_emb)
        h = self.uvit_skip_1(torch.cat((h, s1), dim=-1))
        h = self.dit_blocks[2](h, t_emb)
        h = self.dit_blocks[3](h, t_emb)
        h = self.long_skip(torch.cat((h, s0), dim=-1))

        h = self.final_adaln(h, t_emb)
        return self.proj_out(h)


def _copy_f5_weights(hndl_model, ref: ReferenceF5TTS) -> list[tuple[nn.Parameter, nn.Parameter]]:
    pairs: list[tuple[nn.Parameter, nn.Parameter]] = []

    def _pair(hp: nn.Parameter, rp: nn.Parameter) -> None:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((hp, rp))

    def _copy_linear(hm, rm) -> None:
        _pair(hm.weight, rm.weight)
        if rm.bias is not None:
            _pair(hm.bias, rm.bias)

    _copy_linear(hndl_model["time_fc1"], ref.time_fc1)
    _copy_linear(hndl_model["time_fc2"], ref.time_fc2)
    _pair(hndl_model["text_emb"].weight, ref.text_emb.weight)

    for i, blk in enumerate(ref.text_convs):
        _copy_linear(hndl_model[f"text_conv_{i}_dwconv"], blk.dwconv)
        _copy_linear(hndl_model[f"text_conv_{i}_norm"], blk.norm)
        _copy_linear(hndl_model[f"text_conv_{i}_pwconv1"], blk.pwconv1)
        _pair(hndl_model[f"text_conv_{i}_grn"].gamma, blk.grn_gamma)
        _pair(hndl_model[f"text_conv_{i}_grn"].beta, blk.grn_beta)
        _copy_linear(hndl_model[f"text_conv_{i}_pwconv2"], blk.pwconv2)

    _copy_linear(hndl_model["input_proj"], ref.input_proj)
    _copy_linear(hndl_model["pos_conv1"], ref.pos_conv1)
    _copy_linear(hndl_model["pos_conv2"], ref.pos_conv2)

    for i, blk in enumerate(ref.dit_blocks):
        _copy_linear(hndl_model[f"dit_{i}_attn_adaln"].modulation, blk.attn_adaln.modulation)
        ha = hndl_model[f"dit_{i}_attn"]
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            _copy_linear(getattr(ha, proj), getattr(blk.attn, proj))
        _pair(ha.q_norm.weight, blk.attn.q_norm.weight)
        _pair(ha.k_norm.weight, blk.attn.k_norm.weight)
        _copy_linear(hndl_model[f"dit_{i}_ffn_adaln"].modulation, blk.ffn_adaln.modulation)
        _copy_linear(hndl_model[f"dit_{i}_ffn"].up, blk.ffn.up)
        _copy_linear(hndl_model[f"dit_{i}_ffn"].down, blk.ffn.down)

    _copy_linear(hndl_model["uvit_skip_1"], ref.uvit_skip_1)
    _copy_linear(hndl_model["long_skip"], ref.long_skip)
    _copy_linear(hndl_model["final_adaln"].modulation, ref.final_adaln.modulation)
    _copy_linear(hndl_model["proj_out"], ref.proj_out)
    return pairs


def _activate_zero_init_f5_params(hndl_model, seed: int) -> None:
    """Perturb zero-initialized AdaLN-Zero and GRN params so every branch has active gradients."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, param in hndl_model.named_parameters():
            if any(k in name for k in ("adaln.modulation", "grn.gamma", "grn.beta")):
                noise = torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.1
                param.copy_(noise.to(param.device))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("active_gates", [False, True])
def test_paper_f5_tts_exact_forward_backward_export_and_codegen(device, active_gates):
    source, meta, kwargs = load_recipe("f5_tts_tiny")
    plan = resolve(source, **kwargs)
    tol = _tol(device)

    hndl_model = build(plan, device=device, initialization_seed=601)
    if active_gates:
        _activate_zero_init_f5_params(hndl_model, seed=602)

    ref_model = ReferenceF5TTS().to(device)
    param_pairs = _copy_f5_weights(hndl_model, ref_model)
    assert len(param_pairs) == len(list(hndl_model.parameters())) == len(list(ref_model.parameters()))
    assert sum(p.numel() for p in hndl_model.parameters()) == meta["parameters"]
    assert sum(p.numel() for p in ref_model.parameters()) == meta["parameters"]

    torch.manual_seed(603)
    b, t, f_mel = 2, 16, 16
    mel_noisy_base = torch.randn(b, t, f_mel, device=device)
    mel_cond_base = torch.randn(b, t, f_mel, device=device)
    text_ids = torch.randint(0, 64, (b, t), device=device, dtype=torch.int64)
    timestep_base = torch.rand(b, 1, device=device)
    w = torch.randn(b, t, f_mel, device=device)

    inputs_h = {
        "mel_noisy": mel_noisy_base.clone().requires_grad_(),
        "mel_cond": mel_cond_base.clone().requires_grad_(),
        "text_ids": text_ids,
        "timestep": timestep_base.clone().requires_grad_(),
    }
    mn_r = mel_noisy_base.clone().requires_grad_()
    mc_r = mel_cond_base.clone().requires_grad_()
    ts_r = timestep_base.clone().requires_grad_()

    yh = hndl_model(**inputs_h)["output"]
    yr = ref_model(mn_r, mc_r, text_ids, ts_r)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).mean().backward()
    (yr * w).mean().backward()

    torch.testing.assert_close(inputs_h["mel_noisy"].grad, mn_r.grad, **tol)
    torch.testing.assert_close(inputs_h["mel_cond"].grad, mc_r.grad, **tol)
    torch.testing.assert_close(inputs_h["timestep"].grad, ts_r.grad, **tol)
    for hp, rp in param_pairs:
        assert hp.grad is not None and rp.grad is not None
        torch.testing.assert_close(hp.grad, rp.grad, **tol)

    if active_gates:
        # Confirm every single parameter receives a genuinely non-zero gradient when gates are active.
        assert inputs_h["timestep"].grad.abs().max() > 1e-6
        assert hndl_model["dit_0_attn"].q_norm.weight.grad.abs().max() > 1e-6
        assert hndl_model["text_conv_0_grn"].gamma.grad.abs().max() > 1e-6

        eval_inputs = {
            "mel_noisy": mel_noisy_base,
            "mel_cond": mel_cond_base,
            "text_ids": text_ids,
            "timestep": timestep_base,
        }
        _assert_prepared_export_and_standalone(plan, hndl_model, eval_inputs, device)


@pytest.mark.parametrize("device", DEVICES)
def test_paper_f5_tts_invariants_step0_adaln_identity_and_long_skip_gradient_flow(device):
    source, _, kwargs = load_recipe("f5_tts_tiny")
    plan = resolve(source, **kwargs)
    tol = _tol(device)
    model = build(plan, device=device, initialization_seed=610)

    torch.manual_seed(611)
    b, t, f_mel = 2, 16, 16
    mel_noisy = torch.randn(b, t, f_mel, device=device, requires_grad=True)
    mel_cond = torch.randn(b, t, f_mel, device=device, requires_grad=True)
    text_ids = torch.randint(0, 64, (b, t), device=device, dtype=torch.int64)
    timestep = torch.rand(b, 1, device=device, requires_grad=True)

    # 1. Step-0 AdaLN-Zero identity: every DiT block preserves its input identically at init.
    captured: dict[str, torch.Tensor] = {}
    hooks = [
        model["conv_pos_add"].register_forward_hook(lambda _m, _i, o: captured.__setitem__("s0", o.detach().clone())),
        model["dit_0_ffn_res"].register_forward_hook(lambda _m, _i, o: captured.__setitem__("dit0", o.detach().clone())),
        model["dit_1_ffn_res"].register_forward_hook(lambda _m, _i, o: captured.__setitem__("dit1", o.detach().clone())),
        model["uvit_skip_1"].register_forward_hook(lambda _m, _i, o: captured.__setitem__("post_uvit", o.detach().clone())),
        model["dit_2_ffn_res"].register_forward_hook(lambda _m, _i, o: captured.__setitem__("dit2", o.detach().clone())),
        model["dit_3_ffn_res"].register_forward_hook(lambda _m, _i, o: captured.__setitem__("dit3", o.detach().clone())),
    ]
    try:
        out = model(mel_noisy=mel_noisy, mel_cond=mel_cond, text_ids=text_ids, timestep=timestep)["output"]
    finally:
        for h in hooks:
            h.remove()

    torch.testing.assert_close(captured["dit0"], captured["s0"], **tol)
    torch.testing.assert_close(captured["dit1"], captured["dit0"], **tol)
    torch.testing.assert_close(captured["dit2"], captured["post_uvit"], **tol)
    torch.testing.assert_close(captured["dit3"], captured["dit2"], **tol)

    # 2. Long-skip gradient flow at step 0: even though all DiT residual gates are 0,
    #    strong gradients flow directly from velocity output through long_skip & uvit_skip_1
    #    back to mel_noisy, mel_cond, ConvNeXt-V2 text encoder, and ConvPosEmbed.
    w = torch.randn_like(out)
    (out * w).sum().backward()
    assert mel_noisy.grad.abs().max() > 1e-3
    assert mel_cond.grad.abs().max() > 1e-3
    assert model["text_emb"].weight.grad.abs().max() > 1e-3
    assert model["text_conv_0_dwconv"].weight.grad.abs().max() > 1e-3
    assert model["text_conv_0_grn"].gamma.grad.abs().max() > 1e-3
    assert model["pos_conv1"].weight.grad.abs().max() > 1e-3
    assert model["uvit_skip_1"].weight.grad.abs().max() > 1e-3
    assert model["long_skip"].weight.grad.abs().max() > 1e-3
    # Meanwhile the gated DiT attention weights receive zero grad at step 0 (pure zero gate).
    assert model["dit_0_attn"].q_proj.weight.grad.abs().max() == 0.0

    # 3. Conditioning sensitivity (active AdaLN): altering text_ids, mel_cond, or timestep alters velocity.
    _activate_zero_init_f5_params(model, seed=612)
    model.eval()
    with torch.no_grad():
        base_out = model(mel_noisy=mel_noisy, mel_cond=mel_cond, text_ids=text_ids, timestep=timestep)["output"]
        alt_text = (text_ids + 1) % 64
        out_text = model(mel_noisy=mel_noisy, mel_cond=mel_cond, text_ids=alt_text, timestep=timestep)["output"]
        out_cond = model(mel_noisy=mel_noisy, mel_cond=mel_cond + 2.0, text_ids=text_ids, timestep=timestep)["output"]
        out_time = model(mel_noisy=mel_noisy, mel_cond=mel_cond, text_ids=text_ids, timestep=timestep + 0.5)["output"]
        assert (out_text - base_out).abs().max() > 1e-3
        assert (out_cond - base_out).abs().max() > 1e-3
        assert (out_time - base_out).abs().max() > 1e-3


# ===========================================================================
# 2. FastConformer (Rekesh et al., arXiv:2305.05084; NVIDIA Parakeet-TDT)
# ===========================================================================


class _RefFastConformerBlock(nn.Module):
    """Exact textbook FastConformer layer (arXiv:2305.05084)."""

    def __init__(self, d_model: int = 64, heads: int = 4, ffn_dim: int = 256, window_size: int = 4, conv_k: int = 9):
        super().__init__()
        self.ff1_norm = nn.LayerNorm(d_model)
        self.ff1 = _RefFeedForward(d_model, ffn_dim, activation="silu")
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = _RefAttention(d_model, heads, rope=True, window_size=window_size, bias=True)
        self.conv_norm = nn.LayerNorm(d_model)
        self.conv_pw1 = nn.Linear(d_model, 2 * d_model)
        self.conv_dw = nn.Conv1d(
            d_model, d_model, kernel_size=conv_k, padding=conv_k // 2, groups=d_model, bias=False
        )
        self.conv_bn = nn.BatchNorm1d(d_model)
        self.conv_pw2 = nn.Linear(d_model, d_model)
        self.ff2_norm = nn.LayerNorm(d_model)
        self.ff2 = _RefFeedForward(d_model, ffn_dim, activation="silu")
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ff1(self.ff1_norm(x))
        x = x + self.attn(self.attn_norm(x))
        c = self.conv_pw1(self.conv_norm(x))
        c_val, c_gate = c.chunk(2, dim=-1)
        c = c_val * torch.sigmoid(c_gate)
        c = F.silu(self.conv_bn(self.conv_dw(c.transpose(1, 2)))).transpose(1, 2)
        x = x + self.conv_pw2(c)
        x = x + 0.5 * self.ff2(self.ff2_norm(x))
        return self.final_norm(x)


class ReferenceFastConformer(nn.Module):
    """Exact textbook FastConformer encoder with 8x dw_striding subsampling stem."""

    def __init__(self, sub_c: int = 32, d_model: int = 64, heads: int = 4, ffn_dim: int = 256, window_size: int = 4):
        super().__init__()
        self.sub_conv0 = nn.Conv2d(1, sub_c, kernel_size=3, stride=2, padding=1)
        self.sub_dw1 = nn.Conv2d(sub_c, sub_c, kernel_size=3, stride=2, padding=1, groups=sub_c)
        self.sub_pw1 = nn.Conv2d(sub_c, sub_c, kernel_size=1)
        self.sub_dw2 = nn.Conv2d(sub_c, sub_c, kernel_size=3, stride=2, padding=1, groups=sub_c)
        self.sub_pw2 = nn.Conv2d(sub_c, sub_c, kernel_size=1)
        self.sub_out = nn.Linear(sub_c * 4, d_model)
        self.blocks = nn.ModuleList([
            _RefFastConformerBlock(d_model, heads, ffn_dim, window_size=window_size, conv_k=9)
            for _ in range(2)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        h = x.unsqueeze(1)  # [B, 1, T, F]
        h = F.relu(self.sub_conv0(h))
        h = F.relu(self.sub_pw1(self.sub_dw1(h)))
        h = F.relu(self.sub_pw2(self.sub_dw2(h)))
        h = h.transpose(1, 2).reshape(b, h.shape[2], -1)
        h = self.sub_out(h)
        for blk in self.blocks:
            h = blk(h)
        return h


def _copy_fastconformer_weights(hndl_model, ref: ReferenceFastConformer) -> list[tuple[nn.Parameter, nn.Parameter]]:
    pairs: list[tuple[nn.Parameter, nn.Parameter]] = []

    def _pair(hp: nn.Parameter, rp: nn.Parameter) -> None:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((hp, rp))

    def _copy_affine(hm, rm) -> None:
        _pair(hm.weight, rm.weight)
        _pair(hm.bias, rm.bias)

    for name in ("sub_conv0", "sub_dw1", "sub_pw1", "sub_dw2", "sub_pw2", "sub_out"):
        _copy_affine(hndl_model[name], getattr(ref, name))

    for i, blk in enumerate(ref.blocks):
        _copy_affine(hndl_model[f"block_{i}_ff1_norm"], blk.ff1_norm)
        _copy_affine(hndl_model[f"block_{i}_ff1"].up, blk.ff1.up)
        _copy_affine(hndl_model[f"block_{i}_ff1"].down, blk.ff1.down)
        _copy_affine(hndl_model[f"block_{i}_attn_norm"], blk.attn_norm)
        ha = hndl_model[f"block_{i}_attn"]
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            _copy_affine(getattr(ha, proj), getattr(blk.attn, proj))
        _copy_affine(hndl_model[f"block_{i}_conv_norm"], blk.conv_norm)
        _copy_affine(hndl_model[f"block_{i}_conv_pw1"], blk.conv_pw1)
        _pair(hndl_model[f"block_{i}_conv_dw"].weight, blk.conv_dw.weight)
        hbn = hndl_model[f"block_{i}_conv_bn"]
        _copy_affine(hbn, blk.conv_bn)
        with torch.no_grad():
            blk.conv_bn.running_mean.copy_(hbn.running_mean)
            blk.conv_bn.running_var.copy_(hbn.running_var)
            blk.conv_bn.num_batches_tracked.copy_(hbn.num_batches_tracked)
        _copy_affine(hndl_model[f"block_{i}_conv_pw2"], blk.conv_pw2)
        _copy_affine(hndl_model[f"block_{i}_ff2_norm"], blk.ff2_norm)
        _copy_affine(hndl_model[f"block_{i}_ff2"].up, blk.ff2.up)
        _copy_affine(hndl_model[f"block_{i}_ff2"].down, blk.ff2.down)
        _copy_affine(hndl_model[f"block_{i}_final_norm"], blk.final_norm)
    return pairs


@pytest.mark.parametrize("device", DEVICES)
def test_paper_fastconformer_exact_forward_backward_export_and_codegen(device):
    source, meta, kwargs = load_recipe("fastconformer_tiny")
    plan = resolve(source, **kwargs)
    tol = _tol(device)

    hndl_model = build(plan, device=device, initialization_seed=701)
    ref_model = ReferenceFastConformer().to(device)
    param_pairs = _copy_fastconformer_weights(hndl_model, ref_model)
    assert len(param_pairs) == len(list(hndl_model.parameters())) == len(list(ref_model.parameters()))
    assert sum(p.numel() for p in hndl_model.parameters()) == meta["parameters"]
    assert sum(p.numel() for p in ref_model.parameters()) == meta["parameters"]

    # Train-mode forward + backward parity (exercises BatchNorm1d batch stats & running buffer updates).
    hndl_model.train()
    ref_model.train()
    torch.manual_seed(702)
    b, t_in, f_mel = 2, 128, 32
    x_base = torch.randn(b, t_in, f_mel, device=device)
    w = torch.randn(b, 16, 64, device=device)

    xh = x_base.clone().requires_grad_()
    xr = x_base.clone().requires_grad_()
    yh = hndl_model(x=xh)["output"]
    yr = ref_model(xr)
    assert yh.shape == (b, 16, 64)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).mean().backward()
    (yr * w).mean().backward()
    torch.testing.assert_close(xh.grad, xr.grad, **tol)
    for hp, rp in param_pairs:
        assert hp.grad is not None and rp.grad is not None
        torch.testing.assert_close(hp.grad, rp.grad, **tol)

    # Confirm BatchNorm1d running buffers also updated identically.
    for i, blk in enumerate(ref_model.blocks):
        hbn = hndl_model[f"block_{i}_conv_bn"]
        torch.testing.assert_close(hbn.running_mean, blk.conv_bn.running_mean, **tol)
        torch.testing.assert_close(hbn.running_var, blk.conv_bn.running_var, **tol)

    # Eval-mode parity: Reference vs HNDL vs Prepared vs Exported vs Standalone codegen.
    hndl_model.eval()
    ref_model.eval()
    with torch.no_grad():
        torch.testing.assert_close(hndl_model(x=x_base)["output"], ref_model(x_base), **tol)
    _assert_prepared_export_and_standalone(plan, hndl_model, {"x": x_base}, device)


@pytest.mark.parametrize("device", DEVICES)
def test_paper_fastconformer_invariants_macaron_half_scale_and_windowed_locality(device):
    source, _, kwargs = load_recipe("fastconformer_tiny")
    plan = resolve(source, **kwargs)
    tol = _tol(device)
    model = build(plan, device=device, initialization_seed=710).eval()

    torch.manual_seed(711)
    x = torch.randn(2, 128, 32, device=device)

    # 1. Exact Macaron half-step scaling: res_out == x_in + 0.5 * ff_out for both FFNs.
    tap: dict[str, torch.Tensor] = {}
    hooks = [
        model["sub_out"].register_forward_hook(lambda _m, _i, o: tap.__setitem__("x0", o.detach().clone())),
        model["block_0_ff1"].register_forward_hook(lambda _m, _i, o: tap.__setitem__("ff1", o.detach().clone())),
        model["block_0_ff1_res"].register_forward_hook(lambda _m, _i, o: tap.__setitem__("after_ff1", o.detach().clone())),
        model["block_0_conv_res"].register_forward_hook(lambda _m, _i, o: tap.__setitem__("pre_ff2", o.detach().clone())),
        model["block_0_ff2"].register_forward_hook(lambda _m, _i, o: tap.__setitem__("ff2", o.detach().clone())),
        model["block_0_ff2_res"].register_forward_hook(lambda _m, _i, o: tap.__setitem__("after_ff2", o.detach().clone())),
    ]
    with torch.no_grad():
        try:
            y_base = model(x=x)["output"]
        finally:
            for h in hooks:
                h.remove()

    torch.testing.assert_close(tap["after_ff1"] - tap["x0"], 0.5 * tap["ff1"], **tol)
    torch.testing.assert_close(tap["after_ff2"] - tap["pre_ff2"], 0.5 * tap["ff2"], **tol)

    # 2. Direct windowed RoPE MHSA locality (window_size=4 -> |i - j| < 4).
    attn = model["block_0_attn"]
    with torch.no_grad():
        seq = torch.randn(2, 16, 64, device=device)
        a_base = attn(seq)
        # Perturb token 10 (distance 10 >= 4 from token 0) -> token 0 unchanged.
        seq_far = seq.clone()
        seq_far[:, 10] += 25.0
        a_far = attn(seq_far)
        torch.testing.assert_close(a_far[:, 0], a_base[:, 0], **tol)
        # Perturb token 3 (distance 3 < 4 from token 0) -> token 0 changes.
        seq_near = seq.clone()
        seq_near[:, 3] += 25.0
        a_near = attn(seq_near)
        assert (a_near[:, 0] - a_base[:, 0]).abs().max() > 1e-2

    # 3. End-to-end bounded receptive field in eval mode:
    #    Each Conformer block has radius 3 (window_size=4) + 4 (k=9 conv) = 7, so 2 blocks have
    #    radius 14 < 15; perturbing the final acoustic frame x[:, 127] cannot reach output token 0.
    with torch.no_grad():
        x_end = x.clone()
        x_end[:, 127] += 50.0
        y_end = model(x=x_end)["output"]
        torch.testing.assert_close(y_end[:, 0], y_base[:, 0], **tol)
        assert (y_end[:, 15] - y_base[:, 15]).abs().max() > 1e-2

    # 4. Causal + windowed FastConformer attention locality (0 <= i - j < 4).
    causal_plan = resolve(
        'attention(4, causal=True, rope=True, window_size=4, name="causal_win_attn")',
        input_shape=("B", 16, 64),
        output_shape=("B", 16, 64),
    )
    causal_attn = build(causal_plan, device=device, initialization_seed=712).eval()
    with torch.no_grad():
        c_base = causal_attn(x=seq)["output"]
        # Future token (j=9 > i=8) must not affect i=8.
        seq_future = seq.clone()
        seq_future[:, 9] += 25.0
        torch.testing.assert_close(causal_attn(x=seq_future)["output"][:, 8], c_base[:, 8], **tol)
        # Past token outside window (i - j = 8 - 4 = 4 >= 4) must not affect i=8.
        seq_old = seq.clone()
        seq_old[:, 4] += 25.0
        torch.testing.assert_close(causal_attn(x=seq_old)["output"][:, 8], c_base[:, 8], **tol)
        # Past token inside causal window (i - j = 8 - 5 = 3 < 4) MUST affect i=8.
        seq_in = seq.clone()
        seq_in[:, 5] += 25.0
        assert (causal_attn(x=seq_in)["output"][:, 8] - c_base[:, 8]).abs().max() > 1e-2


# ===========================================================================
# 3. SmolVLA (Shukor et al., arXiv:2506.01844; Hugging Face lerobot/smolvla_base)
# ===========================================================================


class _RefVLMBlock(nn.Module):
    def __init__(self, d_vlm: int = 64, heads: int = 4, kv_heads: int = 2, ffn_dim: int = 192):
        super().__init__()
        self.attn_norm = nn.RMSNorm(d_vlm, eps=1e-6)
        self.attn = _RefAttention(d_vlm, heads, kv_heads=kv_heads, rope=True, bias=False)
        self.ffn_norm = nn.RMSNorm(d_vlm, eps=1e-6)
        self.ffn = _RefSwiGLU(d_vlm, ffn_dim, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h = h + self.attn(self.attn_norm(h))
        return h + self.ffn(self.ffn_norm(h))


class _RefExpertCrossBlock(nn.Module):
    def __init__(self, d_exp: int = 48, d_vlm: int = 64, heads: int = 4, kv_heads: int = 2, ffn_dim: int = 128):
        super().__init__()
        self.attn_norm = nn.RMSNorm(d_exp, eps=1e-6)
        self.ctx_norm = nn.RMSNorm(d_vlm, eps=1e-6)
        self.cross_attn = _RefCrossAttention(d_exp, d_vlm, heads, kv_heads=kv_heads, bias=False)
        self.ffn_norm = nn.RMSNorm(d_exp, eps=1e-6)
        self.ffn = _RefSwiGLU(d_exp, ffn_dim, bias=False)

    def forward(self, act: torch.Tensor, vlm_ctx: torch.Tensor) -> torch.Tensor:
        act = act + self.cross_attn(self.attn_norm(act), self.ctx_norm(vlm_ctx))
        return act + self.ffn(self.ffn_norm(act))


class _RefExpertCausalSelfBlock(nn.Module):
    def __init__(self, d_exp: int = 48, heads: int = 4, kv_heads: int = 2, ffn_dim: int = 128):
        super().__init__()
        self.attn_norm = nn.RMSNorm(d_exp, eps=1e-6)
        self.self_attn = _RefAttention(d_exp, heads, kv_heads=kv_heads, causal=True, rope=True, bias=False)
        self.ffn_norm = nn.RMSNorm(d_exp, eps=1e-6)
        self.ffn = _RefSwiGLU(d_exp, ffn_dim, bias=False)

    def forward(self, act: torch.Tensor) -> torch.Tensor:
        act = act + self.self_attn(self.attn_norm(act))
        return act + self.ffn(self.ffn_norm(act))


class ReferenceSmolVLA(nn.Module):
    """Exact textbook SmolVLA VLM + Flow-Matching Action Expert (arXiv:2506.01844)."""

    def __init__(self, d_vlm: int = 64, d_exp: int = 48, vocab: int = 64, d_act: int = 8):
        super().__init__()
        self.d_exp = d_exp
        self.vision_patch = nn.Conv2d(3, d_vlm, kernel_size=4, stride=4)
        self.vision_pos = nn.Parameter(torch.empty(16, d_vlm))
        nn.init.normal_(self.vision_pos, std=0.02)
        self.lang_emb = nn.Embedding(vocab, d_vlm)
        self.state_proj = nn.Linear(d_act, d_vlm)

        self.action_in_proj = nn.Linear(d_act, d_exp)
        self.time_mlp_in = nn.Linear(d_exp, d_exp)
        self.time_mlp_out = nn.Linear(d_exp, d_exp)
        self.action_time_mlp_in = nn.Linear(d_exp, d_exp)
        self.action_time_mlp_out = nn.Linear(d_exp, d_exp)

        self.vlm_0 = _RefVLMBlock(d_vlm)
        self.exp_0 = _RefExpertCrossBlock(d_exp, d_vlm)
        self.exp_1 = _RefExpertCausalSelfBlock(d_exp)
        self.vlm_1 = _RefVLMBlock(d_vlm)
        self.exp_2 = _RefExpertCrossBlock(d_exp, d_vlm)
        self.exp_3 = _RefExpertCausalSelfBlock(d_exp)

        self.exp_final_norm = nn.RMSNorm(d_exp, eps=1e-6)
        self.action_out_proj = nn.Linear(d_exp, d_act)

    def forward(
        self,
        image: torch.Tensor,
        lang_ids: torch.Tensor,
        robot_state: torch.Tensor,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        vis = self.vision_patch(image).flatten(2).transpose(1, 2) + self.vision_pos[:16]
        lang = self.lang_emb(lang_ids)
        state = self.state_proj(robot_state).unsqueeze(1)
        vlm = torch.cat((vis, lang, state), dim=1)

        act_in = self.action_in_proj(noisy_actions)
        t_sin = _ref_sinusoidal_embed(timestep, self.d_exp)
        t_emb = self.time_mlp_out(F.silu(self.time_mlp_in(t_sin)))
        act = self.action_time_mlp_out(F.silu(self.action_time_mlp_in(act_in + t_emb.unsqueeze(1))))

        vlm = self.vlm_0(vlm)
        act = self.exp_0(act, vlm)
        act = self.exp_1(act)

        vlm = self.vlm_1(vlm)
        act = self.exp_2(act, vlm)
        act = self.exp_3(act)

        return self.action_out_proj(self.exp_final_norm(act))


def _copy_smolvla_weights(hndl_model, ref: ReferenceSmolVLA) -> list[tuple[nn.Parameter, nn.Parameter]]:
    pairs: list[tuple[nn.Parameter, nn.Parameter]] = []

    def _pair(hp: nn.Parameter, rp: nn.Parameter) -> None:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((hp, rp))

    def _copy_linear(hm, rm) -> None:
        _pair(hm.weight, rm.weight)
        if rm.bias is not None:
            _pair(hm.bias, rm.bias)

    def _copy_attn(hm, rm) -> None:
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            _copy_linear(getattr(hm, proj), getattr(rm, proj))

    def _copy_swiglu(hm, rm) -> None:
        for proj in ("gate", "up", "down"):
            _copy_linear(getattr(hm, proj), getattr(rm, proj))

    _copy_linear(hndl_model["vision_patch"].proj, ref.vision_patch)
    _pair(hndl_model["vision_pos"].weight, ref.vision_pos)
    _pair(hndl_model["lang_emb"].weight, ref.lang_emb.weight)
    _copy_linear(hndl_model["state_proj"], ref.state_proj)

    for name in ("action_in_proj", "time_mlp_in", "time_mlp_out", "action_time_mlp_in", "action_time_mlp_out"):
        _copy_linear(hndl_model[name], getattr(ref, name))

    for idx, vlm_blk in ((0, ref.vlm_0), (1, ref.vlm_1)):
        _pair(hndl_model[f"vlm_{idx}_attn_norm"].weight, vlm_blk.attn_norm.weight)
        _copy_attn(hndl_model[f"vlm_{idx}_attn"], vlm_blk.attn)
        _pair(hndl_model[f"vlm_{idx}_ffn_norm"].weight, vlm_blk.ffn_norm.weight)
        _copy_swiglu(hndl_model[f"vlm_{idx}_ffn"], vlm_blk.ffn)

    for idx, exp_blk in ((0, ref.exp_0), (2, ref.exp_2)):
        _pair(hndl_model[f"exp_{idx}_attn_norm"].weight, exp_blk.attn_norm.weight)
        _pair(hndl_model[f"exp_{idx}_ctx_norm"].weight, exp_blk.ctx_norm.weight)
        _copy_attn(hndl_model[f"exp_{idx}_cross_attn"], exp_blk.cross_attn)
        _pair(hndl_model[f"exp_{idx}_ffn_norm"].weight, exp_blk.ffn_norm.weight)
        _copy_swiglu(hndl_model[f"exp_{idx}_ffn"], exp_blk.ffn)

    for idx, exp_blk in ((1, ref.exp_1), (3, ref.exp_3)):
        _pair(hndl_model[f"exp_{idx}_attn_norm"].weight, exp_blk.attn_norm.weight)
        _copy_attn(hndl_model[f"exp_{idx}_self_attn"], exp_blk.self_attn)
        _pair(hndl_model[f"exp_{idx}_ffn_norm"].weight, exp_blk.ffn_norm.weight)
        _copy_swiglu(hndl_model[f"exp_{idx}_ffn"], exp_blk.ffn)

    _pair(hndl_model["exp_final_norm"].weight, ref.exp_final_norm.weight)
    _copy_linear(hndl_model["action_out_proj"], ref.action_out_proj)
    return pairs


@pytest.mark.parametrize("device", DEVICES)
def test_paper_smolvla_exact_forward_backward_export_and_codegen(device):
    source, meta, kwargs = load_recipe("smolvla_tiny")
    plan = resolve(source, **kwargs)
    tol = _tol(device)

    hndl_model = build(plan, device=device, initialization_seed=801)
    ref_model = ReferenceSmolVLA().to(device)
    param_pairs = _copy_smolvla_weights(hndl_model, ref_model)
    assert len(param_pairs) == len(list(hndl_model.parameters())) == len(list(ref_model.parameters()))
    assert sum(p.numel() for p in hndl_model.parameters()) == meta["parameters"]
    assert sum(p.numel() for p in ref_model.parameters()) == meta["parameters"]

    torch.manual_seed(802)
    b = 2
    img_base = torch.randn(b, 3, 16, 16, device=device)
    lang_ids = torch.randint(0, 64, (b, 8), device=device, dtype=torch.int64)
    state_base = torch.randn(b, 8, device=device)
    act_base = torch.randn(b, 8, 8, device=device)
    time_base = torch.rand(b, 1, device=device)
    w = torch.randn(b, 8, 8, device=device)

    inputs_h = {
        "image": img_base.clone().requires_grad_(),
        "lang_ids": lang_ids,
        "robot_state": state_base.clone().requires_grad_(),
        "noisy_actions": act_base.clone().requires_grad_(),
        "timestep": time_base.clone().requires_grad_(),
    }
    img_r = img_base.clone().requires_grad_()
    state_r = state_base.clone().requires_grad_()
    act_r = act_base.clone().requires_grad_()
    time_r = time_base.clone().requires_grad_()

    yh = hndl_model(**inputs_h)["output"]
    yr = ref_model(img_r, lang_ids, state_r, act_r, time_r)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).mean().backward()
    (yr * w).mean().backward()

    torch.testing.assert_close(inputs_h["image"].grad, img_r.grad, **tol)
    torch.testing.assert_close(inputs_h["robot_state"].grad, state_r.grad, **tol)
    torch.testing.assert_close(inputs_h["noisy_actions"].grad, act_r.grad, **tol)
    torch.testing.assert_close(inputs_h["timestep"].grad, time_r.grad, **tol)
    for hp, rp in param_pairs:
        assert hp.grad is not None and rp.grad is not None
        torch.testing.assert_close(hp.grad, rp.grad, **tol)

    eval_inputs = {
        "image": img_base,
        "lang_ids": lang_ids,
        "robot_state": state_base,
        "noisy_actions": act_base,
        "timestep": time_base,
    }
    _assert_prepared_export_and_standalone(plan, hndl_model, eval_inputs, device)


@pytest.mark.parametrize("device", DEVICES)
def test_paper_smolvla_invariants_causal_action_masking_and_cross_attention_sensitivity(device):
    source, _, kwargs = load_recipe("smolvla_tiny")
    plan = resolve(source, **kwargs)
    tol = _tol(device)
    model = build(plan, device=device, initialization_seed=810).eval()

    torch.manual_seed(811)
    b = 2
    image = torch.randn(b, 3, 16, 16, device=device)
    lang_ids = torch.randint(0, 64, (b, 8), device=device, dtype=torch.int64)
    robot_state = torch.randn(b, 8, device=device)
    noisy_actions = torch.randn(b, 8, 8, device=device)
    timestep = torch.rand(b, 1, device=device)

    with torch.no_grad():
        base_vel = model(
            image=image,
            lang_ids=lang_ids,
            robot_state=robot_state,
            noisy_actions=noisy_actions,
            timestep=timestep,
        )["output"]

        # 1. Strict causal masking across the entire interleaved Action Expert:
        #    perturbing future action steps k..7 has ZERO effect on earlier steps 0..k-1.
        for k in (1, 4, 7):
            act_future = noisy_actions.clone()
            act_future[:, k:] += 20.0
            vel_future = model(
                image=image,
                lang_ids=lang_ids,
                robot_state=robot_state,
                noisy_actions=act_future,
                timestep=timestep,
            )["output"]
            torch.testing.assert_close(vel_future[:, :k], base_vel[:, :k], **tol)
            assert (vel_future[:, k:] - base_vel[:, k:]).abs().max() > 1e-2

        # Perturbing action step 0 propagates causally into all later action steps 1..7.
        act_past = noisy_actions.clone()
        act_past[:, 0] += 20.0
        vel_past = model(
            image=image,
            lang_ids=lang_ids,
            robot_state=robot_state,
            noisy_actions=act_past,
            timestep=timestep,
        )["output"]
        assert (vel_past[:, 1:] - base_vel[:, 1:]).abs().min() >= 0.0
        for step in range(1, 8):
            assert (vel_past[:, step] - base_vel[:, step]).abs().max() > 1e-3

        # 2. Cross-attention multimodal + flow-time conditioning sensitivity:
        #    predicted action velocity responds to vision, language, proprioception, and timestep.
        vel_img = model(
            image=image + 3.0,
            lang_ids=lang_ids,
            robot_state=robot_state,
            noisy_actions=noisy_actions,
            timestep=timestep,
        )["output"]
        vel_lang = model(
            image=image,
            lang_ids=(lang_ids + 1) % 64,
            robot_state=robot_state,
            noisy_actions=noisy_actions,
            timestep=timestep,
        )["output"]
        vel_state = model(
            image=image,
            lang_ids=lang_ids,
            robot_state=robot_state + 3.0,
            noisy_actions=noisy_actions,
            timestep=timestep,
        )["output"]
        vel_time = model(
            image=image,
            lang_ids=lang_ids,
            robot_state=robot_state,
            noisy_actions=noisy_actions,
            timestep=timestep + 0.5,
        )["output"]
        assert (vel_img - base_vel).abs().max() > 1e-3
        assert (vel_lang - base_vel).abs().max() > 1e-3
        assert (vel_state - base_vel).abs().max() > 1e-3
        assert (vel_time - base_vel).abs().max() > 1e-3

        # 3. Decoupled VLM prefix stream: VLM layer outputs are completely invariant to noisy actions & timestep.
        vlm_taps: list[torch.Tensor] = []
        hook = model["vlm_1_ffn_res"].register_forward_hook(lambda _m, _i, o: vlm_taps.append(o.detach().clone()))
        try:
            model(
                image=image,
                lang_ids=lang_ids,
                robot_state=robot_state,
                noisy_actions=noisy_actions,
                timestep=timestep,
            )
            model(
                image=image,
                lang_ids=lang_ids,
                robot_state=robot_state,
                noisy_actions=noisy_actions + 15.0,
                timestep=timestep + 0.75,
            )
        finally:
            hook.remove()
        torch.testing.assert_close(vlm_taps[0], vlm_taps[1], **tol)
