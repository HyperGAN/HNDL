"""Exact forward, backward, InferenceCache feat_cache streaming, PreparedNetwork,
prepare_for_export, and standalone-codegen parity tests against independent textbook
PyTorch nn.Module references for 3 frontier 3D video & volumetric architectures:

1. Wan2.1 / Wan-VAE (Wang et al., arXiv:2503.20314) — Causal 3D Video Autoencoder with
   channel-first 5D RMSNorm and exact full-clip vs chunked frame-by-frame feat_cache streaming.
2. NVIDIA Cosmos Causal Wavelet Tokenizer (Agarwal et al., arXiv:2501.03575) — 3D orthonormal
   Haar DWT front-end, causal Conv3d encoder, FSQ bottleneck, causal Deconv3d/Conv3d decoder,
   and 3D orthonormal Haar IDWT reconstruction.
3. V-JEPA 2 (Assran et al., arXiv:2506.09985) — 3D tubelet Conv3d stem, 3D Axial RoPE ViT
   encoder, and learned-query Cross-Attention attentive pooler.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hndl import resolve
from hndl.export import prepare_for_export
from hndl.torch import InferenceCache, build
from tests._network_examples import load as load_recipe

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _tol(device: str) -> dict[str, float]:
    return {"atol": 3e-5, "rtol": 1e-4} if device == "cuda:0" else {"atol": 1e-5, "rtol": 1e-4}


def _compile_standalone(plan, ref_model: nn.Module, device: str) -> nn.Module:
    ns: dict[str, object] = {}
    exec(plan.to_python_source(), ns)
    gen = ns["Model"]().to(device=device).eval()
    gen.load_state_dict(ref_model.state_dict())
    return gen


def _assert_prepared_export_and_standalone(plan, hndl_model: nn.Module, x: torch.Tensor, device: str) -> None:
    tol = _tol(device)
    hndl_model.eval()
    prepared = hndl_model.prepare()
    exported = prepare_for_export(hndl_model, (x,))
    standalone = _compile_standalone(plan, hndl_model, device)
    with torch.no_grad():
        full = hndl_model(x)
        torch.testing.assert_close(prepared(x), full, **tol)
        torch.testing.assert_close(exported(x), full, **tol)
        torch.testing.assert_close(standalone(x), full, **tol)


# ===========================================================================
# Shared plain-PyTorch reference building blocks (zero HNDL internals)
# ===========================================================================


class _RefChannelFirstRMSNorm5D(nn.Module):
    """Textbook Wan-VAE channel-axis RMSNorm over [B, C, T, H, W]."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        inv_rms = torch.rsqrt(xf.square().mean(dim=1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(x.dtype) * self.weight.view(1, -1, 1, 1, 1)


class _RefCausalConv3d(nn.Module):
    """Textbook Wan-VAE / Cosmos left-only temporal-padded 3D convolution."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size=(3, 3, 3), stride=(1, 1, 1), pad_hw=(1, 1)):
        super().__init__()
        self.left_pad = kernel_size[0] - 1
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=(0, pad_hw[0], pad_hw[1]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.left_pad > 0:
            x = F.pad(x, (0, 0, 0, 0, self.left_pad, 0))
        return self.conv(x)


class _RefCausalResBlock3D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm1 = _RefChannelFirstRMSNorm5D(channels)
        self.conv1 = _RefCausalConv3d(channels, channels)
        self.norm2 = _RefChannelFirstRMSNorm5D(channels)
        self.conv2 = _RefCausalConv3d(channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.conv1(F.silu(self.norm1(x)))
        u = self.conv2(F.silu(self.norm2(u)))
        return x + u


def _copy_causal_conv3d(dst: _RefCausalConv3d, src) -> None:
    with torch.no_grad():
        dst.conv.weight.copy_(src.weight)
        dst.conv.bias.copy_(src.bias)


def _copy_causal_resblock(dst: _RefCausalResBlock3D, model, prefix: str) -> None:
    with torch.no_grad():
        dst.norm1.weight.copy_(model[f"{prefix}_norm1"].weight)
        dst.norm2.weight.copy_(model[f"{prefix}_norm2"].weight)
    _copy_causal_conv3d(dst.conv1, model[f"{prefix}_conv1"])
    _copy_causal_conv3d(dst.conv2, model[f"{prefix}_conv2"])


def _assert_causal_resblock_grads(dst: _RefCausalResBlock3D, model, prefix: str, tol: dict[str, float]) -> None:
    pairs = [
        (model[f"{prefix}_norm1"].weight, dst.norm1.weight),
        (model[f"{prefix}_conv1"].weight, dst.conv1.conv.weight),
        (model[f"{prefix}_conv1"].bias, dst.conv1.conv.bias),
        (model[f"{prefix}_norm2"].weight, dst.norm2.weight),
        (model[f"{prefix}_conv2"].weight, dst.conv2.conv.weight),
        (model[f"{prefix}_conv2"].bias, dst.conv2.conv.bias),
    ]
    for hp, rp in pairs:
        torch.testing.assert_close(hp.grad, rp.grad, **tol)


# ===========================================================================
# 1. Wan2.1 / Wan-VAE (arXiv:2503.20314)
# ===========================================================================


class ReferenceWanVAETiny(nn.Module):
    """Independent textbook PyTorch Wan-VAE causal 3D encoder/decoder."""

    def __init__(self):
        super().__init__()
        self.enc_in = _RefCausalConv3d(3, 8)
        self.enc_b1 = _RefCausalResBlock3D(8)
        self.enc_down = _RefCausalConv3d(8, 16, stride=(1, 2, 2))
        self.enc_b2 = _RefCausalResBlock3D(16)
        self.enc_out_norm = _RefChannelFirstRMSNorm5D(16)
        self.to_latent = _RefCausalConv3d(16, 4)

        self.dec_in = _RefCausalConv3d(4, 16)
        self.dec_b1 = _RefCausalResBlock3D(16)
        self.dec_up_conv = _RefCausalConv3d(16, 8)
        self.dec_b2 = _RefCausalResBlock3D(8)
        self.dec_out_norm = _RefChannelFirstRMSNorm5D(8)
        self.dec_out = _RefCausalConv3d(8, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.enc_in(x)
        h = self.enc_b1(h)
        h = self.enc_down(h)
        h = self.enc_b2(h)
        z = self.to_latent(F.silu(self.enc_out_norm(h)))

        d = self.dec_in(z)
        d = self.dec_b1(d)
        d = F.interpolate(d, scale_factor=(1.0, 2.0, 2.0), mode="nearest")
        d = self.dec_up_conv(d)
        d = self.dec_b2(d)
        return self.dec_out(F.silu(self.dec_out_norm(d)))


def _copy_wan_vae(dst: ReferenceWanVAETiny, src) -> None:
    _copy_causal_conv3d(dst.enc_in, src["enc_in"])
    _copy_causal_resblock(dst.enc_b1, src, "enc_b1")
    _copy_causal_conv3d(dst.enc_down, src["enc_down"])
    _copy_causal_resblock(dst.enc_b2, src, "enc_b2")
    with torch.no_grad():
        dst.enc_out_norm.weight.copy_(src["enc_out_norm"].weight)
        dst.dec_out_norm.weight.copy_(src["dec_out_norm"].weight)
    _copy_causal_conv3d(dst.to_latent, src["to_latent"])
    _copy_causal_conv3d(dst.dec_in, src["dec_in"])
    _copy_causal_resblock(dst.dec_b1, src, "dec_b1")
    _copy_causal_conv3d(dst.dec_up_conv, src["dec_up_conv"])
    _copy_causal_resblock(dst.dec_b2, src, "dec_b2")
    _copy_causal_conv3d(dst.dec_out, src["dec_out"])


@pytest.mark.parametrize("device", DEVICES)
def test_wan_vae_tiny_paper_parity_streaming_and_causality(device):
    source, meta, kwargs = load_recipe("wan_vae_tiny")
    plan = resolve(source, **kwargs)
    hndl_model = build(plan, device=device, initialization_seed=101)
    ref_model = ReferenceWanVAETiny().to(device)
    _copy_wan_vae(ref_model, hndl_model)

    assert sum(p.numel() for p in hndl_model.parameters()) == sum(p.numel() for p in ref_model.parameters()) == meta["parameters"]

    tol = _tol(device)
    torch.manual_seed(7)
    x = torch.randn(2, 3, 5, 16, 16, device=device)
    x_h = x.clone().requires_grad_()
    x_r = x.clone().requires_grad_()

    y_h = hndl_model(x_h)
    y_r = ref_model(x_r)
    torch.testing.assert_close(y_h, y_r, **tol)

    w = torch.randn_like(y_h)
    (y_h * w).mean().backward()
    (y_r * w).mean().backward()
    torch.testing.assert_close(x_h.grad, x_r.grad, **tol)

    checked_h = []
    for h_name, r_mod in [
        ("enc_in", ref_model.enc_in),
        ("enc_down", ref_model.enc_down),
        ("to_latent", ref_model.to_latent),
        ("dec_in", ref_model.dec_in),
        ("dec_up_conv", ref_model.dec_up_conv),
        ("dec_out", ref_model.dec_out),
    ]:
        torch.testing.assert_close(hndl_model[h_name].weight.grad, r_mod.conv.weight.grad, **tol)
        torch.testing.assert_close(hndl_model[h_name].bias.grad, r_mod.conv.bias.grad, **tol)
        checked_h.extend([hndl_model[h_name].weight, hndl_model[h_name].bias])
    for b_prefix, r_blk in [
        ("enc_b1", ref_model.enc_b1),
        ("enc_b2", ref_model.enc_b2),
        ("dec_b1", ref_model.dec_b1),
        ("dec_b2", ref_model.dec_b2),
    ]:
        _assert_causal_resblock_grads(r_blk, hndl_model, b_prefix, tol)
        checked_h.extend([
            hndl_model[f"{b_prefix}_norm1"].weight,
            hndl_model[f"{b_prefix}_conv1"].weight,
            hndl_model[f"{b_prefix}_conv1"].bias,
            hndl_model[f"{b_prefix}_norm2"].weight,
            hndl_model[f"{b_prefix}_conv2"].weight,
            hndl_model[f"{b_prefix}_conv2"].bias,
        ])
    torch.testing.assert_close(hndl_model["enc_out_norm"].weight.grad, ref_model.enc_out_norm.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["dec_out_norm"].weight.grad, ref_model.dec_out_norm.weight.grad, **tol)
    checked_h.extend([hndl_model["enc_out_norm"].weight, hndl_model["dec_out_norm"].weight])
    assert len(checked_h) == len(list(hndl_model.parameters())) == len(list(ref_model.parameters()))

    # Strict temporal causality: future frames never affect past outputs (forward & backward)
    hndl_model.eval()
    for split_t in (1, 2, 3, 4):
        x_future_pert = x.clone()
        x_future_pert[:, :, split_t:, :, :] += 5.0
        with torch.no_grad():
            y_orig = hndl_model(x)
            y_pert = hndl_model(x_future_pert)
        torch.testing.assert_close(y_pert[:, :, :split_t], y_orig[:, :, :split_t], atol=0.0, rtol=0.0)

    x_jac = x.clone().requires_grad_()
    hndl_model(x_jac)[:, :, :2].sum().backward()
    assert torch.equal(x_jac.grad[:, :, 2:], torch.zeros_like(x_jac.grad[:, :, 2:]))

    # Exact full-clip vs chunked frame-by-frame & multi-frame InferenceCache feat_cache streaming parity
    prepared = hndl_model.prepare()
    with torch.no_grad():
        full = hndl_model(x)
        prof = plan.profile(batch_size=2, cache_capacity=5)
        for executor in (hndl_model, prepared):
            for parts in ((1, 1, 1, 1, 1), (1, 2, 2), (2, 3)):
                cache = InferenceCache(max_seq_len=5)
                streamed = torch.cat([executor(chunk, cache=cache) for chunk in x.split(parts, dim=2)], dim=2)
                torch.testing.assert_close(streamed, full, **tol)
                assert cache.allocated_bytes == prof.kv_cache_bytes
                assert all(cache.position(k) == 5 for k in cache.keys())

    _assert_prepared_export_and_standalone(plan, hndl_model, x, device)


@pytest.mark.parametrize("device", DEVICES)
def test_wan_vae_temporal_strided_1_plus_4n_compression(device):
    """Verify Wan-VAE's 1 + 4N temporal compression (T=5 -> T=3 -> T=2) with causal_temporal=True."""
    src = (
        "h = conv3d(x, 8, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(0, 1, 1), causal_temporal=True)\n"
        "h = silu(rms_norm(h, channel_first=True))\n"
        "conv3d(h, 16, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(0, 1, 1), causal_temporal=True)\n"
    )
    plan = resolve(src, input_shape=("B", 3, 5, 16, 16), output_shape=("B", 16, 2, 4, 4))
    model = build(plan, device=device, initialization_seed=5).eval()
    x = torch.randn(2, 3, 5, 16, 16, device=device)
    x_pert = x.clone()
    x_pert[:, :, 1:, :, :] += 3.0
    with torch.no_grad():
        # Frame 0 of compressed latent depends ONLY on input frame 0!
        torch.testing.assert_close(model(x)[:, :, 0], model(x_pert)[:, :, 0], atol=0.0, rtol=0.0)


# ===========================================================================
# 2. NVIDIA Cosmos Causal Wavelet Tokenizer (arXiv:2501.03575)
# ===========================================================================


def _ref_haar3d_matrix(device, dtype):
    s = math.sqrt(0.5)
    h1 = torch.tensor([[1.0, 1.0], [1.0, -1.0]], device=device, dtype=dtype) * s
    return torch.kron(torch.kron(h1, h1), h1)


def _ref_haar3d_dwt(x: torch.Tensor) -> torch.Tensor:
    b, c, t2, h2, w2 = x.shape
    t, h, w = t2 // 2, h2 // 2, w2 // 2
    mat = _ref_haar3d_matrix(x.device, x.dtype)
    patches = x.reshape(b, c, t, 2, h, 2, w, 2).permute(0, 1, 2, 4, 6, 3, 5, 7).reshape(b, c, t, h, w, 8)
    coeffs = patches @ mat.t()
    return coeffs.permute(0, 5, 1, 2, 3, 4).reshape(b, 8 * c, t, h, w)


def _ref_haar3d_idwt(x: torch.Tensor) -> torch.Tensor:
    b, c8, t, h, w = x.shape
    c = c8 // 8
    mat = _ref_haar3d_matrix(x.device, x.dtype)
    coeffs = x.reshape(b, 8, c, t, h, w).permute(0, 2, 3, 4, 5, 1)
    patches = coeffs @ mat
    return patches.reshape(b, c, t, h, w, 2, 2, 2).permute(0, 1, 2, 5, 3, 6, 4, 7).reshape(b, c, t * 2, h * 2, w * 2)


def _ref_fsq(x: torch.Tensor, levels=(5, 5, 5, 5)) -> torch.Tensor:
    lv = torch.tensor(levels, device=x.device, dtype=torch.float32)
    half = (lv - 1.0) * 0.5
    z = torch.tanh(x)
    idx = torch.round(half * z.detach().float() + half).clamp(torch.zeros_like(half), lv - 1.0)
    q = ((idx - half) / half).to(x.dtype)
    return z + (q - z).detach()


class ReferenceCosmosTokenizerTiny(nn.Module):
    """Independent textbook PyTorch Cosmos Causal Wavelet Tokenizer."""

    def __init__(self):
        super().__init__()
        self.enc_in = _RefCausalConv3d(24, 16)
        self.enc_b1 = _RefCausalResBlock3D(16)
        self.enc_down = _RefCausalConv3d(16, 24, stride=(1, 2, 2))
        self.enc_out_norm = _RefChannelFirstRMSNorm5D(24)
        self.enc_to_fsq = _RefCausalConv3d(24, 4)

        self.dec_in = _RefCausalConv3d(4, 24)
        self.dec_up_norm = _RefChannelFirstRMSNorm5D(24)
        self.dec_up = nn.ConvTranspose3d(24, 16, kernel_size=(3, 4, 4), stride=(1, 2, 2), padding=(0, 1, 1))
        self.dec_b1 = _RefCausalResBlock3D(16)
        self.dec_out_norm = _RefChannelFirstRMSNorm5D(16)
        self.dec_out = _RefCausalConv3d(16, 24)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = _ref_haar3d_dwt(x)
        h = self.enc_in(w)
        h = self.enc_b1(h)
        h = self.enc_down(h)
        z = self.enc_to_fsq(F.silu(self.enc_out_norm(h)))

        zq = _ref_fsq(z.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)

        d = self.dec_in(zq)
        d_in = F.silu(self.dec_up_norm(d))
        d = self.dec_up(d_in)[:, :, : d_in.shape[2], :, :]
        d = self.dec_b1(d)
        w_hat = self.dec_out(F.silu(self.dec_out_norm(d)))
        return _ref_haar3d_idwt(w_hat)


def _copy_cosmos(dst: ReferenceCosmosTokenizerTiny, src) -> None:
    _copy_causal_conv3d(dst.enc_in, src["enc_in"])
    _copy_causal_resblock(dst.enc_b1, src, "enc_b1")
    _copy_causal_conv3d(dst.enc_down, src["enc_down"])
    _copy_causal_conv3d(dst.enc_to_fsq, src["enc_to_fsq"])
    _copy_causal_conv3d(dst.dec_in, src["dec_in"])
    _copy_causal_resblock(dst.dec_b1, src, "dec_b1")
    _copy_causal_conv3d(dst.dec_out, src["dec_out"])
    with torch.no_grad():
        dst.enc_out_norm.weight.copy_(src["enc_out_norm"].weight)
        dst.dec_up_norm.weight.copy_(src["dec_up_norm"].weight)
        dst.dec_out_norm.weight.copy_(src["dec_out_norm"].weight)
        dst.dec_up.weight.copy_(src["dec_up"].weight)
        dst.dec_up.bias.copy_(src["dec_up"].bias)


@pytest.mark.parametrize("device", DEVICES)
def test_cosmos_tokenizer_tiny_paper_parity_and_invariants(device):
    source, meta, kwargs = load_recipe("cosmos_tokenizer_tiny")
    plan = resolve(source, **kwargs)
    hndl_model = build(plan, device=device, initialization_seed=202)
    ref_model = ReferenceCosmosTokenizerTiny().to(device)
    _copy_cosmos(ref_model, hndl_model)

    assert sum(p.numel() for p in hndl_model.parameters()) == sum(p.numel() for p in ref_model.parameters()) == meta["parameters"]

    tol = _tol(device)
    torch.manual_seed(11)
    x = torch.randn(2, 3, 4, 16, 16, device=device)
    x_h = x.clone().requires_grad_()
    x_r = x.clone().requires_grad_()

    y_h = hndl_model(x_h)
    y_r = ref_model(x_r)
    torch.testing.assert_close(y_h, y_r, **tol)

    w = torch.randn_like(y_h)
    (y_h * w).mean().backward()
    (y_r * w).mean().backward()
    torch.testing.assert_close(x_h.grad, x_r.grad, **tol)

    checked_h = []
    for h_name, r_mod in [
        ("enc_in", ref_model.enc_in),
        ("enc_down", ref_model.enc_down),
        ("enc_to_fsq", ref_model.enc_to_fsq),
        ("dec_in", ref_model.dec_in),
        ("dec_out", ref_model.dec_out),
    ]:
        torch.testing.assert_close(hndl_model[h_name].weight.grad, r_mod.conv.weight.grad, **tol)
        torch.testing.assert_close(hndl_model[h_name].bias.grad, r_mod.conv.bias.grad, **tol)
        checked_h.extend([hndl_model[h_name].weight, hndl_model[h_name].bias])
    for b_prefix, r_blk in [("enc_b1", ref_model.enc_b1), ("dec_b1", ref_model.dec_b1)]:
        _assert_causal_resblock_grads(r_blk, hndl_model, b_prefix, tol)
        checked_h.extend([
            hndl_model[f"{b_prefix}_norm1"].weight,
            hndl_model[f"{b_prefix}_conv1"].weight,
            hndl_model[f"{b_prefix}_conv1"].bias,
            hndl_model[f"{b_prefix}_norm2"].weight,
            hndl_model[f"{b_prefix}_conv2"].weight,
            hndl_model[f"{b_prefix}_conv2"].bias,
        ])
    for hp, rp in [
        (hndl_model["dec_up"].weight, ref_model.dec_up.weight),
        (hndl_model["dec_up"].bias, ref_model.dec_up.bias),
        (hndl_model["enc_out_norm"].weight, ref_model.enc_out_norm.weight),
        (hndl_model["dec_up_norm"].weight, ref_model.dec_up_norm.weight),
        (hndl_model["dec_out_norm"].weight, ref_model.dec_out_norm.weight),
    ]:
        torch.testing.assert_close(hp.grad, rp.grad, **tol)
        checked_h.append(hp)
    assert len(checked_h) == len(list(hndl_model.parameters())) == len(list(ref_model.parameters()))

    # Wavelet-domain temporal causality invariant: perturbing frames [2, 3] cannot affect frames [0, 1]
    hndl_model.eval()
    x_pert = x.clone()
    x_pert[:, :, 2:, :, :] += 4.0
    with torch.no_grad():
        torch.testing.assert_close(hndl_model(x_pert)[:, :, :2], hndl_model(x)[:, :, :2], atol=0.0, rtol=0.0)

        # Verify Haar front-end / back-end Parseval energy preservation & FSQ discrete codebook grid
        w_feat = hndl_model["dwt3d"](x)
        torch.testing.assert_close(w_feat.square().sum(), x.square().sum(), **tol)
        torch.testing.assert_close(hndl_model["idwt3d"](w_feat), x, **tol)

        # Check FSQ outputs lie strictly on {-1.0, -0.5, 0.0, 0.5, 1.0}
        fsq_probe = hndl_model["fsq"](torch.randn(2, 2, 4, 4, 4, device=device))
        grid = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], device=device)
        dist = (fsq_probe.unsqueeze(-1) - grid).abs().min(dim=-1).values
        assert dist.max().item() < 1e-6

    _assert_prepared_export_and_standalone(plan, hndl_model, x, device)


# ===========================================================================
# 3. V-JEPA 2 (arXiv:2506.09985)
# ===========================================================================


def _ref_rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _ref_rope_3d(x: torch.Tensor, heads: int, grid_shape=(2, 4, 4), theta: float = 10000.0) -> torch.Tensor:
    """Textbook 3D Axial RoPE over [B, T, D] splitting head_dim equally across (F, H, W)."""
    b, seq_len, d = x.shape
    head_dim = d // heads
    d_axis = head_dim // 3
    exp = torch.arange(0, d_axis, 2, device=x.device, dtype=torch.float32) / d_axis
    freqs = theta ** (-exp)
    axes = [torch.arange(g, device=x.device, dtype=torch.float32) for g in grid_shape]
    mesh = torch.meshgrid(*axes, indexing="ij")
    coords = torch.stack([m.reshape(-1) for m in mesh], dim=-1)  # [T, 3]
    angles = (coords.unsqueeze(-1) * freqs.view(1, 1, -1)).reshape(seq_len, head_dim // 2)
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(x.dtype)[None, None, :, :]
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(x.dtype)[None, None, :, :]
    xh = x.view(b, seq_len, heads, head_dim).transpose(1, 2)
    out = xh * cos + _ref_rotate_half(xh) * sin
    return out.transpose(1, 2).reshape(b, seq_len, d)


class _RefRoPE3DViTBlock(nn.Module):
    def __init__(self, dim: int = 48, heads: int = 4, mlp_dim: int = 192, grid_shape=(2, 4, 4)):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.grid_shape = grid_shape
        self.norm1 = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.up = nn.Linear(dim, mlp_dim)
        self.down = nn.Linear(mlp_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        q = _ref_rope_3d(self.q_proj(h), self.heads, self.grid_shape).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = _ref_rope_3d(self.k_proj(h), self.heads, self.grid_shape).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        attn = (F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim), dim=-1) @ v)
        attn = attn.transpose(1, 2).reshape(b, t, d)
        x = x + self.o_proj(attn)
        x = x + self.down(F.gelu(self.up(self.norm2(x))))
        return x


class ReferenceVJEPA2Tiny(nn.Module):
    """Independent textbook PyTorch V-JEPA 2 video encoder + attentive pooler."""

    def __init__(self):
        super().__init__()
        self.tubelet_embed = nn.Conv3d(3, 48, kernel_size=(2, 4, 4), stride=(2, 4, 4))
        self.block0 = _RefRoPE3DViTBlock(48, 4, 192, (2, 4, 4))
        self.block1 = _RefRoPE3DViTBlock(48, 4, 192, (2, 4, 4))
        self.enc_norm = nn.LayerNorm(48)

        # Learned-query attentive pooler
        self.probe_query = nn.Parameter(torch.zeros(1, 1, 48))
        self.pool_q_norm = nn.LayerNorm(48)
        self.pool_kv_norm = nn.LayerNorm(48)
        self.pool_q_proj = nn.Linear(48, 48)
        self.pool_k_proj = nn.Linear(48, 48)
        self.pool_v_proj = nn.Linear(48, 48)
        self.pool_o_proj = nn.Linear(48, 48)
        self.pool_norm2 = nn.LayerNorm(48)
        self.pool_up = nn.Linear(48, 192)
        self.pool_down = nn.Linear(192, 48)
        self.head = nn.Linear(48, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        tubes = self.tubelet_embed(x)  # [B, 48, 2, 4, 4]
        tokens = tubes.reshape(b, 48, 32).transpose(1, 2)  # [B, 32, 48]
        h = self.block0(tokens)
        h = self.block1(h)
        enc = self.enc_norm(h)

        q_tok = self.probe_query.expand(b, 1, 48)
        qn = self.pool_q_norm(q_tok)
        kvn = self.pool_kv_norm(enc)
        q = self.pool_q_proj(qn).view(b, 1, 4, 12).transpose(1, 2)
        k = self.pool_k_proj(kvn).view(b, 32, 4, 12).transpose(1, 2)
        v = self.pool_v_proj(kvn).view(b, 32, 4, 12).transpose(1, 2)
        xa = (F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(12.0), dim=-1) @ v).transpose(1, 2).reshape(b, 1, 48)
        p = q_tok + self.pool_o_proj(xa)
        p = p + self.pool_down(F.gelu(self.pool_up(self.pool_norm2(p))))
        return self.head(p[:, 0])


def _copy_linear(dst: nn.Linear, src: nn.Linear) -> None:
    with torch.no_grad():
        dst.weight.copy_(src.weight)
        dst.bias.copy_(src.bias)


def _copy_ln(dst: nn.LayerNorm, src: nn.LayerNorm) -> None:
    with torch.no_grad():
        dst.weight.copy_(src.weight)
        dst.bias.copy_(src.bias)


def _copy_vjepa2(dst: ReferenceVJEPA2Tiny, src) -> None:
    with torch.no_grad():
        dst.tubelet_embed.weight.copy_(src["tubelet_embed"].weight)
        dst.tubelet_embed.bias.copy_(src["tubelet_embed"].bias)
        dst.probe_query.copy_(src["probe_query"].token)
    for b_name, r_blk in [("block0", dst.block0), ("block1", dst.block1)]:
        _copy_ln(r_blk.norm1, src[f"{b_name}_norm1"])
        _copy_linear(r_blk.q_proj, src[f"{b_name}_q_proj"])
        _copy_linear(r_blk.k_proj, src[f"{b_name}_k_proj"])
        _copy_linear(r_blk.v_proj, src[f"{b_name}_v_proj"])
        _copy_linear(r_blk.o_proj, src[f"{b_name}_o_proj"])
        _copy_ln(r_blk.norm2, src[f"{b_name}_norm2"])
        _copy_linear(r_blk.up, src[f"{b_name}_ffn"].up)
        _copy_linear(r_blk.down, src[f"{b_name}_ffn"].down)
    _copy_ln(dst.enc_norm, src["enc_norm"])
    _copy_ln(dst.pool_q_norm, src["pool_q_norm"])
    _copy_ln(dst.pool_kv_norm, src["pool_kv_norm"])
    xattn = src["pool_xattn"]
    _copy_linear(dst.pool_q_proj, xattn.q_proj)
    _copy_linear(dst.pool_k_proj, xattn.k_proj)
    _copy_linear(dst.pool_v_proj, xattn.v_proj)
    _copy_linear(dst.pool_o_proj, xattn.o_proj)
    _copy_ln(dst.pool_norm2, src["pool_norm2"])
    _copy_linear(dst.pool_up, src["pool_ffn"].up)
    _copy_linear(dst.pool_down, src["pool_ffn"].down)
    _copy_linear(dst.head, src["head"])


@pytest.mark.parametrize("device", DEVICES)
def test_vjepa2_tiny_paper_parity_and_3d_rope_sensitivity(device):
    source, meta, kwargs = load_recipe("vjepa2_tiny")
    plan = resolve(source, **kwargs)
    hndl_model = build(plan, device=device, initialization_seed=303)
    ref_model = ReferenceVJEPA2Tiny().to(device)
    _copy_vjepa2(ref_model, hndl_model)

    assert sum(p.numel() for p in hndl_model.parameters()) == sum(p.numel() for p in ref_model.parameters()) == meta["parameters"]

    tol = _tol(device)
    torch.manual_seed(17)
    x = torch.randn(2, 3, 4, 16, 16, device=device)
    x_h = x.clone().requires_grad_()
    x_r = x.clone().requires_grad_()

    y_h = hndl_model(x_h)
    y_r = ref_model(x_r)
    torch.testing.assert_close(y_h, y_r, **tol)

    w = torch.randn_like(y_h)
    (y_h * w).mean().backward()
    (y_r * w).mean().backward()
    torch.testing.assert_close(x_h.grad, x_r.grad, **tol)

    grad_pairs = [
        (hndl_model["tubelet_embed"].weight, ref_model.tubelet_embed.weight),
        (hndl_model["tubelet_embed"].bias, ref_model.tubelet_embed.bias),
        (hndl_model["probe_query"].token, ref_model.probe_query),
        (hndl_model["enc_norm"].weight, ref_model.enc_norm.weight),
        (hndl_model["enc_norm"].bias, ref_model.enc_norm.bias),
        (hndl_model["pool_q_norm"].weight, ref_model.pool_q_norm.weight),
        (hndl_model["pool_q_norm"].bias, ref_model.pool_q_norm.bias),
        (hndl_model["pool_kv_norm"].weight, ref_model.pool_kv_norm.weight),
        (hndl_model["pool_kv_norm"].bias, ref_model.pool_kv_norm.bias),
        (hndl_model["pool_xattn"].q_proj.weight, ref_model.pool_q_proj.weight),
        (hndl_model["pool_xattn"].q_proj.bias, ref_model.pool_q_proj.bias),
        (hndl_model["pool_xattn"].k_proj.weight, ref_model.pool_k_proj.weight),
        (hndl_model["pool_xattn"].k_proj.bias, ref_model.pool_k_proj.bias),
        (hndl_model["pool_xattn"].v_proj.weight, ref_model.pool_v_proj.weight),
        (hndl_model["pool_xattn"].v_proj.bias, ref_model.pool_v_proj.bias),
        (hndl_model["pool_xattn"].o_proj.weight, ref_model.pool_o_proj.weight),
        (hndl_model["pool_xattn"].o_proj.bias, ref_model.pool_o_proj.bias),
        (hndl_model["pool_norm2"].weight, ref_model.pool_norm2.weight),
        (hndl_model["pool_norm2"].bias, ref_model.pool_norm2.bias),
        (hndl_model["pool_ffn"].up.weight, ref_model.pool_up.weight),
        (hndl_model["pool_ffn"].up.bias, ref_model.pool_up.bias),
        (hndl_model["pool_ffn"].down.weight, ref_model.pool_down.weight),
        (hndl_model["pool_ffn"].down.bias, ref_model.pool_down.bias),
        (hndl_model["head"].weight, ref_model.head.weight),
        (hndl_model["head"].bias, ref_model.head.bias),
    ]
    for b_name, r_blk in [("block0", ref_model.block0), ("block1", ref_model.block1)]:
        grad_pairs.extend([
            (hndl_model[f"{b_name}_norm1"].weight, r_blk.norm1.weight),
            (hndl_model[f"{b_name}_norm1"].bias, r_blk.norm1.bias),
            (hndl_model[f"{b_name}_q_proj"].weight, r_blk.q_proj.weight),
            (hndl_model[f"{b_name}_q_proj"].bias, r_blk.q_proj.bias),
            (hndl_model[f"{b_name}_k_proj"].weight, r_blk.k_proj.weight),
            (hndl_model[f"{b_name}_k_proj"].bias, r_blk.k_proj.bias),
            (hndl_model[f"{b_name}_v_proj"].weight, r_blk.v_proj.weight),
            (hndl_model[f"{b_name}_v_proj"].bias, r_blk.v_proj.bias),
            (hndl_model[f"{b_name}_o_proj"].weight, r_blk.o_proj.weight),
            (hndl_model[f"{b_name}_o_proj"].bias, r_blk.o_proj.bias),
            (hndl_model[f"{b_name}_norm2"].weight, r_blk.norm2.weight),
            (hndl_model[f"{b_name}_norm2"].bias, r_blk.norm2.bias),
            (hndl_model[f"{b_name}_ffn"].up.weight, r_blk.up.weight),
            (hndl_model[f"{b_name}_ffn"].up.bias, r_blk.up.bias),
            (hndl_model[f"{b_name}_ffn"].down.weight, r_blk.down.weight),
            (hndl_model[f"{b_name}_ffn"].down.bias, r_blk.down.bias),
        ])
    assert len(grad_pairs) == len(list(hndl_model.parameters())) == len(list(ref_model.parameters()))
    for hp, rp in grad_pairs:
        torch.testing.assert_close(hp.grad, rp.grad, **tol)

    # 3D Axial RoPE invariants: frame order changes output, and RoPE preserves per-token L2 norms
    hndl_model.eval()
    with torch.no_grad():
        x_flipped_time = x.flip(dims=(2,))
        assert not torch.allclose(hndl_model(x), hndl_model(x_flipped_time), atol=1e-4)
        probe_tok = torch.randn(2, 32, 48, device=device)
        rot_tok = hndl_model["block0_rope_q"](probe_tok)
        torch.testing.assert_close(rot_tok.norm(dim=-1), probe_tok.norm(dim=-1), **tol)

    _assert_prepared_export_and_standalone(plan, hndl_model, x, device)
