"""End-to-end forward/backward numerical parity vs standalone PyTorch references for 5 vision/diffusion papers:

- SANA (arXiv:2410.10629): ReLU linear attention + Mix-FFN + AdaLN-Zero (NoPE)
- DDT (arXiv:2504.05741) / RAE DiT^DH (arXiv:2510.11690): decoupled semantic encoder + wide per-token AdaLN decoder
- PixelDiT (arXiv:2511.20645, CVPR '26 Oral): dual-level patch + pixel DiT with Pixel-wise AdaLN & Pixel Token Compaction
- PixNerd (arXiv:2507.23268, ICLR '26): per-patch hypernetwork MLP over 2D DCT-Basis PE + batched matmul + patch_fold
- Plus causal linear_attention InferenceCache prefill-vs-token-by-token parity, model.prepare(), and to_python_source() export.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hndl import resolve
from hndl.deployment import _implementation, _state
from hndl.export import prepare_for_export
from hndl.testing import available_devices
from hndl.torch import InferenceCache, build

REPO_ROOT = Path(__file__).resolve().parents[2]
NETWORKS_DIR = REPO_ROOT / "examples" / "networks"
DEVICES = available_devices()


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


def _randomize_zero_init_adaln(model: nn.Module, seed: int = 101) -> None:
    """Populate zero-initialized AdaLN-Zero projections so modulation & gates actively test gradients."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, module in model.named_modules():
            if hasattr(module, "modulation") and isinstance(module.modulation, nn.Linear):
                w = torch.randn(module.modulation.weight.shape, generator=gen) * 0.1
                b = torch.randn(module.modulation.bias.shape, generator=gen) * 0.1
                module.modulation.weight.copy_(w.to(device=module.modulation.weight.device, dtype=module.modulation.weight.dtype))
                module.modulation.bias.copy_(b.to(device=module.modulation.bias.device, dtype=module.modulation.bias.dtype))


def _assert_named_grad_parity(
    hndl_model: nn.Module,
    ref_model: nn.Module,
    param_pairs: list[tuple[str, torch.nn.Parameter, torch.nn.Parameter]],
    *,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> None:
    for label, p_hndl, p_ref in param_pairs:
        assert p_hndl.grad is not None, f"Missing HNDL grad for {label}"
        assert p_ref.grad is not None, f"Missing ref grad for {label}"
        torch.testing.assert_close(p_hndl.grad, p_ref.grad, rtol=rtol, atol=atol, msg=lambda m: f"{label}: {m}")


def _assert_prepare_and_export_parity(plan, model: nn.Module, inputs: dict[str, torch.Tensor]) -> None:
    model_eval = model.eval()
    prepared = model_eval.prepare(pack=True)
    with torch.no_grad():
        eager_out = model_eval(**inputs)["output"]
        prep_out = prepared(**inputs)["output"]
    torch.testing.assert_close(prep_out, eager_out, rtol=1e-4, atol=1e-4)

    # Standalone exported PyTorch module parity on the same device
    device = next(iter(inputs.values())).device
    namespace = {}
    exec(plan.to_python_source(), namespace)
    exported = namespace["Model"]().to(device).eval()
    exported.load_state_dict(model_eval.state_dict())
    with torch.no_grad():
        exp_out = exported(**inputs)
    torch.testing.assert_close(exp_out, eager_out, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# Pure PyTorch building blocks (zero HNDL operator imports)
# ---------------------------------------------------------------------------


class _RefRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.weight.shape[0],), weight=self.weight, eps=self.eps)


class _RefAdaLNZero(nn.Module):
    def __init__(self, dim: int, cond_dim: int, *, gate: bool = True, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.gate = gate
        self.eps = eps
        self.modulation = nn.Linear(cond_dim, (3 if gate else 2) * dim, bias=True)

    def forward(self, x: torch.Tensor, cond: torch.Tensor):
        params = self.modulation(F.silu(cond))
        normed = F.layer_norm(x, (self.dim,), eps=self.eps)
        per_token = cond.ndim == 3
        if self.gate:
            shift, scale, gate = params.chunk(3, dim=-1)
            if not per_token:
                shift, scale = shift.unsqueeze(1), scale.unsqueeze(1)
                gate = gate.unsqueeze(1).expand_as(x)
            return (1.0 + scale) * normed + shift, gate
        shift, scale = params.chunk(2, dim=-1)
        if not per_token:
            shift, scale = shift.unsqueeze(1), scale.unsqueeze(1)
        return (1.0 + scale) * normed + shift


class _RefQKNormAttention(nn.Module):
    def __init__(self, dim: int, heads: int, eps: float = 1e-6):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.o_proj = nn.Linear(dim, dim, bias=True)
        self.q_norm = _RefRMSNorm(self.head_dim, eps=eps)
        self.k_norm = _RefRMSNorm(self.head_dim, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q = self.q_norm(self.q_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(self.k_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2))
        v = self.v_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.o_proj(out.transpose(1, 2).reshape(b, t, d))


class _RefSwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class _RefReLULinearAttention(nn.Module):
    """Exact SANA (arXiv:2410.10629) ReLU linear attention accumulated in fp32."""

    def __init__(self, dim: int, heads: int, eps: float = 1e-6):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.eps = eps
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q = F.relu(self.q_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2).float())
        k = F.relu(self.k_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2).float())
        v = self.v_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2).float()
        kv = torch.matmul(k.transpose(-2, -1), v)
        z = k.sum(dim=-2, keepdim=True)
        num = torch.matmul(q, kv)
        den = (q * z).sum(dim=-1, keepdim=True) + self.eps
        out = (num / den).to(x.dtype).transpose(1, 2).reshape(b, t, d)
        return self.o_proj(out)


# ---------------------------------------------------------------------------
# (a) SANA (arXiv:2410.10629)
# ---------------------------------------------------------------------------


class _RefSANABlock(nn.Module):
    def __init__(self, dim: int, cond_dim: int, heads: int, grid_hw: int, mix_hidden: int):
        super().__init__()
        self.grid_hw = grid_hw
        self.attn_adaln = _RefAdaLNZero(dim, cond_dim)
        self.lin_attn = _RefReLULinearAttention(dim, heads)
        self.ffn_adaln = _RefAdaLNZero(dim, cond_dim)
        self.mix_up = nn.Linear(dim, 2 * mix_hidden)
        self.mix_dwconv = nn.Conv2d(2 * mix_hidden, 2 * mix_hidden, kernel_size=3, padding=1, groups=2 * mix_hidden)
        self.mix_down = nn.Linear(mix_hidden, dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        n_a, g_a = self.attn_adaln(x, cond)
        x = x + self.lin_attn(n_a) * g_a

        n_f, g_f = self.ffn_adaln(x, cond)
        h = self.mix_up(n_f).transpose(1, 2).reshape(b, -1, self.grid_hw, self.grid_hw)
        h = self.mix_dwconv(h).reshape(b, -1, t).transpose(1, 2)
        g, v = h.chunk(2, dim=2)
        f = self.mix_down(F.silu(g) * v)
        return x + f * g_f


class _RefSANADiT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_stem = nn.Conv2d(3, 64, kernel_size=4, stride=4)
        self.blocks = nn.ModuleList([_RefSANABlock(64, 64, 4, 8, 128) for _ in range(2)])
        self.final_adaln = _RefAdaLNZero(64, 64, gate=False)
        self.unpatchify = nn.Linear(64, 48)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.patch_stem(x).flatten(2).transpose(1, 2)
        for blk in self.blocks:
            h = blk(h, cond)
        h = self.final_adaln(h, cond)
        patches = self.unpatchify(h)
        return F.fold(patches.transpose(1, 2), output_size=(32, 32), kernel_size=4, stride=4)


def test_sana_paper_forward_backward_prepare_and_export_parity(device):
    """SANA (arXiv:2410.10629): exact forward + backward parity vs standalone PyTorch."""
    src = (NETWORKS_DIR / "sana_dit_tiny.hndl").read_text(encoding="utf-8")
    plan = resolve(src, input_shape={"x": ("B", 3, 32, 32), "cond": ("B", 64)}, output_shape=("B", 3, 32, 32))
    hndl_model = build(plan, device=device, initialization_seed=11)
    _randomize_zero_init_adaln(hndl_model, seed=201)

    ref_model = _RefSANADiT().to(device)
    pairs: list[tuple[str, nn.Parameter, nn.Parameter]] = []

    def link(label: str, h_mod: nn.Module, r_mod: nn.Module):
        h_params = dict(h_mod.named_parameters())
        r_params = dict(r_mod.named_parameters())
        assert set(h_params) == set(r_params), f"{label}: {set(h_params)} != {set(r_params)}"
        with torch.no_grad():
            for pname in sorted(h_params):
                r_params[pname].copy_(h_params[pname])
                pairs.append((f"{label}.{pname}", h_params[pname], r_params[pname]))

    link("patch_stem", hndl_model["patch_stem"].proj, ref_model.patch_stem)
    for i, blk in enumerate(ref_model.blocks):
        link(f"attn_adaln{i}", hndl_model[f"attn_adaln{i}"], blk.attn_adaln)
        link(f"lin_attn{i}", hndl_model[f"lin_attn{i}"], blk.lin_attn)
        link(f"ffn_adaln{i}", hndl_model[f"ffn_adaln{i}"], blk.ffn_adaln)
        link(f"mix_up{i}", hndl_model[f"mix_up{i}"], blk.mix_up)
        link(f"mix_dwconv{i}", hndl_model[f"mix_dwconv{i}"], blk.mix_dwconv)
        link(f"mix_down{i}", hndl_model[f"mix_down{i}"], blk.mix_down)
    link("final_adaln", hndl_model["final_adaln"], ref_model.final_adaln)
    link("unpatchify", hndl_model["unpatchify"], ref_model.unpatchify)
    assert len(pairs) == len(list(hndl_model.parameters()))

    torch.manual_seed(3)
    x_h = torch.randn(2, 3, 32, 32, device=device, requires_grad=True)
    c_h = torch.randn(2, 64, device=device, requires_grad=True)
    x_r = x_h.detach().clone().requires_grad_(True)
    c_r = c_h.detach().clone().requires_grad_(True)

    y_h = hndl_model(x=x_h, cond=c_h)["output"]
    y_r = ref_model(x_r, c_r)
    torch.testing.assert_close(y_h, y_r, rtol=1e-4, atol=1e-4)

    grad_out = torch.randn_like(y_h)
    (y_h * grad_out).sum().backward()
    (y_r * grad_out).sum().backward()
    torch.testing.assert_close(x_h.grad, x_r.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(c_h.grad, c_r.grad, rtol=1e-4, atol=1e-4)
    _assert_named_grad_parity(hndl_model, ref_model, pairs, rtol=1e-4, atol=1e-4)

    _assert_prepare_and_export_parity(plan, hndl_model, {"x": x_h.detach(), "cond": c_h.detach()})


# ---------------------------------------------------------------------------
# (b) DDT (arXiv:2504.05741) & RAE DiT^DH (arXiv:2510.11690)
# ---------------------------------------------------------------------------


class _RefDiTBlock(nn.Module):
    def __init__(self, dim: int, cond_dim: int, heads: int, ffn_hidden: int):
        super().__init__()
        self.attn_adaln = _RefAdaLNZero(dim, cond_dim)
        self.attn = _RefQKNormAttention(dim, heads)
        self.ffn_adaln = _RefAdaLNZero(dim, cond_dim)
        self.ffn = _RefSwiGLU(dim, ffn_hidden)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        n_a, g_a = self.attn_adaln(x, cond)
        x = x + self.attn(n_a) * g_a
        n_f, g_f = self.ffn_adaln(x, cond)
        return x + self.ffn(n_f) * g_f


class _RefDDT(nn.Module):
    """Exact DDT / RAE DiT^DH decoupled semantic encoder + wide per-token AdaLN velocity decoder."""

    def __init__(self):
        super().__init__()
        self.enc_stem = nn.Linear(48, 64)
        self.enc_pos = nn.Parameter(torch.zeros(1, 64, 64))
        self.enc_blocks = nn.ModuleList([_RefDiTBlock(64, 64, 4, 192) for _ in range(3)])

        self.dec_stem = nn.Linear(48, 96)
        self.dec_pos = nn.Parameter(torch.zeros(1, 64, 96))
        self.dec_blocks = nn.ModuleList([_RefDiTBlock(96, 64, 4, 256) for _ in range(2)])
        self.final_adaln = _RefAdaLNZero(96, 64, gate=False)
        self.vel_head = nn.Linear(96, 48)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        patches = F.unfold(x, kernel_size=4, stride=4).transpose(1, 2)
        enc = self.enc_stem(patches) + self.enc_pos
        for blk in self.enc_blocks:
            enc = blk(enc, cond)
        z_cond = enc + cond.unsqueeze(1)

        dec = self.dec_stem(patches) + self.dec_pos
        for blk in self.dec_blocks:
            dec = blk(dec, z_cond)
        dec = self.final_adaln(dec, z_cond)
        vel = self.vel_head(dec)
        return F.fold(vel.transpose(1, 2), output_size=(32, 32), kernel_size=4, stride=4)


def test_ddt_rae_paper_forward_backward_prepare_and_export_parity(device):
    """DDT (arXiv:2504.05741) / RAE DiT^DH (arXiv:2510.11690): exact forward + backward parity."""
    src = (NETWORKS_DIR / "ddt_tiny.hndl").read_text(encoding="utf-8")
    plan = resolve(src, input_shape={"x": ("B", 3, 32, 32), "cond": ("B", 64)}, output_shape=("B", 3, 32, 32))
    hndl_model = build(plan, device=device, initialization_seed=17)
    _randomize_zero_init_adaln(hndl_model, seed=202)

    ref_model = _RefDDT().to(device)
    pairs: list[tuple[str, nn.Parameter, nn.Parameter]] = []

    def link(label: str, h_mod: nn.Module, r_mod: nn.Module):
        h_params = dict(h_mod.named_parameters())
        r_params = dict(r_mod.named_parameters())
        assert set(h_params) == set(r_params), f"{label}: {set(h_params)} != {set(r_params)}"
        with torch.no_grad():
            for pname in sorted(h_params):
                r_params[pname].copy_(h_params[pname])
                pairs.append((f"{label}.{pname}", h_params[pname], r_params[pname]))

    link("enc_stem", hndl_model["enc_stem"], ref_model.enc_stem)
    with torch.no_grad():
        ref_model.enc_pos.copy_(hndl_model["enc_pos"].weight.unsqueeze(0))
        ref_model.dec_pos.copy_(hndl_model["dec_pos"].weight.unsqueeze(0))
    pairs.append(("enc_pos", hndl_model["enc_pos"].weight, ref_model.enc_pos))
    pairs.append(("dec_pos", hndl_model["dec_pos"].weight, ref_model.dec_pos))

    for i, blk in enumerate(ref_model.enc_blocks):
        link(f"enc_attn_adaln{i}", hndl_model[f"enc_attn_adaln{i}"], blk.attn_adaln)
        link(f"enc_attn{i}", hndl_model[f"enc_attn{i}"], blk.attn)
        link(f"enc_ffn_adaln{i}", hndl_model[f"enc_ffn_adaln{i}"], blk.ffn_adaln)
        link(f"enc_ffn{i}", hndl_model[f"enc_ffn{i}"], blk.ffn)

    link("dec_stem", hndl_model["dec_stem"], ref_model.dec_stem)
    for i, blk in enumerate(ref_model.dec_blocks):
        link(f"dec_attn_adaln{i}", hndl_model[f"dec_attn_adaln{i}"], blk.attn_adaln)
        link(f"dec_attn{i}", hndl_model[f"dec_attn{i}"], blk.attn)
        link(f"dec_ffn_adaln{i}", hndl_model[f"dec_ffn_adaln{i}"], blk.ffn_adaln)
        link(f"dec_ffn{i}", hndl_model[f"dec_ffn{i}"], blk.ffn)
    link("final_adaln", hndl_model["final_adaln"], ref_model.final_adaln)
    link("vel_head", hndl_model["vel_head"], ref_model.vel_head)
    assert len(pairs) == len(list(hndl_model.parameters()))

    torch.manual_seed(5)
    x_h = torch.randn(2, 3, 32, 32, device=device, requires_grad=True)
    c_h = torch.randn(2, 64, device=device, requires_grad=True)
    x_r = x_h.detach().clone().requires_grad_(True)
    c_r = c_h.detach().clone().requires_grad_(True)

    y_h = hndl_model(x=x_h, cond=c_h)["output"]
    y_r = ref_model(x_r, c_r)
    torch.testing.assert_close(y_h, y_r, rtol=1e-4, atol=1e-4)

    grad_out = torch.randn_like(y_h)
    (y_h * grad_out).sum().backward()
    (y_r * grad_out).sum().backward()
    torch.testing.assert_close(x_h.grad, x_r.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(c_h.grad, c_r.grad, rtol=1e-4, atol=1e-4)
    for label, ph, pr in pairs:
        if label in ("enc_pos", "dec_pos"):
            torch.testing.assert_close(ph.grad, pr.grad.squeeze(0), rtol=1e-4, atol=1e-4)
        else:
            torch.testing.assert_close(ph.grad, pr.grad, rtol=1e-4, atol=1e-4)

    _assert_prepare_and_export_parity(plan, hndl_model, {"x": x_h.detach(), "cond": c_h.detach()})


# ---------------------------------------------------------------------------
# (c) PixelDiT (arXiv:2511.20645, CVPR 2026 Oral)
# ---------------------------------------------------------------------------


class _RefPixelBlock(nn.Module):
    """Pixel-level DiT block with Pixel-wise AdaLN-Zero and Pixel Token Compaction (PTC)."""

    def __init__(self):
        super().__init__()
        self.attn_adaln = _RefAdaLNZero(16, 16)
        self.ptc_down = nn.Linear(256, 64)
        self.attn = _RefQKNormAttention(64, 4)
        self.ptc_up = nn.Linear(64, 256)
        self.ffn_adaln = _RefAdaLNZero(16, 16)
        self.ffn = _RefSwiGLU(16, 32)

    def forward(self, px: torch.Tensor, pix_cond: torch.Tensor) -> torch.Tensor:
        n_a, g_a = self.attn_adaln(px, pix_cond)
        # Pixel Token Compaction: [B, 256, 16] -> [B, 16, 16, 16] -> [B, 16, 256] -> [B, 16, 64]
        as_2d = F.fold(n_a.transpose(1, 2), output_size=(16, 16), kernel_size=1, stride=1)
        packed = F.unfold(as_2d, kernel_size=4, stride=4).transpose(1, 2)
        compact = self.attn(self.ptc_down(packed))
        unpacked_2d = F.fold(self.ptc_up(compact).transpose(1, 2), output_size=(16, 16), kernel_size=4, stride=4)
        expanded = F.unfold(unpacked_2d, kernel_size=1, stride=1).transpose(1, 2)
        px = px + expanded * g_a

        n_f, g_f = self.ffn_adaln(px, pix_cond)
        return px + self.ffn(n_f) * g_f


class _RefPixelDiT(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_stem = nn.Linear(48, 64)
        self.patch_pos = nn.Parameter(torch.zeros(1, 16, 64))
        self.patch_blocks = nn.ModuleList([_RefDiTBlock(64, 64, 4, 192) for _ in range(2)])
        self.pix_cond_expand = nn.Linear(64, 256)

        self.pix_stem = nn.Linear(3, 16)
        self.pix_pos = nn.Parameter(torch.zeros(1, 256, 16))
        self.pix_blocks = nn.ModuleList([_RefPixelBlock() for _ in range(2)])
        self.pix_final_adaln = _RefAdaLNZero(16, 16, gate=False)
        self.pix_head = nn.Linear(16, 3)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        p_raw = F.unfold(x, kernel_size=4, stride=4).transpose(1, 2)
        s = self.patch_stem(p_raw) + self.patch_pos
        for blk in self.patch_blocks:
            s = blk(s, cond)
        s_cond = s + cond.unsqueeze(1)
        pix_cond_2d = F.fold(
            self.pix_cond_expand(s_cond).transpose(1, 2), output_size=(16, 16), kernel_size=4, stride=4
        )
        pix_cond = F.unfold(pix_cond_2d, kernel_size=1, stride=1).transpose(1, 2)

        px = self.pix_stem(F.unfold(x, kernel_size=1, stride=1).transpose(1, 2)) + self.pix_pos
        for blk in self.pix_blocks:
            px = blk(px, pix_cond)
        rgb = self.pix_head(self.pix_final_adaln(px, pix_cond))
        return F.fold(rgb.transpose(1, 2), output_size=(16, 16), kernel_size=1, stride=1)


def test_pixeldit_paper_forward_backward_prepare_and_export_parity(device):
    """PixelDiT (arXiv:2511.20645): exact forward + backward parity vs standalone PyTorch."""
    src = (NETWORKS_DIR / "pixeldit_tiny.hndl").read_text(encoding="utf-8")
    plan = resolve(src, input_shape={"x": ("B", 3, 16, 16), "cond": ("B", 64)}, output_shape=("B", 3, 16, 16))
    hndl_model = build(plan, device=device, initialization_seed=23)
    _randomize_zero_init_adaln(hndl_model, seed=203)

    ref_model = _RefPixelDiT().to(device)
    pairs: list[tuple[str, nn.Parameter, nn.Parameter]] = []

    def link(label: str, h_mod: nn.Module, r_mod: nn.Module):
        h_params = dict(h_mod.named_parameters())
        r_params = dict(r_mod.named_parameters())
        assert set(h_params) == set(r_params), f"{label}: {set(h_params)} != {set(r_params)}"
        with torch.no_grad():
            for pname in sorted(h_params):
                r_params[pname].copy_(h_params[pname])
                pairs.append((f"{label}.{pname}", h_params[pname], r_params[pname]))

    link("patch_stem", hndl_model["patch_stem"], ref_model.patch_stem)
    with torch.no_grad():
        ref_model.patch_pos.copy_(hndl_model["patch_pos"].weight.unsqueeze(0))
        ref_model.pix_pos.copy_(hndl_model["pix_pos"].weight.unsqueeze(0))
    pairs.append(("patch_pos", hndl_model["patch_pos"].weight, ref_model.patch_pos))
    pairs.append(("pix_pos", hndl_model["pix_pos"].weight, ref_model.pix_pos))

    for i, blk in enumerate(ref_model.patch_blocks):
        link(f"patch_attn_adaln{i}", hndl_model[f"patch_attn_adaln{i}"], blk.attn_adaln)
        link(f"patch_attn{i}", hndl_model[f"patch_attn{i}"], blk.attn)
        link(f"patch_ffn_adaln{i}", hndl_model[f"patch_ffn_adaln{i}"], blk.ffn_adaln)
        link(f"patch_ffn{i}", hndl_model[f"patch_ffn{i}"], blk.ffn)

    link("pix_cond_expand", hndl_model["pix_cond_expand"], ref_model.pix_cond_expand)
    link("pix_stem", hndl_model["pix_stem"], ref_model.pix_stem)

    for i, blk in enumerate(ref_model.pix_blocks):
        link(f"pix_attn_adaln{i}", hndl_model[f"pix_attn_adaln{i}"], blk.attn_adaln)
        link(f"ptc_down{i}", hndl_model[f"ptc_down{i}"], blk.ptc_down)
        link(f"pix_attn{i}", hndl_model[f"pix_attn{i}"], blk.attn)
        link(f"ptc_up{i}", hndl_model[f"ptc_up{i}"], blk.ptc_up)
        link(f"pix_ffn_adaln{i}", hndl_model[f"pix_ffn_adaln{i}"], blk.ffn_adaln)
        link(f"pix_ffn{i}", hndl_model[f"pix_ffn{i}"], blk.ffn)

    link("pix_final_adaln", hndl_model["pix_final_adaln"], ref_model.pix_final_adaln)
    link("pix_head", hndl_model["pix_head"], ref_model.pix_head)
    assert len(pairs) == len(list(hndl_model.parameters()))

    torch.manual_seed(7)
    x_h = torch.randn(2, 3, 16, 16, device=device, requires_grad=True)
    c_h = torch.randn(2, 64, device=device, requires_grad=True)
    x_r = x_h.detach().clone().requires_grad_(True)
    c_r = c_h.detach().clone().requires_grad_(True)

    y_h = hndl_model(x=x_h, cond=c_h)["output"]
    y_r = ref_model(x_r, c_r)
    torch.testing.assert_close(y_h, y_r, rtol=1e-4, atol=1e-4)

    grad_out = torch.randn_like(y_h)
    (y_h * grad_out).sum().backward()
    (y_r * grad_out).sum().backward()
    torch.testing.assert_close(x_h.grad, x_r.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(c_h.grad, c_r.grad, rtol=1e-4, atol=1e-4)
    for label, ph, pr in pairs:
        if label in ("patch_pos", "pix_pos"):
            torch.testing.assert_close(ph.grad, pr.grad.squeeze(0), rtol=1e-4, atol=1e-4)
        else:
            torch.testing.assert_close(ph.grad, pr.grad, rtol=1e-4, atol=1e-4)

    _assert_prepare_and_export_parity(plan, hndl_model, {"x": x_h.detach(), "cond": c_h.detach()})


# ---------------------------------------------------------------------------
# (d) PixNerd (arXiv:2507.23268, ICLR 2026)
# ---------------------------------------------------------------------------

PIXNERD_HNDL = """
# PixNerd (arXiv:2507.23268): Patch DiT hypernetwork predicting per-patch MLP weights
# evaluated on local 2D DCT-Basis PE + noisy pixel values via rank-4 batched matmul.
patches = patch_unfold(x, 4, name="patch_unfold")
h = linear(patches, 32, name="patch_stem")
h = pos_embed(h, 16, name="patch_pos")

n_a, g_a = adaln_zero(h, cond, name="attn_adaln")
a = attention(n_a, 4, qk_norm="rms_norm", name="attn")
h = add(h, mul(a, g_a), name="attn_res")

n_f, g_f = adaln_zero(h, cond, name="ffn_adaln")
f = swiglu(n_f, 64, bias=False, name="ffn")
h = add(h, mul(f, g_f), name="ffn_res")

# Hypernetwork predicts per-patch MLP weights W1[B, 16, 19, 16] and W2[B, 16, 16, 3]
h_act = silu(h, name="hyper_act")
w1 = reshape(linear(h_act, 304, name="w1_proj"), 16, 19, 16, name="w1_mat")
w2 = reshape(linear(h_act, 48, name="w2_proj"), 16, 16, 3, name="w2_mat")

# Local 2D coordinates [B, 16, 16, 2] -> DCT-Basis PE [B, 16, 16, 16]
dct_pe = fourier_features(coords, 4, basis="dct", name="dct_pe")

# Noisy pixels inside each patch ordered [B, 16, 16, 3]
pix_in = transpose(reshape(patches, 16, 3, 16, name="pix_c_p"), 2, 3, name="pix_p_c")
mlp_in = concat(dct_pe, pix_in, axis=3, name="field_in")

# Per-patch neural field MLP via rank-4 batched matmul
hidden = silu(matmul(mlp_in, w1, name="mlp_fc1"), name="mlp_act")
vel_pix = matmul(hidden, w2, name="mlp_fc2")

vel_patches = reshape(transpose(vel_pix, 2, 3, name="vel_c_p"), 16, 48, name="vel_flat")
patch_fold(vel_patches, 4, name="to_pixels")
"""


class _RefPixNerd(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_stem = nn.Linear(48, 32)
        self.patch_pos = nn.Parameter(torch.zeros(1, 16, 32))
        self.block = _RefDiTBlock(32, 32, 4, 64)
        self.w1_proj = nn.Linear(32, 19 * 16)
        self.w2_proj = nn.Linear(32, 16 * 3)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        patches = F.unfold(x, kernel_size=4, stride=4).transpose(1, 2)  # [B, 16, 48]
        h = self.block(self.patch_stem(patches) + self.patch_pos, cond)
        h_act = F.silu(h)
        w1 = self.w1_proj(h_act).reshape(b, 16, 19, 16)
        w2 = self.w2_proj(h_act).reshape(b, 16, 16, 3)

        # Explicit 2D DCT-Basis PE: {cos(k1*pi*y) * cos(k2*pi*x)} for k1, k2 in 1..4
        dct_terms = [
            torch.cos(k1 * math.pi * coords[..., 0]) * torch.cos(k2 * math.pi * coords[..., 1])
            for k1, k2 in itertools.product(range(1, 5), range(1, 5))
        ]
        dct_pe = torch.stack(dct_terms, dim=-1)  # [B, 16, 16, 16]

        pix_in = patches.reshape(b, 16, 3, 16).transpose(2, 3)  # [B, 16, 16, 3]
        mlp_in = torch.cat((dct_pe, pix_in), dim=-1)  # [B, 16, 16, 19]
        hidden = F.silu(torch.matmul(mlp_in, w1))  # [B, 16, 16, 16]
        vel_pix = torch.matmul(hidden, w2)  # [B, 16, 16, 3]
        vel_patches = vel_pix.transpose(2, 3).reshape(b, 16, 48)
        return F.fold(vel_patches.transpose(1, 2), output_size=(16, 16), kernel_size=4, stride=4)


def test_pixnerd_paper_forward_backward_prepare_and_export_parity(device):
    """PixNerd (arXiv:2507.23268): per-patch hypernetwork + 2D DCT-Basis PE + batched matmul + patch_fold."""
    plan = resolve(
        PIXNERD_HNDL,
        input_shape={"x": ("B", 3, 16, 16), "cond": ("B", 32), "coords": ("B", 16, 16, 2)},
        output_shape=("B", 3, 16, 16),
    )
    hndl_model = build(plan, device=device, initialization_seed=29)
    _randomize_zero_init_adaln(hndl_model, seed=204)

    ref_model = _RefPixNerd().to(device)
    pairs: list[tuple[str, nn.Parameter, nn.Parameter]] = []

    def link(label: str, h_mod: nn.Module, r_mod: nn.Module):
        h_params = dict(h_mod.named_parameters())
        r_params = dict(r_mod.named_parameters())
        assert set(h_params) == set(r_params), f"{label}: {set(h_params)} != {set(r_params)}"
        with torch.no_grad():
            for pname in sorted(h_params):
                r_params[pname].copy_(h_params[pname])
                pairs.append((f"{label}.{pname}", h_params[pname], r_params[pname]))

    link("patch_stem", hndl_model["patch_stem"], ref_model.patch_stem)
    with torch.no_grad():
        ref_model.patch_pos.copy_(hndl_model["patch_pos"].weight.unsqueeze(0))
    pairs.append(("patch_pos", hndl_model["patch_pos"].weight, ref_model.patch_pos))
    link("attn_adaln", hndl_model["attn_adaln"], ref_model.block.attn_adaln)
    link("attn", hndl_model["attn"], ref_model.block.attn)
    link("ffn_adaln", hndl_model["ffn_adaln"], ref_model.block.ffn_adaln)
    link("ffn", hndl_model["ffn"], ref_model.block.ffn)
    link("w1_proj", hndl_model["w1_proj"], ref_model.w1_proj)
    link("w2_proj", hndl_model["w2_proj"], ref_model.w2_proj)
    assert len(pairs) == len(list(hndl_model.parameters()))

    torch.manual_seed(13)
    x_h = torch.randn(2, 3, 16, 16, device=device, requires_grad=True)
    c_h = torch.randn(2, 32, device=device, requires_grad=True)
    # Local normalized pixel coordinates in [0, 1]^2 inside each 4x4 patch
    coords_h = torch.rand(2, 16, 16, 2, device=device, requires_grad=True)
    x_r = x_h.detach().clone().requires_grad_(True)
    c_r = c_h.detach().clone().requires_grad_(True)
    coords_r = coords_h.detach().clone().requires_grad_(True)

    y_h = hndl_model(x=x_h, cond=c_h, coords=coords_h)["output"]
    y_r = ref_model(x_r, c_r, coords_r)
    torch.testing.assert_close(y_h, y_r, rtol=1e-4, atol=1e-4)

    grad_out = torch.randn_like(y_h)
    (y_h * grad_out).sum().backward()
    (y_r * grad_out).sum().backward()
    torch.testing.assert_close(x_h.grad, x_r.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(c_h.grad, c_r.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(coords_h.grad, coords_r.grad, rtol=1e-4, atol=1e-4)
    for label, ph, pr in pairs:
        if label == "patch_pos":
            torch.testing.assert_close(ph.grad, pr.grad.squeeze(0), rtol=1e-4, atol=1e-4)
        else:
            torch.testing.assert_close(ph.grad, pr.grad, rtol=1e-4, atol=1e-4)

    _assert_prepare_and_export_parity(
        plan, hndl_model, {"x": x_h.detach(), "cond": c_h.detach(), "coords": coords_h.detach()}
    )


# ---------------------------------------------------------------------------
# (e) Causal linear_attention multi-layer streaming + export + deployment
# ---------------------------------------------------------------------------


def test_causal_linear_attention_block_streaming_export_and_deployment(device):
    """Multi-layer causal linear_attention + per-token adaln_zero: prefill == token-by-token + prepare + export."""
    source = """
    for _ in range(2):
        n_a, g_a = adaln_zero(x, cond, name="attn_adaln")
        a = linear_attention(n_a, 4, kv_heads=2, feature_map="relu", causal=True, name="lin_attn")
        x = add(x, mul(a, g_a), name="attn_res")

        n_f, g_f = adaln_zero(x, cond, name="ffn_adaln")
        f = swiglu(n_f, 64, bias=False, name="ffn")
        x = add(x, mul(f, g_f), name="ffn_res")
    """
    plan = resolve(source, input_shape={"x": ("B", 12, 32), "cond": ("B", 12, 16)}, output_shape=("B", 12, 32))
    model = build(plan, device=device, initialization_seed=31).eval()
    _randomize_zero_init_adaln(model, seed=205)

    torch.manual_seed(41)
    x = torch.randn(2, 12, 32, device=device)
    cond = torch.randn(2, 12, 16, device=device)

    with torch.no_grad():
        full = model(x=x, cond=cond)["output"]

        # Prefill 5 tokens then stream remaining 7 tokens one-by-one
        cache = InferenceCache(max_seq_len=32)
        parts = [model(x=x[:, :5, :], cond=cond[:, :5, :], cache=cache)["output"]]
        for t in range(5, 12):
            parts.append(model(x=x[:, t : t + 1, :], cond=cond[:, t : t + 1, :], cache=cache)["output"])
        streamed = torch.cat(parts, dim=1)
        torch.testing.assert_close(streamed, full, rtol=1e-4, atol=1e-4)

    _assert_prepare_and_export_parity(plan, model, {"x": x, "cond": cond})

    # Deployment fingerprinting & prepare_for_export sanity
    assert _implementation(model)
    assert _state(model)
    exported_prep = prepare_for_export(model)
    with torch.no_grad():
        torch.testing.assert_close(exported_prep(x, cond), full, rtol=1e-4, atol=1e-4)


def test_recipes_prepare_for_export_and_deployment_fingerprinting(device):
    """Verify prepare_for_export and deployment fingerprinting on all 3 new bundled recipes."""
    specs = [
        ("sana_dit_tiny", {"x": ("B", 3, 32, 32), "cond": ("B", 64)}, ("B", 3, 32, 32)),
        ("ddt_tiny", {"x": ("B", 3, 32, 32), "cond": ("B", 64)}, ("B", 3, 32, 32)),
        ("pixeldit_tiny", {"x": ("B", 3, 16, 16), "cond": ("B", 64)}, ("B", 3, 16, 16)),
    ]
    for name, inp_s, out_s in specs:
        plan = resolve((NETWORKS_DIR / f"{name}.hndl").read_text(encoding="utf-8"), input_shape=inp_s, output_shape=out_s)
        model = build(plan, device=device, initialization_seed=5).eval()
        _randomize_zero_init_adaln(model, seed=300)
        assert _implementation(model)
        assert _state(model)
        inputs = {k: torch.randn((1, *s[1:]), device=device) for k, s in inp_s.items()}
        with torch.no_grad():
            ref = model(**inputs)["output"]
            exp_model = prepare_for_export(model)
            out = exp_model(*inputs.values())
        torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-4)
