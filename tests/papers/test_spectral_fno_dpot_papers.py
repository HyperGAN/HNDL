"""Exact forward, backward, PreparedNetwork, prepare_for_export, standalone-export,
and zero-shot super-resolution parity tests against independent textbook PyTorch
implementations for 2 real-valued spectral neural operator papers:

- FNO-2D (Li et al., arXiv:2010.08895, ICLR 2021) — 2D Fourier Neural Operator
  with exact low-frequency positive+negative mode truncation and zero-shot
  16x16 -> 32x32 discretization-invariant resolution transfer.
- DPOT / AFNO (Hao et al., arXiv:2403.03542, ICML 2024; Guibas et al.,
  arXiv:2111.13587, ICLR 2022) — 2D Adaptive Fourier Neural Operator Transformer
  with shared block-diagonal 2-layer complex MLP and soft-shrinkage sparsity.
"""

import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hndl import resolve
from hndl.export import prepare_for_export
from hndl.torch import build, load_matched_state_dict
from tests._network_examples import load as load_recipe

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _tol(device):
    return {"atol": 2e-5, "rtol": 1e-4} if device == "cuda:0" else {"atol": 1e-5, "rtol": 1e-4}


def _compile_standalone(plan, reference_model, device):
    ns = {}
    exec(plan.to_python_source(), ns)
    gen = ns["Model"]().to(device=device).eval()
    gen.load_state_dict(reference_model.state_dict())
    return gen


def _assert_prepared_export_and_standalone(plan, hndl_model, x, device):
    tol = _tol(device)
    hndl_model.eval()
    prepared = hndl_model.prepare()
    standalone = _compile_standalone(plan, hndl_model, device)
    exported = prepare_for_export(hndl_model, (x,))
    with torch.no_grad():
        full = hndl_model(x)
        torch.testing.assert_close(prepared(x), full, **tol)
        torch.testing.assert_close(exported(x), full, **tol)
        torch.testing.assert_close(standalone(x), full, **tol)


# ---------------------------------------------------------------------------
# 1. FNO-2D (Li et al., arXiv:2010.08895, ICLR 2021)
# ---------------------------------------------------------------------------


class ReferenceSpectralConv2d(nn.Module):
    """Textbook FNO-2D SpectralConv2d (Li et al., arXiv:2010.08895).

    Operates directly in complex PyTorch via ``torch.fft.rfft2`` and
    ``torch.fft.irfft2``, multiplying the positive vertical corner
    ``[:modes1, :modes2]`` by ``weights1`` and the negative vertical corner
    ``[-modes1:, :modes2]`` by ``weights2`` with ``torch.einsum``.
    """

    def __init__(self, channels: int, modes1: int, modes2: int):
        super().__init__()
        self.channels = channels
        self.modes1 = modes1
        self.modes2 = modes2
        self.weights1_re = nn.Parameter(torch.empty(channels, channels, modes1, modes2))
        self.weights1_im = nn.Parameter(torch.empty(channels, channels, modes1, modes2))
        self.weights2_re = nn.Parameter(torch.empty(channels, channels, modes1, modes2))
        self.weights2_im = nn.Parameter(torch.empty(channels, channels, modes1, modes2))

    @staticmethod
    def _compl_mul2d(inp: torch.Tensor, w_re: torch.Tensor, w_im: torch.Tensor) -> torch.Tensor:
        w = torch.complex(w_re, w_im)
        return torch.einsum("bixy,oixy->boxy", inp, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        out_ft = torch.zeros(b, self.channels, h, w // 2 + 1, dtype=x_ft.dtype, device=x.device)
        out_ft[:, :, : self.modes1, : self.modes2] = self._compl_mul2d(
            x_ft[:, :, : self.modes1, : self.modes2], self.weights1_re, self.weights1_im
        )
        out_ft[:, :, -self.modes1 :, : self.modes2] = self._compl_mul2d(
            x_ft[:, :, -self.modes1 :, : self.modes2], self.weights2_re, self.weights2_im
        )
        return torch.fft.irfft2(out_ft, s=(h, w), norm="ortho")


class ReferenceFNO2d(nn.Module):
    """Independent textbook PyTorch FNO-2D matching ``examples/networks/fno_tiny.hndl``."""

    def __init__(self, in_channels: int = 3, width: int = 16, modes1: int = 4, modes2: int = 4, proj_hidden: int = 32):
        super().__init__()
        self.lift = nn.Conv2d(in_channels, width, kernel_size=1)
        self.spectral = nn.ModuleList([ReferenceSpectralConv2d(width, modes1, modes2) for _ in range(2)])
        self.skips = nn.ModuleList([nn.Conv2d(width, width, kernel_size=1) for _ in range(2)])
        self.proj1 = nn.Conv2d(width, proj_hidden, kernel_size=1)
        self.proj2 = nn.Conv2d(proj_hidden, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.lift(x)
        for spec, skip in zip(self.spectral, self.skips):
            h = F.gelu(spec(h) + skip(h))
        return self.proj2(F.gelu(self.proj1(h)))


def _copy_fno_weights(ref: ReferenceFNO2d, hndl_model, *, width: int = 16, modes1: int = 4, modes2: int = 4) -> None:
    k1 = 2 * modes1
    with torch.no_grad():
        ref.lift.weight.copy_(hndl_model["lift"].weight)
        ref.lift.bias.copy_(hndl_model["lift"].bias)
        for idx in range(2):
            # Grouped 1x1 conv1d weight has shape [K1*K2*C_out, C_in, 1] -> [K1, K2, C_out, C_in]
            w_re = hndl_model[f"fno{idx}_w_re"].weight.reshape(k1, modes2, width, width).permute(2, 3, 0, 1)
            w_im = hndl_model[f"fno{idx}_w_im"].weight.reshape(k1, modes2, width, width).permute(2, 3, 0, 1)
            ref.spectral[idx].weights1_re.copy_(w_re[:, :, :modes1, :])
            ref.spectral[idx].weights1_im.copy_(w_im[:, :, :modes1, :])
            ref.spectral[idx].weights2_re.copy_(w_re[:, :, modes1:, :])
            ref.spectral[idx].weights2_im.copy_(w_im[:, :, modes1:, :])
            ref.skips[idx].weight.copy_(hndl_model[f"fno{idx}_skip"].weight)
            ref.skips[idx].bias.copy_(hndl_model[f"fno{idx}_skip"].bias)
        ref.proj1.weight.copy_(hndl_model["proj1"].weight)
        ref.proj1.bias.copy_(hndl_model["proj1"].bias)
        ref.proj2.weight.copy_(hndl_model["proj2"].weight)
        ref.proj2.bias.copy_(hndl_model["proj2"].bias)


@pytest.mark.parametrize("device", DEVICES)
def test_paper_fno2d_forward_backward_export_parity(device):
    tol = _tol(device)
    source, meta, kwargs = load_recipe("fno_tiny")
    plan = resolve(source, **kwargs)
    hndl_model = build(plan, device=device, initialization_seed=42)
    ref_model = ReferenceFNO2d().to(device)
    _copy_fno_weights(ref_model, hndl_model)

    assert sum(p.numel() for p in hndl_model.parameters()) == meta["parameters"]
    assert sum(p.numel() for p in ref_model.parameters()) == meta["parameters"]

    x = torch.randn(2, 3, 16, 16, device=device, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    y_hndl = hndl_model(x)
    y_ref = ref_model(x_ref)
    torch.testing.assert_close(y_hndl, y_ref, **tol)

    g = torch.randn_like(y_hndl)
    y_hndl.backward(g)
    y_ref.backward(g)
    torch.testing.assert_close(x.grad, x_ref.grad, **tol)

    # Check every single parameter gradient
    torch.testing.assert_close(hndl_model["lift"].weight.grad, ref_model.lift.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["lift"].bias.grad, ref_model.lift.bias.grad, **tol)
    for idx in range(2):
        h_re_grad = hndl_model[f"fno{idx}_w_re"].weight.grad.reshape(8, 4, 16, 16).permute(2, 3, 0, 1)
        h_im_grad = hndl_model[f"fno{idx}_w_im"].weight.grad.reshape(8, 4, 16, 16).permute(2, 3, 0, 1)
        r_re_grad = torch.cat((ref_model.spectral[idx].weights1_re.grad, ref_model.spectral[idx].weights2_re.grad), dim=2)
        r_im_grad = torch.cat((ref_model.spectral[idx].weights1_im.grad, ref_model.spectral[idx].weights2_im.grad), dim=2)
        torch.testing.assert_close(h_re_grad, r_re_grad, **tol)
        torch.testing.assert_close(h_im_grad, r_im_grad, **tol)
        torch.testing.assert_close(hndl_model[f"fno{idx}_skip"].weight.grad, ref_model.skips[idx].weight.grad, **tol)
        torch.testing.assert_close(hndl_model[f"fno{idx}_skip"].bias.grad, ref_model.skips[idx].bias.grad, **tol)
    torch.testing.assert_close(hndl_model["proj1"].weight.grad, ref_model.proj1.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["proj1"].bias.grad, ref_model.proj1.bias.grad, **tol)
    torch.testing.assert_close(hndl_model["proj2"].weight.grad, ref_model.proj2.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["proj2"].bias.grad, ref_model.proj2.bias.grad, **tol)

    _assert_prepared_export_and_standalone(plan, hndl_model, x.detach(), device)


def _sample_bandlimited_2d_field(batch: int, channels: int, size: int, device: str) -> torch.Tensor:
    """Sample a fixed smooth periodic 2D PDE field supported strictly on modes |ky|<=3, 0<=kx<=3."""
    ys = torch.arange(size, device=device, dtype=torch.float32) / size
    xs = torch.arange(size, device=device, dtype=torch.float32) / size
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    out = torch.zeros(batch, channels, size, size, device=device, dtype=torch.float32)
    # Deterministic harmonic coefficients across (b, c)
    for b in range(batch):
        for c in range(channels):
            phase = 0.37 * (b + 1) + 0.71 * (c + 1)
            field = (
                0.5 * torch.cos(2 * math.pi * (1 * yy + 2 * xx) + phase)
                - 0.35 * torch.sin(2 * math.pi * (-2 * yy + 1 * xx) - 0.5 * phase)
                + 0.25 * torch.cos(2 * math.pi * (3 * yy + 3 * xx) + 0.2 * phase)
                + 0.2 * torch.cos(2 * math.pi * (-3 * yy + 2 * xx) + 0.9 * phase)
                + 0.15
            )
            out[b, c] = field
    return out


@pytest.mark.parametrize("device", DEVICES)
def test_paper_fno2d_zero_shot_super_resolution_16_to_32(device):
    """Load 16x16 FNO-2D weights directly into a 32x32 plan via both load_state_dict
    and load_matched_state_dict, verifying exact ReferenceFNO2d parity at 32x32 and
    exact mathematical discretization invariance on bandlimited fields.
    """
    tol = _tol(device)
    source_16, _, kwargs_16 = load_recipe("fno_tiny")
    source_32 = source_16.replace("H = 16\nW = 16", "H = 32\nW = 32")
    assert source_32 != source_16

    plan_16 = resolve(source_16, **kwargs_16)
    plan_32 = resolve(source_32, input_shape=("B", 3, 32, 32), output_shape=("B", 1, 32, 32))

    model_16 = build(plan_16, device=device, initialization_seed=7).eval()
    model_32_direct = build(plan_32, device=device, initialization_seed=99).eval()
    model_32_matched = build(plan_32, device=device, initialization_seed=123).eval()

    # 1. Direct load_state_dict (strict=True) transfers 100% of weights across resolutions
    model_32_direct.load_state_dict(model_16.state_dict(), strict=True)

    # 2. IR-aligned load_matched_state_dict matches every parameter cleanly across resolutions
    receipt = load_matched_state_dict(model_32_matched, model_16.state_dict(), source_plan=plan_16)
    assert not receipt.unmatched_target
    assert not receipt.unmatched_source
    assert receipt.matched_param_count == receipt.total_target_param_count

    # 3. Exact parity against textbook ReferenceFNO2d evaluated at 32x32 with the same 16x16 weights
    ref_model = ReferenceFNO2d().to(device).eval()
    _copy_fno_weights(ref_model, model_16)

    u_16 = _sample_bandlimited_2d_field(2, 3, 16, device)
    u_32 = _sample_bandlimited_2d_field(2, 3, 32, device)
    torch.testing.assert_close(u_32[:, :, ::2, ::2], u_16, atol=1e-6, rtol=1e-6)

    with torch.no_grad():
        out_32_direct = model_32_direct(u_32)
        out_32_matched = model_32_matched(u_32)
        out_32_ref = ref_model(u_32)
        out_16 = model_16(u_16)

    torch.testing.assert_close(out_32_direct, out_32_matched, rtol=0, atol=0)
    torch.testing.assert_close(out_32_direct, out_32_ref, **tol)
    # Full nonlinear 2-layer FNO-2D maintains strong zero-shot super-resolution consistency
    rel_l2 = (out_32_direct[:, :, ::2, ::2] - out_16).norm() / out_16.norm()
    assert rel_l2.item() < 0.05, f"unexpected super-resolution drift: rel_l2={rel_l2.item():.4f}"

    # 4. Exact machine-precision discretization invariance on a pure linear spectral FNO block
    lin_src = """
    WIDTH = 8
    K1 = 8
    K2 = 4
    MODES = 32
    FLAT = 256
    H = {size}
    W = {size}
    h = conv(x, WIDTH, kernel_size=1, name="lift")
    re, im = rfft(h, dims=(-2, -1), modes=(K1, K2), norm="ortho", name="rfft")
    re_f = reshape(permute(re, 2, 3, 1), FLAT, 1)
    im_f = reshape(permute(im, 2, 3, 1), FLAT, 1)
    ri = concat(re_f, im_f, axis=2)
    wr = conv1d(ri, FLAT, kernel_size=1, groups=MODES, bias=False, name="w_re")
    wi = conv1d(ri, FLAT, kernel_size=1, groups=MODES, bias=False, name="w_im")
    wr_r, wr_i = split(wr, 1, dim=2)
    wi_r, wi_i = split(wi, 1, dim=2)
    y_re = permute(reshape(sub(wr_r, wi_i), K1, K2, WIDTH), 3, 1, 2)
    y_im = permute(reshape(add(wi_r, wr_i), K1, K2, WIDTH), 3, 1, 2)
    spec = irfft(y_re, y_im, sizes=(H, W), dims=(-2, -1), norm="ortho", name="irfft")
    add(spec, conv(h, WIDTH, kernel_size=1, name="skip"))
    """
    lin_p16 = resolve(lin_src.format(size=16), input_shape=("B", 3, 16, 16), output_shape=("B", 8, 16, 16))
    lin_p32 = resolve(lin_src.format(size=32), input_shape=("B", 3, 32, 32), output_shape=("B", 8, 32, 32))
    lin_m16 = build(lin_p16, device=device, initialization_seed=5).eval()
    lin_m32 = build(lin_p32, device=device, initialization_seed=6).eval()
    load_matched_state_dict(lin_m32, lin_m16.state_dict(), source_plan=lin_p16)
    with torch.no_grad():
        y16 = lin_m16(u_16)
        y32 = lin_m32(u_32)
    # Exact operator invariance on bandlimited inputs: y32[::2, ::2] == y16 to float32 precision!
    torch.testing.assert_close(y32[:, :, ::2, ::2], y16, atol=2e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# 2. DPOT / AFNO (Hao et al., arXiv:2403.03542; Guibas et al., arXiv:2111.13587)
# ---------------------------------------------------------------------------


class ReferenceAFNO2D(nn.Module):
    """Textbook AFNO-2D / DPOT Fourier Attention (Guibas et al. 2022; Hao et al. 2024).

    Uses ``torch.fft.rfft2`` on ``[B, H, W, D]``, reshapes channels into
    ``(num_blocks, block_size)``, applies a shared block-diagonal 2-layer complex
    MLP via ``torch.einsum``, applies exact ``F.softshrink(..., lambd=0.01)``,
    and transforms back via ``torch.fft.irfft2``.
    """

    def __init__(self, dim: int = 32, num_blocks: int = 4, hidden_scale: int = 2, sparsity_threshold: float = 0.01):
        super().__init__()
        self.dim = dim
        self.num_blocks = num_blocks
        self.block_size = dim // num_blocks
        self.hidden_size = self.block_size * hidden_scale
        self.sparsity_threshold = sparsity_threshold

        self.w1_re = nn.Parameter(torch.empty(num_blocks, self.hidden_size, self.block_size))
        self.w1_im = nn.Parameter(torch.empty(num_blocks, self.hidden_size, self.block_size))
        self.b1_re = nn.Parameter(torch.empty(num_blocks, self.hidden_size))
        self.b1_im = nn.Parameter(torch.empty(num_blocks, self.hidden_size))

        self.w2_re = nn.Parameter(torch.empty(num_blocks, self.block_size, self.hidden_size))
        self.w2_im = nn.Parameter(torch.empty(num_blocks, self.block_size, self.hidden_size))
        self.b2_re = nn.Parameter(torch.empty(num_blocks, self.block_size))
        self.b2_im = nn.Parameter(torch.empty(num_blocks, self.block_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, d = x.shape
        x_ft = torch.fft.rfft2(x, dim=(1, 2), norm="ortho")
        x_ft = x_ft.reshape(b, h, w // 2 + 1, self.num_blocks, self.block_size)

        o1_re = F.relu(
            torch.einsum("...bi,boi->...bo", x_ft.real, self.w1_re)
            - torch.einsum("...bi,boi->...bo", x_ft.imag, self.w1_im)
            + self.b1_re
        )
        o1_im = F.relu(
            torch.einsum("...bi,boi->...bo", x_ft.real, self.w1_im)
            + torch.einsum("...bi,boi->...bo", x_ft.imag, self.w1_re)
            + self.b1_im
        )

        o2_re = (
            torch.einsum("...bi,boi->...bo", o1_re, self.w2_re)
            - torch.einsum("...bi,boi->...bo", o1_im, self.w2_im)
            + self.b2_re
        )
        o2_im = (
            torch.einsum("...bi,boi->...bo", o1_re, self.w2_im)
            + torch.einsum("...bi,boi->...bo", o1_im, self.w2_re)
            + self.b2_im
        )

        y_re = F.softshrink(o2_re, lambd=self.sparsity_threshold)
        y_im = F.softshrink(o2_im, lambd=self.sparsity_threshold)
        y_ft = torch.complex(y_re, y_im).reshape(b, h, w // 2 + 1, d)
        return torch.fft.irfft2(y_ft, s=(h, w), dim=(1, 2), norm="ortho")


class ReferenceAFNOBlock(nn.Module):
    def __init__(self, dim: int = 32, num_blocks: int = 4, mlp_hidden: int = 64):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.filter = ReferenceAFNO2D(dim=dim, num_blocks=num_blocks)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, mlp_hidden)
        self.fc2 = nn.Linear(mlp_hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.filter(self.norm1(x))
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class ReferenceDPOTAFNO(nn.Module):
    """Independent textbook PyTorch DPOT / AFNO model matching ``examples/networks/dpot_afno_tiny.hndl``."""

    def __init__(self, in_channels: int = 3, dim: int = 32, num_blocks: int = 4, mlp_hidden: int = 64):
        super().__init__()
        self.patch_embed = nn.Conv2d(in_channels, dim, kernel_size=2, stride=2)
        self.blocks = nn.ModuleList([ReferenceAFNOBlock(dim=dim, num_blocks=num_blocks, mlp_hidden=mlp_hidden) for _ in range(2)])
        self.final_norm = nn.LayerNorm(dim)
        self.head = nn.ConvTranspose2d(dim, 1, kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x).permute(0, 2, 3, 1)
        for blk in self.blocks:
            x = blk(x)
        x = self.final_norm(x).permute(0, 3, 1, 2)
        return self.head(x)


def _copy_dpot_afno_weights(ref: ReferenceDPOTAFNO, hndl_model, *, num_blocks: int = 4, block_size: int = 8, hidden_size: int = 16) -> None:
    with torch.no_grad():
        ref.patch_embed.weight.copy_(hndl_model["patch_embed"].weight)
        ref.patch_embed.bias.copy_(hndl_model["patch_embed"].bias)
        for idx, blk in enumerate(ref.blocks):
            pfx = f"block{idx}"
            blk.norm1.weight.copy_(hndl_model[f"{pfx}_norm1"].weight)
            blk.norm1.bias.copy_(hndl_model[f"{pfx}_norm1"].bias)

            # fc1 grouped conv1d weights [4*16, 8, 1] -> [4, 16, 8]
            blk.filter.w1_re.copy_(hndl_model[f"{pfx}_fc1_w_re"].weight.reshape(num_blocks, hidden_size, block_size))
            blk.filter.b1_re.copy_(hndl_model[f"{pfx}_fc1_w_re"].bias.reshape(num_blocks, hidden_size))
            blk.filter.w1_im.copy_(hndl_model[f"{pfx}_fc1_w_im"].weight.reshape(num_blocks, hidden_size, block_size))
            blk.filter.b1_im.copy_(hndl_model[f"{pfx}_fc1_w_im_b"].bias.reshape(num_blocks, hidden_size))

            # fc2 grouped conv1d weights [4*8, 16, 1] -> [4, 8, 16]
            blk.filter.w2_re.copy_(hndl_model[f"{pfx}_fc2_w_re"].weight.reshape(num_blocks, block_size, hidden_size))
            blk.filter.b2_re.copy_(hndl_model[f"{pfx}_fc2_w_re"].bias.reshape(num_blocks, block_size))
            blk.filter.w2_im.copy_(hndl_model[f"{pfx}_fc2_w_im"].weight.reshape(num_blocks, block_size, hidden_size))
            blk.filter.b2_im.copy_(hndl_model[f"{pfx}_fc2_w_im_b"].bias.reshape(num_blocks, block_size))

            blk.norm2.weight.copy_(hndl_model[f"{pfx}_norm2"].weight)
            blk.norm2.bias.copy_(hndl_model[f"{pfx}_norm2"].bias)
            blk.fc1.weight.copy_(hndl_model[f"{pfx}_mlp"].up.weight)
            blk.fc1.bias.copy_(hndl_model[f"{pfx}_mlp"].up.bias)
            blk.fc2.weight.copy_(hndl_model[f"{pfx}_mlp"].down.weight)
            blk.fc2.bias.copy_(hndl_model[f"{pfx}_mlp"].down.bias)

        ref.final_norm.weight.copy_(hndl_model["final_norm"].weight)
        ref.final_norm.bias.copy_(hndl_model["final_norm"].bias)
        ref.head.weight.copy_(hndl_model["head"].weight)
        ref.head.bias.copy_(hndl_model["head"].bias)


@pytest.mark.parametrize("device", DEVICES)
def test_paper_dpot_afno_forward_backward_export_parity(device):
    tol = _tol(device)
    source, meta, kwargs = load_recipe("dpot_afno_tiny")
    plan = resolve(source, **kwargs)
    hndl_model = build(plan, device=device, initialization_seed=19)
    ref_model = ReferenceDPOTAFNO().to(device)
    _copy_dpot_afno_weights(ref_model, hndl_model)

    # Verify exact parameter counts and complex weight sharing (ties)
    assert sum(p.numel() for p in hndl_model.parameters()) == meta["parameters"]
    assert sum(p.numel() for p in ref_model.parameters()) == meta["parameters"]
    for idx in range(2):
        for fc in ("fc1", "fc2"):
            assert hndl_model[f"block{idx}_{fc}_w_re_nb"].weight is hndl_model[f"block{idx}_{fc}_w_re"].weight
            assert hndl_model[f"block{idx}_{fc}_w_im_b"].weight is hndl_model[f"block{idx}_{fc}_w_im"].weight

    x = torch.randn(2, 3, 16, 16, device=device, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)

    y_hndl = hndl_model(x)
    y_ref = ref_model(x_ref)
    torch.testing.assert_close(y_hndl, y_ref, **tol)

    g = torch.randn_like(y_hndl)
    y_hndl.backward(g)
    y_ref.backward(g)
    torch.testing.assert_close(x.grad, x_ref.grad, **tol)

    # Verify every single parameter gradient matches textbook PyTorch
    torch.testing.assert_close(hndl_model["patch_embed"].weight.grad, ref_model.patch_embed.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["patch_embed"].bias.grad, ref_model.patch_embed.bias.grad, **tol)
    for idx, blk in enumerate(ref_model.blocks):
        pfx = f"block{idx}"
        torch.testing.assert_close(hndl_model[f"{pfx}_norm1"].weight.grad, blk.norm1.weight.grad, **tol)
        torch.testing.assert_close(hndl_model[f"{pfx}_norm1"].bias.grad, blk.norm1.bias.grad, **tol)
        torch.testing.assert_close(
            hndl_model[f"{pfx}_fc1_w_re"].weight.grad.reshape(4, 16, 8), blk.filter.w1_re.grad, **tol
        )
        torch.testing.assert_close(
            hndl_model[f"{pfx}_fc1_w_re"].bias.grad.reshape(4, 16), blk.filter.b1_re.grad, **tol
        )
        torch.testing.assert_close(
            hndl_model[f"{pfx}_fc1_w_im"].weight.grad.reshape(4, 16, 8), blk.filter.w1_im.grad, **tol
        )
        torch.testing.assert_close(
            hndl_model[f"{pfx}_fc1_w_im_b"].bias.grad.reshape(4, 16), blk.filter.b1_im.grad, **tol
        )
        torch.testing.assert_close(
            hndl_model[f"{pfx}_fc2_w_re"].weight.grad.reshape(4, 8, 16), blk.filter.w2_re.grad, **tol
        )
        torch.testing.assert_close(
            hndl_model[f"{pfx}_fc2_w_re"].bias.grad.reshape(4, 8), blk.filter.b2_re.grad, **tol
        )
        torch.testing.assert_close(
            hndl_model[f"{pfx}_fc2_w_im"].weight.grad.reshape(4, 8, 16), blk.filter.w2_im.grad, **tol
        )
        torch.testing.assert_close(
            hndl_model[f"{pfx}_fc2_w_im_b"].bias.grad.reshape(4, 8), blk.filter.b2_im.grad, **tol
        )
        torch.testing.assert_close(hndl_model[f"{pfx}_norm2"].weight.grad, blk.norm2.weight.grad, **tol)
        torch.testing.assert_close(hndl_model[f"{pfx}_norm2"].bias.grad, blk.norm2.bias.grad, **tol)
        torch.testing.assert_close(hndl_model[f"{pfx}_mlp"].up.weight.grad, blk.fc1.weight.grad, **tol)
        torch.testing.assert_close(hndl_model[f"{pfx}_mlp"].up.bias.grad, blk.fc1.bias.grad, **tol)
        torch.testing.assert_close(hndl_model[f"{pfx}_mlp"].down.weight.grad, blk.fc2.weight.grad, **tol)
        torch.testing.assert_close(hndl_model[f"{pfx}_mlp"].down.bias.grad, blk.fc2.bias.grad, **tol)
    torch.testing.assert_close(hndl_model["final_norm"].weight.grad, ref_model.final_norm.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["final_norm"].bias.grad, ref_model.final_norm.bias.grad, **tol)
    torch.testing.assert_close(hndl_model["head"].weight.grad, ref_model.head.weight.grad, **tol)
    torch.testing.assert_close(hndl_model["head"].bias.grad, ref_model.head.bias.grad, **tol)

    _assert_prepared_export_and_standalone(plan, hndl_model, x.detach(), device)


def test_dpot_afno_softshrink_exact_sparsity_invariant():
    """Verify HNDL's clamp+sub soft-shrinkage composition matches F.softshrink identically."""
    plan = resolve(
        "sub(x, clamp(x, -0.01, 0.01))",
        input_shape=("B", 4, 8, 5),
        output_shape=("B", 4, 8, 5),
    )
    model = build(plan, device="cpu")
    v = torch.linspace(-0.05, 0.05, 2 * 4 * 8 * 5).reshape(2, 4, 8, 5).requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)
    out = model(x=v)["output"]
    ref = F.softshrink(v_ref, lambd=0.01)
    torch.testing.assert_close(out, ref, rtol=0, atol=1e-7)
    assert (out[v.abs() <= 0.01] == 0).all()
    g = torch.randn_like(out)
    out.backward(g)
    ref.backward(g)
    torch.testing.assert_close(v.grad, v_ref.grad, rtol=0, atol=1e-7)
