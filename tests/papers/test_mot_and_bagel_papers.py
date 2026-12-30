"""Exact forward, backward, InferenceCache, PreparedNetwork, prepare_for_export,
and standalone-codegen parity tests against standalone reference PyTorch implementations for:

- Mixture-of-Transformers / MoT (Liang et al., arXiv:2411.04996, Meta/Stanford)
- BAGEL Unified Multimodal Understanding & Generation MoT (Deng et al., arXiv:2505.14683, ByteDance Seed)
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hndl import prepare_for_export, resolve
from hndl.torch import InferenceCache, build
from tests._network_examples import load as load_recipe

DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def _tol(device: str) -> dict[str, float]:
    return {"atol": 1e-4, "rtol": 1e-4} if device == "cuda:0" else {"atol": 1e-5, "rtol": 1e-5}


def _compile_standalone(plan, reference_model, device):
    ns: dict = {}
    exec(plan.to_python_source(), ns)
    gen = ns["Model"]().to(device=device).eval()
    gen.load_state_dict(reference_model.state_dict(), strict=True)
    return gen


def _ref_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), weight, eps)


def _ref_gqa_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    heads: int,
    kv_heads: int,
    *,
    causal: bool = False,
    attn_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    b, t, d_q = q.shape
    head_dim = d_q // heads
    qh = q.view(b, t, heads, head_dim).transpose(1, 2)
    kh = k.view(b, t, kv_heads, head_dim).transpose(1, 2)
    vh = v.view(b, t, kv_heads, head_dim).transpose(1, 2)
    if kv_heads != heads:
        rep = heads // kv_heads
        kh = kh.repeat_interleave(rep, dim=1)
        vh = vh.repeat_interleave(rep, dim=1)
    scores = (qh @ kh.transpose(-2, -1)) / math.sqrt(head_dim)
    if attn_bias is not None:
        bias = attn_bias.unsqueeze(1) if attn_bias.ndim == 3 else attn_bias
        scores = scores + bias.to(scores.dtype)
    if causal:
        mask = torch.ones((t, t), device=q.device, dtype=torch.bool).triu(1)
        scores = scores.masked_fill(mask, float("-inf"))
    return (scores.softmax(dim=-1) @ vh).transpose(1, 2).reshape(b, t, d_q)


# ---------------------------------------------------------------------------
# 1. Meta/Stanford Mixture-of-Transformers (MoT, arXiv:2411.04996)
#    3 heterogeneous modalities: text=0 (SwiGLU 192), image=1 (SwiGLU 160),
#    speech=2 (GELU MLP 128), with shared global causal GQA self-attention.
# ---------------------------------------------------------------------------


class _RefSwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class _RefMLP(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(d, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class ReferenceMoTBlock(nn.Module):
    """Exact MoT Transformer block (arXiv:2411.04996) with 3 heterogeneous modalities."""

    def __init__(self, d: int, heads: int, kv_heads: int, ffn_widths: tuple[int, int, int]):
        super().__init__()
        self.d = d
        self.heads = heads
        self.kv_heads = kv_heads
        self.kv_dim = kv_heads * (d // heads)

        self.attn_norms = nn.ModuleList([nn.RMSNorm(d, eps=1e-6) for _ in range(3)])
        self.q_projs = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(3)])
        self.k_projs = nn.ModuleList([nn.Linear(d, self.kv_dim, bias=False) for _ in range(3)])
        self.v_projs = nn.ModuleList([nn.Linear(d, self.kv_dim, bias=False) for _ in range(3)])
        self.o_projs = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(3)])

        self.ffn_norms = nn.ModuleList([nn.RMSNorm(d, eps=1e-6) for _ in range(3)])
        self.ffns = nn.ModuleList([
            _RefSwiGLU(d, ffn_widths[0]),
            _RefSwiGLU(d, ffn_widths[1]),
            _RefMLP(d, ffn_widths[2]),
        ])

    def forward(self, x: torch.Tensor, modality_ids: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        n = b * t
        flat_x = x.reshape(n, d)
        flat_ids = modality_ids.reshape(n)

        q = x.new_zeros(n, d)
        k = x.new_zeros(n, self.kv_dim)
        v = x.new_zeros(n, self.kv_dim)
        for m in range(3):
            idx = torch.nonzero(flat_ids == m, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            h_m = self.attn_norms[m](flat_x[idx])
            q = q.index_copy(0, idx, self.q_projs[m](h_m))
            k = k.index_copy(0, idx, self.k_projs[m](h_m))
            v = v.index_copy(0, idx, self.v_projs[m](h_m))

        attn = _ref_gqa_sdpa(
            q.reshape(b, t, d),
            k.reshape(b, t, self.kv_dim),
            v.reshape(b, t, self.kv_dim),
            self.heads,
            self.kv_heads,
            causal=True,
        ).reshape(n, d)

        o = x.new_zeros(n, d)
        for m in range(3):
            idx = torch.nonzero(flat_ids == m, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            o = o.index_copy(0, idx, self.o_projs[m](attn[idx]))
        flat_h = flat_x + o

        ffn_out = x.new_zeros(n, d)
        for m in range(3):
            idx = torch.nonzero(flat_ids == m, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            ffn_out = ffn_out.index_copy(0, idx, self.ffns[m](self.ffn_norms[m](flat_h[idx])))
        return (flat_h + ffn_out).reshape(b, t, d)


class ReferenceMoTModel(nn.Module):
    def __init__(self, layers: int = 2, d: int = 64, heads: int = 4, kv_heads: int = 2, ffn_widths=(192, 160, 128)):
        super().__init__()
        self.blocks = nn.ModuleList([ReferenceMoTBlock(d, heads, kv_heads, ffn_widths) for _ in range(layers)])
        self.final_norms = nn.ModuleList([nn.RMSNorm(d, eps=1e-6) for _ in range(3)])

    def forward(self, x: torch.Tensor, modality_ids: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = blk(h, modality_ids)
        b, t, d = h.shape
        n = b * t
        flat_h = h.reshape(n, d)
        flat_ids = modality_ids.reshape(n)
        out = h.new_zeros(n, d)
        for m in range(3):
            idx = torch.nonzero(flat_ids == m, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            out = out.index_copy(0, idx, self.final_norms[m](flat_h[idx]))
        return out.reshape(b, t, d)


def _copy_mot_weights(hndl_model, ref_model: ReferenceMoTModel) -> list[tuple[torch.nn.Parameter, torch.nn.Parameter]]:
    pairs: list[tuple[torch.nn.Parameter, torch.nn.Parameter]] = []

    def _pair(hp, rp):
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((hp, rp))

    for li, blk in enumerate(ref_model.blocks):
        qkv = hndl_model[f"block_{li}_qkv"]
        o_proj = hndl_model[f"block_{li}_o_proj"]
        ffn = hndl_model[f"block_{li}_ffn"]
        for m in range(3):
            br_qkv = qkv.branches[m]
            _pair(br_qkv["norm"].weight, blk.attn_norms[m].weight)
            _pair(br_qkv["q"].weight, blk.q_projs[m].weight)
            _pair(br_qkv["k"].weight, blk.k_projs[m].weight)
            _pair(br_qkv["v"].weight, blk.v_projs[m].weight)
            _pair(o_proj.branches[m]["o"].weight, blk.o_projs[m].weight)
            br_ffn = ffn.branches[m]
            _pair(br_ffn["norm"].weight, blk.ffn_norms[m].weight)
            if m in (0, 1):
                _pair(br_ffn["ffn"].gate.weight, blk.ffns[m].gate.weight)
                _pair(br_ffn["ffn"].up.weight, blk.ffns[m].up.weight)
                _pair(br_ffn["ffn"].down.weight, blk.ffns[m].down.weight)
            else:
                _pair(br_ffn["ffn"].up.weight, blk.ffns[m].fc1.weight)
                _pair(br_ffn["ffn"].down.weight, blk.ffns[m].fc2.weight)
    fnorm = hndl_model["final_norm"]
    for m in range(3):
        _pair(fnorm.branches[m]["norm"].weight, ref_model.final_norms[m].weight)
    return pairs


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("absent_speech", [False, True])
def test_paper_mot_recipe_exact_forward_backward_streaming_export_and_codegen(device, absent_speech):
    source, meta, kwargs = load_recipe("mot_tiny")
    plan = resolve(source, **kwargs)
    tol = _tol(device)

    hndl_model = build(plan, device=device, initialization_seed=401)
    ref_model = ReferenceMoTModel(layers=2, d=64, heads=4, kv_heads=2, ffn_widths=(192, 160, 128)).to(device)
    param_pairs = _copy_mot_weights(hndl_model, ref_model)
    assert sum(p.numel() for p in hndl_model.parameters()) == meta["parameters"]
    assert sum(p.numel() for p in ref_model.parameters()) == meta["parameters"]

    torch.manual_seed(402)
    b, t, d = 2, 32, 64
    x_base = torch.randn(b, t, d, device=device)
    if absent_speech:
        # Zero speech tokens (modality 2 absent) -> tests sparse skipping!
        ids = torch.tensor(
            [[0, 0, 1, 1] * 8, [1, 0, 1, 0] * 8],
            device=device,
            dtype=torch.int64,
        )
    else:
        ids = (torch.arange(b * t, device=device, dtype=torch.int64) % 3).reshape(b, t)
    w = torch.randn(b, t, d, device=device)

    speech_calls = [0]
    hook = hndl_model["block_0_ffn"].branches[2]["ffn"].register_forward_hook(
        lambda *_: speech_calls.__setitem__(0, speech_calls[0] + 1)
    )
    try:
        xh = x_base.clone().requires_grad_()
        xr = x_base.clone().requires_grad_()
        yh = hndl_model(x=xh, modality_ids=ids)["output"]
        yr = ref_model(xr, ids)
        torch.testing.assert_close(yh, yr, **tol)

        (yh * w).sum().backward()
        (yr * w).sum().backward()
    finally:
        hook.remove()

    assert speech_calls[0] == (0 if absent_speech else 1)
    torch.testing.assert_close(xh.grad, xr.grad, **tol)
    for hp, rp in param_pairs:
        if rp.grad is None:
            assert hp.grad is None
        else:
            assert hp.grad is not None
            torch.testing.assert_close(hp.grad, rp.grad, **tol)

    # Eval-mode parity: InferenceCache streaming, prepare(), prepare_for_export(), standalone codegen
    hndl_model.eval()
    prepared = hndl_model.prepare()
    exported = prepare_for_export(hndl_model, {"x": x_base, "modality_ids": ids})
    standalone = _compile_standalone(plan, hndl_model, device)

    with torch.no_grad():
        full = hndl_model(x=x_base, modality_ids=ids)["output"]
        torch.testing.assert_close(prepared(x=x_base, modality_ids=ids)["output"], full, **tol)
        torch.testing.assert_close(exported(x_base, ids), full, **tol)
        torch.testing.assert_close(standalone(x_base, ids), full, **tol)

        ep = torch.export.export(exported, (x_base, ids), strict=False)
        torch.testing.assert_close(ep.module()(x_base, ids), full, **tol)

        # Prefill + incremental decode streaming parity across interleaved modalities!
        for runner in (hndl_model, prepared):
            cache = InferenceCache(max_seq_len=t + 4)
            prefill = 16
            chunks = [
                (x_base[:, :prefill], ids[:, :prefill]),
                *((x_base[:, i : i + 1], ids[:, i : i + 1]) for i in range(prefill, t)),
            ]
            streamed = torch.cat(
                [runner(cx, ci, cache=cache) for cx, ci in chunks],
                dim=1,
            )
            torch.testing.assert_close(streamed, full, atol=2e-4, rtol=2e-4)


# ---------------------------------------------------------------------------
# 2. ByteDance BAGEL (arXiv:2505.14683)
#    Dual-expert MoT (understanding=0, generation=1) with per-expert QK-RMSNorm,
#    heterogeneous FFN widths, and hybrid causal-text / bidirectional-image
#    generalized causal attention mask (`attn_bias` passed to `sdpa`).
# ---------------------------------------------------------------------------


def _build_bagel_hybrid_mask(modality_ids: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Build BAGEL generalized causal attention bias [B, T, T]:
    - Understanding/text tokens (modality 0): standard causal attention (j <= i).
    - Contiguous generation/image spans (modality 1): full bidirectional attention
      within the span, plus causal access to all earlier tokens (j <= i).
    """
    b, t = modality_ids.shape
    device = modality_ids.device
    bias = torch.full((b, t, t), -1e9, device=device, dtype=dtype)
    for bi in range(b):
        ids_b = modality_ids[bi].tolist()
        # Causal lower triangle is always allowed
        for i in range(t):
            bias[bi, i, : i + 1] = 0.0
        # Contiguous generation spans (modality == 1) attend bidirectionally within the span
        i = 0
        while i < t:
            if ids_b[i] == 1:
                j = i
                while j < t and ids_b[j] == 1:
                    j += 1
                bias[bi, i:j, i:j] = 0.0
                i = j
            else:
                i += 1
    return bias


class ReferenceBAGELBlock(nn.Module):
    """Exact BAGEL dual-expert MoT block (arXiv:2505.14683) with per-expert QK-RMSNorm
    and hybrid causal-text / bidirectional-image generalized attention."""

    def __init__(self, d: int, heads: int, kv_heads: int, ffn_widths: tuple[int, int]):
        super().__init__()
        self.d = d
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = d // heads
        self.kv_dim = kv_heads * self.head_dim

        self.attn_norms = nn.ModuleList([nn.RMSNorm(d, eps=1e-6) for _ in range(2)])
        self.q_projs = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(2)])
        self.k_projs = nn.ModuleList([nn.Linear(d, self.kv_dim, bias=False) for _ in range(2)])
        self.v_projs = nn.ModuleList([nn.Linear(d, self.kv_dim, bias=False) for _ in range(2)])
        self.q_norms = nn.ModuleList([nn.RMSNorm(d, eps=1e-6) for _ in range(2)])
        self.k_norms = nn.ModuleList([nn.RMSNorm(self.kv_dim, eps=1e-6) for _ in range(2)])
        self.o_projs = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(2)])

        self.ffn_norms = nn.ModuleList([nn.RMSNorm(d, eps=1e-6) for _ in range(2)])
        self.ffns = nn.ModuleList([
            _RefSwiGLU(d, ffn_widths[0]),
            _RefSwiGLU(d, ffn_widths[1]),
        ])

    def forward(self, x: torch.Tensor, modality_ids: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        n = b * t
        flat_x = x.reshape(n, d)
        flat_ids = modality_ids.reshape(n)

        q = x.new_zeros(n, d)
        k = x.new_zeros(n, self.kv_dim)
        v = x.new_zeros(n, self.kv_dim)
        for m in range(2):
            idx = torch.nonzero(flat_ids == m, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            h_m = self.attn_norms[m](flat_x[idx])
            q = q.index_copy(0, idx, self.q_norms[m](self.q_projs[m](h_m)))
            k = k.index_copy(0, idx, self.k_norms[m](self.k_projs[m](h_m)))
            v = v.index_copy(0, idx, self.v_projs[m](h_m))

        attn = _ref_gqa_sdpa(
            q.reshape(b, t, d),
            k.reshape(b, t, self.kv_dim),
            v.reshape(b, t, self.kv_dim),
            self.heads,
            self.kv_heads,
            causal=False,
            attn_bias=attn_bias,
        ).reshape(n, d)

        o = x.new_zeros(n, d)
        for m in range(2):
            idx = torch.nonzero(flat_ids == m, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            o = o.index_copy(0, idx, self.o_projs[m](attn[idx]))
        flat_h = flat_x + o

        ffn_out = x.new_zeros(n, d)
        for m in range(2):
            idx = torch.nonzero(flat_ids == m, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            ffn_out = ffn_out.index_copy(0, idx, self.ffns[m](self.ffn_norms[m](flat_h[idx])))
        return (flat_h + ffn_out).reshape(b, t, d)


class ReferenceBAGELModel(nn.Module):
    def __init__(self, layers: int = 2, d: int = 48, heads: int = 4, kv_heads: int = 2, ffn_widths=(128, 96)):
        super().__init__()
        self.blocks = nn.ModuleList([ReferenceBAGELBlock(d, heads, kv_heads, ffn_widths) for _ in range(layers)])

    def forward(self, x: torch.Tensor, modality_ids: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = blk(h, modality_ids, attn_bias)
        return h


BAGEL_HNDL = """
D = 48
HEADS = 4
KV_HEADS = 2
KV_DIM = 24

def expert_qkv(h):
    h = rms_norm(h, name="norm")
    q = rms_norm(linear(h, D, bias=False, name="q"), name="q_norm")
    k = rms_norm(linear(h, KV_DIM, bias=False, name="k"), name="k_norm")
    v = linear(h, KV_DIM, bias=False, name="v")
    return q, k, v

def expert_o(h):
    return linear(h, D, bias=False, name="o")

def und_ffn(h):
    return swiglu(rms_norm(h, name="norm"), 128, bias=False, name="ffn")

def gen_ffn(h):
    return swiglu(rms_norm(h, name="norm"), 96, bias=False, name="ffn")

def bagel_block(h, modality_ids, attn_bias):
    q, k, v = route((expert_qkv, expert_qkv), h, modality_ids, name="qkv")
    y = sdpa(q, k, v, HEADS, kv_heads=KV_HEADS, attn_bias=attn_bias, causal=False, name="attn")
    h = add(h, route((expert_o, expert_o), y, modality_ids, name="o_proj"))
    return add(h, route((und_ffn, gen_ffn), h, modality_ids, name="ffn"))

h = x
for _ in range(2):
    h = bagel_block(h, modality_ids, attn_bias, name="blk")
out = h
"""


@pytest.mark.parametrize("device", DEVICES)
def test_paper_bagel_hybrid_attention_dual_expert_parity(device):
    b, t, d = 2, 12, 48
    tol = _tol(device)
    plan = resolve(
        BAGEL_HNDL,
        input_shape={"x": ("B", t, d), "modality_ids": ("B", t), "attn_bias": ("B", t, t)},
        input_dtype={"modality_ids": "int64"},
        output_shape=("B", t, d),
    )
    hndl_model = build(plan, device=device, initialization_seed=501)
    ref_model = ReferenceBAGELModel(layers=2, d=d, heads=4, kv_heads=2, ffn_widths=(128, 96)).to(device)

    param_pairs: list[tuple[torch.nn.Parameter, torch.nn.Parameter]] = []

    def _pair(hp, rp):
        with torch.no_grad():
            rp.copy_(hp)
        param_pairs.append((hp, rp))

    for li, blk in enumerate(ref_model.blocks):
        qkv = hndl_model[f"blk_{li}_qkv"]
        o_proj = hndl_model[f"blk_{li}_o_proj"]
        ffn = hndl_model[f"blk_{li}_ffn"]
        for m in range(2):
            _pair(qkv.branches[m]["norm"].weight, blk.attn_norms[m].weight)
            _pair(qkv.branches[m]["q"].weight, blk.q_projs[m].weight)
            _pair(qkv.branches[m]["k"].weight, blk.k_projs[m].weight)
            _pair(qkv.branches[m]["v"].weight, blk.v_projs[m].weight)
            _pair(qkv.branches[m]["q_norm"].weight, blk.q_norms[m].weight)
            _pair(qkv.branches[m]["k_norm"].weight, blk.k_norms[m].weight)
            _pair(o_proj.branches[m]["o"].weight, blk.o_projs[m].weight)
            _pair(ffn.branches[m]["norm"].weight, blk.ffn_norms[m].weight)
            _pair(ffn.branches[m]["ffn"].gate.weight, blk.ffns[m].gate.weight)
            _pair(ffn.branches[m]["ffn"].up.weight, blk.ffns[m].up.weight)
            _pair(ffn.branches[m]["ffn"].down.weight, blk.ffns[m].down.weight)

    assert sum(p.numel() for p in hndl_model.parameters()) == sum(p.numel() for p in ref_model.parameters())

    torch.manual_seed(502)
    x_base = torch.randn(b, t, d, device=device)
    # Sample 0: [text(4), image_span(4), text(4)]
    # Sample 1: [text(2), image_span(6), text(4)]
    ids = torch.tensor(
        [
            [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0],
            [0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        ],
        device=device,
        dtype=torch.int64,
    )
    attn_bias = _build_bagel_hybrid_mask(ids, x_base.dtype)
    w = torch.randn(b, t, d, device=device)

    xh = x_base.clone().requires_grad_()
    xr = x_base.clone().requires_grad_()
    yh = hndl_model(x=xh, modality_ids=ids, attn_bias=attn_bias)["output"]
    yr = ref_model(xr, ids, attn_bias)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).sum().backward()
    (yr * w).sum().backward()
    torch.testing.assert_close(xh.grad, xr.grad, **tol)
    for hp, rp in param_pairs:
        assert hp.grad is not None and rp.grad is not None
        torch.testing.assert_close(hp.grad, rp.grad, **tol)

    # Confirm hybrid bidirectional attention truly couples future tokens within the image span
    # (changing image token 7 changes image token 4's output, whereas changing text token 11 does NOT!).
    hndl_model.eval()
    with torch.no_grad():
        x_pert_img = x_base.clone()
        x_pert_img[0, 7] += 10.0
        y_pert_img = hndl_model(x=x_pert_img, modality_ids=ids, attn_bias=attn_bias)["output"]
        assert (y_pert_img[0, 4] - yh.detach()[0, 4]).abs().max() > 1e-3

        x_pert_txt = x_base.clone()
        x_pert_txt[0, 11] += 10.0
        y_pert_txt = hndl_model(x=x_pert_txt, modality_ids=ids, attn_bias=attn_bias)["output"]
        torch.testing.assert_close(y_pert_txt[0, 4], yh.detach()[0, 4], **tol)

    # Eval parity: prepare(), prepare_for_export(), torch.export, and standalone codegen
    prepared = hndl_model.prepare()
    exported = prepare_for_export(hndl_model, {"x": x_base, "modality_ids": ids, "attn_bias": attn_bias})
    standalone = _compile_standalone(plan, hndl_model, device)
    with torch.no_grad():
        full = hndl_model(x=x_base, modality_ids=ids, attn_bias=attn_bias)["output"]
        torch.testing.assert_close(prepared(x=x_base, modality_ids=ids, attn_bias=attn_bias)["output"], full, **tol)
        torch.testing.assert_close(exported(x_base, ids, attn_bias), full, **tol)
        torch.testing.assert_close(standalone(x_base, ids, attn_bias), full, **tol)
        ep = torch.export.export(exported, (x_base, ids, attn_bias), strict=False)
        torch.testing.assert_close(ep.module()(x_base, ids, attn_bias), full, **tol)
