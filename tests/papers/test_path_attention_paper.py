"""Reference-PyTorch paper parity test suite for PaTH Attention & PaTH-FoX:

- PaTH Attention: Position Encoding via Accumulating Householder Transformations
  (Songlin Yang, Yikang Shen, Kaiyue Wen, Shawn Tan, Mayank Mishra, Liliang Ren,
  Rameswar Panda, Yoon Kim; arXiv:2505.16381, NeurIPS 2025)
- Paired with Forgetting Transformer / FoX (Lin et al., arXiv:2503.02130)
  causal log-decay in ``examples/networks/path_fox_tiny.hndl``.

Verifies 100% weight transfer against an independent textbook PyTorch
``ReferencePaTHFoX`` computing explicit Householder matrix products
``P_{i<-j} = H_i H_{i-1} ... H_{j+1}`` with ``H_tau = I - beta_tau w_tau w_tau^T``,
CPU+CUDA forward and input/all-parameter backward parity, strict causality,
exact token-by-token & chunked ``InferenceCache`` streaming parity, non-commutative
state-tracking sensitivity, ``prepare()``, ``prepare_for_export()``, and standalone
``plan.to_python_source()`` export.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from hndl import prepare_for_export, resolve
from hndl.testing import available_devices
from hndl.torch import InferenceCache, build

DEVICES = available_devices()
NETWORKS_DIR = Path(__file__).resolve().parents[2] / "examples" / "networks"


class _RefSwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


def _explicit_path_fox_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    beta: torch.Tensor,
    log_f: torch.Tensor,
) -> torch.Tensor:
    """Textbook PaTH-FoX causal GQA via explicit matrix product ``P_{i<-j} = H_i ... H_{j+1}``.

    Shapes:
      - ``q``: ``[B, H, T, d]``
      - ``k``, ``v``, ``w``: ``[B, H_kv, T, d]``
      - ``beta``: ``[B, H_kv, T]``
      - ``log_f``: ``[B, H, T]``
    """
    b, heads, t, d = q.shape
    kv_heads = k.shape[1]
    rep = heads // kv_heads
    scale = 1.0 / math.sqrt(d)

    qf = q.float()
    kf = k.float()
    wf = w.float()
    bf = beta.float()
    eye = torch.eye(d, device=q.device, dtype=torch.float32)
    h_mats = eye - bf[..., None, None] * (wf[..., :, None] * wf[..., None, :])

    rows = []
    for i in range(t):
        p_mat = eye.expand(b, kv_heads, d, d).clone()
        cols = [None] * t
        for j in range(i, -1, -1):
            if j < i:
                p_mat = p_mat @ h_mats[:, :, j + 1]
            pk = (p_mat @ kf[:, :, j, :, None]).squeeze(-1)
            pk_h = pk.repeat_interleave(rep, dim=1) if rep > 1 else pk
            cols[j] = (qf[:, :, i] * pk_h).sum(dim=-1) * scale
        for j in range(i + 1, t):
            cols[j] = qf.new_zeros((b, heads))
        rows.append(torch.stack(cols, dim=-1))
    scores = torch.stack(rows, dim=-2)

    c = torch.cumsum(log_f.float(), dim=-1)
    scores = scores + (c.unsqueeze(-1) - c.unsqueeze(-2))
    causal = torch.ones((t, t), device=q.device, dtype=torch.bool).triu(1)
    scores = scores.masked_fill(causal, float("-inf"))
    weights = scores.softmax(dim=-1).to(v.dtype)
    vh = v.repeat_interleave(rep, dim=1) if rep > 1 else v
    return (weights @ vh).transpose(1, 2).reshape(b, t, heads * d)


class ReferencePaTHFoXBlock(nn.Module):
    """Exact textbook PaTH-FoX decoder block matching ``path_fox_tiny.hndl``."""

    def __init__(self, dim: int = 64, heads: int = 4, kv_heads: int = 2, ffn_hidden: int = 192):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = dim // heads
        kv_dim = kv_heads * self.head_dim

        self.attn_norm = nn.RMSNorm(dim, eps=1e-6)
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_proj = nn.Linear(dim, kv_dim, bias=False)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.v_proj = nn.Linear(dim, kv_dim, bias=False)
        self.w_proj = nn.Linear(dim, kv_dim, bias=False)
        self.beta_proj = nn.Linear(dim, kv_heads, bias=True)
        self.f_proj = nn.Linear(dim, heads, bias=True)
        self.gate_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)
        self.ffn_norm = nn.RMSNorm(dim, eps=1e-6)
        self.ffn = _RefSwiGLU(dim, ffn_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        h = self.attn_norm(x)
        q = self.q_norm(self.q_proj(h).view(b, t, self.heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(b, t, self.kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        w = F.normalize(
            self.w_proj(h).view(b, t, self.kv_heads, self.head_dim), p=2.0, dim=-1, eps=1e-6
        ).transpose(1, 2)
        beta = (2.0 * torch.sigmoid(self.beta_proj(h))).transpose(1, 2)
        log_f = F.logsigmoid(self.f_proj(h)).transpose(1, 2)

        y = _explicit_path_fox_attention(q, k, v, w, beta, log_f)
        g = torch.sigmoid(self.gate_proj(h))
        x = x + self.o_proj(y * g)
        return x + self.ffn(self.ffn_norm(x))


class ReferencePaTHFoX(nn.Module):
    """Exact 2-layer textbook PyTorch PaTH-FoX LM matching ``examples/networks/path_fox_tiny.hndl``."""

    def __init__(
        self,
        vocab: int = 128,
        dim: int = 64,
        layers: int = 2,
        heads: int = 4,
        kv_heads: int = 2,
        ffn_hidden: int = 192,
    ):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList(
            [ReferencePaTHFoXBlock(dim, heads, kv_heads, ffn_hidden) for _ in range(layers)]
        )
        self.final_norm = nn.RMSNorm(dim, eps=1e-6)
        self.lm_head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(ids)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.final_norm(x))


def _bind_path_fox(ref: ReferencePaTHFoX, hndl_model: nn.Module) -> list[tuple[nn.Parameter, nn.Parameter, str]]:
    pairs: list[tuple[nn.Parameter, nn.Parameter, str]] = []

    def bind(rp: nn.Parameter, hp: nn.Parameter, label: str) -> None:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((rp, hp, label))

    bind(ref.tok_emb.weight, hndl_model["tok_emb"].weight, "tok_emb")
    for idx, blk in enumerate(ref.blocks):
        pfx = f"block_{idx}"
        bind(blk.attn_norm.weight, hndl_model[f"{pfx}_attn_norm"].weight, f"l{idx}.attn_norm")
        bind(blk.q_norm.weight, hndl_model[f"{pfx}_q_norm_head_norm"].weight, f"l{idx}.q_norm")
        bind(blk.k_norm.weight, hndl_model[f"{pfx}_k_norm_head_norm"].weight, f"l{idx}.k_norm")
        for proj in ("q_proj", "k_proj", "v_proj", "w_proj", "gate_proj", "o_proj"):
            bind(getattr(blk, proj).weight, hndl_model[f"{pfx}_{proj}"].weight, f"l{idx}.{proj}.w")
        for proj in ("beta_proj", "f_proj"):
            bind(getattr(blk, proj).weight, hndl_model[f"{pfx}_{proj}"].weight, f"l{idx}.{proj}.w")
            bind(getattr(blk, proj).bias, hndl_model[f"{pfx}_{proj}"].bias, f"l{idx}.{proj}.b")
        bind(blk.ffn_norm.weight, hndl_model[f"{pfx}_ffn_norm"].weight, f"l{idx}.ffn_norm")
        for fn in ("gate", "up", "down"):
            bind(getattr(blk.ffn, fn).weight, getattr(hndl_model[f"{pfx}_ffn"], fn).weight, f"l{idx}.ffn.{fn}")
    bind(ref.final_norm.weight, hndl_model["final_norm"].weight, "final_norm")
    bind(ref.lm_head.weight, hndl_model["lm_head"].weight, "lm_head")
    return pairs


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seq_len", [16, 40])
def test_path_fox_tiny_forward_backward_streaming_export_and_standalone_parity(device, seq_len):
    """Verify ``path_fox_tiny.hndl`` against explicit Householder-product ``ReferencePaTHFoX``
    at both single-chunk (T=16) and multi-chunk (T=40 > WY chunk 32) lengths."""
    source = (NETWORKS_DIR / "path_fox_tiny.hndl").read_text(encoding="utf-8")
    plan = resolve(source, input_shape=("B", seq_len), output_shape=("B", seq_len, 128), input_dtype="int64")
    hndl_model = build(plan, device=device, initialization_seed=42)
    ref = ReferencePaTHFoX().to(device)

    pairs = _bind_path_fox(ref, hndl_model)
    assert len(pairs) == len(list(ref.parameters())) == len(list(hndl_model.parameters()))

    gen = torch.Generator().manual_seed(420 + seq_len)
    ids = torch.randint(0, 128, (2, seq_len), generator=gen, dtype=torch.int64).to(device)

    # 1. Exact forward parity against explicit Householder matrix product oracle.
    y_hndl = hndl_model(ids)
    y_ref = ref(ids)
    torch.testing.assert_close(y_hndl, y_ref, atol=1e-4, rtol=1e-4)

    # 2. Exact backward gradient parity on every parameter (including tied QK-RMSNorm, w_proj, beta_proj, f_proj).
    grad_out = torch.randn(y_hndl.shape, generator=gen, dtype=y_hndl.dtype).to(device) / math.sqrt(y_hndl.numel())
    y_hndl.backward(grad_out)
    y_ref.backward(grad_out)
    for rp, hp, label in pairs:
        assert hp.grad is not None and rp.grad is not None
        torch.testing.assert_close(hp.grad, rp.grad, atol=2e-4, rtol=2e-4, msg=f"grad mismatch in {label}")

    # 3. Also verify input-activation gradient parity right after tok_emb.
    hndl_model.eval()
    ref.eval()
    x_emb = hndl_model["tok_emb"](ids).detach()
    x_h = x_emb.clone().requires_grad_()
    x_r = x_emb.clone().requires_grad_()
    # Run the first PaTH-FoX block in isolation via ReferencePaTHFoXBlock vs standalone HNDL block.
    blk_src = "\n".join(line for line in source.splitlines() if not line.startswith(("x = embedding", "for _", "    x = path_fox_block", "rms_norm(x", "linear(bias=")))
    blk_src += "\npath_fox_block(x, name='block')\n"
    blk_plan = resolve(blk_src, input_shape=("B", seq_len, 64), output_shape=("B", seq_len, 64))
    blk_hndl = build(blk_plan, device=device, initialization_seed=99).eval()
    blk_ref = ReferencePaTHFoXBlock().to(device).eval()
    with torch.no_grad():
        blk_ref.attn_norm.weight.copy_(blk_hndl["block_attn_norm"].weight)
        blk_ref.q_norm.weight.copy_(blk_hndl["block_q_norm_head_norm"].weight)
        blk_ref.k_norm.weight.copy_(blk_hndl["block_k_norm_head_norm"].weight)
        for proj in ("q_proj", "k_proj", "v_proj", "w_proj", "gate_proj", "o_proj"):
            getattr(blk_ref, proj).weight.copy_(blk_hndl[f"block_{proj}"].weight)
        for proj in ("beta_proj", "f_proj"):
            getattr(blk_ref, proj).weight.copy_(blk_hndl[f"block_{proj}"].weight)
            getattr(blk_ref, proj).bias.copy_(blk_hndl[f"block_{proj}"].bias)
        blk_ref.ffn_norm.weight.copy_(blk_hndl["block_ffn_norm"].weight)
        for fn in ("gate", "up", "down"):
            getattr(blk_ref.ffn, fn).weight.copy_(getattr(blk_hndl["block_ffn"], fn).weight)
    yb_h = blk_hndl(x_h)
    yb_r = blk_ref(x_r)
    torch.testing.assert_close(yb_h, yb_r, atol=1e-4, rtol=1e-4)
    gb = torch.randn(yb_h.shape, generator=gen, dtype=yb_h.dtype).to(device) / math.sqrt(yb_h.numel())
    yb_h.backward(gb)
    yb_r.backward(gb)
    torch.testing.assert_close(x_h.grad, x_r.grad, atol=2e-4, rtol=2e-4)

    with torch.no_grad():
        y_base = hndl_model(ids)

        # 4. Strict causality: mutating future tokens never alters earlier logits.
        cut = seq_len // 2
        ids_pert = ids.clone()
        ids_pert[:, cut:] = (ids_pert[:, cut:] + 19) % 128
        y_pert = hndl_model(ids_pert)
        torch.testing.assert_close(y_pert[:, :cut], y_base[:, :cut], atol=1e-5, rtol=1e-5)

        # 5. Exact InferenceCache streaming parity (token-by-token AND multi-chunk, eager + prepared)
        #    and exact zero-overhead KV cache byte match with static profiler.
        cap = seq_len + 8
        prof = plan.profile(batch_size=2, cache_capacity=cap)
        assert prof.total_parameters == sum(p.numel() for p in hndl_model.parameters()) == 128140
        fast = hndl_model.prepare()
        torch.testing.assert_close(fast(ids), y_base, atol=1e-5, rtol=1e-5)

        chunk_splits = (5, 1, 6, 4) if seq_len == 16 else (9, 1, 14, 1, 15)
        for runner in (hndl_model, fast):
            for splits in ((1,) * seq_len, chunk_splits):
                cache = InferenceCache(max_seq_len=cap)
                streamed = torch.cat([runner(chunk, cache=cache) for chunk in ids.split(splits, dim=1)], dim=1)
                torch.testing.assert_close(streamed, y_base, atol=2e-5, rtol=1e-4)
                assert cache.allocated_bytes == prof.kv_cache_bytes

        # 6. Static export preparation & zero-HNDL standalone Python export parity.
        exported = prepare_for_export(hndl_model)
        torch.testing.assert_close(exported(ids), y_base, atol=1e-5, rtol=1e-5)

        ns = {}
        exec(plan.to_python_source(), ns)
        standalone = ns["Model"]().to(device).eval()
        standalone.load_state_dict(hndl_model.state_dict())
        torch.testing.assert_close(standalone(ids), y_base, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_path_fox_non_commutative_state_tracking_invariant(device):
    """Verify the defining PaTH Attention property on the full PaTH-FoX model:
    swapping two distinct intermediate tokens strictly changes downstream logits
    via non-commutative Householder path accumulation (and leaves earlier tokens unchanged)."""
    source = (NETWORKS_DIR / "path_fox_tiny.hndl").read_text(encoding="utf-8")
    plan = resolve(source, input_shape=("B", 10), output_shape=("B", 10, 128), input_dtype="int64")
    model = build(plan, device=device, initialization_seed=17).eval()

    ids = torch.tensor([[3, 17, 42, 91, 5, 11, 23, 31, 7, 13]], device=device, dtype=torch.int64)
    ids_swapped = ids.clone()
    ids_swapped[:, 2], ids_swapped[:, 3] = ids[:, 3].clone(), ids[:, 2].clone()

    with torch.no_grad():
        y_orig = model(ids)
        y_swap = model(ids_swapped)

    # Prefix before the swap (positions 0, 1) is strictly identical.
    torch.testing.assert_close(y_orig[:, :2], y_swap[:, :2], atol=0.0, rtol=0.0)
    # Downstream tokens (even well after the swap, where both swapped tokens are in the prefix)
    # diverge cleanly because H_3 H_2 != H_2 H_3!
    assert (y_orig[:, 4:] - y_swap[:, 4:]).abs().max().item() > 1e-2

    # Airtight isolated state-tracking proof on PaTH-FoX SDPA directly:
    # Keep q, k, v, and FoX log_decay completely fixed (with intermediate keys/values zeroed out
    # and equal decay at positions 2 and 3), swapping ONLY (w_2, beta_2) <-> (w_3, beta_3).
    # Any commutative relative encoding or FoX-only decay is invariant; PaTH strictly distinguishes
    # H_3 H_2 from H_2 H_3 at query position 4 attending back to key 0!
    from hndl.operators.sdpa import SDPA

    torch.manual_seed(19)
    sdpa = SDPA(heads=4, kv_heads=2, head_dim=8, v_head_dim=8, causal=True).to(device).eval()
    q = torch.randn(1, 5, 32, device=device)
    k = torch.zeros(1, 5, 16, device=device)
    v = torch.zeros(1, 5, 16, device=device)
    k[:, 0] = torch.randn(1, 16, device=device)
    k[:, 4] = torch.randn(1, 16, device=device)
    v[:, 0] = torch.randn(1, 16, device=device)
    v[:, 4] = torch.randn(1, 16, device=device)
    log_f = torch.full((1, 5, 4), -0.2, device=device)
    w = F.normalize(torch.randn(1, 5, 2, 8, device=device), dim=-1).reshape(1, 5, 16)
    beta = torch.full((1, 5, 2), 1.8, device=device)
    w_swap = w.clone()
    w_swap[:, 2], w_swap[:, 3] = w[:, 3].clone(), w[:, 2].clone()
    beta_swap = beta.clone()
    beta_swap[:, 2], beta_swap[:, 3] = beta[:, 3].clone(), beta[:, 2].clone()

    with torch.no_grad():
        o_fox_only = sdpa(q, k, v, log_decay=log_f)
        o_path_a = sdpa(q, k, v, log_decay=log_f, path_w=w, path_beta=beta)
        o_path_b = sdpa(q, k, v, log_decay=log_f, path_w=w_swap, path_beta=beta_swap)
        # FoX-only with identical decay cannot distinguish the swap; PaTH strictly does!
        assert (o_path_a[:, 4] - o_path_b[:, 4]).abs().max().item() > 1e-3
        assert (o_path_a[:, 4] - o_fox_only[:, 4]).abs().max().item() > 1e-3
