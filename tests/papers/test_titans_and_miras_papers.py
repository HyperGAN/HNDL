"""Exact forward, outer-backward (BPTT), InferenceCache streaming, PreparedNetwork,
prepare_for_export, and standalone-codegen parity tests against standalone reference
PyTorch implementations for:

- Google Titans-MAG: Learning to Memorize at Test Time (Behrouz, Zhong, Mirrokni,
  arXiv:2501.00663, NeurIPS 2025) — 2-layer SiLU residual MLP neural long-term memory
  with surprise momentum & adaptive forgetting paired with sliding-window causal SDPA
  and learned MAG sigmoid branch gating.
- MIRAS / Yaad: It's All Connected — A Journey Through Test-Time Memorization
  (Behrouz et al., arXiv:2504.13173, ICLR 2026) — robust Huber attentional bias with
  gradient clipping and chunkwise fast-weight MLP updates.
"""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn
from torch.func import functional_call, grad, vmap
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
    gen = ns["Model"]().to(device=device)
    gen.load_state_dict(reference_model.state_dict(), strict=True)
    return gen


def _ref_windowed_causal_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    heads: int,
    window_size: int,
) -> torch.Tensor:
    b, t, d = q.shape
    head_dim = d // heads
    qh = q.view(b, t, heads, head_dim).transpose(1, 2)
    kh = k.view(b, t, heads, head_dim).transpose(1, 2)
    vh = v.view(b, t, heads, head_dim).transpose(1, 2)
    scores = (qh @ kh.transpose(-2, -1)) / math.sqrt(head_dim)
    idx = torch.arange(t, device=q.device)
    diff = idx[:, None] - idx[None, :]
    blocked = (diff < 0) | (diff >= window_size)
    scores = scores.masked_fill(blocked, float("-inf"))
    return (scores.softmax(dim=-1) @ vh).transpose(1, 2).reshape(b, t, d)


def _ref_chunkwise_ttt_memory(
    mem_mod: nn.Module,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    lr: torch.Tensor | None,
    decay: torch.Tensor | None,
    momentum: torch.Tensor | None,
    chunk_size: int,
    loss: str = "l2",
    huber_delta: float = 1.0,
    grad_clip: float | None = None,
    default_lr: float = 0.1,
    default_decay: float = 0.0,
    default_momentum: float = 0.0,
) -> torch.Tensor:
    """Reference Titans / MIRAS chunkwise fast-weight test-time training loop."""
    b, t, _ = q.shape
    init_params = dict(mem_mod.named_parameters())
    buffers = dict(mem_mod.named_buffers())
    fast_params = {n: p.unsqueeze(0).expand(b, *p.shape) for n, p in init_params.items()}
    use_mom = (momentum is not None) or (default_momentum > 0.0)
    mom_state = {n: torch.zeros_like(fp) for n, fp in fast_params.items()} if use_mom else None

    def _read_one(params, q_b):
        return functional_call(mem_mod, (params, buffers), (q_b,))

    def _loss_one(params, k_b, v_b):
        pred = functional_call(mem_mod, (params, buffers), (k_b,))
        if loss == "huber":
            return F.huber_loss(pred, v_b, reduction="mean", delta=huber_delta)
        return F.mse_loss(pred, v_b, reduction="mean")

    read_fn = vmap(_read_one)
    grad_fn = vmap(grad(_loss_one))

    outs = []
    for t0 in range(0, t, chunk_size):
        t1 = min(t, t0 + chunk_size)
        outs.append(read_fn(fast_params, q[:, t0:t1]))
        if t1 < t:
            k_c = k[:, t0:t1]
            v_c = v[:, t0:t1]
            if torch.is_grad_enabled():
                grads = grad_fn(fast_params, k_c, v_c)
            else:
                with torch.enable_grad():
                    grads = grad_fn(fast_params, k_c, v_c)
                grads = {n: g.detach() for n, g in grads.items()}
            if grad_clip is not None:
                sq_norms = [g.reshape(b, -1).square().sum(dim=-1) for g in grads.values()]
                total_norm = (torch.stack(sq_norms, dim=0).sum(dim=0) + 1e-12).sqrt()
                clip_coef = (grad_clip / total_norm).clamp(max=1.0)
                grads = {n: g * clip_coef.reshape((b,) + (1,) * (g.ndim - 1)) for n, g in grads.items()}
            lr_c = lr[:, t0:t1, 0].mean(dim=1) if lr is not None else default_lr
            dc_c = decay[:, t0:t1, 0].mean(dim=1) if decay is not None else default_decay
            mm_c = momentum[:, t0:t1, 0].mean(dim=1) if momentum is not None else default_momentum
            new_fast = {}
            new_mom = {} if use_mom else None
            for name, p in fast_params.items():
                vs = (b,) + (1,) * (p.ndim - 1)
                lr_v = lr_c.reshape(vs) if isinstance(lr_c, torch.Tensor) else lr_c
                dc_v = dc_c.reshape(vs) if isinstance(dc_c, torch.Tensor) else dc_c
                if use_mom:
                    mm_v = mm_c.reshape(vs) if isinstance(mm_c, torch.Tensor) else mm_c
                    s = mm_v * mom_state[name] - lr_v * grads[name]
                    new_mom[name] = s
                    new_fast[name] = (1.0 - dc_v) * p + s
                else:
                    new_fast[name] = (1.0 - dc_v) * p - lr_v * grads[name]
            fast_params, mom_state = new_fast, new_mom
    return torch.cat(outs, dim=1)


# ---------------------------------------------------------------------------
# 1. Google Titans-MAG (arXiv:2501.00663, NeurIPS 2025)
# ---------------------------------------------------------------------------


class _RefResidualMemoryMLP(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(d, hidden)
        self.w2 = nn.Linear(hidden, d)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.w2(F.silu(self.w1(z)))


class _RefSwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class ReferenceTitansMAGBlock(nn.Module):
    def __init__(self, d: int = 32, heads: int = 4, window: int = 8, chunk: int = 4, mem_hidden: int = 64, ffn_hidden: int = 96):
        super().__init__()
        self.heads = heads
        self.window = window
        self.chunk = chunk
        self.norm1 = nn.RMSNorm(d, eps=1e-6)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.lr_proj = nn.Linear(d, 1)
        self.decay_proj = nn.Linear(d, 1)
        self.mom_proj = nn.Linear(d, 1)
        self.mem = _RefResidualMemoryMLP(d, mem_hidden)
        self.mem_norm = nn.RMSNorm(d, eps=1e-6)
        self.mag_gate = nn.Linear(d, d)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.norm2 = nn.RMSNorm(d, eps=1e-6)
        self.ffn = _RefSwiGLU(d, ffn_hidden)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        u = self.norm1(h)
        q = self.q_proj(u)
        k = self.k_proj(u)
        v = self.v_proj(u)

        y_short = _ref_windowed_causal_sdpa(q, k, v, self.heads, self.window)

        q_mem = F.normalize(q, p=2.0, dim=-1, eps=1e-12)
        k_mem = F.normalize(k, p=2.0, dim=-1, eps=1e-12)
        lr_t = torch.sigmoid(self.lr_proj(u))
        decay_t = torch.sigmoid(self.decay_proj(u))
        mom_t = torch.sigmoid(self.mom_proj(u))
        y_mem = _ref_chunkwise_ttt_memory(
            self.mem,
            q_mem,
            k_mem,
            v,
            lr=lr_t,
            decay=decay_t,
            momentum=mom_t,
            chunk_size=self.chunk,
            loss="l2",
        )
        y_mem = self.mem_norm(y_mem)

        gate = torch.sigmoid(self.mag_gate(u))
        h = h + self.o_proj(y_short + gate * y_mem)
        return h + self.ffn(self.norm2(h))


class ReferenceTitansMAGModel(nn.Module):
    def __init__(self, layers: int = 2):
        super().__init__()
        self.blocks = nn.ModuleList([ReferenceTitansMAGBlock() for _ in range(layers)])
        self.final_norm = nn.RMSNorm(32, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = blk(h)
        return self.final_norm(h)


def _copy_titans_weights(hndl_model, ref_model: ReferenceTitansMAGModel):
    with torch.no_grad():
        for idx, blk in enumerate(ref_model.blocks):
            p = f"n_block_{idx}_"
            blk.norm1.weight.copy_(hndl_model.nodes[p + "norm1"].weight)
            blk.q_proj.weight.copy_(hndl_model.nodes[p + "q_proj"].weight)
            blk.k_proj.weight.copy_(hndl_model.nodes[p + "k_proj"].weight)
            blk.v_proj.weight.copy_(hndl_model.nodes[p + "v_proj"].weight)
            blk.lr_proj.weight.copy_(hndl_model.nodes[p + "lr_proj"].weight)
            blk.lr_proj.bias.copy_(hndl_model.nodes[p + "lr_proj"].bias)
            blk.decay_proj.weight.copy_(hndl_model.nodes[p + "decay_proj"].weight)
            blk.decay_proj.bias.copy_(hndl_model.nodes[p + "decay_proj"].bias)
            blk.mom_proj.weight.copy_(hndl_model.nodes[p + "mom_proj"].weight)
            blk.mom_proj.bias.copy_(hndl_model.nodes[p + "mom_proj"].bias)

            ltm_mem = hndl_model.nodes[p + "ltm"].memory
            blk.mem.w1.weight.copy_(ltm_mem.nodes["n_w1"].weight)
            blk.mem.w1.bias.copy_(ltm_mem.nodes["n_w1"].bias)
            blk.mem.w2.weight.copy_(ltm_mem.nodes["n_w2"].weight)
            blk.mem.w2.bias.copy_(ltm_mem.nodes["n_w2"].bias)

            blk.mem_norm.weight.copy_(hndl_model.nodes[p + "mem_norm"].weight)
            blk.mag_gate.weight.copy_(hndl_model.nodes[p + "mag_gate"].weight)
            blk.mag_gate.bias.copy_(hndl_model.nodes[p + "mag_gate"].bias)
            blk.o_proj.weight.copy_(hndl_model.nodes[p + "o_proj"].weight)
            blk.norm2.weight.copy_(hndl_model.nodes[p + "norm2"].weight)

            ffn = hndl_model.nodes[p + "ffn"]
            blk.ffn.gate.weight.copy_(ffn.gate.weight)
            blk.ffn.up.weight.copy_(ffn.up.weight)
            blk.ffn.down.weight.copy_(ffn.down.weight)

        ref_model.final_norm.weight.copy_(hndl_model.nodes["n_final_norm"].weight)


def _assert_titans_grad_parity(hndl_model, ref_model: ReferenceTitansMAGModel, tol: dict[str, float]):
    for idx, blk in enumerate(ref_model.blocks):
        p = f"n_block_{idx}_"
        ltm_mem = hndl_model.nodes[p + "ltm"].memory
        ffn = hndl_model.nodes[p + "ffn"]
        pairs = [
            (hndl_model.nodes[p + "norm1"].weight, blk.norm1.weight),
            (hndl_model.nodes[p + "q_proj"].weight, blk.q_proj.weight),
            (hndl_model.nodes[p + "k_proj"].weight, blk.k_proj.weight),
            (hndl_model.nodes[p + "v_proj"].weight, blk.v_proj.weight),
            (hndl_model.nodes[p + "lr_proj"].weight, blk.lr_proj.weight),
            (hndl_model.nodes[p + "lr_proj"].bias, blk.lr_proj.bias),
            (hndl_model.nodes[p + "decay_proj"].weight, blk.decay_proj.weight),
            (hndl_model.nodes[p + "decay_proj"].bias, blk.decay_proj.bias),
            (hndl_model.nodes[p + "mom_proj"].weight, blk.mom_proj.weight),
            (hndl_model.nodes[p + "mom_proj"].bias, blk.mom_proj.bias),
            (ltm_mem.nodes["n_w1"].weight, blk.mem.w1.weight),
            (ltm_mem.nodes["n_w1"].bias, blk.mem.w1.bias),
            (ltm_mem.nodes["n_w2"].weight, blk.mem.w2.weight),
            (ltm_mem.nodes["n_w2"].bias, blk.mem.w2.bias),
            (hndl_model.nodes[p + "mem_norm"].weight, blk.mem_norm.weight),
            (hndl_model.nodes[p + "mag_gate"].weight, blk.mag_gate.weight),
            (hndl_model.nodes[p + "mag_gate"].bias, blk.mag_gate.bias),
            (hndl_model.nodes[p + "o_proj"].weight, blk.o_proj.weight),
            (hndl_model.nodes[p + "norm2"].weight, blk.norm2.weight),
            (ffn.gate.weight, blk.ffn.gate.weight),
            (ffn.up.weight, blk.ffn.up.weight),
            (ffn.down.weight, blk.ffn.down.weight),
        ]
        for hp, rp in pairs:
            assert hp.grad is not None and rp.grad is not None
            torch.testing.assert_close(hp.grad, rp.grad, **tol)
    torch.testing.assert_close(
        hndl_model.nodes["n_final_norm"].weight.grad,
        ref_model.final_norm.weight.grad,
        **tol,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_titans_mag_paper_exact_parity(device):
    source, meta, kwargs = load_recipe("titans_mag_tiny")
    plan = resolve(source, **kwargs)
    hndl_model = build(plan, device=device, initialization_seed=17)
    ref_model = ReferenceTitansMAGModel(layers=2).to(device=device)
    _copy_titans_weights(hndl_model, ref_model)
    assert sum(p.numel() for p in hndl_model.parameters()) == sum(p.numel() for p in ref_model.parameters()) == meta["parameters"]

    tol = _tol(device)
    g = torch.Generator(device=device).manual_seed(123)
    x_h = torch.randn(2, 16, 32, device=device, generator=g, requires_grad=True)
    x_r = x_h.detach().clone().requires_grad_(True)

    # Exact forward & outer BPTT backward parity
    y_h = hndl_model(x_h)
    y_r = ref_model(x_r)
    torch.testing.assert_close(y_h, y_r, **tol)

    grad_out = torch.randn_like(y_h)
    (y_h * grad_out).sum().backward()
    (y_r * grad_out).sum().backward()
    torch.testing.assert_close(x_h.grad, x_r.grad, **tol)
    _assert_titans_grad_parity(hndl_model, ref_model, tol)

    # InferenceCache streaming parity (both chunk-aligned 4x4 and prefill+token-by-token 5 + 1*11!)
    hndl_model.eval()
    x_eval = x_h.detach()
    with torch.no_grad():
        y_full = hndl_model(x_eval)

    cache_chunk = InferenceCache(max_seq_len=32)
    with torch.no_grad():
        y_chunked = torch.cat([hndl_model(x_eval[:, t:t + 4], cache=cache_chunk) for t in range(0, 16, 4)], dim=1)
    torch.testing.assert_close(y_chunked, y_full, **tol)

    cache_tok = InferenceCache(max_seq_len=32)
    with torch.inference_mode():
        parts = [hndl_model(x_eval[:, :5], cache=cache_tok)]
        for t in range(5, 16):
            parts.append(hndl_model(x_eval[:, t:t + 1], cache=cache_tok))
        y_tok = torch.cat(parts, dim=1)
    torch.testing.assert_close(y_tok, y_full, **tol)

    # PreparedNetwork, prepare_for_export, and standalone zero-HNDL codegen parity
    prep = hndl_model.prepare()
    exported = prepare_for_export(hndl_model)
    gen = _compile_standalone(plan, hndl_model, device).eval()
    with torch.no_grad():
        torch.testing.assert_close(prep(x_eval), y_full, **tol)
        torch.testing.assert_close(exported(x_eval), y_full, **tol)
        torch.testing.assert_close(gen(x_eval), y_full, **tol)


# ---------------------------------------------------------------------------
# 2. MIRAS / Yaad (arXiv:2504.13173, ICLR 2026) — Huber Attentional Bias
# ---------------------------------------------------------------------------


_MIRAS_YAAD_HNDL = """
D = 24
MEM_HIDDEN = 48

def yaad_mem(z):
    h = rms_norm(z, name="mnorm")
    h = linear(h, MEM_HIDDEN, name="w1")
    h = silu(h)
    h = linear(h, D, name="w2")
    return add(z, h)

u = rms_norm(x, name="in_norm")
q = l2_norm(linear(u, D, bias=False, name="q_proj"))
k = l2_norm(linear(u, D, bias=False, name="k_proj"))
v = linear(u, D, bias=False, name="v_proj")
lr_t = sigmoid(linear(u, 1, name="lr_proj"))
decay_t = sigmoid(linear(u, 1, name="decay_proj"))
mom_t = sigmoid(linear(u, 1, name="mom_proj"))

mem_out = ttt_memory(
    yaad_mem,
    q, k, v,
    lr=lr_t,
    decay=decay_t,
    momentum=mom_t,
    chunk_size=3,
    loss="huber",
    huber_delta=0.5,
    grad_clip=1.0,
    name="yaad_ltm",
)
h = add(x, linear(mem_out, D, bias=False, name="o_proj"))
out = rms_norm(h, name="out_norm")
"""


class _RefYaadMemory(nn.Module):
    def __init__(self, d: int = 24, hidden: int = 48):
        super().__init__()
        self.mnorm = nn.RMSNorm(d, eps=1e-6)
        self.w1 = nn.Linear(d, hidden)
        self.w2 = nn.Linear(hidden, d)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.w2(F.silu(self.w1(self.mnorm(z))))


class ReferenceMirasYaadModel(nn.Module):
    def __init__(self, d: int = 24, mem_hidden: int = 48, chunk: int = 3, huber_delta: float = 0.5, grad_clip: float = 1.0):
        super().__init__()
        self.chunk = chunk
        self.huber_delta = huber_delta
        self.grad_clip = grad_clip
        self.in_norm = nn.RMSNorm(d, eps=1e-6)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.lr_proj = nn.Linear(d, 1)
        self.decay_proj = nn.Linear(d, 1)
        self.mom_proj = nn.Linear(d, 1)
        self.mem = _RefYaadMemory(d, mem_hidden)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.out_norm = nn.RMSNorm(d, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.in_norm(x)
        q = F.normalize(self.q_proj(u), p=2.0, dim=-1, eps=1e-12)
        k = F.normalize(self.k_proj(u), p=2.0, dim=-1, eps=1e-12)
        v = self.v_proj(u)
        lr_t = torch.sigmoid(self.lr_proj(u))
        decay_t = torch.sigmoid(self.decay_proj(u))
        mom_t = torch.sigmoid(self.mom_proj(u))
        mem_out = _ref_chunkwise_ttt_memory(
            self.mem,
            q,
            k,
            v,
            lr=lr_t,
            decay=decay_t,
            momentum=mom_t,
            chunk_size=self.chunk,
            loss="huber",
            huber_delta=self.huber_delta,
            grad_clip=self.grad_clip,
        )
        return self.out_norm(x + self.o_proj(mem_out))


@pytest.mark.parametrize("device", DEVICES)
def test_miras_yaad_huber_paper_exact_parity(device):
    # Use non-divisible T=11 with chunk_size=3 (chunks of 3, 3, 3, 2) + injected outlier spike!
    plan = resolve(_MIRAS_YAAD_HNDL, input_shape=("B", 11, 24), output_shape=("B", 11, 24))
    hndl_model = build(plan, device=device, initialization_seed=29)
    ref_model = ReferenceMirasYaadModel().to(device=device)

    with torch.no_grad():
        ref_model.in_norm.weight.copy_(hndl_model.nodes["n_in_norm"].weight)
        ref_model.q_proj.weight.copy_(hndl_model.nodes["n_q_proj"].weight)
        ref_model.k_proj.weight.copy_(hndl_model.nodes["n_k_proj"].weight)
        ref_model.v_proj.weight.copy_(hndl_model.nodes["n_v_proj"].weight)
        ref_model.lr_proj.weight.copy_(hndl_model.nodes["n_lr_proj"].weight)
        ref_model.lr_proj.bias.copy_(hndl_model.nodes["n_lr_proj"].bias)
        ref_model.decay_proj.weight.copy_(hndl_model.nodes["n_decay_proj"].weight)
        ref_model.decay_proj.bias.copy_(hndl_model.nodes["n_decay_proj"].bias)
        ref_model.mom_proj.weight.copy_(hndl_model.nodes["n_mom_proj"].weight)
        ref_model.mom_proj.bias.copy_(hndl_model.nodes["n_mom_proj"].bias)
        ltm_mem = hndl_model.nodes["n_yaad_ltm"].memory
        ref_model.mem.mnorm.weight.copy_(ltm_mem.nodes["n_mnorm"].weight)
        ref_model.mem.w1.weight.copy_(ltm_mem.nodes["n_w1"].weight)
        ref_model.mem.w1.bias.copy_(ltm_mem.nodes["n_w1"].bias)
        ref_model.mem.w2.weight.copy_(ltm_mem.nodes["n_w2"].weight)
        ref_model.mem.w2.bias.copy_(ltm_mem.nodes["n_w2"].bias)
        ref_model.o_proj.weight.copy_(hndl_model.nodes["n_o_proj"].weight)
        ref_model.out_norm.weight.copy_(hndl_model.nodes["n_out_norm"].weight)

    assert sum(p.numel() for p in hndl_model.parameters()) == sum(p.numel() for p in ref_model.parameters())

    tol = _tol(device)
    g = torch.Generator(device=device).manual_seed(77)
    base_x = torch.randn(2, 11, 24, device=device, generator=g)
    base_x[:, 1:2] *= 15.0  # outlier token in chunk 0 exercises Huber linear tail & grad_clip
    x_h = base_x.clone().requires_grad_(True)
    x_r = base_x.clone().requires_grad_(True)

    y_h = hndl_model(x_h)
    y_r = ref_model(x_r)
    torch.testing.assert_close(y_h, y_r, **tol)

    grad_out = torch.randn_like(y_h)
    (y_h * grad_out).sum().backward()
    (y_r * grad_out).sum().backward()
    torch.testing.assert_close(x_h.grad, x_r.grad, **tol)

    ltm_mem = hndl_model.nodes["n_yaad_ltm"].memory
    for hp, rp in [
        (hndl_model.nodes["n_in_norm"].weight, ref_model.in_norm.weight),
        (hndl_model.nodes["n_q_proj"].weight, ref_model.q_proj.weight),
        (hndl_model.nodes["n_k_proj"].weight, ref_model.k_proj.weight),
        (hndl_model.nodes["n_v_proj"].weight, ref_model.v_proj.weight),
        (hndl_model.nodes["n_lr_proj"].weight, ref_model.lr_proj.weight),
        (hndl_model.nodes["n_lr_proj"].bias, ref_model.lr_proj.bias),
        (hndl_model.nodes["n_decay_proj"].weight, ref_model.decay_proj.weight),
        (hndl_model.nodes["n_decay_proj"].bias, ref_model.decay_proj.bias),
        (hndl_model.nodes["n_mom_proj"].weight, ref_model.mom_proj.weight),
        (hndl_model.nodes["n_mom_proj"].bias, ref_model.mom_proj.bias),
        (ltm_mem.nodes["n_mnorm"].weight, ref_model.mem.mnorm.weight),
        (ltm_mem.nodes["n_w1"].weight, ref_model.mem.w1.weight),
        (ltm_mem.nodes["n_w1"].bias, ref_model.mem.w1.bias),
        (ltm_mem.nodes["n_w2"].weight, ref_model.mem.w2.weight),
        (ltm_mem.nodes["n_w2"].bias, ref_model.mem.w2.bias),
        (hndl_model.nodes["n_o_proj"].weight, ref_model.o_proj.weight),
        (hndl_model.nodes["n_out_norm"].weight, ref_model.out_norm.weight),
    ]:
        assert hp.grad is not None and rp.grad is not None
        torch.testing.assert_close(hp.grad, rp.grad, **tol)

    # Streaming (chunk-aligned + token-by-token), PreparedNetwork, prepare_for_export, standalone codegen parity
    hndl_model.eval()
    x_eval = base_x
    with torch.no_grad():
        y_full = hndl_model(x_eval)

    cache = InferenceCache(max_seq_len=32)
    with torch.no_grad():
        y_stream = torch.cat(
            [hndl_model(x_eval[:, 0:3], cache=cache), hndl_model(x_eval[:, 3:6], cache=cache),
             hndl_model(x_eval[:, 6:9], cache=cache), hndl_model(x_eval[:, 9:11], cache=cache)],
            dim=1,
        )
    torch.testing.assert_close(y_stream, y_full, **tol)

    cache.reset()
    with torch.inference_mode():
        y_tok = torch.cat([hndl_model(x_eval[:, t:t + 1], cache=cache) for t in range(11)], dim=1)
    torch.testing.assert_close(y_tok, y_full, **tol)

    prep = hndl_model.prepare()
    exported = prepare_for_export(hndl_model)
    gen = _compile_standalone(plan, hndl_model, device).eval()
    with torch.no_grad():
        torch.testing.assert_close(prep(x_eval), y_full, **tol)
        torch.testing.assert_close(exported(x_eval), y_full, **tol)
        torch.testing.assert_close(gen(x_eval), y_full, **tol)


def test_miras_yaad_huber_outlier_robustness_vs_l2():
    """MIRAS/Yaad Huber attentional bias dampens extreme outlier updates vs unclipped L2."""
    src_huber = _MIRAS_YAAD_HNDL.replace("grad_clip=1.0,", "grad_clip=None,")
    src_l2 = src_huber.replace('loss="huber",', 'loss="l2",')
    m_huber = build(resolve(src_huber, input_shape=("B", 9, 24), output_shape=("B", 9, 24)), device="cpu", initialization_seed=5).eval()
    m_l2 = build(resolve(src_l2, input_shape=("B", 9, 24), output_shape=("B", 9, 24)), device="cpu", initialization_seed=5).eval()
    m_l2.load_state_dict(m_huber.state_dict())

    g = torch.Generator().manual_seed(101)
    x_clean = torch.randn(2, 9, 24, generator=g)
    x_outlier = x_clean.clone()
    x_outlier[:, 0:3] *= 30.0
    with torch.no_grad():
        drift_huber = (m_huber(x_outlier)[:, 3:] - m_huber(x_clean)[:, 3:]).norm()
        drift_l2 = (m_l2(x_outlier)[:, 3:] - m_l2(x_clean)[:, 3:]).norm()
    assert drift_huber < drift_l2

