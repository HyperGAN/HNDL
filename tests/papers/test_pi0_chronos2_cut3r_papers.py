"""Exact forward, backward (inputs + 100% of parameters), architectural invariant,
PreparedNetwork, prepare_for_export, torch.export, and zero-HNDL standalone codegen
parity tests against independent plain-PyTorch nn.Module references for 3 Wave 3A
cross-domain frontier papers composed with ZERO edits to src/hndl/:

1. Pi0 (Black et al., Physical Intelligence, arXiv:2410.24164; openpi)
   - Higher-order route(...) separating VLM backbone (SwiGLU-192) vs smaller
     Action Expert (SwiGLU-64) with decoupled weights sharing 1D RoPE and an
     explicit 3-block causal prefix-LM SDPA mask, sinusoidal flow timestep +
     action-time MLP, zero action/state/timestep-to-VLM leakage Jacobian check,
     and 4-step Euler flow-matching ODE rollout parity.
2. Chronos-2 (Ansari et al., Amazon Science, arXiv:2510.15821; amazon/chronos-2)
   - Multivariate patched series [B, V=4, P=8, patch_len=8], input/output
     ResidualBlocks, shared learnable [REG] separator token, alternating
     Time-Axis RoPE Attention and Group-Axis NoPE Cross-Variate Attention with
     tiled group mask, multi-quantile [B, 4, 9, 16] output head, exact
     cross-group zero-leakage (Jacobian + perturbation), and exact variate
     permutation equivariance.
3. CUT3R (Wang et al., CVPR 2025 Highlight, arXiv:2501.12387)
   - Persistent recurrent 3D state tokens [B, 8, 32] interacting with incoming
     4x4 image patch tokens [B, 16, 32] + learnable camera pose token via 2
     dual-stream Transformer blocks (2D axial RoPE skip_prefix=1 + State-Read
     Cross-Attention and NoPE State-Write Cross-Attention), exact single-step
     AND 3-frame BPTT multi-frame recurrent rollout parity, temporal memory
     propagation check, and state-token permutation invariance/equivariance.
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
    return {"atol": 1e-4, "rtol": 1e-4} if device == "cuda:0" else {"atol": 1e-5, "rtol": 1e-5}


def _compile_standalone(plan, reference_model: nn.Module, device: str) -> nn.Module:
    ns: dict = {}
    exec(plan.to_python_source(), ns)
    gen = ns["Model"]().to(device=device).eval()
    gen.load_state_dict(reference_model.state_dict(), strict=True)
    return gen


def _assert_prepared_export_and_standalone(
    plan,
    hndl_model: nn.Module,
    inputs: dict[str, torch.Tensor],
    device: str,
) -> None:
    tol = _tol(device)
    hndl_model.eval()
    det = {k: v.detach() for k, v in inputs.items()}
    ordered_args = tuple(det[name] for name in plan.inputs)

    prepared = hndl_model.prepare()
    exported = prepare_for_export(hndl_model, det)
    standalone = _compile_standalone(plan, hndl_model, device)
    ep = torch.export.export(exported, ordered_args, strict=False)

    with torch.no_grad():
        full = hndl_model(**det)
        prep_out = prepared(**det)
        exp_out = exported(*ordered_args)
        ep_out = ep.module()(*ordered_args)
        gen_out = standalone(**det)

        if len(plan.outputs) == 1:
            ref_t = full["output"]
            torch.testing.assert_close(prep_out["output"], ref_t, **tol)
            torch.testing.assert_close(exp_out, ref_t, **tol)
            torch.testing.assert_close(ep_out, ref_t, **tol)
            torch.testing.assert_close(gen_out, ref_t, **tol)
        else:
            for key in full:
                torch.testing.assert_close(prep_out[key], full[key], **tol)
                torch.testing.assert_close(exp_out[key], full[key], **tol)
                torch.testing.assert_close(ep_out[key], full[key], **tol)
                torch.testing.assert_close(gen_out[key], full[key], **tol)


# ---------------------------------------------------------------------------
# Independent textbook PyTorch math helpers (zero hndl.operators imports)
# ---------------------------------------------------------------------------


def _ref_rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _ref_rope_1d(x: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    """Apply 1D rotate-half RoPE to [B, H, T, D_h]."""
    t, dh = x.shape[-2], x.shape[-1]
    calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    exp = torch.arange(0, dh, 2, device=x.device, dtype=calc_dtype) / dh
    freqs = float(theta) ** (-exp)
    angles = torch.arange(t, device=x.device, dtype=calc_dtype)[:, None] * freqs[None, :]
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(x.dtype)[None, None, :, :]
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(x.dtype)[None, None, :, :]
    return x * cos + _ref_rotate_half(x) * sin


def _ref_rope_2d_skip_prefix(
    x: torch.Tensor,
    h_grid: int,
    w_grid: int,
    skip_prefix: int,
    theta: float = 10000.0,
) -> torch.Tensor:
    """Apply 2D axial RoPE to [B, H, skip_prefix + H*W, D_h], leaving prefix unrotated."""
    dh = x.shape[-1]
    prefix = x[:, :, :skip_prefix, :]
    body = x[:, :, skip_prefix:, :]
    n_tok = h_grid * w_grid
    d_axis = dh // 2
    calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    exp = torch.arange(0, d_axis, 2, device=x.device, dtype=calc_dtype) / d_axis
    freqs = float(theta) ** (-exp)
    idx = torch.arange(n_tok, device=x.device, dtype=calc_dtype)
    rows = idx // w_grid
    cols = idx % w_grid
    angles = torch.cat((rows[:, None] * freqs[None, :], cols[:, None] * freqs[None, :]), dim=-1)
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1).to(x.dtype)[None, None, :, :]
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1).to(x.dtype)[None, None, :, :]
    return torch.cat((prefix, body * cos + _ref_rotate_half(body) * sin), dim=2)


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


def _ref_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Explicit textbook scaled dot-product attention on [B, H, T_q, D_h], [B, H_kv, T_kv, D_h]."""
    h = q.shape[1]
    h_kv = k.shape[1]
    dh = q.shape[-1]
    if h_kv != h:
        rep = h // h_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(dh)
    if attn_bias is not None:
        bias = attn_bias.unsqueeze(1) if attn_bias.ndim == 3 else attn_bias
        scores = scores + bias.to(scores.dtype)
    return scores.softmax(dim=-1) @ v


class _RefSwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int, bias: bool = False):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=bias)
        self.up = nn.Linear(dim, hidden, bias=bias)
        self.down = nn.Linear(hidden, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


# ===========================================================================
# 1. Pi0 (Physical Intelligence, arXiv:2410.24164; openpi)
# ===========================================================================


class _RefPi0Block(nn.Module):
    """Exact textbook Pi0 joint layer: decoupled VLM (0) vs Action Expert (1)
    pre-RMSNorm, Q/K/V/O, and heterogeneous SwiGLU FFN sharing 1D RoPE and a
    3-block causal prefix-LM attention mask."""

    def __init__(self, d: int = 64, heads: int = 4, kv_heads: int = 2, vlm_ffn: int = 192, exp_ffn: int = 64):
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
        self.o_projs = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(2)])
        self.ffn_norms = nn.ModuleList([nn.RMSNorm(d, eps=1e-6) for _ in range(2)])
        self.ffns = nn.ModuleList([_RefSwiGLU(d, vlm_ffn, bias=False), _RefSwiGLU(d, exp_ffn, bias=False)])

    def forward(self, h_vlm: torch.Tensor, h_exp: torch.Tensor, block_mask: torch.Tensor):
        b, t_vlm, d = h_vlm.shape
        t_exp = h_exp.shape[1]
        t_tot = t_vlm + t_exp

        v_n = self.attn_norms[0](h_vlm)
        e_n = self.attn_norms[1](h_exp)
        q = torch.cat((self.q_projs[0](v_n), self.q_projs[1](e_n)), dim=1)
        k = torch.cat((self.k_projs[0](v_n), self.k_projs[1](e_n)), dim=1)
        v = torch.cat((self.v_projs[0](v_n), self.v_projs[1](e_n)), dim=1)

        qh = _ref_rope_1d(q.view(b, t_tot, self.heads, self.head_dim).transpose(1, 2))
        kh = _ref_rope_1d(k.view(b, t_tot, self.kv_heads, self.head_dim).transpose(1, 2))
        vh = v.view(b, t_tot, self.kv_heads, self.head_dim).transpose(1, 2)

        y = _ref_sdpa(qh, kh, vh, attn_bias=block_mask).transpose(1, 2).reshape(b, t_tot, d)
        y_vlm, y_exp = y[:, :t_vlm], y[:, t_vlm:]

        h_vlm = h_vlm + self.o_projs[0](y_vlm)
        h_exp = h_exp + self.o_projs[1](y_exp)

        h_vlm = h_vlm + self.ffns[0](self.ffn_norms[0](h_vlm))
        h_exp = h_exp + self.ffns[1](self.ffn_norms[1](h_exp))
        return h_vlm, h_exp


class ReferencePi0(nn.Module):
    """Independent plain-PyTorch Pi0 (arXiv:2410.24164) reference."""

    def __init__(self):
        super().__init__()
        self.d = 64
        self.d_exp = 32
        self.h_act = 8

        self.vision_patch = nn.Conv2d(3, self.d, kernel_size=4, stride=4)
        self.vision_pos = nn.Parameter(torch.zeros(16, self.d))
        self.lang_emb = nn.Embedding(64, self.d)

        self.state_proj = nn.Linear(8, self.d)
        self.action_in_proj = nn.Linear(8, self.d_exp)
        self.action_time_mlp_in = nn.Linear(2 * self.d_exp, self.d_exp)
        self.action_time_mlp_out = nn.Linear(self.d_exp, self.d)

        self.blocks = nn.ModuleList([_RefPi0Block(self.d, 4, 2, 192, 64) for _ in range(2)])
        self.vlm_final_norm = nn.RMSNorm(self.d, eps=1e-6)
        self.act_final_norm = nn.RMSNorm(self.d, eps=1e-6)
        self.action_out_proj = nn.Linear(self.d, 8)

    @staticmethod
    def _build_block_mask(b: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        # Block 1 [0:24] VLM -> [0:24]; Block 2 [24:25] state -> [0:25]; Block 3 [25:33] actions -> [0:33]
        mask = torch.zeros((b, 33, 33), device=device, dtype=dtype)
        mask[:, :24, 24:] = -1e9
        mask[:, 24:25, 25:] = -1e9
        return mask

    def forward(
        self,
        image: torch.Tensor,
        lang_ids: torch.Tensor,
        robot_state: torch.Tensor,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        b = image.shape[0]
        vis = self.vision_patch(image).flatten(2).transpose(1, 2) + self.vision_pos
        lang = self.lang_emb(lang_ids)
        h_vlm = torch.cat((vis, lang), dim=1)

        state_tok = self.state_proj(robot_state).unsqueeze(1)
        act_emb = self.action_in_proj(noisy_actions)
        t_sin = _ref_sinusoidal_embed(timestep, self.d_exp).unsqueeze(1).repeat(1, self.h_act, 1)
        act_tok = self.action_time_mlp_out(F.silu(self.action_time_mlp_in(torch.cat((act_emb, t_sin), dim=-1))))
        h_exp = torch.cat((state_tok, act_tok), dim=1)

        block_mask = self._build_block_mask(b, image.device, image.dtype)
        for blk in self.blocks:
            h_vlm, h_exp = blk(h_vlm, h_exp, block_mask)

        vlm_out = self.vlm_final_norm(h_vlm)
        velocity = self.action_out_proj(self.act_final_norm(h_exp[:, 1:]))
        return {"velocity": velocity, "vlm_out": vlm_out}


def _copy_pi0_weights(hndl_model, ref_model: ReferencePi0) -> list[tuple[nn.Parameter, nn.Parameter]]:
    pairs: list[tuple[nn.Parameter, nn.Parameter]] = []

    def _pair(hp: nn.Parameter, rp: nn.Parameter) -> None:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((hp, rp))

    _pair(hndl_model["vision_patch"].proj.weight, ref_model.vision_patch.weight)
    _pair(hndl_model["vision_patch"].proj.bias, ref_model.vision_patch.bias)
    _pair(hndl_model["vision_pos"].weight, ref_model.vision_pos)
    _pair(hndl_model["lang_emb"].weight, ref_model.lang_emb.weight)

    _pair(hndl_model["state_proj"].weight, ref_model.state_proj.weight)
    _pair(hndl_model["state_proj"].bias, ref_model.state_proj.bias)
    _pair(hndl_model["action_in_proj"].weight, ref_model.action_in_proj.weight)
    _pair(hndl_model["action_in_proj"].bias, ref_model.action_in_proj.bias)
    _pair(hndl_model["action_time_mlp_in"].weight, ref_model.action_time_mlp_in.weight)
    _pair(hndl_model["action_time_mlp_in"].bias, ref_model.action_time_mlp_in.bias)
    _pair(hndl_model["action_time_mlp_out"].weight, ref_model.action_time_mlp_out.weight)
    _pair(hndl_model["action_time_mlp_out"].bias, ref_model.action_time_mlp_out.bias)

    for li, blk in enumerate(ref_model.blocks):
        qkv = hndl_model[f"block_{li}_qkv"]
        o_proj = hndl_model[f"block_{li}_o_proj"]
        ffn = hndl_model[f"block_{li}_ffn"]
        for br in range(2):
            _pair(qkv.branches[br]["norm"].weight, blk.attn_norms[br].weight)
            _pair(qkv.branches[br]["q"].weight, blk.q_projs[br].weight)
            _pair(qkv.branches[br]["k"].weight, blk.k_projs[br].weight)
            _pair(qkv.branches[br]["v"].weight, blk.v_projs[br].weight)
            _pair(o_proj.branches[br]["o"].weight, blk.o_projs[br].weight)
            _pair(ffn.branches[br]["norm"].weight, blk.ffn_norms[br].weight)
            _pair(ffn.branches[br]["ffn"].gate.weight, blk.ffns[br].gate.weight)
            _pair(ffn.branches[br]["ffn"].up.weight, blk.ffns[br].up.weight)
            _pair(ffn.branches[br]["ffn"].down.weight, blk.ffns[br].down.weight)

    _pair(hndl_model["vlm_final_norm"].weight, ref_model.vlm_final_norm.weight)
    _pair(hndl_model["act_final_norm"].weight, ref_model.act_final_norm.weight)
    _pair(hndl_model["action_out_proj"].weight, ref_model.action_out_proj.weight)
    _pair(hndl_model["action_out_proj"].bias, ref_model.action_out_proj.bias)

    assert len(pairs) == len(list(hndl_model.parameters()))
    assert len(pairs) == len(list(ref_model.parameters()))
    return pairs


@pytest.mark.parametrize("device", DEVICES)
def test_paper_pi0_exact_forward_backward_export_and_codegen(device: str):
    source, meta, kwargs = load_recipe("pi0_tiny")
    plan = resolve(source, **kwargs)
    tol = _tol(device)

    hndl_model = build(plan, device=device, initialization_seed=301)
    ref_model = ReferencePi0().to(device)
    param_pairs = _copy_pi0_weights(hndl_model, ref_model)
    assert sum(p.numel() for p in hndl_model.parameters()) == meta["parameters"]
    assert sum(p.numel() for p in ref_model.parameters()) == meta["parameters"]

    torch.manual_seed(302)
    b = 2
    inputs_base = {
        "image": torch.randn(b, 3, 16, 16, device=device),
        "lang_ids": torch.randint(0, 64, (b, 8), device=device, dtype=torch.int64),
        "robot_state": torch.randn(b, 8, device=device),
        "noisy_actions": torch.randn(b, 8, 8, device=device),
        "timestep": torch.rand(b, 1, device=device),
    }
    w_vel = torch.randn(b, 8, 8, device=device)
    w_vlm = torch.randn(b, 24, 64, device=device)

    h_in = {k: (v.clone().requires_grad_() if v.is_floating_point() else v) for k, v in inputs_base.items()}
    r_in = {k: (v.clone().requires_grad_() if v.is_floating_point() else v) for k, v in inputs_base.items()}

    out_h = hndl_model(**h_in)
    out_r = ref_model(**r_in)
    torch.testing.assert_close(out_h["velocity"], out_r["velocity"], **tol)
    torch.testing.assert_close(out_h["vlm_out"], out_r["vlm_out"], **tol)

    ((out_h["velocity"] * w_vel).sum() + (out_h["vlm_out"] * w_vlm).sum()).backward()
    ((out_r["velocity"] * w_vel).sum() + (out_r["vlm_out"] * w_vlm).sum()).backward()

    for key in ("image", "robot_state", "noisy_actions", "timestep"):
        assert h_in[key].grad is not None and r_in[key].grad is not None
        torch.testing.assert_close(h_in[key].grad, r_in[key].grad, **tol)
    for hp, rp in param_pairs:
        assert hp.grad is not None and rp.grad is not None
        torch.testing.assert_close(hp.grad, rp.grad, **tol)

    _assert_prepared_export_and_standalone(plan, hndl_model, inputs_base, device)


@pytest.mark.parametrize("device", DEVICES)
def test_paper_pi0_zero_action_to_vlm_leakage_and_euler_rollout(device: str):
    source, _, kwargs = load_recipe("pi0_tiny")
    plan = resolve(source, **kwargs)
    tol = _tol(device)

    hndl_model = build(plan, device=device, initialization_seed=303).eval()
    ref_model = ReferencePi0().to(device).eval()
    _copy_pi0_weights(hndl_model, ref_model)

    torch.manual_seed(304)
    b = 2
    image = torch.randn(b, 3, 16, 16, device=device, requires_grad=True)
    lang_ids = torch.randint(0, 64, (b, 8), device=device, dtype=torch.int64)
    robot_state = torch.randn(b, 8, device=device, requires_grad=True)
    noisy_actions = torch.randn(b, 8, 8, device=device, requires_grad=True)
    timestep = torch.rand(b, 1, device=device, requires_grad=True)

    # 1. Exact zero action/state/timestep-to-VLM leakage Jacobian check
    w_vlm = torch.randn(b, 24, 64, device=device)
    out = hndl_model(
        image=image,
        lang_ids=lang_ids,
        robot_state=robot_state,
        noisy_actions=noisy_actions,
        timestep=timestep,
    )
    (out["vlm_out"] * w_vlm).sum().backward()
    assert noisy_actions.grad.abs().max().item() == 0.0
    assert robot_state.grad.abs().max().item() == 0.0
    assert timestep.grad.abs().max().item() == 0.0
    assert image.grad.abs().max().item() > 1e-6

    # 2. Perturbation invariance of VLM prefix + active VLM->action & bidirectional action coupling
    with torch.no_grad():
        base_inp = {
            "image": image.detach(),
            "lang_ids": lang_ids,
            "robot_state": robot_state.detach(),
            "noisy_actions": noisy_actions.detach(),
            "timestep": timestep.detach(),
        }
        base_out = hndl_model(**base_inp)

        # Wildly perturb all Action Expert inputs -> vlm_out stays 100% invariant
        pert_act = {
            **base_inp,
            "robot_state": torch.randn_like(base_inp["robot_state"]) * 10.0,
            "noisy_actions": torch.randn_like(base_inp["noisy_actions"]) * 10.0,
            "timestep": torch.rand_like(base_inp["timestep"]),
        }
        pert_out = hndl_model(**pert_act)
        torch.testing.assert_close(pert_out["vlm_out"], base_out["vlm_out"], atol=1e-6, rtol=0.0)
        assert (pert_out["velocity"] - base_out["velocity"]).abs().max().item() > 1e-2

        # Perturbing image or robot_state changes predicted velocity (prefix->suffix conditioning)
        pert_img = hndl_model(**{**base_inp, "image": base_inp["image"] + 5.0})
        assert (pert_img["velocity"] - base_out["velocity"]).abs().max().item() > 1e-3

        pert_st = hndl_model(**{**base_inp, "robot_state": base_inp["robot_state"] + 5.0})
        assert (pert_st["velocity"] - base_out["velocity"]).abs().max().item() > 1e-3

        # Bidirectional within Block 3: perturbing action step 7 changes step 0 velocity
        a_step7 = base_inp["noisy_actions"].clone()
        a_step7[:, 7] += 10.0
        pert_step7 = hndl_model(**{**base_inp, "noisy_actions": a_step7})
        assert (pert_step7["velocity"][:, 0] - base_out["velocity"][:, 0]).abs().max().item() > 1e-3

        # 3. 4-step Euler Flow-Matching ODE integration: prefix VLM stays invariant across all steps
        a_h = base_inp["noisy_actions"].clone()
        a_r = base_inp["noisy_actions"].clone()
        dt = 0.25
        vlm_step0 = None
        for step in range(4):
            tau = torch.full((b, 1), step * dt, device=device, dtype=a_h.dtype)
            oh = hndl_model(
                image=base_inp["image"],
                lang_ids=lang_ids,
                robot_state=base_inp["robot_state"],
                noisy_actions=a_h,
                timestep=tau,
            )
            or_ = ref_model(base_inp["image"], lang_ids, base_inp["robot_state"], a_r, tau)
            if vlm_step0 is None:
                vlm_step0 = oh["vlm_out"]
            else:
                torch.testing.assert_close(oh["vlm_out"], vlm_step0, atol=1e-6, rtol=0.0)
            a_h = a_h + dt * oh["velocity"]
            a_r = a_r + dt * or_["velocity"]
        torch.testing.assert_close(a_h, a_r, **tol)


# ===========================================================================
# 2. Chronos-2 (Amazon Science, arXiv:2510.15821; amazon/chronos-2)
# ===========================================================================


class _RefChronos2ResidualBlock(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int, out_dim: int):
        super().__init__()
        self.hidden = nn.Linear(in_dim, hid_dim, bias=True)
        self.output = nn.Linear(hid_dim, out_dim, bias=True)
        self.residual = nn.Linear(in_dim, out_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(F.relu(self.hidden(x))) + self.residual(x)


class _RefChronos2Block(nn.Module):
    """Exact textbook Chronos2EncoderBlock: Time-Axis RoPE Attention +
    Group-Axis NoPE Cross-Variate Attention (with group_mask) + ReLU FFN."""

    def __init__(self, d: int = 32, heads: int = 4, ffn_dim: int = 64):
        super().__init__()
        self.d = d
        self.heads = heads
        self.head_dim = d // heads

        self.time_norm = nn.RMSNorm(d, eps=1e-6)
        self.time_q = nn.Linear(d, d, bias=False)
        self.time_k = nn.Linear(d, d, bias=False)
        self.time_v = nn.Linear(d, d, bias=False)
        self.time_o = nn.Linear(d, d, bias=False)

        self.group_norm = nn.RMSNorm(d, eps=1e-6)
        self.group_q = nn.Linear(d, d, bias=False)
        self.group_k = nn.Linear(d, d, bias=False)
        self.group_v = nn.Linear(d, d, bias=False)
        self.group_o = nn.Linear(d, d, bias=False)

        self.ffn_norm = nn.RMSNorm(d, eps=1e-6)
        self.ffn_up = nn.Linear(d, ffn_dim, bias=False)
        self.ffn_down = nn.Linear(ffn_dim, d, bias=False)

    def forward(self, h: torch.Tensor, group_mask: torch.Tensor) -> torch.Tensor:
        # h: [B, V, P_tot, D], group_mask: [B, 1, V, V]
        b, v, p_tot, d = h.shape

        # 1. Time-axis RoPE self-attention across P_tot patches per variate
        ht = self.time_norm(h).reshape(b * v, p_tot, d)
        tq = _ref_rope_1d(self.time_q(ht).view(b * v, p_tot, self.heads, self.head_dim).transpose(1, 2))
        tk = _ref_rope_1d(self.time_k(ht).view(b * v, p_tot, self.heads, self.head_dim).transpose(1, 2))
        tv = self.time_v(ht).view(b * v, p_tot, self.heads, self.head_dim).transpose(1, 2)
        ta = self.time_o(_ref_sdpa(tq, tk, tv).transpose(1, 2).reshape(b * v, p_tot, d))
        h = h + ta.reshape(b, v, p_tot, d)

        # 2. Group-axis NoPE cross-variate attention across V variates per time step
        hg = self.group_norm(h).transpose(1, 2).reshape(b * p_tot, v, d)
        g_bias = group_mask.repeat_interleave(p_tot, dim=0)
        gq = self.group_q(hg).view(b * p_tot, v, self.heads, self.head_dim).transpose(1, 2)
        gk = self.group_k(hg).view(b * p_tot, v, self.heads, self.head_dim).transpose(1, 2)
        gv = self.group_v(hg).view(b * p_tot, v, self.heads, self.head_dim).transpose(1, 2)
        ga = self.group_o(_ref_sdpa(gq, gk, gv, attn_bias=g_bias).transpose(1, 2).reshape(b * p_tot, v, d))
        h = h + ga.reshape(b, p_tot, v, d).transpose(1, 2)

        # 3. Position-wise Pre-RMSNorm ReLU FFN
        hf = self.ffn_norm(h)
        h = h + self.ffn_down(F.relu(self.ffn_up(hf)))
        return h


class ReferenceChronos2(nn.Module):
    """Independent plain-PyTorch Chronos-2 (arXiv:2510.15821) reference."""

    def __init__(self, v: int = 4, p_ctx: int = 6, p_fut: int = 2, patch_len: int = 8, d: int = 32, q: int = 9):
        super().__init__()
        self.v = v
        self.p_ctx = p_ctx
        self.p_fut = p_fut
        self.patch_len = patch_len
        self.d = d
        self.q = q

        self.in_block = _RefChronos2ResidualBlock(patch_len, d, d)
        self.reg_token = nn.Parameter(torch.zeros(1, 1, 1, d))
        self.blocks = nn.ModuleList([_RefChronos2Block(d, heads=4, ffn_dim=64) for _ in range(2)])
        self.final_norm = nn.RMSNorm(d, eps=1e-6)
        self.out_block = _RefChronos2ResidualBlock(d, d, q * patch_len)

    def forward(self, series: torch.Tensor, group_mask: torch.Tensor) -> torch.Tensor:
        b = series.shape[0]
        emb = self.in_block(series)
        ctx = emb[:, :, : self.p_ctx, :]
        fut = emb[:, :, self.p_ctx :, :]
        reg = self.reg_token.expand(b, self.v, 1, self.d)
        h = torch.cat((ctx, reg, fut), dim=2)
        for blk in self.blocks:
            h = blk(h, group_mask)
        h = self.final_norm(h)
        fut_h = h[:, :, self.p_ctx + 1 :, :]
        q_raw = self.out_block(fut_h)  # [B, V, P_fut, Q * patch_len]
        q_grid = q_raw.reshape(b, self.v, self.p_fut, self.q, self.patch_len).transpose(2, 3)
        return q_grid.reshape(b, self.v, self.q, self.p_fut * self.patch_len)


def _build_group_mask(group_ids: list[list[int]], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    g = torch.tensor(group_ids, device=device, dtype=torch.int64)
    same = g[:, :, None] == g[:, None, :]
    mask = torch.where(same, torch.zeros(1, device=device, dtype=dtype), torch.full((1,), -1e9, device=device, dtype=dtype))
    return mask.unsqueeze(1)


def _copy_chronos2_weights(hndl_model, ref_model: ReferenceChronos2) -> list[tuple[nn.Parameter, nn.Parameter]]:
    pairs: list[tuple[nn.Parameter, nn.Parameter]] = []

    def _pair(hp: nn.Parameter, rp: nn.Parameter) -> None:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((hp, rp))

    _pair(hndl_model["in_hid"].weight, ref_model.in_block.hidden.weight)
    _pair(hndl_model["in_hid"].bias, ref_model.in_block.hidden.bias)
    _pair(hndl_model["in_out"].weight, ref_model.in_block.output.weight)
    _pair(hndl_model["in_out"].bias, ref_model.in_block.output.bias)
    _pair(hndl_model["in_res"].weight, ref_model.in_block.residual.weight)
    _pair(hndl_model["in_res"].bias, ref_model.in_block.residual.bias)
    _pair(hndl_model["reg_token"].weight, ref_model.reg_token)

    for li, blk in enumerate(ref_model.blocks):
        _pair(hndl_model[f"block_{li}_time_norm"].weight, blk.time_norm.weight)
        _pair(hndl_model[f"block_{li}_time_q"].weight, blk.time_q.weight)
        _pair(hndl_model[f"block_{li}_time_k"].weight, blk.time_k.weight)
        _pair(hndl_model[f"block_{li}_time_v"].weight, blk.time_v.weight)
        _pair(hndl_model[f"block_{li}_time_o"].weight, blk.time_o.weight)

        _pair(hndl_model[f"block_{li}_group_norm"].weight, blk.group_norm.weight)
        _pair(hndl_model[f"block_{li}_group_q"].weight, blk.group_q.weight)
        _pair(hndl_model[f"block_{li}_group_k"].weight, blk.group_k.weight)
        _pair(hndl_model[f"block_{li}_group_v"].weight, blk.group_v.weight)
        _pair(hndl_model[f"block_{li}_group_o"].weight, blk.group_o.weight)

        _pair(hndl_model[f"block_{li}_ffn_norm"].weight, blk.ffn_norm.weight)
        _pair(hndl_model[f"block_{li}_ffn"].up.weight, blk.ffn_up.weight)
        _pair(hndl_model[f"block_{li}_ffn"].down.weight, blk.ffn_down.weight)

    _pair(hndl_model["final_norm"].weight, ref_model.final_norm.weight)
    _pair(hndl_model["out_hid"].weight, ref_model.out_block.hidden.weight)
    _pair(hndl_model["out_hid"].bias, ref_model.out_block.hidden.bias)
    _pair(hndl_model["out_proj"].weight, ref_model.out_block.output.weight)
    _pair(hndl_model["out_proj"].bias, ref_model.out_block.output.bias)
    _pair(hndl_model["out_res"].weight, ref_model.out_block.residual.weight)
    _pair(hndl_model["out_res"].bias, ref_model.out_block.residual.bias)

    assert len(pairs) == len(list(hndl_model.parameters()))
    assert len(pairs) == len(list(ref_model.parameters()))
    return pairs


@pytest.mark.parametrize("device", DEVICES)
def test_paper_chronos2_exact_forward_backward_export_and_codegen(device: str):
    source, meta, kwargs = load_recipe("chronos2_tiny")
    plan = resolve(source, **kwargs)
    tol = _tol(device)

    hndl_model = build(plan, device=device, initialization_seed=401)
    ref_model = ReferenceChronos2().to(device)
    param_pairs = _copy_chronos2_weights(hndl_model, ref_model)
    assert sum(p.numel() for p in hndl_model.parameters()) == meta["parameters"]
    assert sum(p.numel() for p in ref_model.parameters()) == meta["parameters"]

    torch.manual_seed(402)
    b = 2
    series_base = torch.randn(b, 4, 8, 8, device=device)
    group_mask = _build_group_mask([[0, 0, 1, 1], [0, 1, 1, 1]], device=device, dtype=series_base.dtype)
    w = torch.randn(b, 4, 9, 16, device=device)

    sh = series_base.clone().requires_grad_()
    sr = series_base.clone().requires_grad_()
    yh = hndl_model(series=sh, group_mask=group_mask)["output"]
    yr = ref_model(sr, group_mask)
    torch.testing.assert_close(yh, yr, **tol)

    (yh * w).sum().backward()
    (yr * w).sum().backward()
    torch.testing.assert_close(sh.grad, sr.grad, **tol)
    for hp, rp in param_pairs:
        assert hp.grad is not None and rp.grad is not None
        torch.testing.assert_close(hp.grad, rp.grad, **tol)

    _assert_prepared_export_and_standalone(plan, hndl_model, {"series": series_base, "group_mask": group_mask}, device)


@pytest.mark.parametrize("device", DEVICES)
def test_paper_chronos2_cross_group_zero_leakage_and_variate_permutation_equivariance(device: str):
    source, _, kwargs = load_recipe("chronos2_tiny")
    plan = resolve(source, **kwargs)
    tol = _tol(device)

    hndl_model = build(plan, device=device, initialization_seed=403).eval()
    torch.manual_seed(404)
    b = 2
    series = torch.randn(b, 4, 8, 8, device=device)
    # Two disjoint multivariate groups: {0, 1} and {2, 3}
    g_mask = _build_group_mask([[0, 0, 1, 1], [0, 0, 1, 1]], device=device, dtype=series.dtype)

    # 1. Exact cross-group zero-leakage Jacobian check
    s_grad = series.clone().requires_grad_()
    q_out = hndl_model(series=s_grad, group_mask=g_mask)["output"]
    w_grp0 = torch.randn(b, 2, 9, 16, device=device)
    (q_out[:, :2] * w_grp0).sum().backward()
    assert s_grad.grad[:, 2:].abs().max().item() == 0.0
    assert s_grad.grad[:, :2].abs().max().item() > 1e-5

    with torch.no_grad():
        base_q = hndl_model(series=series, group_mask=g_mask)["output"]

        # 2. Perturbing group 1 ({2, 3}) has ZERO effect on group 0 ({0, 1})
        s_pert_other = series.clone()
        s_pert_other[:, 2:] += 10.0
        q_pert_other = hndl_model(series=s_pert_other, group_mask=g_mask)["output"]
        torch.testing.assert_close(q_pert_other[:, :2], base_q[:, :2], atol=1e-6, rtol=0.0)
        assert (q_pert_other[:, 2:] - base_q[:, 2:]).abs().max().item() > 1e-2

        # Within-group cross-variate attention IS active: perturbing variate 1 changes variate 0
        s_pert_same = series.clone()
        s_pert_same[:, 1] += 10.0
        q_pert_same = hndl_model(series=s_pert_same, group_mask=g_mask)["output"]
        assert (q_pert_same[:, 0] - base_q[:, 0]).abs().max().item() > 1e-3

        # Univariate mode (4 singleton groups): variate 0 is isolated from variates 1, 2, 3
        u_mask = _build_group_mask([[0, 1, 2, 3], [0, 1, 2, 3]], device=device, dtype=series.dtype)
        q_u_base = hndl_model(series=series, group_mask=u_mask)["output"]
        s_pert_123 = series.clone()
        s_pert_123[:, 1:] += 10.0
        q_u_pert = hndl_model(series=s_pert_123, group_mask=u_mask)["output"]
        torch.testing.assert_close(q_u_pert[:, 0], q_u_base[:, 0], atol=1e-6, rtol=0.0)

        # 3. Exact variate permutation equivariance (NoPE group attention + shared [REG] token)
        perm = torch.tensor([2, 0, 3, 1], device=device, dtype=torch.int64)
        mixed_mask = _build_group_mask([[0, 0, 1, 1], [0, 1, 1, 2]], device=device, dtype=series.dtype)
        q_orig = hndl_model(series=series, group_mask=mixed_mask)["output"]
        q_perm = hndl_model(
            series=series[:, perm],
            group_mask=mixed_mask[:, :, perm][:, :, :, perm],
        )["output"]
        torch.testing.assert_close(q_perm, q_orig[:, perm], **tol)


# ===========================================================================
# 3. CUT3R (Wang et al., CVPR 2025 Highlight, arXiv:2501.12387)
# ===========================================================================


class _RefMultiHeadAttention(nn.Module):
    """Independent textbook multi-head self/cross-attention with bias=True."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.o_proj = nn.Linear(dim, dim, bias=True)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor | None = None) -> torch.Tensor:
        src = q_in if kv_in is None else kv_in
        b, tq, d = q_in.shape
        tk = src.shape[1]
        q = self.q_proj(q_in).view(b, tq, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(src).view(b, tk, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(src).view(b, tk, self.heads, self.head_dim).transpose(1, 2)
        out = _ref_sdpa(q, k, v).transpose(1, 2).reshape(b, tq, d)
        return self.o_proj(out)


class _RefCUT3RBlock(nn.Module):
    """Exact textbook CUT3R dual-stream block:
    1. Image stream (State-Read): 2D RoPE SA (skip_prefix=1) + Cross-Attn(img <- state) + GELU FFN
    2. State stream (State-Write): NoPE SA + Cross-Attn(state <- img) + GELU FFN
    """

    def __init__(self, d: int = 32, heads: int = 4, ffn_dim: int = 64):
        super().__init__()
        self.d = d
        self.heads = heads
        self.head_dim = d // heads

        self.img_sa_norm = nn.LayerNorm(d)
        self.img_q = nn.Linear(d, d, bias=True)
        self.img_k = nn.Linear(d, d, bias=True)
        self.img_v = nn.Linear(d, d, bias=True)
        self.img_o = nn.Linear(d, d, bias=True)

        self.read_q_norm = nn.LayerNorm(d)
        self.read_kv_norm = nn.LayerNorm(d)
        self.state_read = _RefMultiHeadAttention(d, heads)

        self.img_ffn_norm = nn.LayerNorm(d)
        self.img_ffn_up = nn.Linear(d, ffn_dim, bias=True)
        self.img_ffn_down = nn.Linear(ffn_dim, d, bias=True)

        self.state_sa_norm = nn.LayerNorm(d)
        self.state_self_attn = _RefMultiHeadAttention(d, heads)

        self.write_q_norm = nn.LayerNorm(d)
        self.write_kv_norm = nn.LayerNorm(d)
        self.state_write = _RefMultiHeadAttention(d, heads)

        self.state_ffn_norm = nn.LayerNorm(d)
        self.state_ffn_up = nn.Linear(d, ffn_dim, bias=True)
        self.state_ffn_down = nn.Linear(ffn_dim, d, bias=True)

    def forward(self, img: torch.Tensor, st: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t_img, d = img.shape
        in1 = self.img_sa_norm(img)
        iq = _ref_rope_2d_skip_prefix(
            self.img_q(in1).view(b, t_img, self.heads, self.head_dim).transpose(1, 2), 4, 4, skip_prefix=1
        )
        ik = _ref_rope_2d_skip_prefix(
            self.img_k(in1).view(b, t_img, self.heads, self.head_dim).transpose(1, 2), 4, 4, skip_prefix=1
        )
        iv = self.img_v(in1).view(b, t_img, self.heads, self.head_dim).transpose(1, 2)
        img = img + self.img_o(_ref_sdpa(iq, ik, iv).transpose(1, 2).reshape(b, t_img, d))

        img = img + self.state_read(self.read_q_norm(img), self.read_kv_norm(st))
        img = img + self.img_ffn_down(F.gelu(self.img_ffn_up(self.img_ffn_norm(img))))

        st = st + self.state_self_attn(self.state_sa_norm(st))
        st = st + self.state_write(self.write_q_norm(st), self.write_kv_norm(img))
        st = st + self.state_ffn_down(F.gelu(self.state_ffn_up(self.state_ffn_norm(st))))
        return img, st


class ReferenceCUT3R(nn.Module):
    """Independent plain-PyTorch CUT3R (arXiv:2501.12387) reference."""

    def __init__(self, d: int = 32, heads: int = 4, ffn_dim: int = 64):
        super().__init__()
        self.d = d
        self.pose_token = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList([_RefCUT3RBlock(d, heads, ffn_dim) for _ in range(2)])
        self.state_final_norm = nn.LayerNorm(d)
        self.img_final_norm = nn.LayerNorm(d)
        self.pose_fc1 = nn.Linear(d, d)
        self.pose_head = nn.Linear(d, 7)
        self.pts_fc1 = nn.Linear(d, d)
        self.pts_head = nn.Linear(d, 4)

    def forward(self, x: torch.Tensor, state: torch.Tensor) -> dict[str, torch.Tensor]:
        b = x.shape[0]
        img = torch.cat((self.pose_token.expand(b, 1, self.d), x), dim=1)
        st = state
        for blk in self.blocks:
            img, st = blk(img, st)
        state_next = self.state_final_norm(st)
        img_out = self.img_final_norm(img)
        pose = self.pose_head(F.gelu(self.pose_fc1(img_out[:, 0])))
        pts3d = self.pts_head(F.gelu(self.pts_fc1(img_out[:, 1:])))
        return {"state_next": state_next, "pts3d": pts3d, "pose": pose}


def _copy_cut3r_weights(hndl_model, ref_model: ReferenceCUT3R) -> list[tuple[nn.Parameter, nn.Parameter]]:
    pairs: list[tuple[nn.Parameter, nn.Parameter]] = []

    def _pair(hp: nn.Parameter, rp: nn.Parameter) -> None:
        with torch.no_grad():
            rp.copy_(hp)
        pairs.append((hp, rp))

    def _pair_ln(hm, rm) -> None:
        _pair(hm.weight, rm.weight)
        _pair(hm.bias, rm.bias)

    def _pair_lin(hm, rm) -> None:
        _pair(hm.weight, rm.weight)
        _pair(hm.bias, rm.bias)

    def _pair_mha(hm, rm) -> None:
        _pair_lin(hm.q_proj, rm.q_proj)
        _pair_lin(hm.k_proj, rm.k_proj)
        _pair_lin(hm.v_proj, rm.v_proj)
        _pair_lin(hm.o_proj, rm.o_proj)

    _pair(hndl_model["pose_token"].weight, ref_model.pose_token)

    for li, blk in enumerate(ref_model.blocks):
        _pair_ln(hndl_model[f"block_{li}_img_sa_norm"], blk.img_sa_norm)
        _pair_lin(hndl_model[f"block_{li}_img_q"], blk.img_q)
        _pair_lin(hndl_model[f"block_{li}_img_k"], blk.img_k)
        _pair_lin(hndl_model[f"block_{li}_img_v"], blk.img_v)
        _pair_lin(hndl_model[f"block_{li}_img_o"], blk.img_o)

        _pair_ln(hndl_model[f"block_{li}_read_q_norm"], blk.read_q_norm)
        _pair_ln(hndl_model[f"block_{li}_read_kv_norm"], blk.read_kv_norm)
        _pair_mha(hndl_model[f"block_{li}_state_read"], blk.state_read)

        _pair_ln(hndl_model[f"block_{li}_img_ffn_norm"], blk.img_ffn_norm)
        _pair_lin(hndl_model[f"block_{li}_img_ffn"].up, blk.img_ffn_up)
        _pair_lin(hndl_model[f"block_{li}_img_ffn"].down, blk.img_ffn_down)

        _pair_ln(hndl_model[f"block_{li}_state_sa_norm"], blk.state_sa_norm)
        _pair_mha(hndl_model[f"block_{li}_state_self_attn"], blk.state_self_attn)

        _pair_ln(hndl_model[f"block_{li}_write_q_norm"], blk.write_q_norm)
        _pair_ln(hndl_model[f"block_{li}_write_kv_norm"], blk.write_kv_norm)
        _pair_mha(hndl_model[f"block_{li}_state_write"], blk.state_write)

        _pair_ln(hndl_model[f"block_{li}_state_ffn_norm"], blk.state_ffn_norm)
        _pair_lin(hndl_model[f"block_{li}_state_ffn"].up, blk.state_ffn_up)
        _pair_lin(hndl_model[f"block_{li}_state_ffn"].down, blk.state_ffn_down)

    _pair_ln(hndl_model["state_final_norm"], ref_model.state_final_norm)
    _pair_ln(hndl_model["img_final_norm"], ref_model.img_final_norm)
    _pair_lin(hndl_model["pose_fc1"], ref_model.pose_fc1)
    _pair_lin(hndl_model["pose_head"], ref_model.pose_head)
    _pair_lin(hndl_model["pts_fc1"], ref_model.pts_fc1)
    _pair_lin(hndl_model["pts_head"], ref_model.pts_head)

    assert len(pairs) == len(list(hndl_model.parameters()))
    assert len(pairs) == len(list(ref_model.parameters()))
    return pairs


@pytest.mark.parametrize("device", DEVICES)
def test_paper_cut3r_single_step_forward_backward_export_and_codegen(device: str):
    source, meta, kwargs = load_recipe("cut3r_tiny")
    plan = resolve(source, **kwargs)
    tol = _tol(device)

    hndl_model = build(plan, device=device, initialization_seed=501)
    ref_model = ReferenceCUT3R().to(device)
    param_pairs = _copy_cut3r_weights(hndl_model, ref_model)
    assert sum(p.numel() for p in hndl_model.parameters()) == meta["parameters"]
    assert sum(p.numel() for p in ref_model.parameters()) == meta["parameters"]

    torch.manual_seed(502)
    b = 2
    x_base = torch.randn(b, 16, 32, device=device)
    s_base = torch.randn(b, 8, 32, device=device)
    w_s = torch.randn(b, 8, 32, device=device)
    w_pts = torch.randn(b, 16, 4, device=device)
    w_pose = torch.randn(b, 7, device=device)

    xh = x_base.clone().requires_grad_()
    sh = s_base.clone().requires_grad_()
    xr = x_base.clone().requires_grad_()
    sr = s_base.clone().requires_grad_()

    oh = hndl_model(x=xh, state=sh)
    or_ = ref_model(xr, sr)
    for key in ("state_next", "pts3d", "pose"):
        torch.testing.assert_close(oh[key], or_[key], **tol)

    ((oh["state_next"] * w_s).sum() + (oh["pts3d"] * w_pts).sum() + (oh["pose"] * w_pose).sum()).backward()
    ((or_["state_next"] * w_s).sum() + (or_["pts3d"] * w_pts).sum() + (or_["pose"] * w_pose).sum()).backward()

    torch.testing.assert_close(xh.grad, xr.grad, **tol)
    torch.testing.assert_close(sh.grad, sr.grad, **tol)
    for hp, rp in param_pairs:
        assert hp.grad is not None and rp.grad is not None
        torch.testing.assert_close(hp.grad, rp.grad, **tol)

    _assert_prepared_export_and_standalone(plan, hndl_model, {"x": x_base, "state": s_base}, device)


@pytest.mark.parametrize("device", DEVICES)
def test_paper_cut3r_3frame_bptt_rollout_and_state_invariants(device: str):
    source, _, kwargs = load_recipe("cut3r_tiny")
    plan = resolve(source, **kwargs)
    tol = _tol(device)

    hndl_model = build(plan, device=device, initialization_seed=503)
    ref_model = ReferenceCUT3R().to(device)
    param_pairs = _copy_cut3r_weights(hndl_model, ref_model)

    torch.manual_seed(504)
    b, n_frames = 2, 3
    s0_base = torch.randn(b, 8, 32, device=device)
    frames_base = [torch.randn(b, 16, 32, device=device) for _ in range(n_frames)]
    w_pts = [torch.randn(b, 16, 4, device=device) for _ in range(n_frames)]
    w_pose = [torch.randn(b, 7, device=device) for _ in range(n_frames)]
    w_s_final = torch.randn(b, 8, 32, device=device)

    # 1. Exact 3-frame recurrent BPTT forward + backward parity
    s0_h = s0_base.clone().requires_grad_()
    s0_r = s0_base.clone().requires_grad_()
    frames_h = [f.clone().requires_grad_() for f in frames_base]
    frames_r = [f.clone().requires_grad_() for f in frames_base]

    st_h, st_r = s0_h, s0_r
    loss_h = torch.zeros((), device=device)
    loss_r = torch.zeros((), device=device)
    for t in range(n_frames):
        oh = hndl_model(x=frames_h[t], state=st_h)
        or_ = ref_model(frames_r[t], st_r)
        for key in ("state_next", "pts3d", "pose"):
            torch.testing.assert_close(oh[key], or_[key], **tol)
        loss_h = loss_h + (oh["pts3d"] * w_pts[t]).sum() + (oh["pose"] * w_pose[t]).sum()
        loss_r = loss_r + (or_["pts3d"] * w_pts[t]).sum() + (or_["pose"] * w_pose[t]).sum()
        st_h = oh["state_next"]
        st_r = or_["state_next"]

    loss_h = loss_h + (st_h * w_s_final).sum()
    loss_r = loss_r + (st_r * w_s_final).sum()
    loss_h.backward()
    loss_r.backward()

    torch.testing.assert_close(s0_h.grad, s0_r.grad, **tol)
    for t in range(n_frames):
        torch.testing.assert_close(frames_h[t].grad, frames_r[t].grad, **tol)
    for hp, rp in param_pairs:
        assert hp.grad is not None and rp.grad is not None
        torch.testing.assert_close(hp.grad, rp.grad, **tol)

    # 2. Temporal memory propagation across the 3-frame rollout (frame 0 affects frame 2 via state)
    hndl_model.eval()
    with torch.no_grad():
        def _rollout(f0):
            s = s0_base
            out = None
            for f in (f0, frames_base[1], frames_base[2]):
                out = hndl_model(x=f, state=s)
                s = out["state_next"]
            return out

        out_base = _rollout(frames_base[0])
        delta_f0 = torch.randn_like(frames_base[0]) * 3.0
        out_pert = _rollout(frames_base[0] + delta_f0)
        assert (out_pert["pts3d"] - out_base["pts3d"]).abs().max().item() > 1e-4
        assert (out_pert["pose"] - out_base["pose"]).abs().max().item() > 1e-4
        assert (out_pert["state_next"] - out_base["state_next"]).abs().max().item() > 1e-3

        # 3. Persistent state-token permutation invariance (pts3d, pose) & equivariance (state_next)
        perm = torch.tensor([5, 1, 7, 0, 3, 6, 2, 4], device=device, dtype=torch.int64)
        o_orig = hndl_model(x=frames_base[0], state=s0_base)
        o_perm = hndl_model(x=frames_base[0], state=s0_base[:, perm])
        torch.testing.assert_close(o_perm["pts3d"], o_orig["pts3d"], **tol)
        torch.testing.assert_close(o_perm["pose"], o_orig["pose"], **tol)
        torch.testing.assert_close(o_perm["state_next"], o_orig["state_next"][:, perm], **tol)
