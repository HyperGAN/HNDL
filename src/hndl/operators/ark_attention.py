"""Attention Routing Kernel (Ark) hybrid softmax-and-linear attention."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..errors import HNDLError
from ..operator import Arg, Example, Policy, operator
from ._packing import clear_packed_cache, project
from .rms_norm import RMSNorm

_FEATURE_MAPS = ("elu", "relu", "exp")
_ROUTING_MODES = ("learned", "all_kv", "all_recurrent", "periodic", "random")


def _validate(args):
    heads = args["heads"]
    kv_heads = args["kv_heads"]
    if kv_heads > 0 and heads % kv_heads != 0:
        raise HNDLError(
            "E_CONSTRAINT",
            f"ark_attention heads={heads} must be divisible by kv_heads={kv_heads}",
        )


def _relation(s):
    heads = s.args["heads"]
    kv_heads = s.args.get("kv_heads", 0)
    head_dim = s.args.get("head_dim", 0)
    if kv_heads > 0 and heads % kv_heads != 0:
        s.error(
            "E_CONSTRAINT",
            f"ark_attention heads={heads} must be divisible by kv_heads={kv_heads}",
        )
    for port in ("x", "out"):
        shape = s.shape(port)
        if shape is not None and len(shape) == 3 and shape[2] is not None:
            width = shape[2]
            if head_dim == 0 and width % heads != 0:
                s.error(
                    "E_CONSTRAINT",
                    f"ark_attention heads={heads} must divide width D={width} when head_dim=0",
                )
            return


def _is_capturing(device):
    return device.type == "cuda" and torch.cuda.is_current_stream_capturing()


def _log_feature_map(u, feature_map, eps):
    if feature_map == "elu":
        return torch.where(u > 0.0, torch.log1p(u.clamp(min=0.0)), u)
    if feature_map == "relu":
        return torch.log(F.relu(u) + eps)
    return u


def _stable_softmax_lse(log_weights, dim=-1):
    """Autograd-safe normalized weights and log-sum-exp along ``dim``.

    When every entry along ``dim`` is ``-inf``, returns zero weights and
    ``-inf`` log-sum-exp with exact zero gradients and no NaNs in forward or
    backward.
    """
    axis = dim if dim >= 0 else log_weights.ndim + dim
    m = log_weights.max(dim=axis, keepdim=True).values
    has_valid = torch.isfinite(m)
    m_safe = torch.where(has_valid, m, torch.zeros_like(m)).detach()
    valid = torch.isfinite(log_weights)
    shifted = torch.where(valid, log_weights - m_safe, torch.zeros_like(log_weights))
    weights = torch.where(valid, torch.exp(shifted), torch.zeros_like(log_weights))
    z = weights.sum(dim=axis, keepdim=True)
    z_safe = torch.where(has_valid, z, torch.ones_like(z))
    probs = weights / z_safe
    out_log_w = torch.where(
        has_valid,
        m_safe + torch.log(z_safe),
        torch.full_like(m_safe, float("-inf")),
    ).squeeze(axis)
    return probs, out_log_w


def _stable_merge(values, log_weights, dim=-1):
    """Autograd-safe log-space weighted merge along ``dim`` of ``log_weights``.

    ``values`` has shape ``(*S, D_v)`` and ``log_weights`` has shape ``(*S)``.
    When every log-weight along ``dim`` is ``-inf``, returns ``(0, -inf)`` with
    exact zero gradients and no NaNs.
    """
    axis = dim if dim >= 0 else log_weights.ndim + dim
    probs, out_log_w = _stable_softmax_lse(log_weights, dim=axis)
    out_val = (probs.unsqueeze(-1) * values).sum(dim=axis)
    return out_val, out_log_w


def _reference(module):
    """Direct Eq. (3) O(T^2) single-denominator causal hybrid log-score softmax."""

    def run(x):
        b, t, _ = x.shape
        if t == 0 or b == 0:
            return x * 0.0
        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        heads = module.heads
        kv_heads = module.kv_heads
        group_size = heads // kv_heads
        d_k = module.head_dim
        d_v = module.v_head_dim

        q_base = module.q_proj(x)
        k_base = module.k_proj(x)
        v = module.v_proj(x).view(b, t, kv_heads, d_v)

        q_exp = q_base.view(b, t, heads, d_k)
        k_exp = k_base.view(b, t, kv_heads, d_k)
        if module.lora_rank > 0:
            q_lin = (q_base + module.lin_q_up(module.lin_q_down(x))).view(b, t, heads, d_k)
            k_lin = (k_base + module.lin_k_up(module.lin_k_down(x))).view(b, t, kv_heads, d_k)
        else:
            q_lin = q_exp
            k_lin = k_exp

        if module.qk_norm:
            q_exp = module.exp_q_norm(q_exp)
            k_exp = module.exp_k_norm(k_exp)
            q_lin = module.lin_q_norm(q_lin)
            k_lin = module.lin_k_norm(k_lin)

        router_scores = torch.sigmoid(module.router_proj(x.detach()).to(calc_dtype))
        retain = module._compute_routing(router_scores, offset=0)

        q_exp_c = q_exp.to(calc_dtype).view(b, t, kv_heads, group_size, d_k).permute(0, 2, 3, 1, 4)
        k_exp_c = k_exp.to(calc_dtype).permute(0, 2, 1, 3)
        v_c = v.to(calc_dtype).permute(0, 2, 1, 3)

        log_phi_q = _log_feature_map(q_lin.to(calc_dtype), module.feature_map, module.eps)
        log_phi_k = _log_feature_map(k_lin.to(calc_dtype), module.feature_map, module.eps)
        log_phi_q = log_phi_q.view(b, t, kv_heads, group_size, d_k).permute(0, 2, 3, 1, 4)
        log_phi_k = log_phi_k.permute(0, 2, 1, 3)

        scale = 1.0 / math.sqrt(d_k)
        s_exp = torch.matmul(q_exp_c, k_exp_c.unsqueeze(2).transpose(-2, -1)) * scale
        s_lin = torch.logsumexp(
            log_phi_q.unsqueeze(-2) + log_phi_k.unsqueeze(2).unsqueeze(-3),
            dim=-1,
        ) + math.log(scale)

        if module.use_decay:
            log_f = F.logsigmoid(module.f_proj(x).to(calc_dtype)).permute(0, 2, 1)
            cum_l = torch.cumsum(log_f, dim=-1)
            decay = (cum_l.unsqueeze(-1) - cum_l.unsqueeze(-2)).clamp(max=0.0).unsqueeze(2)
            s_exp = s_exp + decay
            s_lin = s_lin + decay

        retain_key = retain.permute(0, 2, 1).unsqueeze(2).unsqueeze(-2)
        s_hybrid = torch.where(retain_key, s_exp, s_lin)

        idx = torch.arange(t, device=x.device)
        causal = (idx[:, None] >= idx[None, :]).view(1, 1, 1, t, t)
        s_hybrid = torch.where(causal, s_hybrid, torch.full_like(s_hybrid, float("-inf")))
        weights = torch.softmax(s_hybrid, dim=-1)
        o = torch.matmul(weights, v_c.unsqueeze(2))
        o = o.permute(0, 3, 1, 2, 4).reshape(b, t, heads, d_v).to(x.dtype)

        g = F.silu(module.g_proj(x)).view(b, t, heads, d_v)
        return module.o_proj((module.o_norm(o) * g).reshape(b, t, heads * d_v))

    return run


@operator(
    "ark_attention",
    identity="ark_attention",
    version=1,
    summary="Attention Routing Kernel (Ark) hybrid softmax-and-linear attention with learned per-KV-head token routing.",
    shape="x[B, T, D] -> out[B, T, D]",
    relation=_relation,
    validate=_validate,
    args={
        "heads": Arg(
            int,
            min=1,
            help="Number of query attention heads; must divide D when head_dim=0.",
        ),
        "kv_heads": Arg(
            int,
            0,
            min=0,
            positional=False,
            help="Number of key/value and routing heads for GQA/MQA; 0 defaults to heads. Must divide heads.",
        ),
        "head_dim": Arg(
            int,
            0,
            min=0,
            positional=False,
            help="Query and key dimension per head; 0 defaults to D // heads.",
        ),
        "v_head_dim": Arg(
            int,
            0,
            min=0,
            positional=False,
            help="Value dimension per head; 0 defaults to head_dim.",
        ),
        "lora_rank": Arg(
            int,
            32,
            min=0,
            positional=False,
            help="Low-rank adapter rank for linear-branch query/key specialization; 0 disables QK LoRA.",
        ),
        "feature_map": Arg(
            str,
            "elu",
            choices=_FEATURE_MAPS,
            positional=False,
            help='Positive linear-branch kernel feature map in log-space: "elu" (1+ELU), "relu", or "exp".',
        ),
        "qk_norm": Arg(
            bool,
            True,
            positional=False,
            help="Apply independent per-head RMSNorm to exponential and linear queries and keys.",
        ),
        "use_decay": Arg(
            bool,
            True,
            positional=False,
            help="Apply a learned per-KV-head unmasked exponential decay gate across both branches.",
        ),
        "threshold": Arg(
            float,
            0.5,
            min=0.0,
            max=1.0,
            exclusive_min=True,
            exclusive_max=True,
            positional=False,
            help="Hard routing threshold tau in (0, 1); tokens with router score > tau use the exponential KV branch.",
        ),
        "target_kv_ratio": Arg(
            float,
            0.1,
            min=0.0,
            max=1.0,
            positional=False,
            help="Target fraction of tokens retained in the KV cache; guides initial cache capacity and budget control.",
        ),
        "chunk_size": Arg(
            int,
            64,
            min=1,
            max=512,
            positional=False,
            help="Chunk length for log-space chunkwise linear-branch evaluation.",
        ),
        "bias": Arg(
            bool,
            False,
            positional=False,
            help="Add learned bias to Q, K, V, output gate, and output projections.",
        ),
        "router_bias": Arg(
            bool,
            False,
            positional=False,
            help="Add learned bias to the per-KV-head router projection.",
        ),
        "eps": Arg(
            float,
            1e-6,
            min=0.0,
            exclusive_min=True,
            positional=False,
            help="Epsilon for RMSNorm layers and the relu feature map.",
        ),
    },
    policies={
        "nope": Policy("sequence.ark_nope@1", {"use_decay": False}),
    },
    reference=_reference,
    examples=[
        Example(
            "ark_attention(4, kv_heads=2, lora_rank=8, chunk_size=16)",
            ("B", 16, 32),
            ("B", 16, 32),
            "GQA Ark attention with learned per-KV-head routing, QK LoRA, and exponential decay.",
        ),
        Example(
            'ark_attention(4, kv_heads=2, lora_rank=8, chunk_size=16, policy="nope")',
            ("B", 16, 32),
            ("B", 16, 32),
            "NoPE Ark attention selecting the built-in nope policy with decay disabled.",
        ),
    ],
    category="sequence",
)
class ArkAttention(nn.Module):
    """Attention Routing Kernel (Ark; arXiv:2612.06276) causal hybrid attention.

    Routes each token independently per KV head ``g in {0, ..., kv_heads - 1}``
    between an exact exponential (softmax / KV-cache) branch and a compressed
    log-space linear (recurrent-state) branch sharing a single causal
    denominator:

    ```text
    r_tilde[t, g] = sigmoid(router_proj(stop_grad(x[t]))[g])
    r[t, g]       = 1 if r_tilde[t, g] > threshold else 0

    s_exp[t, j]   = (q_exp[t] . k_exp[j]) / sqrt(head_dim) + L_g(t) - L_g(j)
    s_lin[t, j]   = logsumexp_d(log_phi(q_lin[t])_d + log_phi(k_lin[j])_d)
                    + L_g(t) - L_g(j) - 0.5 * log(head_dim)
    s[t, j]       = s_exp[t, j] if r[j, g] == 1 else s_lin[t, j]   (j <= t)
    o[t]          = sum_{j <= t} softmax_{j <= t}(s[t, j]) * v[j]
    out[t]        = o_proj(o_norm(o[t]) * silu(g_proj(x[t])))
    ```

    **Axes and grouping.** Input and output tensors have shape ``[B, T, D]``.
    ``heads`` query heads are partitioned evenly into ``kv_heads`` groups
    (``kv_heads=0`` defaults to ``heads``). Each KV group shares its keys,
    values, router decision, and decay trajectory across ``heads // kv_heads``
    query heads. ``head_dim=0`` defaults to ``D // heads`` and ``v_head_dim=0``
    defaults to ``head_dim``.

    **Routing and gradient isolation.** ``router_proj`` operates on
    ``x.detach()`` so language-modeling loss never pushes gradients into the
    router and router supervision never perturbs the backbone. Hard routing
    assigns exact threshold equality (``r_tilde == threshold``) to the linear
    branch (``r = 0``). Use ``configure_routing(mode, ratio=..., period=...)``
    for runtime interventions (``"learned"``, ``"all_kv"``,
    ``"all_recurrent"``, ``"periodic"``, ``"random"``), and
    ``hndl.ark.ark_router_supervision`` with ``ArkBudgetController`` to train
    ``router_proj``.

    **Decay and feature maps.** When ``use_decay=True`` (disabled by
    ``policy="nope"``), ``f_proj`` produces per-KV-head log-decay steps
    ``log_f = logsigmoid(f_proj(x))`` accumulated on the full unmasked timeline
    ``L_g(t) = cumsum(log_f)``. Linear-branch queries and keys optionally add a
    zero-initialized low-rank residual (``lora_rank > 0``), undergo independent
    per-head RMSNorm when ``qk_norm=True``, and map to log-space via ``"elu"``
    (exact ``log(1 + ELU(u))``), ``"relu"`` (``log(relu(u) + eps)``), or
    ``"exp"`` (``u``).

    **Chunkwise evaluation and incremental cache.** In ``forward()``, retained
    keys are packed per ``(b, g)`` in eager mode (or evaluated with static
    shapes under ``torch.compile`` / CUDA graph capture), compressed keys are
    evaluated with a log-space chunkwise recurrence of length ``chunk_size``,
    and both branches are combined in log-space. With an ``InferenceCache``,
    only retained tokens occupy KV slots (initially sized from
    ``target_kv_ratio * max_seq_len`` and grown transparently up to
    ``max_seq_len`` when needed), while compressed tokens update the constant-
    size recurrent state ``(v_mean, log_z)``.

    **Parameters.** Submodules are standard ``nn.Linear`` and ``RMSNorm``
    layers: ``q_proj``, ``k_proj``, ``v_proj``, optional ``lin_q_down``,
    ``lin_q_up``, ``lin_k_down``, ``lin_k_up``, optional ``exp_q_norm``,
    ``exp_k_norm``, ``lin_q_norm``, ``lin_k_norm``, ``router_proj``, optional
    ``f_proj`` (bias initialized to ``+2.0``), ``o_norm``, ``g_proj``, and
    ``o_proj``.
    """

    _supports_inference_cache = True

    def __init__(
        self,
        heads,
        kv_heads=0,
        head_dim=0,
        v_head_dim=0,
        lora_rank=32,
        feature_map="elu",
        qk_norm=True,
        use_decay=True,
        threshold=0.5,
        target_kv_ratio=0.1,
        chunk_size=64,
        bias=False,
        router_bias=False,
        eps=1e-6,
        *,
        D,
    ):
        super().__init__()
        self.heads = int(heads)
        self.D = int(D)
        self.kv_heads = int(kv_heads) if kv_heads > 0 else self.heads
        if self.heads % self.kv_heads != 0:
            raise HNDLError(
                "E_CONSTRAINT",
                f"ark_attention heads={self.heads} must be divisible by kv_heads={self.kv_heads}",
            )
        if head_dim == 0:
            if self.D % self.heads != 0:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"ark_attention heads={self.heads} must divide width D={self.D} when head_dim=0",
                )
            self.head_dim = self.D // self.heads
        else:
            self.head_dim = int(head_dim)
        self.v_head_dim = int(v_head_dim) if v_head_dim > 0 else self.head_dim
        self.lora_rank = int(lora_rank)
        self.feature_map = str(feature_map)
        if self.feature_map not in _FEATURE_MAPS:
            raise HNDLError(
                "E_ARGUMENT",
                f"feature_map must be one of {', '.join(_FEATURE_MAPS)}",
            )
        self.qk_norm = bool(qk_norm)
        self.use_decay = bool(use_decay)
        self.threshold = float(threshold)
        if not (0.0 < self.threshold < 1.0):
            raise HNDLError("E_ARGUMENT", "threshold must be strictly between 0.0 and 1.0")
        self.target_kv_ratio = float(target_kv_ratio)
        if not (0.0 <= self.target_kv_ratio <= 1.0):
            raise HNDLError("E_ARGUMENT", "target_kv_ratio must be in [0.0, 1.0]")
        self.chunk_size = int(chunk_size)
        if self.chunk_size < 1:
            raise HNDLError("E_ARGUMENT", "chunk_size must be >= 1")
        self.bias = bool(bias)
        self.router_bias = bool(router_bias)
        self.eps = float(eps)
        if self.eps <= 0.0:
            raise HNDLError("E_ARGUMENT", "eps must be > 0.0")

        q_dim = self.heads * self.head_dim
        k_dim = self.kv_heads * self.head_dim
        v_dim = self.kv_heads * self.v_head_dim
        o_dim = self.heads * self.v_head_dim

        self.q_proj = nn.Linear(self.D, q_dim, bias=self.bias)
        self.k_proj = nn.Linear(self.D, k_dim, bias=self.bias)
        self.v_proj = nn.Linear(self.D, v_dim, bias=self.bias)

        if self.lora_rank > 0:
            self.lin_q_down = nn.Linear(self.D, self.lora_rank, bias=False)
            self.lin_q_up = nn.Linear(self.lora_rank, q_dim, bias=False)
            self.lin_k_down = nn.Linear(self.D, self.lora_rank, bias=False)
            self.lin_k_up = nn.Linear(self.lora_rank, k_dim, bias=False)
            nn.init.zeros_(self.lin_q_up.weight)
            nn.init.zeros_(self.lin_k_up.weight)
        else:
            self.lin_q_down = None
            self.lin_q_up = None
            self.lin_k_down = None
            self.lin_k_up = None

        if self.qk_norm:
            self.exp_q_norm = RMSNorm(eps=self.eps, affine=True, D=self.head_dim)
            self.exp_k_norm = RMSNorm(eps=self.eps, affine=True, D=self.head_dim)
            self.lin_q_norm = RMSNorm(eps=self.eps, affine=True, D=self.head_dim)
            self.lin_k_norm = RMSNorm(eps=self.eps, affine=True, D=self.head_dim)
        else:
            self.exp_q_norm = None
            self.exp_k_norm = None
            self.lin_q_norm = None
            self.lin_k_norm = None

        self.router_proj = nn.Linear(self.D, self.kv_heads, bias=self.router_bias)

        if self.use_decay:
            self.f_proj = nn.Linear(self.D, self.kv_heads, bias=True)
            nn.init.constant_(self.f_proj.bias, 2.0)
        else:
            self.f_proj = None

        self.o_norm = RMSNorm(eps=self.eps, affine=True, D=self.v_head_dim)
        self.g_proj = nn.Linear(self.D, o_dim, bias=self.bias)
        self.o_proj = nn.Linear(o_dim, self.D, bias=self.bias)

        self._routing_mode = "learned"
        self._routing_ratio = None
        self._routing_period = None

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        if getattr(self, "_hndl_packing", False):
            clear_packed_cache(self)
        return result

    def configure_routing(self, mode="learned", *, ratio=None, period=None):
        """Select the runtime token-routing policy without modifying weights.

        Supported modes: ``"learned"``, ``"all_kv"``, ``"all_recurrent"``,
        ``"periodic"``, and ``"random"``.
        """
        if not isinstance(mode, str) or mode not in _ROUTING_MODES:
            raise HNDLError(
                "E_ARGUMENT",
                f"routing mode must be one of {', '.join(_ROUTING_MODES)}, got {mode!r}",
            )
        if ratio is not None:
            if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not math.isfinite(ratio):
                raise HNDLError("E_ARGUMENT", "routing ratio must be a finite float in [0.0, 1.0]")
            ratio = float(ratio)
            if not (0.0 <= ratio <= 1.0):
                raise HNDLError("E_ARGUMENT", "routing ratio must be in [0.0, 1.0]")
        if period is not None:
            if isinstance(period, bool) or not isinstance(period, int) or period < 1:
                raise HNDLError("E_ARGUMENT", "routing period must be a positive integer")
        if mode == "periodic" and ratio is not None and period is not None:
            raise HNDLError(
                "E_ARGUMENT",
                "specify either ratio or period for periodic routing, not both",
            )
        self._routing_mode = mode
        self._routing_ratio = ratio
        self._routing_period = period
        return self

    def _compute_routing(self, router_scores, offset=0):
        b, t, g = router_scores.shape
        mode = self._routing_mode
        if mode == "learned":
            return router_scores > self.threshold
        if mode == "all_kv":
            return torch.ones((b, t, g), dtype=torch.bool, device=router_scores.device)
        if mode == "all_recurrent":
            return torch.zeros((b, t, g), dtype=torch.bool, device=router_scores.device)
        if mode == "periodic":
            if self._routing_period is not None:
                period = self._routing_period
            else:
                ratio = self.target_kv_ratio if self._routing_ratio is None else self._routing_ratio
                if ratio <= 0.0:
                    return torch.zeros((b, t, g), dtype=torch.bool, device=router_scores.device)
                if ratio >= 1.0:
                    return torch.ones((b, t, g), dtype=torch.bool, device=router_scores.device)
                period = max(1, round(1.0 / ratio))
            positions = torch.arange(offset, offset + t, device=router_scores.device)
            return (positions % period == 0).view(1, t, 1).expand(b, t, g)
        # mode == "random"
        ratio = self.target_kv_ratio if self._routing_ratio is None else self._routing_ratio
        if ratio <= 0.0:
            return torch.zeros((b, t, g), dtype=torch.bool, device=router_scores.device)
        if ratio >= 1.0:
            return torch.ones((b, t, g), dtype=torch.bool, device=router_scores.device)
        return torch.rand((b, t, g), device=router_scores.device) < ratio

    def _project_inputs(self, x, calc_dtype, offset=0):
        b, t, _ = x.shape
        q_base, k_base, v_raw = project(self, x, ("q_proj", "k_proj", "v_proj"))
        v = v_raw.view(b, t, self.kv_heads, self.v_head_dim)

        q_exp = q_base.view(b, t, self.heads, self.head_dim)
        k_exp = k_base.view(b, t, self.kv_heads, self.head_dim)
        if self.lora_rank > 0:
            q_lin = (q_base + self.lin_q_up(self.lin_q_down(x))).view(b, t, self.heads, self.head_dim)
            k_lin = (k_base + self.lin_k_up(self.lin_k_down(x))).view(b, t, self.kv_heads, self.head_dim)
        else:
            q_lin = q_exp
            k_lin = k_exp

        if self.qk_norm:
            q_exp = self.exp_q_norm(q_exp)
            k_exp = self.exp_k_norm(k_exp)
            q_lin = self.lin_q_norm(q_lin)
            k_lin = self.lin_k_norm(k_lin)

        router_scores = torch.sigmoid(self.router_proj(x.detach()).to(calc_dtype))
        retain = self._compute_routing(router_scores, offset=offset)

        log_phi_q = _log_feature_map(q_lin.to(calc_dtype), self.feature_map, self.eps)
        log_phi_k = _log_feature_map(k_lin.to(calc_dtype), self.feature_map, self.eps)

        if self.use_decay:
            log_f = F.logsigmoid(self.f_proj(x).to(calc_dtype))
        else:
            log_f = None

        return q_exp, k_exp, q_lin, k_lin, v, log_phi_q, log_phi_k, log_f, router_scores, retain

    def _exp_branch_packed(self, q_exp, k_exp, v, retain, cum_l):
        """Eager packed exponential attention over retained keys per (b, g)."""
        b, g, m, t, d_k = q_exp.shape
        d_v = v.shape[-1]
        device = q_exp.device
        dtype = q_exp.dtype

        c = retain.to(torch.int32).cumsum(dim=-1)  # [B, G, T]
        max_n = int(c[..., -1].max().item())
        if max_n == 0:
            o_exp = torch.zeros((b, g, m, t, d_v), device=device, dtype=dtype)
            log_z_exp = torch.full((b, g, m, t), float("-inf"), device=device, dtype=dtype)
            return o_exp, log_z_exp

        pos = torch.arange(t, device=device, dtype=torch.long).view(1, 1, t).expand(b, g, t)
        slot = torch.where(retain, (c - 1).to(torch.long), torch.full_like(pos, max_n))
        gather_idx = torch.zeros((b, g, max_n + 1), device=device, dtype=torch.long)
        gather_idx.scatter_(2, slot, pos)
        gather_idx = gather_idx[:, :, :max_n]

        k_pack = torch.gather(k_exp, 2, gather_idx.unsqueeze(-1).expand(b, g, max_n, d_k))
        v_pack = torch.gather(v, 2, gather_idx.unsqueeze(-1).expand(b, g, max_n, d_v))

        scale = 1.0 / math.sqrt(d_k)
        logits = torch.matmul(q_exp, k_pack.unsqueeze(2).transpose(-2, -1)) * scale
        if cum_l is not None:
            l_pack = torch.gather(cum_l, 2, gather_idx)
            decay_exp = (cum_l.unsqueeze(-1) - l_pack.unsqueeze(-2)).clamp(max=0.0).unsqueeze(2)
            logits = logits + decay_exp

        slot_idx = torch.arange(max_n, device=device, dtype=torch.int32).view(1, 1, 1, 1, max_n)
        valid_exp = slot_idx < c.unsqueeze(2).unsqueeze(-1)
        logits = torch.where(valid_exp, logits, torch.full_like(logits, float("-inf")))

        probs_exp, log_z_exp = _stable_softmax_lse(logits, dim=-1)
        o_exp = torch.matmul(probs_exp, v_pack.unsqueeze(2))
        return o_exp, log_z_exp

    def _exp_branch_static(self, q_exp, k_exp, v, retain, cum_l):
        """Static-shape masked exponential attention for torch.compile / CUDA graphs."""
        b, g, m, t, d_k = q_exp.shape
        device = q_exp.device
        scale = 1.0 / math.sqrt(d_k)

        logits = torch.matmul(q_exp, k_exp.unsqueeze(2).transpose(-2, -1)) * scale
        if cum_l is not None:
            decay_exp = (cum_l.unsqueeze(-1) - cum_l.unsqueeze(-2)).clamp(max=0.0).unsqueeze(2)
            logits = logits + decay_exp

        idx = torch.arange(t, device=device)
        causal = (idx[:, None] >= idx[None, :]).view(1, 1, 1, t, t)
        valid_exp = causal & retain.unsqueeze(2).unsqueeze(-2)
        logits = torch.where(valid_exp, logits, torch.full_like(logits, float("-inf")))

        probs_exp, log_z_exp = _stable_softmax_lse(logits, dim=-1)
        o_exp = torch.matmul(probs_exp, v.unsqueeze(2))
        return o_exp, log_z_exp

    def _linear_branch(self, log_phi_q, log_phi_k, v, retain, log_f, v_mean=None, log_z=None):
        """Log-space chunkwise recurrence (Algorithms 4-6)."""
        b, g, m, t, d_k = log_phi_q.shape
        d_v = v.shape[-1]
        device = log_phi_q.device
        dtype = log_phi_q.dtype
        neg_inf = float("-inf")
        log_inv_sqrt_dk = -0.5 * math.log(d_k)
        return_state = v_mean is not None or log_z is not None

        v_mean_cur = (
            torch.zeros((b, g, d_k, d_v), device=device, dtype=dtype)
            if v_mean is None
            else v_mean
        )
        log_z_cur = (
            torch.full((b, g, d_k), neg_inf, device=device, dtype=dtype)
            if log_z is None
            else log_z
        )
        has_incoming = log_z is not None

        chunk_size = self.chunk_size
        o_chunks = []
        lz_chunks = []

        for start in range(0, t, chunk_size):
            end = min(start + chunk_size, t)
            clen = end - start

            lq_c = log_phi_q[:, :, :, start:end, :]
            lk_c = log_phi_k[:, :, start:end, :]
            v_c = v[:, :, start:end, :]
            ret_c = retain[:, :, start:end]

            if log_f is not None:
                lf_c = log_f[:, :, start:end]
                e_c = torch.cumsum(lf_c, dim=-1)
                delta_c = (e_c.unsqueeze(-1) - e_c.unsqueeze(-2)).clamp(max=0.0)
                lam_c = (e_c[..., -1:] - e_c).clamp(max=0.0)
                chunk_decay = e_c[..., -1]
            else:
                e_c = None
                delta_c = None
                lam_c = None
                chunk_decay = None

            # Intra-chunk local log-scores A_{t, j} and local output.
            a_raw = torch.logsumexp(
                lq_c.unsqueeze(-2) + lk_c.unsqueeze(2).unsqueeze(-3),
                dim=-1,
            )
            if delta_c is not None:
                a_raw = a_raw + delta_c.unsqueeze(2)
            idx = torch.arange(clen, device=device)
            causal_c = (idx[:, None] >= idx[None, :]).view(1, 1, 1, clen, clen)
            valid_jk = causal_c & (~ret_c).unsqueeze(2).unsqueeze(-2)
            a_masked = torch.where(valid_jk, a_raw, torch.full_like(a_raw, neg_inf))
            probs_intra, log_z_intra = _stable_softmax_lse(a_masked, dim=-1)
            o_intra = torch.matmul(probs_intra, v_c.unsqueeze(2))

            if start == 0 and not has_incoming:
                o_lin_c = o_intra
                log_z_lin_raw_c = log_z_intra
            else:
                log_w_inter = lq_c + log_z_cur.unsqueeze(2).unsqueeze(3)
                if e_c is not None:
                    log_w_inter = log_w_inter + e_c.unsqueeze(2).unsqueeze(-1)
                probs_inter, log_z_inter = _stable_softmax_lse(log_w_inter, dim=-1)
                o_inter = torch.matmul(probs_inter, v_mean_cur.unsqueeze(2))
                o_lin_c, log_z_lin_raw_c = _stable_merge(
                    torch.stack((o_inter, o_intra), dim=0),
                    torch.stack((log_z_inter, log_z_intra), dim=0),
                    dim=0,
                )

            o_chunks.append(o_lin_c)
            lz_chunks.append(log_z_lin_raw_c + log_inv_sqrt_dk)

            if end < t or return_state:
                lk_end = lk_c if lam_c is None else (lk_c + lam_c.unsqueeze(-1))
                lk_end = torch.where(ret_c.unsqueeze(-1), torch.full_like(lk_end, neg_inf), lk_end)
                probs_loc, log_z_loc = _stable_softmax_lse(lk_end, dim=-2)
                v_bar_loc = torch.matmul(probs_loc.transpose(-2, -1), v_c)

                log_z_decayed = (
                    log_z_cur if chunk_decay is None else (log_z_cur + chunk_decay.unsqueeze(-1))
                )
                v_mean_cur, log_z_cur = _stable_merge(
                    torch.stack((v_mean_cur, v_bar_loc), dim=0),
                    torch.stack((log_z_decayed, log_z_loc), dim=0),
                    dim=0,
                )

        o_lin = o_chunks[0] if len(o_chunks) == 1 else torch.cat(o_chunks, dim=3)
        log_z_lin = lz_chunks[0] if len(lz_chunks) == 1 else torch.cat(lz_chunks, dim=3)
        return o_lin, log_z_lin, v_mean_cur, log_z_cur

    def _ensure_kv_capacity(self, state, cache, needed):
        kv_cap = state.tensors["kv_k"].shape[2]
        if needed <= kv_cap:
            return
        new_cap = min(cache.max_seq_len, max(needed, kv_cap * 2))
        keys = ("kv_k", "kv_v", "kv_pos", "kv_log_f") if self.use_decay else ("kv_k", "kv_v", "kv_pos")
        for key in keys:
            old = state.tensors[key]
            shape = list(old.shape)
            shape[2] = new_cap
            buf = torch.zeros(shape, device=old.device, dtype=old.dtype)
            buf[:, :, :kv_cap].copy_(old)
            state.tensors[key] = buf

    def _init_cache_state(self, state, cache, batch, device, x_dtype, calc_dtype):
        g = self.kv_heads
        d_k = self.head_dim
        d_v = self.v_head_dim
        kv_cap = (
            min(cache.max_seq_len, max(1, math.ceil(self.target_kv_ratio * cache.max_seq_len)))
            if self.target_kv_ratio > 0.0
            else cache.max_seq_len
        )
        state.tensors["v_mean"] = torch.zeros((batch, g, d_k, d_v), device=device, dtype=calc_dtype)
        state.tensors["log_z"] = torch.full((batch, g, d_k), float("-inf"), device=device, dtype=calc_dtype)
        if self.use_decay:
            state.tensors["cum_log_f"] = torch.zeros((batch, g), device=device, dtype=calc_dtype)
        state.tensors["kv_k"] = torch.zeros((batch, g, kv_cap, d_k), device=device, dtype=x_dtype)
        state.tensors["kv_v"] = torch.zeros((batch, g, kv_cap, d_v), device=device, dtype=x_dtype)
        if self.use_decay:
            state.tensors["kv_log_f"] = torch.zeros((batch, g, kv_cap), device=device, dtype=calc_dtype)
        state.tensors["kv_pos"] = torch.zeros((batch, g, kv_cap), device=device, dtype=torch.int32)
        state.tensors["kv_len"] = torch.zeros((batch, g), device=device, dtype=torch.int32)

    def _forward_cached(self, x, cache, node_id):
        state = cache._node(self, node_id, x, f"ark_attention:{self.use_decay}")
        b, t, _ = x.shape
        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        if "v_mean" not in state.tensors:
            self._init_cache_state(state, cache, b, x.device, x.dtype, calc_dtype)

        offset = state.position
        g = self.kv_heads
        m = self.heads // g
        d_k = self.head_dim
        d_v = self.v_head_dim
        scale = 1.0 / math.sqrt(d_k)
        log_inv_sqrt_dk = -0.5 * math.log(d_k)

        q_exp, k_exp, _, _, v, log_phi_q, log_phi_k, log_f, _, retain = self._project_inputs(
            x, calc_dtype, offset=offset
        )

        v_mean = state.tensors["v_mean"]
        log_z = state.tensors["log_z"]
        kv_len = state.tensors["kv_len"]

        if t == 1:
            # Fast single-token decode path (Algorithms 7-8).
            q_exp_c = q_exp[:, 0].to(calc_dtype).view(b, g, m, d_k)
            k_exp_0 = k_exp[:, 0]                  # [B, G, d_k] (x.dtype)
            v_0 = v[:, 0]                          # [B, G, d_v] (x.dtype)
            v_0_c = v_0.to(calc_dtype)
            lq_0 = log_phi_q[:, 0].view(b, g, m, d_k)
            lk_0 = log_phi_k[:, 0]                 # [B, G, d_k]
            ret_0 = retain[:, 0]                   # [B, G]

            if self.use_decay:
                lf_0 = log_f[:, 0]                 # [B, G]
                cum_log_f = state.tensors["cum_log_f"]
                cum_log_f.add_(lf_0)
                log_z.add_(lf_0.unsqueeze(-1))
            else:
                cum_log_f = None

            # Update recurrent state only for compressed (r == 0) slots via vectorized masking (zero sync).
            new_v = v_0_c.unsqueeze(-2).expand_as(v_mean)
            merged_v, merged_lz = _stable_merge(
                torch.stack((v_mean, new_v), dim=0),
                torch.stack((log_z, lk_0), dim=0),
                dim=0,
            )
            use_lin = (~ret_0).unsqueeze(-1)
            v_mean.copy_(torch.where(use_lin.unsqueeze(-1), merged_v, v_mean))
            log_z.copy_(torch.where(use_lin, merged_lz, log_z))

            # Conditionally append retained (r == 1) slots into KV buffers without .nonzero() syncs.
            kv_cap = state.tensors["kv_k"].shape[2]
            if self._routing_mode != "all_recurrent":
                if offset + 1 > kv_cap and kv_cap < cache.max_seq_len:
                    if x.is_cuda:
                        # Grow KV capacity proactively on CUDA (O(log T) resizes, zero host sync).
                        self._ensure_kv_capacity(state, cache, offset + 1)
                        kv_cap = state.tensors["kv_k"].shape[2]
                    else:
                        needed = int((kv_len + ret_0.to(torch.int32)).max().item())
                        if needed > kv_cap:
                            self._ensure_kv_capacity(state, cache, needed)
                            kv_cap = state.tensors["kv_k"].shape[2]
                slots_l = kv_len.to(torch.long).clamp(max=kv_cap - 1)
                idx_k = slots_l.unsqueeze(-1).unsqueeze(-1).expand(b, g, 1, d_k)
                idx_v = slots_l.unsqueeze(-1).unsqueeze(-1).expand(b, g, 1, d_v)
                ret_m = ret_0.unsqueeze(-1).unsqueeze(-1)
                kv_k = state.tensors["kv_k"]
                kv_v = state.tensors["kv_v"]
                kv_k.scatter_(2, idx_k, torch.where(ret_m, k_exp_0.unsqueeze(2), kv_k.gather(2, idx_k)))
                kv_v.scatter_(2, idx_v, torch.where(ret_m, v_0.unsqueeze(2), kv_v.gather(2, idx_v)))
                idx_s = slots_l.unsqueeze(-1)
                ret_s = ret_0.unsqueeze(-1)
                if self.use_decay:
                    kv_lf_buf = state.tensors["kv_log_f"]
                    kv_lf_buf.scatter_(
                        2, idx_s, torch.where(ret_s, cum_log_f.unsqueeze(2), kv_lf_buf.gather(2, idx_s))
                    )
                kv_pos_buf = state.tensors["kv_pos"]
                pos_val = torch.full((b, g, 1), offset, device=x.device, dtype=torch.int32)
                kv_pos_buf.scatter_(2, idx_s, torch.where(ret_s, pos_val, kv_pos_buf.gather(2, idx_s)))
                kv_len.add_(ret_0.to(torch.int32))

            # Linear readout.
            log_w_lin = lq_0 + log_z.unsqueeze(2)
            probs_lin, log_z_lin_raw = _stable_softmax_lse(log_w_lin, dim=-1)
            o_lin = torch.matmul(probs_lin.unsqueeze(-2), v_mean.unsqueeze(2)).squeeze(-2)
            log_z_lin = log_z_lin_raw + log_inv_sqrt_dk

            # Exponential readout from retained KV cache (bounded statically on CPU; zero sync).
            if self._routing_mode == "all_recurrent":
                o_exp = torch.zeros_like(o_lin)
                log_z_exp = torch.full_like(log_z_lin, float("-inf"))
            else:
                read_len = min(offset + 1, kv_cap) if x.is_cuda else int(kv_len.max().item())
                if read_len == 0:
                    o_exp = torch.zeros_like(o_lin)
                    log_z_exp = torch.full_like(log_z_lin, float("-inf"))
                else:
                    k_cached = state.tensors["kv_k"][:, :, :read_len].to(calc_dtype)
                    v_cached = state.tensors["kv_v"][:, :, :read_len].to(calc_dtype)
                    logits = (
                        torch.matmul(q_exp_c.unsqueeze(-2), k_cached.unsqueeze(2).transpose(-2, -1)).squeeze(-2)
                        * scale
                    )
                    if self.use_decay:
                        kv_lf = state.tensors["kv_log_f"][:, :, :read_len]
                        decay_exp = (cum_log_f.unsqueeze(-1) - kv_lf).clamp(max=0.0).unsqueeze(2)
                        logits = logits + decay_exp
                    slot_idx = torch.arange(read_len, device=x.device, dtype=torch.int32).view(1, 1, 1, read_len)
                    valid_exp = slot_idx < kv_len.unsqueeze(2).unsqueeze(-1)
                    logits = torch.where(valid_exp, logits, torch.full_like(logits, float("-inf")))
                    probs_exp, log_z_exp = _stable_softmax_lse(logits, dim=-1)
                    o_exp = torch.matmul(probs_exp.unsqueeze(-2), v_cached.unsqueeze(2)).squeeze(-2)

            o, _ = _stable_merge(
                torch.stack((o_lin, o_exp), dim=0),
                torch.stack((log_z_lin, log_z_exp), dim=0),
                dim=0,
            )
            o = o.reshape(b, 1, self.heads, d_v).to(x.dtype)
        else:
            # Multi-token cached prefill / chunked continuation.
            q_exp_c = q_exp.to(calc_dtype).view(b, t, g, m, d_k).permute(0, 2, 3, 1, 4)
            v_c = v.to(calc_dtype).permute(0, 2, 1, 3)
            lq_c = log_phi_q.view(b, t, g, m, d_k).permute(0, 2, 3, 1, 4)
            lk_c = log_phi_k.permute(0, 2, 1, 3)
            ret_g = retain.permute(0, 2, 1)  # [B, G, T]

            if self.use_decay:
                lf_g = log_f.permute(0, 2, 1)  # [B, G, T]
                cum_log_f = state.tensors["cum_log_f"]
                cum_l = cum_log_f.unsqueeze(-1) + torch.cumsum(lf_g, dim=-1)
            else:
                lf_g = None
                cum_l = None

            o_lin, log_z_lin, v_mean_new, log_z_new = self._linear_branch(
                lq_c, lk_c, v_c, ret_g, lf_g, v_mean=v_mean, log_z=log_z
            )
            v_mean.copy_(v_mean_new)
            log_z.copy_(log_z_new)

            c_new = ret_g.to(torch.int32).cumsum(dim=-1)
            old_len = kv_len.clone()
            new_len = old_len + c_new[..., -1]
            max_total = int(new_len.max().item())

            if max_total == 0:
                o_exp = torch.zeros_like(o_lin)
                log_z_exp = torch.full_like(log_z_lin, float("-inf"))
            else:
                self._ensure_kv_capacity(state, cache, max_total)
                ret_b, ret_h, ret_t = ret_g.nonzero(as_tuple=True)
                if ret_b.numel() > 0:
                    dst_slot = (old_len[ret_b, ret_h] + c_new[ret_b, ret_h, ret_t] - 1).to(torch.long)
                    state.tensors["kv_k"][ret_b, ret_h, dst_slot] = k_exp[ret_b, ret_t, ret_h]
                    state.tensors["kv_v"][ret_b, ret_h, dst_slot] = v[ret_b, ret_t, ret_h]
                    if self.use_decay:
                        state.tensors["kv_log_f"][ret_b, ret_h, dst_slot] = cum_l[ret_b, ret_h, ret_t]
                    state.tensors["kv_pos"][ret_b, ret_h, dst_slot] = (offset + ret_t).to(torch.int32)
                kv_len.copy_(new_len)

                k_cached = state.tensors["kv_k"][:, :, :max_total].to(calc_dtype)
                v_cached = state.tensors["kv_v"][:, :, :max_total].to(calc_dtype)
                logits = torch.matmul(q_exp_c, k_cached.unsqueeze(2).transpose(-2, -1)) * scale
                if self.use_decay:
                    kv_lf = state.tensors["kv_log_f"][:, :, :max_total]
                    decay_exp = (cum_l.unsqueeze(-1) - kv_lf.unsqueeze(-2)).clamp(max=0.0).unsqueeze(2)
                    logits = logits + decay_exp
                c_total = old_len.unsqueeze(-1) + c_new
                slot_idx = torch.arange(max_total, device=x.device, dtype=torch.int32).view(1, 1, 1, 1, max_total)
                valid_exp = slot_idx < c_total.unsqueeze(2).unsqueeze(-1)
                logits = torch.where(valid_exp, logits, torch.full_like(logits, float("-inf")))
                probs_exp, log_z_exp = _stable_softmax_lse(logits, dim=-1)
                o_exp = torch.matmul(probs_exp, v_cached.unsqueeze(2))

            if self.use_decay:
                state.tensors["cum_log_f"].copy_(cum_l[..., -1])

            o, _ = _stable_merge(
                torch.stack((o_lin, o_exp), dim=0),
                torch.stack((log_z_lin, log_z_exp), dim=0),
                dim=0,
            )
            o = o.permute(0, 3, 1, 2, 4).reshape(b, t, self.heads, d_v).to(x.dtype)

        gate = F.silu(self.g_proj(x)).view(b, t, self.heads, d_v)
        out = self.o_proj((self.o_norm(o) * gate).reshape(b, t, self.heads * d_v))
        state.position += t
        return out

    def forward(self, x, *, cache=None, node_id=None):
        if cache is not None:
            return self._forward_cached(x, cache, node_id)
        b, t, _ = x.shape
        if t == 0 or b == 0:
            return x * 0.0

        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        g = self.kv_heads
        m = self.heads // g
        d_k = self.head_dim
        d_v = self.v_head_dim

        q_exp, k_exp, q_lin, k_lin, v, log_phi_q, log_phi_k, log_f, router_scores, retain = (
            self._project_inputs(x, calc_dtype, offset=0)
        )

        collector = getattr(self, "_hndl_ark_collector", None)
        if collector is not None and torch.is_grad_enabled():
            collector.record(
                self, x, q_exp, k_exp, log_phi_q, log_phi_k, log_f, router_scores, self.threshold
            )

        q_exp_c = q_exp.to(calc_dtype).view(b, t, g, m, d_k).permute(0, 2, 3, 1, 4)
        k_exp_c = k_exp.to(calc_dtype).permute(0, 2, 1, 3)
        v_c = v.to(calc_dtype).permute(0, 2, 1, 3)
        lq_c = log_phi_q.view(b, t, g, m, d_k).permute(0, 2, 3, 1, 4)
        lk_c = log_phi_k.permute(0, 2, 1, 3)
        ret_g = retain.permute(0, 2, 1)  # [B, G, T]

        if self.use_decay:
            lf_g = log_f.permute(0, 2, 1)  # [B, G, T]
            cum_l = torch.cumsum(lf_g, dim=-1)
        else:
            lf_g = None
            cum_l = None

        if x.is_cuda or torch.compiler.is_compiling() or _is_capturing(x.device):
            o_exp, log_z_exp = self._exp_branch_static(q_exp_c, k_exp_c, v_c, ret_g, cum_l)
        else:
            o_exp, log_z_exp = self._exp_branch_packed(q_exp_c, k_exp_c, v_c, ret_g, cum_l)

        o_lin, log_z_lin, _, _ = self._linear_branch(lq_c, lk_c, v_c, ret_g, lf_g)

        o, _ = _stable_merge(
            torch.stack((o_lin, o_exp), dim=0),
            torch.stack((log_z_lin, log_z_exp), dim=0),
            dim=0,
        )
        o = o.permute(0, 3, 1, 2, 4).reshape(b, t, self.heads, d_v).to(x.dtype)

        gate = F.silu(self.g_proj(x)).view(b, t, self.heads, d_v)
        out = self.o_proj((self.o_norm(o) * gate).reshape(b, t, self.heads * d_v))

        if torch.is_grad_enabled():
            # Exact zero-gradient anchors keep router_proj and inactive branch
            # parameters participating with 0.0 gradients (DDP / test safety)
            # without altering forward outputs or leaking router gradients.
            anchor = (
                router_scores.sum() * 0.0
                + q_exp.sum(dtype=calc_dtype) * 0.0
                + k_exp.sum(dtype=calc_dtype) * 0.0
                + q_lin.sum(dtype=calc_dtype) * 0.0
                + k_lin.sum(dtype=calc_dtype) * 0.0
                + v.sum(dtype=calc_dtype) * 0.0
            )
            if log_f is not None:
                anchor = anchor + log_f.sum(dtype=calc_dtype) * 0.0
            out = out + anchor.to(out.dtype)

        return out

    def extra_repr(self):
        return (
            f"heads={self.heads}, kv_heads={self.kv_heads}, head_dim={self.head_dim}, "
            f"v_head_dim={self.v_head_dim}, lora_rank={self.lora_rank}, "
            f"feature_map={self.feature_map!r}, qk_norm={self.qk_norm}, "
            f"use_decay={self.use_decay}, threshold={self.threshold}, "
            f"target_kv_ratio={self.target_kv_ratio}, chunk_size={self.chunk_size}"
        )
