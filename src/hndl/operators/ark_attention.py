"""Attention Routing Kernels (Ark): per-token routing between a KV cache and a recurrent state."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..errors import HNDLError
from ..operator import Arg, Example, operator

_EPS_FLOOR = 1e-20


def _feature_map(x, kind):
    """The non-negative linear-attention feature map ``phi`` (paper Section 2.1/6)."""
    if kind == "elu_plus_one":
        return F.elu(x) + 1.0
    if kind == "relu":
        return F.relu(x) + 1e-6
    if kind == "exp":
        return torch.exp(x.clamp(-20.0, 20.0))
    raise HNDLError("E_ARGUMENT", f"unknown ark_attention feature_map {kind!r}")


def _relation(s):
    s.rank("x", 3)
    s.rank("out", 3)
    heads = s.args["heads"]
    kv_heads = s.args.get("kv_heads", 0)
    head_dim = s.args.get("head_dim", 0)
    if kv_heads > 0 and heads % kv_heads != 0:
        s.error(
            "E_CONSTRAINT",
            f"ark_attention heads={heads} must be divisible by kv_heads={kv_heads}",
        )

    a, b = s.shape("x"), s.shape("out")
    if a is not None:
        if a[1] is not None:
            s.axis("out", 1, a[1])
        if a[2] is not None:
            s.axis("out", 2, a[2])
    if b is not None:
        if b[1] is not None:
            s.axis("x", 1, b[1])
        if b[2] is not None:
            s.axis("x", 2, b[2])

    shape = s.shape("x") or s.shape("out")
    if shape is not None and shape[2] is not None:
        d = shape[2]
        if head_dim == 0 and d % heads != 0:
            s.error(
                "E_CONSTRAINT",
                f"ark_attention heads={heads} must divide width D={d} when head_dim=0",
            )


def _reference(module):
    """Pairwise implementation of the routed readout (paper Eq. 4).

    Both branches are built as explicit per-pair weight matrices and combined
    under the shared denominator; this is intentionally a different code path
    from the module forward, which reads the linear branch from the recurrent
    state (Eq. 6) and merges the two branch masses (Eq. 5).
    """
    heads = module.heads
    kv_heads = module.kv_heads
    head_dim = module.head_dim
    group = heads // kv_heads
    eps = module.eps

    def _norm(t, weight):
        return F.rms_norm(t, (head_dim,), weight, eps)

    def run(x):
        b, t, _ = x.shape
        if t == 0 or b == 0:
            return x * 0.0
        calc = torch.float64 if x.dtype == torch.float64 else torch.float32
        xc = x.to(calc)

        q_flat = F.linear(xc, module.q_proj.weight.to(calc), _bias(module.q_proj, calc))
        k_flat = F.linear(xc, module.k_proj.weight.to(calc), _bias(module.k_proj, calc))
        v_flat = F.linear(xc, module.v_proj.weight.to(calc), _bias(module.v_proj, calc))
        q = q_flat.view(b, t, heads, head_dim).transpose(1, 2)
        k = k_flat.view(b, t, kv_heads, head_dim).transpose(1, 2)
        v = v_flat.view(b, t, kv_heads, head_dim).transpose(1, 2)

        if module.lora_rank > 0:
            q_lin = q_flat + F.linear(
                F.linear(q_flat, module.q_lora_down.weight.to(calc)),
                module.q_lora_up.weight.to(calc),
            )
            k_lin = k_flat + F.linear(
                F.linear(k_flat, module.k_lora_down.weight.to(calc)),
                module.k_lora_up.weight.to(calc),
            )
        else:
            q_lin = q_flat
            k_lin = k_flat
        q_lin = q_lin.view(b, t, heads, head_dim).transpose(1, 2)
        k_lin = k_lin.view(b, t, kv_heads, head_dim).transpose(1, 2)

        q_exp = _norm(q, module.exp_q_norm.to(calc)) / math.sqrt(head_dim)
        k_exp = _norm(k, module.exp_k_norm.to(calc))
        phi_q = _feature_map(_norm(q_lin, module.lin_q_norm.to(calc)), module.feature_map)
        phi_q = phi_q / math.sqrt(head_dim)
        phi_k = _feature_map(_norm(k_lin, module.lin_k_norm.to(calc)), module.feature_map)

        scores = torch.sigmoid(F.linear(xc, module.router_proj.weight.to(calc)))
        scores = scores.transpose(1, 2)  # [B, kv_heads, T]
        if module.routing == "all_kv":
            hard = torch.ones_like(scores, dtype=torch.bool)
        elif module.routing == "all_recurrent":
            hard = torch.zeros_like(scores, dtype=torch.bool)
        else:
            hard = scores > module.router_threshold

        if module.decay:
            f = torch.sigmoid(
                F.linear(xc, module.decay_proj.weight.to(calc), module.decay_proj.bias.to(calc))
            ).transpose(1, 2)
        else:
            f = torch.ones_like(scores)
        cum_log = torch.cumsum(torch.log(f.clamp(min=_EPS_FLOOR)), dim=-1)
        # decay[t, j] = f_{j:t} = exp(L(t) - L(j)), per KV group.
        decay = torch.exp(cum_log.unsqueeze(-1) - cum_log.unsqueeze(-2))

        causal = torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device))

        k_exp_h = k_exp.repeat_interleave(group, dim=1)
        v_h = v.repeat_interleave(group, dim=1)
        decay_h = decay.repeat_interleave(group, dim=1)
        hard_h = hard.repeat_interleave(group, dim=1)
        phi_k_h = phi_k.repeat_interleave(group, dim=1)

        exp_scores = torch.matmul(q_exp, k_exp_h.transpose(-2, -1))
        w_exp = torch.exp(exp_scores) * decay_h
        w_exp = w_exp * (hard_h.unsqueeze(2) & causal).to(calc)

        w_lin = torch.matmul(phi_q, phi_k_h.transpose(-2, -1)) * decay_h
        w_lin = w_lin * ((~hard_h).unsqueeze(2) & causal).to(calc)

        weights = w_exp + w_lin
        denom = weights.sum(dim=-1, keepdim=True)
        numer = torch.matmul(weights, v_h)
        out = torch.where(denom > 0, numer / denom.clamp(min=_EPS_FLOOR), torch.zeros_like(numer))

        out = out.transpose(1, 2)  # [B, T, heads, head_dim]
        out = F.rms_norm(out, (head_dim,), None, eps) * module.out_norm_weight.to(calc)
        gate = F.silu(F.linear(xc, module.gate_proj.weight.to(calc), _bias(module.gate_proj, calc)))
        out = out * gate.view(b, t, heads, head_dim)
        out = out.reshape(b, t, heads * head_dim)
        result = F.linear(out, module.o_proj.weight.to(calc), _bias(module.o_proj, calc))
        return result.to(x.dtype)

    return run


def _bias(linear, dtype):
    return linear.bias.to(dtype) if linear.bias is not None else None


@operator(
    "ark_attention",
    param_roles={
        "exp_q_norm": "norm_scale",
        "exp_k_norm": "norm_scale",
        "lin_q_norm": "norm_scale",
        "lin_k_norm": "norm_scale",
        "out_norm_weight": "norm_scale",
    },
    summary="Attention Routing Kernels (Ark): a learned router sends each token, per KV group, "
    "to a KV cache (exponential kernel) or a fixed-size recurrent state (linear kernel).",
    shape="x[B, T, D] -> out[B, T, D]",
    relation=_relation,
    args={
        "heads": Arg(int, min=1, help="Number of query heads; must divide width D when head_dim=0."),
        "kv_heads": Arg(
            int,
            0,
            min=0,
            positional=False,
            help="Number of KV groups for grouped-query routing; 0 means kv_heads == heads. Must divide heads.",
        ),
        "head_dim": Arg(
            int, 0, min=0, positional=False, help="Dimension per head; 0 defaults to D // heads."
        ),
        "router_threshold": Arg(
            float,
            0.5,
            min=0,
            max=1,
            exclusive_min=True,
            exclusive_max=True,
            positional=False,
            help="Routing threshold tau: a token is retained in the KV cache when its router "
            "score exceeds tau; equality routes to the recurrent state.",
        ),
        "target_kv_fraction": Arg(
            float,
            0.1,
            min=0,
            max=1,
            positional=False,
            help="Target fraction of entries kept in the KV cache (c*_KV) for the router budget loss.",
        ),
        "feature_map": Arg(
            str,
            "elu_plus_one",
            choices=("elu_plus_one", "relu", "exp"),
            positional=False,
            help='Linear-kernel feature map phi: "elu_plus_one" (1 + ELU, the paper default), '
            '"relu" (ReLU + eps), or "exp".',
        ),
        "lora_rank": Arg(
            int,
            8,
            min=0,
            positional=False,
            help="Rank of the linear-branch-only Q/K LoRA adapters (applied before QK norm); 0 disables them.",
        ),
        "routing": Arg(
            str,
            "learned",
            choices=("learned", "all_kv", "all_recurrent"),
            positional=False,
            help='Routing policy: "learned" uses the router; "all_kv" and "all_recurrent" force '
            "every entry into one memory (the paper's Section 7 interventions).",
        ),
        "decay": Arg(
            bool,
            True,
            positional=False,
            help="Use the shared scalar data-dependent forget gate for both branches; "
            "False fixes every gate to 1 (the NoPE-layer ablation variant).",
        ),
        "bias": Arg(
            bool, False, positional=False, help="Add learned bias to the Q/K/V, gate and output projections."
        ),
        "eps": Arg(
            float,
            1e-6,
            min=0,
            exclusive_min=True,
            positional=False,
            help="Epsilon for the per-branch QK RMSNorm and the output RMSNorm.",
        ),
    },
    examples=[
        Example(
            "ark_attention(4)",
            ("B", 16, 64),
            ("B", 16, 64),
            "Ark mixer with 4 heads and 4 KV groups; the router retains about 10% of entries by target.",
        ),
        Example(
            "ark_attention(4, kv_heads=2, routing=\"all_kv\")",
            ("B", 12, 32),
            ("B", 12, 32),
            "Grouped-query Ark with every entry forced to the KV cache (decayed softmax attention).",
        ),
        Example(
            "ark_attention(2, head_dim=16, lora_rank=4, feature_map=\"relu\")",
            ("B", 12, 32),
            ("B", 12, 32),
            "Ark with an explicit head_dim, rank-4 linear-branch QK adapters and the ReLU feature map.",
        ),
    ],
    reference=_reference,
    category="sequence",
)
class ArkAttention(nn.Module):
    """Attention Routing Kernels (Ark), from Bick et al., "Not Every Token
    Deserves Softmax" (arXiv:2612.06276).

    For each token, in each KV group, a learned router (Eq. 7)

    ```text
    r_tilde = sigmoid(W_R x_t)          # one row of W_R per KV group, no bias
    r       = 1[r_tilde > tau]          # equality routes to the recurrent state
    ```

    sends the entry to exactly one of two memories: retained entries stay in a
    KV cache and are read through the exponential kernel; the rest are folded
    into a fixed-size recurrent state ``S`` (``head_dim x head_dim``) with
    normalizer state ``z``, read through the linear kernel
    ``phi(q)^T phi(k)`` with ``phi = 1 + ELU`` by default. Both branches share
    one scalar data-dependent forget gate ``f_t in (0, 1)`` per KV group and
    one output denominator (Eq. 5):

    ```text
    S_t = f_t S_{t-1} + (1 - r_t) phi(k_t) v_t^T
    z_t = f_t z_{t-1} + (1 - r_t) phi(k_t)
    o_t = [S_t^T phi(q_t) + sum_{j in R(t)} exp(q_t^T k_j) f_{j:t} v_j]
          / [phi(q_t)^T z_t + sum_{j in R(t)} exp(q_t^T k_j) f_{j:t}]
    ```

    The exponential branch uses the base Q/K projections; the linear branch
    adds low-rank Q/K adapters (``lora_rank``, up-projections zero-initialized)
    before its own QK-RMSNorm; each branch RMS-normalizes its queries and keys
    separately. There are no short convolutions and no RoPE: decay is the
    positional mechanism, applied at every position including retained ones.
    The merged output is RMS-normalized, multiplied by a swish (SiLU) output
    gate and projected back to ``D``.

    The forward pass uses hard routing decisions, so the language-modeling
    loss gives the router no gradient (paper Section 3.2); the router is
    trained by :meth:`router_losses`, whose approximation and budget losses
    update only ``router_proj``. :meth:`initial_state` and :meth:`step`
    implement the Section 4.4 decode: a fixed-size recurrent state plus only
    the retained KV entries. :meth:`memory_accounting` reports the Section
    4.5 carried-memory elements for a routing mask.

    The paper leaves two details open; this implementation chooses: the decay
    gate is a per-KV-group sigmoid projection whose bias starts at 3.0
    (``f`` near 0.95), and the QK LoRA rank defaults to 8. The Triton
    chunkwise/packed kernels of paper Section 4 are not reproduced; this is
    the portable PyTorch form, mathematically identical to Eq. 4-6.
    """

    def __init__(
        self,
        heads,
        kv_heads=0,
        head_dim=0,
        router_threshold=0.5,
        target_kv_fraction=0.1,
        feature_map="elu_plus_one",
        lora_rank=8,
        routing="learned",
        decay=True,
        bias=False,
        eps=1e-6,
        *,
        D,
    ):
        super().__init__()
        self.heads = int(heads)
        self.kv_heads = int(kv_heads) if kv_heads > 0 else self.heads
        if self.heads % self.kv_heads != 0:
            raise HNDLError(
                "E_CONSTRAINT",
                f"ark_attention heads={self.heads} must be divisible by kv_heads={self.kv_heads}",
            )
        self.D = int(D)
        if head_dim == 0:
            if self.D % self.heads != 0:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"ark_attention heads={self.heads} must divide width D={self.D} when head_dim=0",
                )
            self.head_dim = self.D // self.heads
        else:
            self.head_dim = int(head_dim)
        self.router_threshold = float(router_threshold)
        self.target_kv_fraction = float(target_kv_fraction)
        self.feature_map = str(feature_map)
        self.lora_rank = int(lora_rank)
        self.routing = str(routing)
        self.decay = bool(decay)
        self.bias = bool(bias)
        self.eps = float(eps)
        # Adaptive budget-loss weight (Eq. 9); a plain float, not a parameter.
        self.lambda_budget = 0.0

        q_dim = self.heads * self.head_dim
        kv_dim = self.kv_heads * self.head_dim
        self.q_dim = q_dim
        self.kv_dim = kv_dim

        self.q_proj = nn.Linear(self.D, q_dim, bias=self.bias)
        self.k_proj = nn.Linear(self.D, kv_dim, bias=self.bias)
        self.v_proj = nn.Linear(self.D, kv_dim, bias=self.bias)
        self.o_proj = nn.Linear(q_dim, self.D, bias=self.bias)
        self.gate_proj = nn.Linear(self.D, q_dim, bias=self.bias)

        # Router (Eq. 7): one row per KV group, no bias.
        self.router_proj = nn.Linear(self.D, self.kv_heads, bias=False)
        # Shared scalar decay gate per KV group; bias starts at 3.0 so the
        # initial forget gate is near 0.95 rather than 0.5.
        self.decay_proj = nn.Linear(self.D, self.kv_heads, bias=True)
        with torch.no_grad():
            self.decay_proj.bias.fill_(3.0)

        if self.lora_rank > 0:
            self.q_lora_down = nn.Linear(q_dim, self.lora_rank, bias=False)
            self.q_lora_up = nn.Linear(self.lora_rank, q_dim, bias=False)
            self.k_lora_down = nn.Linear(kv_dim, self.lora_rank, bias=False)
            self.k_lora_up = nn.Linear(self.lora_rank, kv_dim, bias=False)
            with torch.no_grad():
                self.q_lora_up.weight.zero_()
                self.k_lora_up.weight.zero_()
        else:
            self.q_lora_down = None
            self.q_lora_up = None
            self.k_lora_down = None
            self.k_lora_up = None

        self.exp_q_norm = nn.Parameter(torch.ones(self.head_dim))
        self.exp_k_norm = nn.Parameter(torch.ones(self.head_dim))
        self.lin_q_norm = nn.Parameter(torch.ones(self.head_dim))
        self.lin_k_norm = nn.Parameter(torch.ones(self.head_dim))
        self.out_norm_weight = nn.Parameter(torch.ones(self.heads, self.head_dim))

    # -- branch tensors ----------------------------------------------------

    def _branch_tensors(self, x, *, detach_params=False):
        """Per-branch Q/K/V, feature maps, router scores/decisions and gates.

        Shapes: ``q_exp``/``phi_q`` are ``[B, heads, T, head_dim]``;
        ``k_exp``/``v``/``phi_k`` are ``[B, kv_heads, T, head_dim]``;
        ``scores``/``hard``/``f`` are ``[B, kv_heads, T]``.
        """
        b, t, _ = x.shape
        heads, kv_heads, dh = self.heads, self.kv_heads, self.head_dim
        calc = torch.float64 if x.dtype == torch.float64 else torch.float32
        xc = x.to(calc)

        def lin(module, inp):
            w = module.weight.to(calc)
            bias = module.bias.to(calc) if module.bias is not None else None
            if detach_params:
                w = w.detach()
                bias = bias.detach() if bias is not None else None
            return F.linear(inp, w, bias)

        def param(p):
            p = p.to(calc)
            return p.detach() if detach_params else p

        q_flat = lin(self.q_proj, xc)
        k_flat = lin(self.k_proj, xc)
        v_flat = lin(self.v_proj, xc)
        if self.lora_rank > 0:
            q_lin_flat = q_flat + lin(self.q_lora_up, lin(self.q_lora_down, q_flat))
            k_lin_flat = k_flat + lin(self.k_lora_up, lin(self.k_lora_down, k_flat))
        else:
            q_lin_flat = q_flat
            k_lin_flat = k_flat

        q = q_flat.view(b, t, heads, dh).transpose(1, 2)
        k = k_flat.view(b, t, kv_heads, dh).transpose(1, 2)
        v = v_flat.view(b, t, kv_heads, dh).transpose(1, 2)
        q_lin = q_lin_flat.view(b, t, heads, dh).transpose(1, 2)
        k_lin = k_lin_flat.view(b, t, kv_heads, dh).transpose(1, 2)

        q_exp = F.rms_norm(q, (dh,), param(self.exp_q_norm), self.eps) / math.sqrt(dh)
        k_exp = F.rms_norm(k, (dh,), param(self.exp_k_norm), self.eps)
        phi_q = _feature_map(
            F.rms_norm(q_lin, (dh,), param(self.lin_q_norm), self.eps), self.feature_map
        ) / math.sqrt(dh)
        phi_k = _feature_map(
            F.rms_norm(k_lin, (dh,), param(self.lin_k_norm), self.eps), self.feature_map
        )

        router_w = self.router_proj.weight.to(calc)
        if detach_params:
            router_w = router_w.detach()
        scores = torch.sigmoid(F.linear(xc, router_w)).transpose(1, 2)
        if self.routing == "all_kv":
            hard = torch.ones_like(scores, dtype=torch.bool)
        elif self.routing == "all_recurrent":
            hard = torch.zeros_like(scores, dtype=torch.bool)
        else:
            hard = scores > self.router_threshold

        if self.decay:
            f = torch.sigmoid(lin(self.decay_proj, xc)).transpose(1, 2)
        else:
            f = torch.ones_like(scores)

        gate = F.silu(lin(self.gate_proj, xc)).view(b, t, heads, dh)
        return {
            "q_exp": q_exp,
            "k_exp": k_exp,
            "v": v,
            "phi_q": phi_q,
            "phi_k": phi_k,
            "scores": scores,
            "hard": hard,
            "f": f,
            "gate": gate,
            "calc_dtype": calc,
        }

    def _finish(self, merged, gate, batch, positions):
        """Output RMSNorm, swish gate and projection (paper Section 3.3)."""
        out = merged.transpose(1, 2)  # [B, T, heads, head_dim]
        calc = out.dtype
        out = F.rms_norm(out, (self.head_dim,), None, self.eps) * self.out_norm_weight.to(calc)
        out = out * gate.to(calc)
        out = out.reshape(batch, positions, self.heads * self.head_dim)
        return F.linear(out, self.o_proj.weight.to(calc), _bias(self.o_proj, calc))

    # -- router API ---------------------------------------------------------

    def router_scores(self, x):
        """Router scores ``r_tilde`` of Eq. 7, shape ``[B, kv_heads, T]`` in (0, 1)."""
        return self._branch_tensors(x)["scores"]

    def routing_mask(self, x):
        """Hard routing decisions, bool ``[B, kv_heads, T]``; True = KV cache."""
        return self._branch_tensors(x)["hard"]

    @staticmethod
    def update_lambda_budget(lambda_budget, ema_shortfall, eta, lambda_max):
        """Eq. 9: ``clip(lambda + eta * EMA[shortfall], 0, lambda_max)``."""
        return float(min(max(lambda_budget + eta * ema_shortfall, 0.0), lambda_max))

    def router_losses(
        self,
        x,
        *,
        sampled_queries=10,
        lambda_approx=1.0,
        budget_weight=None,
        generator=None,
    ):
        """The router training objective of paper Section 3.2 (Eq. 8-9).

        Returns a dict with ``loss``, ``approx_loss``, ``budget_loss`` and
        ``retained_fraction``. Every branch quantity is detached and every
        backbone parameter is used detached, so gradients from ``loss`` reach
        only ``router_proj.weight``; the budget term's hard indicator carries
        its gradient through the ``1 - r_tilde`` straight-through surrogate.
        """
        if budget_weight is None:
            budget_weight = max(self.lambda_budget, 1.0)
        b, t, _ = x.shape
        group = self.heads // self.kv_heads
        bt = self._branch_tensors(x.detach(), detach_params=True)
        calc = bt["calc_dtype"]
        q_exp, k_exp, v = bt["q_exp"], bt["k_exp"], bt["v"]
        phi_q, phi_k, f = bt["phi_q"], bt["phi_k"], bt["f"]

        cum_log = torch.cumsum(torch.log(f.clamp(min=_EPS_FLOOR)), dim=-1)
        decay = torch.exp(cum_log.unsqueeze(-1) - cum_log.unsqueeze(-2))
        decay_h = decay.repeat_interleave(group, dim=1)
        causal = torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device))

        k_exp_h = k_exp.repeat_interleave(group, dim=1)
        phi_k_h = phi_k.repeat_interleave(group, dim=1)
        exp_scores = torch.matmul(q_exp, k_exp_h.transpose(-2, -1))
        w_exp_full = torch.exp(exp_scores) * decay_h * causal.to(calc)
        p_exp = w_exp_full / w_exp_full.sum(dim=-1, keepdim=True).clamp(min=_EPS_FLOOR)
        w_lin_full = torch.matmul(phi_q, phi_k_h.transpose(-2, -1)) * decay_h * causal.to(calc)
        p_lin = w_lin_full / w_lin_full.sum(dim=-1, keepdim=True).clamp(min=_EPS_FLOOR)

        # Router scores with a live weight on detached representations.
        scores = torch.sigmoid(
            F.linear(x.detach().to(calc), self.router_proj.weight.to(calc))
        ).transpose(1, 2)  # [B, kv_heads, T]
        r_keys = scores.repeat_interleave(group, dim=1)  # per query head, over key positions

        if sampled_queries is None or sampled_queries >= t:
            query_idx = torch.arange(t, device=x.device)
        else:
            query_idx = torch.randint(
                0, t, (int(sampled_queries),), device=x.device, generator=generator
            )
        p_exp_q = p_exp[:, :, query_idx, :]
        p_lin_q = p_lin[:, :, query_idx, :]
        mixed = r_keys.unsqueeze(2) * p_exp_q + (1.0 - r_keys.unsqueeze(2)) * p_lin_q
        mixed = mixed / mixed.sum(dim=-1, keepdim=True).clamp(min=_EPS_FLOOR)
        kl = (
            p_exp_q * (torch.log(p_exp_q.clamp(min=_EPS_FLOOR)) - torch.log(mixed.clamp(min=_EPS_FLOOR)))
        ).sum(dim=-1)
        approx = kl.mean()

        hard_lin = (scores <= self.router_threshold).to(calc)
        soft_lin = 1.0 - scores
        ste_lin = hard_lin + (soft_lin - soft_lin.detach())
        c_lin = ste_lin.mean(dim=(1, 2))  # per sequence, pooled over groups/positions
        target_lin = 1.0 - self.target_kv_fraction
        budget = torch.clamp(target_lin - c_lin, min=0.0).pow(2).mean()

        retained = (scores > self.router_threshold).to(calc).mean()
        return {
            "loss": lambda_approx * approx + budget_weight * budget,
            "approx_loss": approx,
            "budget_loss": budget,
            "retained_fraction": retained,
        }

    # -- memory accounting ---------------------------------------------------

    def memory_accounting(self, mask):
        """Carried-memory elements (paper Section 4.5 / A.4) for a routing mask.

        ``mask`` is a bool tensor ``[B, kv_heads, T]`` (or ``[kv_heads, T]``,
        treated as one sequence). The recurrent state is fixed-size; the KV
        cache holds only retained entries.
        """
        if mask.dim() == 2:
            mask = mask.unsqueeze(0)
        b, kv_heads, t = mask.shape
        dh = self.head_dim
        retained = int(mask.sum().item())
        recurrent = b * kv_heads * (dh * dh + dh)
        kv_cache = retained * (dh + dh)
        full_kv = b * kv_heads * t * (dh + dh)
        return {
            "retained_entries": retained,
            "total_entries": b * kv_heads * t,
            "recurrent_state_elements": recurrent,
            "kv_cache_elements": kv_cache,
            "total_elements": recurrent + kv_cache,
            "full_softmax_kv_elements": full_kv,
            "kv_fraction_of_full": (kv_cache / full_kv) if full_kv else 0.0,
        }

    # -- decode (paper Section 4.4) ------------------------------------------

    def initial_state(self, batch, *, device=None, dtype=None):
        """An empty decode state: zero recurrent state and an empty KV cache.

        The cache stores, per batch element and KV group, a Python list of
        retained ``(key, value, cumulative log-decay)`` entries only, so its
        size is exactly the retained-entry count.
        """
        ref = self.router_proj.weight
        device = device if device is not None else ref.device
        dtype = dtype if dtype is not None else torch.float32
        kv_heads, dh = self.kv_heads, self.head_dim
        return {
            "S": torch.zeros(batch, kv_heads, dh, dh, device=device, dtype=dtype),
            "z": torch.zeros(batch, kv_heads, dh, device=device, dtype=dtype),
            "cum_log_decay": torch.zeros(batch, kv_heads, device=device, dtype=dtype),
            "position": 0,
            "cache_keys": [[[] for _ in range(kv_heads)] for _ in range(batch)],
            "cache_values": [[[] for _ in range(kv_heads)] for _ in range(batch)],
            "cache_log_decay": [[[] for _ in range(kv_heads)] for _ in range(batch)],
        }

    def cached_entry_count(self, state):
        """Total retained KV entries across batch and KV groups in ``state``."""
        return sum(len(entries) for per_batch in state["cache_keys"] for entries in per_batch)

    def step(self, x_t, state):
        """One decode step (paper Section 4.4). ``x_t`` is ``[B, 1, D]``.

        Returns ``(out, new_state)`` with ``out`` of shape ``[B, 1, D]``. The
        new token is routed once: a retained token appends its key, value and
        cumulative log-decay to the KV cache; any other token updates the
        recurrent state. The recurrent state decays on every step.
        """
        if x_t.dim() == 2:
            x_t = x_t.unsqueeze(1)
        b, _, _ = x_t.shape
        kv_heads, dh = self.kv_heads, self.head_dim
        group = self.heads // kv_heads
        bt = self._branch_tensors(x_t)
        calc = bt["calc_dtype"]
        f_t = bt["f"][:, :, 0].to(calc)  # [B, kv_heads]
        cum_log = state["cum_log_decay"].to(calc) + torch.log(f_t.clamp(min=_EPS_FLOOR))

        S = state["S"].to(calc) * f_t.unsqueeze(-1).unsqueeze(-1)
        z = state["z"].to(calc) * f_t.unsqueeze(-1)
        phi_k = bt["phi_k"][:, :, 0].to(calc)
        v_t = bt["v"][:, :, 0].to(calc)
        hard = bt["hard"][:, :, 0]
        lin_mask = (~hard).to(calc).unsqueeze(-1)
        S = S + (phi_k * lin_mask).unsqueeze(-1) * v_t.unsqueeze(-2)
        z = z + phi_k * lin_mask

        cache_keys = [[list(entries) for entries in per_batch] for per_batch in state["cache_keys"]]
        cache_values = [[list(entries) for entries in per_batch] for per_batch in state["cache_values"]]
        cache_logs = [[list(entries) for entries in per_batch] for per_batch in state["cache_log_decay"]]
        k_t = bt["k_exp"][:, :, 0].to(calc)
        for bi in range(b):
            for g in range(kv_heads):
                if bool(hard[bi, g]):
                    cache_keys[bi][g].append(k_t[bi, g])
                    cache_values[bi][g].append(v_t[bi, g])
                    cache_logs[bi][g].append(cum_log[bi, g])

        # Linear readout for every query head in each group.
        phi_q = bt["phi_q"][:, :, 0].to(calc).view(b, kv_heads, group, dh)
        lin_num = torch.einsum("bghd,bgde->bghe", phi_q, S)
        lin_den = torch.einsum("bghd,bgd->bgh", phi_q, z)

        exp_num = torch.zeros(b, kv_heads, group, dh, device=x_t.device, dtype=calc)
        exp_den = torch.zeros(b, kv_heads, group, device=x_t.device, dtype=calc)
        q_exp = bt["q_exp"][:, :, 0].to(calc).view(b, kv_heads, group, dh)
        for bi in range(b):
            for g in range(kv_heads):
                if not cache_keys[bi][g]:
                    continue
                keys = torch.stack(cache_keys[bi][g])
                values = torch.stack(cache_values[bi][g])
                logs = torch.stack(cache_logs[bi][g])
                logits = q_exp[bi, g] @ keys.transpose(-2, -1) + (cum_log[bi, g] - logs)
                w = torch.exp(logits)
                exp_den[bi, g] = w.sum(dim=-1)
                exp_num[bi, g] = w @ values

        denom = (lin_den + exp_den).unsqueeze(-1)
        merged = (lin_num + exp_num) / denom.clamp(min=_EPS_FLOOR)
        merged = torch.where(denom > 0, merged, torch.zeros_like(merged))
        merged = merged.reshape(b, self.heads, dh).unsqueeze(2)  # [B, heads, 1, dh]
        out = self._finish(merged, bt["gate"], b, 1)

        new_state = {
            "S": S,
            "z": z,
            "cum_log_decay": cum_log,
            "position": state["position"] + 1,
            "cache_keys": cache_keys,
            "cache_values": cache_values,
            "cache_log_decay": cache_logs,
        }
        return out.to(x_t.dtype), new_state

    # -- forward --------------------------------------------------------------

    def forward(self, x, *, cache=None, node_id=None):
        if cache is not None:
            raise HNDLError(
                "E_UNSUPPORTED",
                "ark_attention decode uses its own step()/initial_state() state, "
                "not the incremental inference cache",
            )
        b, t, _ = x.shape
        if t == 0 or b == 0:
            return x * 0.0
        heads, kv_heads, dh = self.heads, self.kv_heads, self.head_dim
        group = heads // kv_heads
        bt = self._branch_tensors(x)
        calc = bt["calc_dtype"]
        q_exp, k_exp, v = bt["q_exp"], bt["k_exp"], bt["v"]
        phi_q, phi_k, f, hard = bt["phi_q"], bt["phi_k"], bt["f"], bt["hard"]

        # Exponential branch: pairwise attention over retained entries only.
        cum_log = torch.cumsum(torch.log(f.clamp(min=_EPS_FLOOR)), dim=-1)
        decay_log = cum_log.unsqueeze(-1) - cum_log.unsqueeze(-2)  # per KV group
        k_h = k_exp.repeat_interleave(group, dim=1)
        v_h = v.repeat_interleave(group, dim=1)
        decay_h = decay_log.repeat_interleave(group, dim=1)
        hard_h = hard.repeat_interleave(group, dim=1)
        causal = torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device))
        logits = torch.matmul(q_exp, k_h.transpose(-2, -1)) + decay_h
        w_exp = torch.exp(logits) * (hard_h.unsqueeze(2) & causal).to(calc)
        exp_num = torch.matmul(w_exp, v_h)
        exp_den = w_exp.sum(dim=-1)

        # Linear branch: the sequential recurrence of Eq. 6, read out per step.
        S = torch.zeros(b, kv_heads, dh, dh, device=x.device, dtype=calc)
        z = torch.zeros(b, kv_heads, dh, device=x.device, dtype=calc)
        phi_q_grouped = phi_q.view(b, kv_heads, group, t, dh)
        lin_nums = []
        lin_dens = []
        for step in range(t):
            f_t = f[:, :, step]
            S = S * f_t.unsqueeze(-1).unsqueeze(-1)
            z = z * f_t.unsqueeze(-1)
            keep = (~hard[:, :, step]).to(calc).unsqueeze(-1)
            pk = phi_k[:, :, step] * keep
            S = S + pk.unsqueeze(-1) * v[:, :, step].unsqueeze(-2)
            z = z + pk
            pq = phi_q_grouped[:, :, :, step]
            lin_nums.append(torch.einsum("bghd,bgde->bghe", pq, S))
            lin_dens.append(torch.einsum("bghd,bgd->bgh", pq, z))
        lin_num = torch.stack(lin_nums, dim=3).reshape(b, heads, t, dh)
        lin_den = torch.stack(lin_dens, dim=3).reshape(b, heads, t)

        denom = (exp_den + lin_den).unsqueeze(-1)
        merged = (exp_num + lin_num) / denom.clamp(min=_EPS_FLOOR)
        merged = torch.where(denom > 0, merged, torch.zeros_like(merged))
        return self._finish(merged, bt["gate"], b, t).to(x.dtype)

    def extra_repr(self):
        return (
            f"heads={self.heads}, kv_heads={self.kv_heads}, head_dim={self.head_dim}, "
            f"routing={self.routing!r}, feature_map={self.feature_map!r}, "
            f"lora_rank={self.lora_rank}, router_threshold={self.router_threshold}"
        )
