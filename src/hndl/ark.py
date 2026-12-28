"""Router supervision and primal-dual budget control for Ark attention (arXiv:2612.06276)."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .operators.ark_attention import ArkAttention, _stable_softmax_lse

__all__ = ["ArkBudgetController", "ark_router_supervision"]


def _check_settings(
    target_kv_ratio: float,
    lambda_budget: float,
    eta: float,
    ema_decay: float,
    lambda_max: float,
    *,
    budget_name: str = "lambda_budget",
) -> None:
    """Raise ValueError for a controller setting that is out of range or not finite."""
    # Chained comparisons are False for NaN, so each check rejects it.
    if isinstance(target_kv_ratio, bool) or not (0.0 <= float(target_kv_ratio) <= 1.0):
        raise ValueError("target_kv_ratio must be in [0.0, 1.0]")
    if isinstance(lambda_max, bool) or not (0.0 <= float(lambda_max) < math.inf):
        raise ValueError("lambda_max must be finite and >= 0.0")
    if isinstance(lambda_budget, bool) or not (0.0 <= float(lambda_budget) <= float(lambda_max)):
        raise ValueError(f"{budget_name} must be in [0.0, lambda_max]")
    if isinstance(eta, bool) or not (0.0 <= float(eta) < math.inf):
        raise ValueError("eta must be finite and >= 0.0")
    if isinstance(ema_decay, bool) or not (0.0 <= float(ema_decay) < 1.0):
        raise ValueError("ema_decay must be in [0.0, 1.0)")


class ArkBudgetController:
    """Primal-dual EMA budget controller for Ark router supervision (Eq. 7).

    Tracks an exponential moving average of the realized linear-fraction
    deficit ``(1 - target_kv_ratio) - realized_linear_fraction`` and applies
    projected dual ascent to ``lambda_budget`` within ``[0.0, lambda_max]``.
    """

    def __init__(
        self,
        target_kv_ratio: float = 0.1,
        lambda_init: float = 0.0,
        eta: float = 0.1,
        ema_decay: float = 0.9,
        lambda_max: float = 10.0,
    ) -> None:
        _check_settings(target_kv_ratio, lambda_init, eta, ema_decay, lambda_max, budget_name="lambda_init")

        self.target_kv_ratio = float(target_kv_ratio)
        self.lambda_budget = float(lambda_init)
        self.ema_deficit = 0.0
        self.eta = float(eta)
        self.ema_decay = float(ema_decay)
        self.lambda_max = float(lambda_max)

    def step(self, realized_linear_fraction: float | torch.Tensor) -> float:
        """Update EMA deficit and dual budget multiplier from realized linear fraction.

        A fraction outside ``[0.0, 1.0]``, NaN included, raises ``ValueError``
        and leaves the controller unchanged.
        """
        if isinstance(realized_linear_fraction, torch.Tensor):
            realized = float(realized_linear_fraction.detach().item())
        else:
            realized = float(realized_linear_fraction)
        if not (0.0 <= realized <= 1.0):
            raise ValueError(f"realized_linear_fraction must be in [0.0, 1.0], got {realized}")
        deficit = (1.0 - self.target_kv_ratio) - realized
        self.ema_deficit = self.ema_decay * self.ema_deficit + (1.0 - self.ema_decay) * deficit
        self.lambda_budget = min(
            self.lambda_max,
            max(0.0, self.lambda_budget + self.eta * self.ema_deficit),
        )
        return self.lambda_budget

    def state_dict(self) -> dict[str, float]:
        """Serialize controller state for checkpointing."""
        return {
            "target_kv_ratio": self.target_kv_ratio,
            "lambda_budget": self.lambda_budget,
            "ema_deficit": self.ema_deficit,
            "eta": self.eta,
            "ema_decay": self.ema_decay,
            "lambda_max": self.lambda_max,
        }

    def load_state_dict(self, state: dict[str, float]) -> None:
        """Restore controller state from a checkpoint dictionary.

        ``lambda_budget`` and ``ema_deficit`` are required; a setting the
        dictionary omits keeps its current value. A missing key or an invalid
        value raises ``ValueError`` and leaves the controller unchanged.
        """
        missing = [key for key in ("lambda_budget", "ema_deficit") if key not in state]
        if missing:
            raise ValueError(f"controller state is missing {', '.join(missing)}")
        target_kv_ratio = state.get("target_kv_ratio", self.target_kv_ratio)
        lambda_budget = state["lambda_budget"]
        ema_deficit = float(state["ema_deficit"])
        eta = state.get("eta", self.eta)
        ema_decay = state.get("ema_decay", self.ema_decay)
        lambda_max = state.get("lambda_max", self.lambda_max)
        _check_settings(target_kv_ratio, lambda_budget, eta, ema_decay, lambda_max)
        if not math.isfinite(ema_deficit):
            raise ValueError("ema_deficit must be finite")

        self.target_kv_ratio = float(target_kv_ratio)
        self.lambda_budget = float(lambda_budget)
        self.ema_deficit = ema_deficit
        self.eta = float(eta)
        self.ema_decay = float(ema_decay)
        self.lambda_max = float(lambda_max)


class _ArkRouterCollector:
    """Collects detached attention statistics and router scores across Ark layers."""

    def __init__(
        self,
        *,
        num_queries: int = 10,
        target_kv_ratio: float | None = None,
        fallback_device: torch.device | None = None,
    ) -> None:
        self.num_queries = num_queries
        self.target_kv_ratio = None if target_kv_ratio is None else float(target_kv_ratio)
        self._fallback_device = fallback_device
        self._records: list[tuple[torch.Tensor, torch.Tensor, float, float]] = []

    def clear(self) -> None:
        """Release all recorded tensors and autograd references."""
        self._records.clear()

    def record(
        self,
        module: ArkAttention,
        x: torch.Tensor,
        q_exp: torch.Tensor,
        k_exp: torch.Tensor,
        log_phi_q: torch.Tensor,
        log_phi_k: torch.Tensor,
        log_f: torch.Tensor | None,
        router_scores: torch.Tensor,
        threshold: float,
    ) -> None:
        """Compute detached per-layer sampled-query KL loss (Eq. 6) and record router scores."""
        del x
        b, t, g = router_scores.shape
        if b == 0 or t == 0:
            return

        calc_dtype = router_scores.dtype
        heads = module.heads
        group_size = heads // g
        d_k = module.head_dim
        device = router_scores.device
        scale = 1.0 / math.sqrt(d_k)

        if t == 1:
            q_idx = torch.zeros(1, device=device, dtype=torch.long)
        elif self.num_queries >= t - 1:
            q_idx = torch.arange(1, t, device=device, dtype=torch.long)
        else:
            q_idx = 1 + torch.randperm(t - 1, device=device)[: self.num_queries]
        q_len = int(q_idx.shape[0])

        with torch.no_grad():
            q_exp_q = (
                q_exp.detach()[:, q_idx]
                .to(calc_dtype)
                .view(b, q_len, g, group_size, d_k)
                .permute(0, 2, 3, 1, 4)
            )
            k_exp_d = k_exp.detach().to(calc_dtype).permute(0, 2, 1, 3)
            lq_q = (
                log_phi_q.detach()[:, q_idx]
                .to(calc_dtype)
                .view(b, q_len, g, group_size, d_k)
                .permute(0, 2, 3, 1, 4)
            )
            lk_d = log_phi_k.detach().to(calc_dtype).permute(0, 2, 1, 3)

            s_exp = torch.matmul(q_exp_q, k_exp_d.unsqueeze(2).transpose(-2, -1)) * scale
            s_lin = torch.logsumexp(
                lq_q.unsqueeze(-2) + lk_d.unsqueeze(2).unsqueeze(-3),
                dim=-1,
            ) + math.log(scale)

            if log_f is not None:
                cum_l = torch.cumsum(log_f.detach().to(calc_dtype).permute(0, 2, 1), dim=-1)
                decay = (
                    (cum_l[:, :, q_idx].unsqueeze(-1) - cum_l.unsqueeze(-2))
                    .clamp(max=0.0)
                    .unsqueeze(2)
                )
                s_exp = s_exp + decay
                s_lin = s_lin + decay

            k_idx = torch.arange(t, device=device, dtype=torch.long)
            causal = (k_idx[None, :] <= q_idx[:, None]).view(1, 1, 1, q_len, t)
            neg_inf = torch.full_like(s_exp, float("-inf"))
            p_full, log_z_full = _stable_softmax_lse(torch.where(causal, s_exp, neg_inf), dim=-1)

            m_pair = torch.maximum(s_exp, s_lin)
            a_exp = torch.exp(s_exp - m_pair)
            b_lin = torch.exp(s_lin - m_pair)

        r_key = router_scores.permute(0, 2, 1).unsqueeze(2).unsqueeze(-2)
        min_mix = 1e-12 if calc_dtype == torch.float64 else 1e-7
        mix = (r_key * a_exp + (1.0 - r_key) * b_lin).clamp(min=min_mix)
        s_soft = m_pair + torch.log(mix)

        _, log_z_soft = _stable_softmax_lse(torch.where(causal, s_soft, neg_inf), dim=-1)
        diff = (s_exp - log_z_full.unsqueeze(-1)) - (s_soft - log_z_soft.unsqueeze(-1))
        kl = torch.where(causal, p_full * diff, torch.zeros_like(diff)).sum(dim=-1)
        layer_approx = kl.mean()

        self._records.append((layer_approx, router_scores, float(threshold), float(module.target_kv_ratio)))

    def loss(
        self,
        *,
        lambda_approx: float = 1.0,
        controller: ArkBudgetController | None = None,
        lambda_budget: float | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Combine per-layer approximation KL and cross-layer pooled STE budget loss."""
        if controller is not None and lambda_budget is not None:
            raise ValueError("pass either controller or lambda_budget, not both")
        if lambda_budget is not None:
            lam_b = float(lambda_budget)
        elif controller is not None:
            lam_b = float(controller.lambda_budget)
        else:
            lam_b = 1.0

        num_layers = len(self._records)
        if num_layers == 0:
            zero = torch.zeros((), device=self._fallback_device)
            return zero, {
                "approx_loss": 0.0,
                "budget_loss": 0.0,
                "linear_fraction": 0.0,
                "kv_fraction": 0.0,
                "lambda_budget": lam_b,
                "num_layers": 0,
            }

        batch = self._records[0][1].shape[0]
        for _, r_scores, _, _ in self._records[1:]:
            if r_scores.shape[0] != batch:
                raise ValueError(
                    f"inconsistent batch sizes across Ark layers: expected {batch}, got {r_scores.shape[0]}"
                )

        if self.target_kv_ratio is not None:
            target_kv = self.target_kv_ratio
        elif controller is not None:
            target_kv = controller.target_kv_ratio
        else:
            target_kv = sum(rec[3] for rec in self._records) / num_layers
        target_lin = 1.0 - target_kv

        ste_parts = []
        for _, r_scores, tau, _ in self._records:
            hard_lin = (r_scores <= tau).to(r_scores.dtype)
            soft_lin = 1.0 - r_scores
            ste_lin = soft_lin + (hard_lin - soft_lin).detach()
            ste_parts.append(ste_lin.reshape(batch, -1))
        pooled_ste_lin = torch.cat(ste_parts, dim=1)
        lin_frac_per_seq = pooled_ste_lin.mean(dim=1)

        budget_loss = F.relu(target_lin - lin_frac_per_seq).mean()
        linear_fraction = lin_frac_per_seq.mean()
        approx_loss = torch.stack([rec[0] for rec in self._records]).mean()

        total_loss = float(lambda_approx) * approx_loss + lam_b * budget_loss
        lin_val = float(linear_fraction.detach().item())
        metrics: dict[str, Any] = {
            "approx_loss": float(approx_loss.detach().item()),
            "budget_loss": float(budget_loss.detach().item()),
            "linear_fraction": lin_val,
            "kv_fraction": float(1.0 - lin_val),
            "lambda_budget": lam_b,
            "num_layers": num_layers,
        }
        return total_loss, metrics


@contextmanager
def ark_router_supervision(
    model: nn.Module,
    *,
    num_queries: int = 10,
    target_kv_ratio: float | None = None,
) -> Iterator[_ArkRouterCollector]:
    """Attach an Ark router supervision collector to all ``ArkAttention`` submodules.

    Guarantees detachment and release of all recorded tensors on context exit,
    including when an exception is raised.
    """
    if isinstance(num_queries, bool) or not isinstance(num_queries, int) or num_queries < 1:
        raise ValueError("num_queries must be a positive integer")
    if target_kv_ratio is not None and (
        isinstance(target_kv_ratio, bool) or not (0.0 <= float(target_kv_ratio) <= 1.0)
    ):
        raise ValueError("target_kv_ratio must be in [0.0, 1.0]")

    first_param = next(model.parameters(), None)
    fallback_device = first_param.device if first_param is not None else None
    collector = _ArkRouterCollector(
        num_queries=num_queries,
        target_kv_ratio=target_kv_ratio,
        fallback_device=fallback_device,
    )
    attached: list[tuple[ArkAttention, Any]] = []
    for module in model.modules():
        if isinstance(module, ArkAttention):
            prev = getattr(module, "_hndl_ark_collector", None)
            module._hndl_ark_collector = collector
            attached.append((module, prev))
    try:
        yield collector
    finally:
        for module, prev in attached:
            if prev is None:
                module.__dict__.pop("_hndl_ark_collector", None)
            else:
                module._hndl_ark_collector = prev
        collector.clear()
