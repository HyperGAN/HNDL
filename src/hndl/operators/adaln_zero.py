"""Rank-3 adaptive LayerNorm-Zero conditioning modulation for Diffusion Transformers."""

import types
import torch
from torch import nn
from torch.nn import functional as F

from ..errors import HNDLError
from ..operator import Arg, Example, Port, operator


def _reference(module):
    eps = module.eps
    linear = module.modulation
    gate_enabled = module.gate

    def run(x, cond):
        per_token = cond.ndim == 3
        params = F.linear(F.silu(cond), linear.weight, linear.bias)
        if gate_enabled:
            shift, scale, gate = params.chunk(3, dim=-1)
        else:
            shift, scale = params.chunk(2, dim=-1)
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        normed = (x - mean) / torch.sqrt(var + eps)
        if not per_token:
            shift = shift.unsqueeze(1)
            scale = scale.unsqueeze(1)
        out = (1.0 + scale) * normed + shift
        if gate_enabled:
            gate_out = gate if per_token else gate.unsqueeze(1).expand_as(x)
            return out, gate_out
        return out

    return run


@operator(
    "adaln_zero",
    param_roles={"modulation.weight": "residual_gate", "modulation.bias": "residual_gate"},
    summary="Rank-3 adaptive LayerNorm-Zero conditioning modulation for Diffusion Transformers.",
    shape="x[B, T, D], cond[B, ..., D_cond] -> out[B, T, D]",
    shape_text="x[B, T, D], cond[B, D_cond] or cond[B, T, D_cond] -> out[B, T, D] (and gate[B, T, D] when gate=True)",
    args={
        "eps": Arg(
            float,
            1e-6,
            min=0,
            exclusive_min=True,
            positional=False,
            help="Epsilon added to the variance in LayerNorm.",
        ),
        "gate": Arg(
            bool,
            True,
            positional=False,
            since="0.10.0",
            help="Whether to output gate tensor.",
        ),
    },
    examples=[
        Example(
            "c = mean(1)\ncond = linear(c, 32)\nnormed, gate = adaln_zero(x, cond)\nmul(normed, gate)",
            ("B", 16, 64),
            ("B", 16, 64),
            "Modulates sequence features with a global [B, D_cond] conditioning vector and produces residual gate.",
        ),
        Example(
            "cond = linear(x, 32)\nnormed, gate = adaln_zero(x, cond)\nmul(normed, gate)",
            ("B", 16, 64),
            ("B", 16, 64),
            "Per-token rank-3 conditioning cond[B, T, D_cond] modulates each token independently (DDT / RAE / PixelDiT).",
        ),
    ],
    reference=_reference,
    category="normalization",
)
class AdaLNZero(nn.Module):
    """Rank-3 adaptive LayerNorm-Zero conditioning modulation for Diffusion Transformers.

    Maps a global conditioning vector ``cond[B, D_cond]`` or per-token conditioning
    sequence ``cond[B, T, D_cond]`` through a zero-initialized linear layer to
    produce shift, scale, and optional dimension-wise gate parameters:
    ``shift, scale, gate = Linear(SiLU(cond)).chunk(3, dim=-1)`` (when ``gate=True``)
    ``shift, scale = Linear(SiLU(cond)).chunk(2, dim=-1)`` (when ``gate=False``)
    ``normed = LayerNorm(x, affine=False)``
    ``out = (1 + scale) * normed + shift``
    ``gate_out = gate`` (broadcast across ``T`` when ``cond`` is rank 2).
    """

    def __init__(self, eps=1e-6, gate=True, *, D, D_cond):
        super().__init__()
        self.eps = float(eps)
        self.gate = bool(gate)
        self.D = int(D)
        self.D_cond = int(D_cond)
        dim_mult = 3 if self.gate else 2
        self.modulation = nn.Linear(self.D_cond, dim_mult * self.D, bias=True)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x, cond):
        if cond.ndim == 2:
            per_token = False
        elif cond.ndim == 3:
            if cond.shape[1] != x.shape[1]:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"adaln_zero rank-3 cond sequence length {cond.shape[1]} must match x sequence length {x.shape[1]}",
                )
            per_token = True
        else:
            raise HNDLError(
                "E_CONSTRAINT",
                f"adaln_zero cond must have rank 2 [B, D_cond] or rank 3 [B, T, D_cond], got rank {cond.ndim}",
            )
        params = self.modulation(F.silu(cond))
        if self.gate:
            shift, scale, gate = params.chunk(3, dim=-1)
        else:
            shift, scale = params.chunk(2, dim=-1)
        fused = getattr(self, "_hndl_fused_core", None)
        if fused is not None and fused.can_use(
            self, x, shift, scale, extra_modules=(self.modulation,), for_norm=True
        ):
            fused.mark_triton(self)
            out = fused.adaln_zero_mod(x, shift, scale, self.eps)
            if self.gate:
                gate_out = gate if per_token else gate.unsqueeze(1).expand_as(x)
                return out, gate_out
            return out
        normed = F.layer_norm(x, (self.D,), eps=self.eps)
        if not per_token:
            shift = shift.unsqueeze(1)
            scale = scale.unsqueeze(1)
        out = (1.0 + scale) * normed + shift
        if self.gate:
            gate_out = gate if per_token else gate.unsqueeze(1).expand_as(x)
            return out, gate_out
        return out

    def extra_repr(self):
        s = f"D={self.D}, D_cond={self.D_cond}, eps={self.eps}"
        if not self.gate:
            s += ", gate=False"
        return s


def _output_ports_for(self, args):
    if not args.get("gate", True):
        return ("out",)
    return ("out", "gate")


def _returns_tuple(self, args):
    return args.get("gate", True)


def _relation(s):
    x = s.shape("x")
    cond = s.shape("cond")
    if cond is not None:
        if len(cond) not in (2, 3):
            s.error(
                "E_CONSTRAINT",
                f"adaln_zero cond must have rank 2 [B, D_cond] or rank 3 [B, T, D_cond], got rank {len(cond)}",
            )
        if len(cond) == 3:
            if x is not None and x[1] is not None:
                s.axis("cond", 1, x[1])
            elif cond[1] is not None:
                s.axis("x", 1, cond[1])
                s.axis("out", 1, cond[1])
    if "gate" in s.outputs:
        s.rank("gate", 3)
        x = s.shape("x")
        if x is not None:
            s.axis("gate", 1, x[1])
            s.axis("gate", 2, x[2])


_op = AdaLNZero.__hndl_operator__
_gate_port = Port(name="gate", pattern=None, dtype="compute", variadic=False)
object.__setattr__(_op, "outputs", (_op.outputs[0], _gate_port))
object.__setattr__(_op, "output_ports", ("out", "gate"))
object.__setattr__(_op, "_port_dtypes", {p.name: p.dtype for p in (*_op.inputs, *_op.outputs)})
object.__setattr__(_op, "output_ports_for", types.MethodType(_output_ports_for, _op))
object.__setattr__(_op, "returns_tuple", types.MethodType(_returns_tuple, _op))
object.__setattr__(_op, "relation", _relation)
