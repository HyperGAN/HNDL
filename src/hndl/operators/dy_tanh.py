"""Dynamic Tanh (dy_tanh) normalization / activation operator."""

import torch
from torch import nn

from ..operator import Arg, Example, operator


def _relation(s):
    shape = s.shape("x") or s.shape("out")
    if shape is None:
        return
    rank = len(shape)
    s.rank("x", rank)
    s.rank("out", rank)
    s.equal("x", "out")
    dim = s.args.get("dim")
    shape = s.shape("x") or s.shape("out")
    if shape is not None and shape[-1] is not None:
        d = shape[-1]
        if dim is None or dim == 0:
            s.arg("dim", d)
        elif dim != d:
            s.error("E_CONSTRAINT", f"dy_tanh dim={dim} does not match tensor dim {d}")


def _reference(module):
    alpha = module.alpha
    fn = getattr(module, "fn", "tanh")
    shift = getattr(module, "shift", None)
    affine = module.affine
    gamma = module.gamma if affine else None
    beta = module.beta if affine else None

    def run(x):
        z = alpha * x
        if shift is not None:
            z = z + shift
        scaled = torch.erf(z) if fn == "erf" else torch.tanh(z)
        if affine:
            return scaled * gamma + beta
        return scaled

    return run


@operator(
    "dy_tanh",
    identity="dynamic_tanh",
    param_roles={"alpha": "norm_scale", "shift": "norm_bias", "gamma": "norm_scale", "beta": "norm_bias"},
    summary="Dynamic Tanh / Dynamic Erf (Derf) pointwise normalization with learned alpha, optional shift, and affine scaling.",
    shape="x[B, ..., D] -> out[B, ..., D]",
    relation=_relation,
    args={
        "dim": Arg(int, inferable=True, dim="D", min=1, help="Feature dimension D."),
        "init_alpha": Arg(float, 1.0, positional=False, help="Initial value for learned scalar alpha."),
        "affine": Arg(bool, True, positional=False, help="Learn affine per-channel gamma and beta."),
        "fn": Arg(
            str,
            "tanh",
            choices=("tanh", "erf"),
            positional=False,
            since="0.21.0",
            help="Pointwise squashing function: 'tanh' (DyT) or 'erf' (Derf, arXiv:2512.10938).",
        ),
        "learn_shift": Arg(
            bool,
            False,
            positional=False,
            since="0.21.0",
            help="Learn scalar shift s in fn(alpha * x + s) (Derf).",
        ),
    },
    examples=[
        Example(
            "dy_tanh(dim=32)",
            ("B", 8, 32),
            ("B", 8, 32),
            "Dynamic Tanh normalization with learned alpha and affine gamma/beta.",
        ),
        Example(
            'dy_tanh(dim=32, init_alpha=0.5, fn="erf", learn_shift=True)',
            ("B", 8, 32),
            ("B", 8, 32),
            "Dynamic Erf (Derf) normalization: gamma * erf(alpha * x + s) + beta.",
        ),
    ],
    reference=_reference,
    category="activation",
)
class DyTanh(nn.Module):
    """Dynamic Tanh / Dynamic Erf (Derf) activation layer:
    ``y = gamma * fn(alpha * x + s) + beta`` where ``fn`` is ``tanh`` (DyT) or
    ``erf`` (Derf, arXiv:2512.10938) and optional learned scalar shift ``s`` is
    enabled via ``learn_shift=True``.
    """

    def __init__(self, dim=0, init_alpha=1.0, affine=True, fn="tanh", learn_shift=False, *, D=0):
        super().__init__()
        actual_dim = int(dim) if dim > 0 else int(D)
        self.dim = actual_dim
        self.affine = bool(affine)
        self.fn = str(fn)
        self.learn_shift = bool(learn_shift)

        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))
        if self.learn_shift:
            self.shift = nn.Parameter(torch.tensor(0.0))
        else:
            self.register_parameter("shift", None)
        if self.affine and self.dim > 0:
            self.gamma = nn.Parameter(torch.ones(self.dim))
            self.beta = nn.Parameter(torch.zeros(self.dim))
        else:
            self.register_parameter("gamma", None)
            self.register_parameter("beta", None)

    def forward(self, x):
        z = self.alpha * x
        if self.shift is not None:
            z = z + self.shift
        scaled = torch.erf(z) if self.fn == "erf" else torch.tanh(z)
        if self.affine and self.gamma is not None:
            return scaled * self.gamma + self.beta
        return scaled

    def extra_repr(self):
        parts = [f"dim={self.dim}", f"affine={self.affine}"]
        if self.fn != "tanh":
            parts.append(f"fn={self.fn!r}")
        if self.learn_shift:
            parts.append("learn_shift=True")
        return ", ".join(parts)
