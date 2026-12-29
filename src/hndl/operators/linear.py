import torch
from torch.nn import functional as F
from torch.nn.utils import parametrizations

from ..errors import HNDLError
from ..operator import Arg, Example, MAX_DIMENSION_LITERAL, operator
from ._equalized import EqualLinear, eval_weight
from ._relations import non_image


def _normalize_l2_weight(weight, dim):
    if weight.dtype in (torch.float16, torch.bfloat16):
        return F.normalize(weight.float(), p=2.0, dim=dim, eps=1e-12).to(weight.dtype)
    return F.normalize(weight, p=2.0, dim=dim, eps=1e-12)


def _validate(args):
    if args['equalized'] and args['spectral_norm']:
        raise HNDLError('E_ARGUMENT', 'linear equalized=True cannot be combined with spectral_norm=True')
    weight_norm = args.get('weight_norm', 'none')
    if weight_norm != 'none':
        if args['spectral_norm']:
            raise HNDLError('E_ARGUMENT', 'linear weight_norm cannot be combined with spectral_norm=True')
        if args['equalized']:
            raise HNDLError('E_ARGUMENT', 'linear weight_norm cannot be combined with equalized=True')


def _reference(module):
    def apply(x):
        weight = eval_weight(module)
        weight_norm = getattr(module, "weight_norm", "none")
        if weight_norm == "l2_in":
            weight = _normalize_l2_weight(weight, dim=1)
        elif weight_norm == "l2_out":
            weight = _normalize_l2_weight(weight, dim=0)
        scale = (module.in_features ** -0.5) if getattr(module, "equalized", False) else 1
        return F.linear(x, weight * scale, module.bias)

    return apply


@operator(
    "linear",
    summary="Fully connected layer: a learned affine map on the last axis.",
    shape="x[B, ..., D_in] -> out[B, ..., D_out]",
    relation=non_image,
    reference=_reference,
    validate=_validate,
    args={
        "out_features": Arg(int, inferable=True, dim="D_out", min=1, max=MAX_DIMENSION_LITERAL,
                            help="Output width. Omit it to infer the width from what follows."),
        "in_features": Arg(int, inferable=True, dim="D_in", min=1, max=MAX_DIMENSION_LITERAL, positional=False,
                           help="Input width. Normally inferred from the incoming tensor."),
        "bias": Arg(bool, True, positional=False, help="Add a learned bias vector."),
        "spectral_norm": Arg(bool, False, positional=False,
                             help="Divide the weight by its largest singular value, estimated by power iteration."),
        "equalized": Arg(bool, False, positional=False, since="0.7.0",
                         help="Initialize raw weights N(0,1), zero bias, and scale weights by 1/sqrt(fan_in) at runtime."),
        "weight_norm": Arg(
            str,
            "none",
            choices=("none", "l2_in", "l2_out"),
            positional=False,
            since="0.20.0",
            help="Forward-time L2 weight normalization: 'none', 'l2_in' (unit rows along input dim=1), "
                 "or 'l2_out' (unit columns along output dim=0).",
        ),
    },
    examples=[
        Example("linear(64)\nrelu()\nlinear()", ("B", 128), ("B", 10),
                "The final width is inferred from the output contract."),
        Example("linear(32, bias=False)", ("B", 16), ("B", 32)),
        Example("linear(32, equalized=True)", ("B", 16), ("B", 32),
                "Equalized learning rate with unit gain and unchanged parameter shapes."),
        Example("linear(32, bias=False, weight_norm='l2_in')\nlinear(16, bias=False, weight_norm='l2_out')",
                ("B", 8, 16), ("B", 8, 16),
                "Hyperspherical unit-norm projections (nGPT / cosine classifiers) with unit rows or columns."),
        Example("linear(64)\nrelu()\nlinear()", ("B", 16, 32), ("B", 16, 8),
                "On a [B, T, D] sequence the map applies to every position."),
        Example("linear(128, spectral_norm=True)\nleaky_relu(0.2)\nlinear(spectral_norm=True)",
                ("B", 256), ("B", 1),
                "A spectrally normalized GAN critic head: every layer is 1-Lipschitz by construction."),
    ],
    category="core",
)
class Linear(EqualLinear):
    """Computes ``out = x @ weight.T + bias`` with ``weight`` of shape
    ``[out_features, in_features]``, applied to the last axis of ``[B, D]``
    or ``[B, T, D]`` inputs. No activation is applied; add one explicitly.
    Parameters are ``weight`` and, when enabled, ``bias``.

    ## Equalized learning rate

    ``equalized=True`` initializes raw weights from N(0,1) and biases at zero.
    Every forward uses ``weight / sqrt(in_features)``; bias remains unscaled.
    Gain and learning-rate multiplier are both one; activations remain separate.
    Parameter names and shapes are unchanged, but checkpoints and ``init=``
    contain raw weights. Loading ordinary linear weights directly therefore
    changes their effective scale. This option cannot combine with spectral norm
    or ``weight_norm``.

    ## Hyperspherical weight normalization

    ``weight_norm="l2_in"`` normalizes every row of ``weight[out, in]`` along
    ``dim=1`` (unit vectors in input space), and ``weight_norm="l2_out"``
    normalizes every column along ``dim=0`` (unit vectors in output space), via
    ``F.normalize(weight, p=2, dim=..., eps=1e-12)`` at forward time (accumulated
    in ``float32`` for ``float16``/``bfloat16`` stability). Parameter names and
    shapes remain unchanged (``weight`` and optional ``bias``), preserving weight
    tying, optimizer independence, ``torch.autograd.forward_ad``, and
    ``torch.compile(fullgraph=True)``. Cannot combine with ``spectral_norm=True``
    or ``equalized=True``.

    ## Spectral normalization

    With ``spectral_norm=True`` the weight is reparametrized as ``weight /
    sigma(weight)``, where ``sigma`` is the largest singular value estimated
    by one power iteration per forward pass
    (``torch.nn.utils.parametrizations.spectral_norm``). Each layer is then
    1-Lipschitz, which is the standard constraint for a GAN discriminator.

    The parametrization renames the registered state: the learned tensor
    becomes ``parametrizations.weight.original`` and ``weight`` turns into a
    computed attribute, with persistent buffers
    ``parametrizations.weight.0._u`` and ``parametrizations.weight.0._v``
    holding the power-iteration vectors. ``init`` and ``trainable``
    overrides must therefore target ``parametrizations.weight.original``
    instead of ``weight``; ``bias`` is unaffected. The power iteration
    refreshes the buffers in training mode only, so evaluation is a pure
    function of the stored state.
    """

    def __init__(self, in_features, out_features, bias, spectral_norm, equalized=False, weight_norm="none"):
        if equalized and spectral_norm:
            raise HNDLError('E_ARGUMENT', 'linear equalized=True cannot be combined with spectral_norm=True')
        if weight_norm not in ("none", "l2_in", "l2_out"):
            raise HNDLError('E_ARGUMENT', f"linear weight_norm must be 'none', 'l2_in', or 'l2_out', got {weight_norm!r}")
        if weight_norm != "none" and spectral_norm:
            raise HNDLError('E_ARGUMENT', 'linear weight_norm cannot be combined with spectral_norm=True')
        if weight_norm != "none" and equalized:
            raise HNDLError('E_ARGUMENT', 'linear weight_norm cannot be combined with equalized=True')
        self.weight_norm = str(weight_norm)
        super().__init__(in_features, out_features, bias, equalized=equalized)
        if spectral_norm:
            parametrizations.spectral_norm(self)

    def effective_weight(self):
        """Return the effective projection weight after any active scaling or normalization."""
        if self.weight_norm == "l2_in":
            return _normalize_l2_weight(self.weight, dim=1)
        if self.weight_norm == "l2_out":
            return _normalize_l2_weight(self.weight, dim=0)
        if self.equalized:
            return self.weight * self._scale
        return self.weight

    def forward(self, x):
        if self.weight_norm == "l2_in":
            return F.linear(x, _normalize_l2_weight(self.weight, dim=1), self.bias)
        if self.weight_norm == "l2_out":
            return F.linear(x, _normalize_l2_weight(self.weight, dim=0), self.bias)
        return super().forward(x)

    def extra_repr(self):
        base = super().extra_repr()
        if self.weight_norm != "none":
            return f"{base}, weight_norm={self.weight_norm!r}"
        return base
