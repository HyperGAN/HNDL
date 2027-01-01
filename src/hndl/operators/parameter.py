"""Learnable parameter tensor broadcast across the runtime batch dimension."""

import torch
from torch import nn

from ..errors import HNDLError
from ..operator import Arg, Example, INTS, MAX_DIMENSION_LITERAL, PARAMETER_ROLES, operator


def _relation(s):
    shape = s.args["shape"]
    if not shape:
        # An omitted shape is read from the output contract by finalize.
        return
    s.rank("out", len(shape) + 1)
    for axis, value in enumerate(shape, 1):
        s.axis("out", axis, value)


def _validate(args):
    if len(args["shape"]) > 4:
        raise HNDLError("E_ARGUMENT", "parameter shape must have at most four non-batch dimensions")


def _finalize(args, input_shapes, output_shapes):
    return {**args, "shape": tuple(output_shapes["out"][1:])}


def _reference(module):
    weight = module.weight
    shape = module.shape

    def run(x):
        return weight.expand(x.shape[0], *shape)

    return run


@operator(
    "parameter",
    param_roles={"weight": "embedding"},
    summary="Emit a learnable tensor of fixed non-batch shape broadcast across the batch.",
    shape="x[B, ...]:any -> out",
    relation=_relation,
    shape_text="out == [B, *shape]; x contributes only its batch extent and device",
    args={
        "shape": Arg(
            INTS,
            (),
            min=1,
            max=MAX_DIMENSION_LITERAL,
            help="Non-batch dimensions of the learnable parameter. Omit to infer from the output contract.",
        ),
        "init_std": Arg(
            float,
            0.02,
            min=0.0,
            positional=False,
            help="Standard deviation for normal initialization when init_kind='normal'.",
        ),
        "init_kind": Arg(
            str,
            "normal",
            choices=("normal", "constant"),
            positional=False,
            help="Initialization scheme for the parameter: 'normal' (zero-mean) or 'constant'.",
        ),
        "init_value": Arg(
            float,
            0.0,
            positional=False,
            help="Fill value when init_kind='constant'.",
        ),
        "role": Arg(
            str,
            "embedding",
            choices=tuple(sorted(PARAMETER_ROLES)),
            positional=False,
            help="Parameter role used by HNDL initialization and weight-decay policies.",
        ),
    },
    positional_rest="shape",
    validate=_validate,
    finalize=_finalize,
    reference=_reference,
    examples=[
        Example(
            "regs = parameter(5, 16)\nconcat(regs, x, axis=1)",
            ("B", 8, 16),
            ("B", 13, 16),
            "Prepend a learnable [CLS] plus 4 register tokens to a patch sequence.",
        ),
        Example(
            'bias = parameter(8, init_kind="constant", init_value=0.1, role="bias")\nadd(x, bias)',
            ("B", 8),
            ("B", 8),
            "A learnable constant-initialized per-feature bias vector.",
        ),
        Example(
            "h = linear(12)\np = parameter()\nadd(h, p)",
            ("B", 4, 6),
            ("B", 4, 12),
            "An omitted shape is inferred from the output contract imposed by add.",
        ),
    ],
    category="core",
)
class Parameter(nn.Module):
    """Learnable parameter tensor of shape ``[1, *shape]`` broadcast over batch ``B``.

    ```text
    out = weight.expand(B, *shape)
    ```

    Give the non-batch dimensions positionally (``parameter(5, 64)``) or as
    ``shape=(5, 64)``, or omit them to infer from downstream contracts. The
    incoming tensor ``x`` supplies only the runtime batch size and device (any
    rank and dtype are accepted, including integer token ids). Gradients flow
    into ``weight`` while ``x`` receives no gradient from this node.

    Useful for learnable ``[CLS]`` + register tokens (DINOv3, ViT-5), in-context
    conditioning tokens (JiT, iMF), attentive pooler / Perceiver / DETR queries
    (V-JEPA 2), and general learned basis or bias tensors.
    """

    def __init__(self, shape, init_std=0.02, init_kind="normal", init_value=0.0, role="embedding"):
        super().__init__()
        self.shape = tuple(int(d) for d in shape)
        self.init_std = float(init_std)
        self.init_kind = str(init_kind)
        self.init_value = float(init_value)
        self.role = str(role)
        self.weight = nn.Parameter(torch.empty(1, *self.shape))
        if self.init_kind == "constant":
            nn.init.constant_(self.weight, self.init_value)
        else:
            nn.init.normal_(self.weight, mean=0.0, std=self.init_std)
        self.__hndl_param_roles__ = {"weight": self.role}

    def forward(self, x):
        return self.weight.expand(x.shape[0], *self.shape)

    def extra_repr(self):
        parts = [f"shape={self.shape}", f"init_kind={self.init_kind!r}"]
        if self.init_kind == "normal":
            parts.append(f"init_std={self.init_std}")
        else:
            parts.append(f"init_value={self.init_value}")
        if self.role != "embedding":
            parts.append(f"role={self.role!r}")
        return ", ".join(parts)
