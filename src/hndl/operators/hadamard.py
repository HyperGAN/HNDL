"""Fast normalized orthogonal Walsh-Hadamard transform (FWHT) over the last axis."""

import torch
from torch import nn
from torch.nn import functional as F

from ..errors import HNDLError
from ..operator import Example, SUPPORTED_RANKS, operator


def _is_power_of_two(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


def _sylvester_matrix(d: int, device, dtype) -> torch.Tensor:
    h = torch.ones((1, 1), device=device, dtype=dtype)
    size = 1
    while size < d:
        top = torch.cat((h, h), dim=1)
        bot = torch.cat((h, -h), dim=1)
        h = torch.cat((top, bot), dim=0)
        size *= 2
    return h * (d ** -0.5)


def _fwht(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    if d == 1:
        return x
    orig_shape = x.shape
    calc_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
    y = x.to(calc_dtype) if calc_dtype != x.dtype else x
    h = y.reshape(-1, d)
    rows = h.shape[0]
    step = 1
    while step < d:
        groups = d // (2 * step)
        h = h.reshape(rows * groups, 2, step)
        a = h[:, 0, :]
        b = h[:, 1, :]
        h = torch.stack((a + b, a - b), dim=1)
        step *= 2
    out = h.reshape(orig_shape) * (d ** -0.5)
    return out.to(x.dtype) if out.dtype != x.dtype else out


def _relation(s):
    x_s = s.shape("x")
    out_s = s.shape("out")
    rank = len(x_s) if x_s is not None else (len(out_s) if out_s is not None else None)
    if rank is None:
        return
    if rank not in SUPPORTED_RANKS:
        ranks = ", ".join(map(str, SUPPORTED_RANKS))
        s.error("E_CONSTRAINT", f"hadamard input rank {rank} is unsupported; expected one of ({ranks})")
    s.rank("x", rank)
    s.rank("out", rank)
    s.equal("x", "out")
    x_s = s.shape("x")
    out_s = s.shape("out")
    d = x_s[-1] if x_s[-1] is not None else out_s[-1]
    if d is not None and not _is_power_of_two(d):
        s.error("E_CONSTRAINT", f"hadamard requires a power-of-2 last dimension D, got D={d}")


def _reference(module):
    """Explicit dense Sylvester matrix product ``(H_D / sqrt(D)) @ x``."""

    def run(x):
        d = x.shape[-1]
        if not _is_power_of_two(d):
            raise HNDLError("E_CONSTRAINT", f"hadamard requires a power-of-2 last dimension D, got D={d}")
        if d == 1:
            return x
        calc_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        y = x.to(calc_dtype) if calc_dtype != x.dtype else x
        mat = _sylvester_matrix(d, x.device, calc_dtype)
        out = F.linear(y, mat)
        return out.to(x.dtype) if out.dtype != x.dtype else out

    return run


@operator(
    "hadamard",
    summary="Fast normalized orthogonal Walsh-Hadamard transform (H @ x / sqrt(D)) over the last axis.",
    shape="x[B, ..., D] -> out[B, ..., D]",
    relation=_relation,
    reference=_reference,
    examples=[
        Example("hadamard()", ("B", 16), ("B", 16),
                "Normalized 16-point Walsh-Hadamard mixing over a rank-2 feature batch."),
        Example("hadamard()\nhadamard()", ("B", 8, 32), ("B", 8, 32),
                "Exact involutory property: applying hadamard twice recovers the input."),
        Example("hadamard()", ("B", 4, 8, 16), ("B", 4, 8, 16),
                "Head-wise Walsh-Hadamard rotation on [B, H, T, D] tensors (DeepSeek-V3.2 DSA / QuaRot)."),
    ],
    category="arithmetic",
)
class Hadamard(nn.Module):
    """Normalized orthogonal Walsh-Hadamard transform ``(H_D / sqrt(D)) @ x``
    applied along the last axis ``D`` of rank 2--5 tensors ``x[B, ..., D]``.

    ``D`` must be a positive power of two (``1, 2, 4, 8, ...``). Computed via
    the ``O(D log D)`` Sylvester butterfly recurrence with zero parameters and
    zero persistent buffers:

    ```text
    H_1  = [1]
    H_2m = [[H_m,  H_m],
            [H_m, -H_m]]
    out  = (H_D @ x) / sqrt(D)
    ```

    The transform is symmetric, orthogonal (``||hadamard(x)||_2 == ||x||_2``),
    and involutory (``hadamard(hadamard(x)) == x``). Reduced-precision inputs
    (``float16`` / ``bfloat16``) accumulate the butterfly stages in ``float32``
    before casting back to the input dtype. Strictly tokenwise along every
    non-feature axis and safe for ``InferenceCache`` streaming,
    ``torch.autograd.forward_ad``, ``torch.compile(fullgraph=True)``, and
    standalone code generation.
    """

    def forward(self, x):
        if x.ndim not in SUPPORTED_RANKS:
            ranks = ", ".join(map(str, SUPPORTED_RANKS))
            raise HNDLError("E_RANK", f"hadamard input rank {x.ndim} is unsupported; expected one of ({ranks})")
        d = x.shape[-1]
        if not _is_power_of_two(d):
            raise HNDLError("E_CONSTRAINT", f"hadamard requires a power-of-2 last dimension D, got D={d}")
        return _fwht(x)

    def extra_repr(self):
        return ""
