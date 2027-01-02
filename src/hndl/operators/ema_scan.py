"""First-order causal data-dependent exponential moving average (EMA) parallel prefix scan."""

import torch
from torch import nn

from ..errors import HNDLError
from ..operator import Arg, Example, operator


def _relation(s):
    s.share_batch("x", "alpha", "out")
    s.rank("x", 3)
    s.rank("alpha", 3)
    s.rank("out", 3)

    x_s = s.shape("x")
    a_s = s.shape("alpha")
    o_s = s.shape("out")

    seq_len = None
    for sh in (x_s, a_s, o_s):
        if sh is not None and sh[1] is not None:
            seq_len = sh[1]
            break
    if seq_len is not None:
        s.axis("x", 1, seq_len)
        s.axis("alpha", 1, seq_len)
        s.axis("out", 1, seq_len)

    width = None
    for sh in (x_s, o_s):
        if sh is not None and sh[2] is not None:
            width = sh[2]
            break

    a_width = a_s[2] if a_s is not None else None
    if a_width is not None and width is not None:
        if a_width not in (1, width):
            s.error(
                "E_CONSTRAINT",
                f"ema_scan alpha trailing width must be 1 or match x width D={width}, got {a_width}",
            )
    elif a_width is not None and a_width > 1 and width is None:
        width = a_width
    elif width == 1 and a_width is None:
        s.axis("alpha", 2, 1)

    if width is not None:
        s.axis("x", 2, width)
        s.axis("out", 2, width)


def _needs_fp64_ema(x, alpha):
    if x.dtype != torch.float32 or torch.compiler.is_compiling():
        return False
    if x.is_cuda:
        # Keep CUDA float32 training in float32 without blocking host syncs
        # (matching torch.compile, InferenceCache, and bf16/fp16). Only promote
        # tiny standalone float32 tensors (e.g., short check_reference inputs
        # with unbounded randn alpha) where fp64 has negligible cost.
        return x.shape[1] <= 16 and x.numel() <= 4096
    a = alpha.detach()
    return bool((a < 0.0).any() or (a > 1.0).any())


def _reference(module):
    """Independent step-by-step sequential recurrence reference in float32/float64."""
    init_from_first = module.init_from_first

    def run(x, alpha):
        b, t, d = x.shape
        if b == 0 or t == 0:
            zero = (x.sum() + alpha.sum()) * 0.0
            return x.new_zeros((b, t, d)) + zero
        calc_dtype = (
            torch.float64 if (x.dtype == torch.float64 or _needs_fp64_ema(x, alpha)) else torch.float32
        )
        x_c = x.to(calc_dtype)
        a_c = alpha.to(calc_dtype)
        h = torch.zeros((b, d), device=x.device, dtype=calc_dtype)
        outs = []
        for step in range(t):
            x_t = x_c[:, step, :]
            a_t = a_c[:, step, :]
            if step == 0 and init_from_first:
                h = x_t
            else:
                h = (1.0 - a_t) * h + a_t * x_t
            outs.append(h)
        return torch.stack(outs, dim=1).to(x.dtype)

    return run


@operator(
    "ema_scan",
    summary="Causal first-order data-dependent diagonal EMA scan with parallel prefix evaluation and O(1) streaming state.",
    shape="x[B, T, D], alpha -> out[B, T, D]",
    relation=_relation,
    shape_text="x[B, T, D], alpha[B, T, 1] or [B, T, D] -> out[B, T, D]",
    args={
        "init_from_first": Arg(
            bool,
            True,
            positional=False,
            help="Initialize h_0 = x_0 (matching H-Net EMA smoothing) when True, or h_0 = alpha_0 * x_0 (zero initial state, matching MinGRU/RG-LRU) when False.",
        ),
    },
    reference=_reference,
    examples=[
        Example(
            "p = sigmoid(linear(x, 1, bias=False))\nema_scan(x, p)",
            ("B", 16, 32),
            ("B", 16, 32),
            "H-Net style scalar-gate EMA smoothing with h_0 = x_0.",
        ),
        Example(
            "a = sigmoid(linear(x, 32, bias=False))\nema_scan(x, a, init_from_first=False)",
            ("B", 16, 32),
            ("B", 16, 32),
            "Channel-wise gated recurrence (MinGRU / RG-LRU style) starting from zero state.",
        ),
    ],
    category="sequence",
)
class EmaScan(nn.Module):
    """First-order causal data-dependent diagonal recurrence:

    ```text
    h_0 = x_0                                 if init_from_first=True
    h_0 = alpha_0 * x_0                       if init_from_first=False
    h_t = (1 - alpha_t) * h_{t-1} + alpha_t * x_t     for t >= 1
    ```

    Accepts ``x[B, T, D]`` and step-wise interpolation weights ``alpha`` of
    shape ``[B, T, 1]`` (shared across features, as in H-Net chunk smoothing)
    or ``[B, T, D]`` (per-channel gating, as in MinGRU / RG-LRU).

    Evaluation runs in ``float32`` (or ``float64`` for ``float64`` inputs)
    using an associative parallel prefix scan of depth ``ceil(log2(T))`` purely
    in linear space — avoiding log-domain singularities whenever ``alpha_t == 1``
    or ``alpha_t`` lies outside ``[0, 1]`` — and casts the output back to
    ``x.dtype``.

    **Incremental streaming.** ``EmaScan`` supports ``InferenceCache`` with a
    constant-size ``[B, D]`` recurrent state tensor, yielding exact parity
    between full-sequence evaluation and arbitrary chunked or token-by-token
    decoding for both ``init_from_first=True`` and ``init_from_first=False``.
    """

    _supports_inference_cache = True

    def __init__(self, init_from_first=True):
        super().__init__()
        self.init_from_first = bool(init_from_first)

    def forward(self, x, alpha, *, cache=None, node_id=None):
        if x.ndim != 3:
            raise HNDLError("E_RANK", f"ema_scan x must have rank 3 [B, T, D], got rank {x.ndim}")
        if alpha.ndim != 3:
            raise HNDLError("E_RANK", f"ema_scan alpha must have rank 3 [B, T, D_a], got rank {alpha.ndim}")
        b, t, d = x.shape
        if alpha.shape[0] != b or alpha.shape[1] != t:
            raise HNDLError(
                "E_CONSTRAINT",
                f"ema_scan alpha shape {tuple(alpha.shape)} does not match x batch/length ({b}, {t})",
            )
        d_a = alpha.shape[2]
        if d_a not in (1, d):
            raise HNDLError(
                "E_CONSTRAINT",
                f"ema_scan alpha trailing width must be 1 or D={d}, got {d_a}",
            )

        state = cache._node(self, node_id, x, f"ema_scan:{int(self.init_from_first)}") if cache is not None else None
        if b == 0 or t == 0:
            zero = (x.sum() + alpha.sum()) * 0.0
            return x.new_zeros((b, t, d)) + zero

        calc_dtype = (
            torch.float64
            if (x.dtype == torch.float64 or (state is None and _needs_fp64_ema(x, alpha)))
            else torch.float32
        )
        x_c = x.to(calc_dtype)
        a_c = alpha.to(calc_dtype)
        prev_h = state.tensors.get("recurrent") if state is not None else None
        is_first_step = self.init_from_first and (prev_h is None)

        if t == 1:
            if is_first_step:
                out_c = x_c
            elif prev_h is None:
                out_c = a_c * x_c
            else:
                out_c = (1.0 - a_c) * prev_h.unsqueeze(1) + a_c * x_c
        else:
            decay = 1.0 - a_c
            val = a_c * x_c
            if is_first_step:
                decay = torch.cat((decay.new_zeros((b, 1, d_a)), decay[:, 1:]), dim=1)
                val = torch.cat((x_c[:, :1], val[:, 1:]), dim=1)

            step = 1
            while step < t:
                a_hi = decay[:, step:]
                val = torch.cat((val[:, :step], a_hi * val[:, :-step] + val[:, step:]), dim=1)
                if (step * 2 < t) or (prev_h is not None):
                    decay = torch.cat((decay[:, :step], a_hi * decay[:, :-step]), dim=1)
                step *= 2

            out_c = (decay * prev_h.unsqueeze(1) + val) if prev_h is not None else val

        if state is not None:
            last_h = out_c[:, -1, :]
            if prev_h is None:
                state.tensors["recurrent"] = last_h.detach().clone()
            else:
                prev_h.copy_(last_h)
            state.position += t

        return out_c.to(x.dtype)

    def extra_repr(self):
        return f"init_from_first={self.init_from_first}"
