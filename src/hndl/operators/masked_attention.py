import math

import torch
from torch import nn
from torch.nn import functional as F

from ..errors import HNDLError
from ..operator import Arg, Example, operator
from ._packing import clear_packed_cache, project
from .layer_norm import LayerNorm
from .rms_norm import RMSNorm


def _relation(s):
    mask_dtype = s.dtype("mask")
    if mask_dtype is not None and mask_dtype != "bool":
        s.error("E_DTYPE", f"masked_attention mask must be bool, got {mask_dtype}")

    s.share_batch("x", "mask", "out")
    s.rank("x", 3)
    s.rank("out", 3)

    x_shape = s.shape("x")
    out_shape = s.shape("out")
    mask_shape = s.shape("mask")

    if mask_shape is not None:
        mask_rank = len(mask_shape)
        if mask_rank not in (2, 3):
            s.error(
                "E_RANK",
                f"masked_attention mask must have rank 2 [B, T] or rank 3 [B, T, T], got rank {mask_rank}",
            )

    t_candidates = []
    if x_shape is not None and x_shape[1] is not None:
        t_candidates.append(x_shape[1])
    if out_shape is not None and out_shape[1] is not None:
        t_candidates.append(out_shape[1])
    if mask_shape is not None:
        if mask_shape[1] is not None:
            t_candidates.append(mask_shape[1])
        if len(mask_shape) == 3 and mask_shape[2] is not None:
            t_candidates.append(mask_shape[2])

    if t_candidates:
        seq_len = t_candidates[0]
        s.axis("x", 1, seq_len)
        s.axis("out", 1, seq_len)
        if mask_shape is not None:
            s.axis("mask", 1, seq_len)
            if len(mask_shape) == 3:
                s.axis("mask", 2, seq_len)

    heads = s.args["heads"]
    kv_heads = s.args.get("kv_heads", 0)
    head_dim = s.args.get("head_dim", 0)
    if kv_heads > 0 and heads % kv_heads != 0:
        s.error("E_CONSTRAINT", f"heads={heads} must be divisible by kv_heads={kv_heads}")

    width = None
    for shape in (x_shape, out_shape):
        if shape is not None and len(shape) == 3 and shape[2] is not None:
            width = shape[2]
            break
    if width is not None and head_dim == 0 and width % heads != 0:
        s.error("E_CONSTRAINT", f"heads={heads} must divide the model width D={width}")


def _split_heads(tensor, heads, head_dim):
    batch, positions, _ = tensor.shape
    return tensor.view(batch, positions, heads, head_dim).transpose(1, 2)


def _prepare_mask(mask, batch, positions, causal, device):
    if mask.dtype != torch.bool:
        raise HNDLError("E_DTYPE", f"masked_attention mask must have dtype bool, got {mask.dtype}")
    if mask.ndim == 2:
        if tuple(mask.shape) != (batch, positions):
            raise HNDLError(
                "E_CONSTRAINT",
                f"masked_attention 2D mask shape {tuple(mask.shape)} does not match (B={batch}, T={positions})",
            )
        attn_mask = mask[:, None, None, :]
    elif mask.ndim == 3:
        if tuple(mask.shape) != (batch, positions, positions):
            raise HNDLError(
                "E_CONSTRAINT",
                f"masked_attention 3D mask shape {tuple(mask.shape)} does not match "
                f"(B={batch}, T={positions}, T={positions})",
            )
        attn_mask = mask[:, None, :, :]
    else:
        raise HNDLError(
            "E_RANK",
            f"masked_attention mask must have rank 2 [B, T] or rank 3 [B, T, T], got rank {mask.ndim}",
        )
    if causal:
        causal_mask = torch.tril(torch.ones((positions, positions), device=device, dtype=torch.bool))
        attn_mask = attn_mask & causal_mask
    has_valid = attn_mask.any(dim=-1, keepdim=True)
    safe_mask = attn_mask | ~has_valid
    return safe_mask, has_valid


def _reference(module):
    """Explicit ``softmax(QK^T / sqrt(head_dim) + mask) V`` with all-False row guard."""

    def run(x, mask):
        batch, positions, _ = x.shape
        heads, kv_heads, head_dim = module.heads, module.kv_heads, module.head_dim
        q = _split_heads(module.q_proj(x), heads, head_dim)
        k = _split_heads(module.k_proj(x), kv_heads, head_dim)
        v = _split_heads(module.v_proj(x), kv_heads, head_dim)
        if module.qk_norm in ("layer_norm", "rms_norm"):
            q = module.q_norm(q)
            k = module.k_norm(k)
        if kv_heads != heads:
            repeats = heads // kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)
        safe_mask, has_valid = _prepare_mask(mask, batch, positions, module.causal, x.device)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
        scores = scores.masked_fill(~safe_mask, float("-inf"))
        weights = scores.softmax(dim=-1)
        weights = weights * has_valid.to(weights.dtype)
        attended = weights @ v
        merged = attended.transpose(1, 2).reshape(batch, positions, heads * head_dim)
        return module.o_proj(merged)

    return run


@operator(
    "masked_attention",
    identity="masked_attention",
    version=1,
    summary="Multi-head self-attention with an explicit per-example [B, T] or pairwise [B, T, T] boolean mask.",
    shape="x[B, T, D], mask:bool -> out[B, T, D]",
    relation=_relation,
    shape_text="x[B, T, D], mask[B, T]:bool or mask[B, T, T]:bool -> out[B, T, D]",
    args={
        "heads": Arg(int, min=1, help="Number of query attention heads; must divide D when head_dim=0."),
        "kv_heads": Arg(
            int,
            0,
            min=0,
            positional=False,
            help="Number of key/value heads for GQA/MQA; 0 means kv_heads == heads. Must divide heads.",
        ),
        "head_dim": Arg(
            int,
            0,
            min=0,
            positional=False,
            help="Per-head dimension override; 0 means D // heads.",
        ),
        "causal": Arg(
            bool,
            False,
            positional=False,
            help="Combine the boolean mask with a lower-triangular causal mask via logical AND.",
        ),
        "dropout": Arg(
            float,
            0.0,
            min=0.0,
            max=1.0,
            exclusive_max=True,
            positional=False,
            help="Dropout probability on the attention weights, applied in training mode only.",
        ),
        "bias": Arg(
            bool,
            True,
            positional=False,
            help="Add a learned bias to each of the four projections.",
        ),
        "qk_norm": Arg(
            str,
            "none",
            choices=("none", "layer_norm", "rms_norm"),
            positional=False,
            help='Per-head query/key normalization: "none", "layer_norm", or "rms_norm".',
        ),
        "eps": Arg(
            float,
            1e-6,
            min=0.0,
            exclusive_min=True,
            positional=False,
            help="Epsilon for QK normalization.",
        ),
    },
    reference=_reference,
    examples=[
        Example(
            's = mean(x, 2)\nm = cast(s, "bool")\nmasked_attention(x, m, 4)',
            ("B", 8, 16),
            ("B", 8, 16),
            "Per-example [B, T] boolean key mask with 4 attention heads.",
        ),
        Example(
            'k = transpose(x, 1, 2)\npairs = matmul(x, k)\nm = cast(pairs, "bool")\n'
            "masked_attention(x, m, 2, causal=True)",
            ("B", 6, 16),
            ("B", 6, 16),
            "Pairwise [B, T, T] boolean attention mask combined with causal masking.",
        ),
    ],
    category="sequence",
)
class MaskedAttention(nn.Module):
    """Multi-head self-attention on a ``[B, T, D]`` sequence controlled by an
    explicit boolean attention mask ``mask`` where ``True`` marks allowed
    positions and ``False`` masks them out.

    Two boolean mask layouts are accepted:

    - **Per-example key mask** ``mask[B, T]``: expanded to ``[B, 1, 1, T]`` so
      every query attends only to keys ``j`` where ``mask[b, j]`` is ``True``.
    - **Pairwise mask** ``mask[B, T, T]``: expanded to ``[B, 1, T, T]`` so
      query ``i`` attends to key ``j`` when ``mask[b, i, j]`` is ``True``.

    When ``causal=True``, the expanded mask is combined via logical AND with a
    lower-triangular ``[T, T]`` causal mask.

    **All-False row safety.** If every key for a given query row is masked out
    (all ``False``), standard masked softmax produces ``NaN`` in both forward
    and backward passes. ``MaskedAttention`` guards against this by feeding a
    non-empty ``safe_mask = attn_mask | ~has_valid`` into
    ``F.scaled_dot_product_attention`` and multiplying the attended output by
    ``has_valid`` afterwards, ensuring finite outputs and finite zero gradients
    for fully masked rows.

    **Submodules.** ``q_proj``, ``k_proj``, ``v_proj``, and ``o_proj`` are
    ``nn.Linear`` layers (supporting packed QKV projection via HNDL's packing
    runtime), with optional ``q_norm`` and ``k_norm`` submodules when
    ``qk_norm`` is ``"layer_norm"`` or ``"rms_norm"``. ``dropout`` is active in
    training mode only; at ``dropout=0`` forward is deterministic in both train
    and eval modes.
    """

    def __init__(
        self,
        heads,
        kv_heads=0,
        head_dim=0,
        causal=False,
        dropout=0.0,
        bias=True,
        qk_norm="none",
        eps=1e-6,
        *,
        D,
    ):
        super().__init__()
        self.heads = int(heads)
        self.kv_heads = int(kv_heads) if kv_heads > 0 else self.heads
        if self.heads % self.kv_heads != 0:
            raise HNDLError("E_CONSTRAINT", f"heads={self.heads} must be divisible by kv_heads={self.kv_heads}")
        if head_dim == 0:
            if D % self.heads != 0:
                raise HNDLError("E_CONSTRAINT", f"heads={self.heads} must divide the model width D={D}")
            self.head_dim = D // self.heads
        else:
            self.head_dim = int(head_dim)
        self.causal = bool(causal)
        self.dropout = float(dropout)
        self.bias = bool(bias)
        self.qk_norm = str(qk_norm)
        if self.qk_norm not in ("none", "layer_norm", "rms_norm"):
            raise HNDLError("E_ARGUMENT", f"qk_norm must be one of none, layer_norm, rms_norm; got {self.qk_norm!r}")
        self.eps = float(eps)

        q_dim = self.heads * self.head_dim
        kv_dim = self.kv_heads * self.head_dim
        self.q_proj = nn.Linear(D, q_dim, bias=self.bias)
        self.k_proj = nn.Linear(D, kv_dim, bias=self.bias)
        self.v_proj = nn.Linear(D, kv_dim, bias=self.bias)
        self.o_proj = nn.Linear(q_dim, D, bias=self.bias)

        if self.qk_norm == "layer_norm":
            self.q_norm = LayerNorm(eps=self.eps, affine=True, D=self.head_dim)
            self.k_norm = LayerNorm(eps=self.eps, affine=True, D=self.head_dim)
        elif self.qk_norm == "rms_norm":
            self.q_norm = RMSNorm(eps=self.eps, affine=True, D=self.head_dim)
            self.k_norm = RMSNorm(eps=self.eps, affine=True, D=self.head_dim)

    def _apply(self, fn, recurse=True):
        res = super()._apply(fn, recurse=recurse)
        if getattr(self, "_hndl_packing", False):
            clear_packed_cache(self)
        return res

    def forward(self, x, mask):
        batch, positions, _ = x.shape
        heads, kv_heads, head_dim = self.heads, self.kv_heads, self.head_dim
        qp, kp, vp = project(self, x, ("q_proj", "k_proj", "v_proj"))
        q = _split_heads(qp, heads, head_dim)
        k = _split_heads(kp, kv_heads, head_dim)
        v = _split_heads(vp, kv_heads, head_dim)

        if self.qk_norm in ("layer_norm", "rms_norm"):
            q = self.q_norm(q)
            k = self.k_norm(k)

        safe_mask, has_valid = _prepare_mask(mask, batch, positions, self.causal, x.device)
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=safe_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
            enable_gqa=(kv_heads != heads),
        )
        attended = attended * has_valid.to(attended.dtype)
        merged = attended.transpose(1, 2).reshape(batch, positions, heads * head_dim)
        return self.o_proj(merged)

    def extra_repr(self):
        opts = ""
        if self.kv_heads != self.heads:
            opts += f", kv_heads={self.kv_heads}"
        if not self.bias:
            opts += ", bias=False"
        if self.qk_norm != "none":
            opts += f", qk_norm={self.qk_norm!r}"
        return f"heads={self.heads}, head_dim={self.head_dim}, causal={self.causal}, dropout={self.dropout}{opts}"
