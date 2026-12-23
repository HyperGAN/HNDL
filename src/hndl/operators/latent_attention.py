"""Multi-Head Latent Attention (MLA) with compressed KV cache and decoupled RoPE."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..inference import _decode_mask, _kv_append
from ..errors import HNDLError
from ..operator import PAIR, Arg, Example, operator
from ._packing import clear_packed_cache, project
from .rope import _cached_rope_tables, compute_rope_tables


def _refresh_absorbed_weights_hook(module, incompatible_keys):
    if getattr(module, "_weight_absorption", False):
        module.absorb_weights()


def _rotate_half(tensor):
    half = tensor.shape[-1] // 2
    return torch.cat((-tensor[..., half:], tensor[..., :half]), dim=-1)


def _relation(s):
    s.rank("x", 3)
    s.rank("out", 3)
    heads = s.args["heads"]
    qk_nope_head_dim = s.args["qk_nope_head_dim"]
    qk_rope_head_dim = s.args["qk_rope_head_dim"]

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
        if qk_nope_head_dim == 0 and d % heads != 0:
            s.error(
                "E_CONSTRAINT",
                f"latent_attention heads={heads} must divide width D={d} when qk_nope_head_dim=0",
            )
    if qk_rope_head_dim > 0 and qk_rope_head_dim % 2 != 0:
        s.error("E_CONSTRAINT", f"latent_attention qk_rope_head_dim must be even (got {qk_rope_head_dim})")

    spatial_shape = s.args.get("spatial_shape", (0, 0))
    if isinstance(spatial_shape, int):
        spatial_shape = (spatial_shape, spatial_shape)
    sh, sw = spatial_shape
    if sh > 0 or sw > 0:
        if sh < 1 or sw < 1:
            s.error("E_ARGUMENT", "latent_attention spatial_shape must have positive height and width")
        if qk_rope_head_dim == 0:
            s.error("E_ARGUMENT", "latent_attention spatial_shape requires qk_rope_head_dim > 0")
        elif qk_rope_head_dim % 4 != 0:
            s.error(
                "E_CONSTRAINT",
                f"latent_attention 2D axial RoPE requires qk_rope_head_dim divisible by 4 (got {qk_rope_head_dim})",
            )
        if shape is not None and shape[1] is not None and shape[1] != sh * sw:
            s.error(
                "E_CONSTRAINT",
                f"latent_attention spatial_shape={spatial_shape} covers {sh * sw} tokens, "
                f"but sequence length is {shape[1]}",
            )


def _reference(module):
    heads = module.heads
    d_nope = module.qk_nope_head_dim
    d_rope = module.qk_rope_head_dim
    d_v = module.v_head_dim
    scale = module.scale
    causal = module.causal

    def run(x):
        b, t, _ = x.shape

        c_kv = F.linear(x, module.kv_down.weight, module.kv_down.bias)
        c_kv = F.rms_norm(c_kv, (module.kv_lora_rank,), module.kv_norm.weight, module.kv_norm.eps)
        kc = F.linear(c_kv, module.k_up.weight, module.k_up.bias).view(b, t, heads, d_nope).transpose(1, 2)
        v = F.linear(c_kv, module.v_up.weight, module.v_up.bias).view(b, t, heads, d_v).transpose(1, 2)

        if d_rope > 0:
            kr_raw = F.linear(x, module.k_rope_proj.weight, module.k_rope_proj.bias)
            rope_scaling = getattr(module, "rope_scaling", "none")
            rope_scale = getattr(module, "rope_scale", 1.0)
            spatial_shape = getattr(module, "spatial_shape", (0, 0))
            cos_4d, sin_4d = compute_rope_tables(
                t, d_rope, x.device, x.dtype,
                theta=module.rope_theta, rope_scaling=rope_scaling, rope_scale=rope_scale, spatial_shape=spatial_shape,
            )
            cos = cos_4d[0, 0]
            sin = sin_4d[0, 0]
            kr = kr_raw * cos.unsqueeze(0) + _rotate_half(kr_raw) * sin.unsqueeze(0)
            kr = kr.unsqueeze(1).expand(b, heads, t, d_rope)
            k = torch.cat([kc, kr], dim=-1)
        else:
            k = kc

        if module.q_lora_rank > 0:
            cq = F.linear(x, module.q_down.weight, module.q_down.bias)
            cq = F.rms_norm(cq, (module.q_lora_rank,), module.q_norm.weight, module.q_norm.eps)
            q_all = F.linear(cq, module.q_up.weight, module.q_up.bias).view(b, t, heads, d_nope + d_rope).transpose(1, 2)
        else:
            q_all = F.linear(x, module.q_up.weight, module.q_up.bias).view(b, t, heads, d_nope + d_rope).transpose(1, 2)

        if d_rope > 0:
            qc = q_all[..., :d_nope]
            qr_raw = q_all[..., d_nope:]
            qr = qr_raw * cos.unsqueeze(0).unsqueeze(0) + _rotate_half(qr_raw) * sin.unsqueeze(0).unsqueeze(0)
            q = torch.cat([qc, qr], dim=-1)
        else:
            q = q_all

        scores = (q @ k.transpose(-2, -1)) * scale
        if causal:
            mask = torch.ones(t, t, device=x.device, dtype=torch.bool).triu(1)
            scores = scores.masked_fill(mask, float("-inf"))
        weights = scores.softmax(dim=-1)
        attended = weights @ v

        out = F.linear(
            attended.transpose(1, 2).contiguous().view(b, t, heads * d_v),
            module.o_proj.weight,
            module.o_proj.bias,
        )
        return out

    return run


@operator(
    "latent_attention",
    summary="Multi-Head Latent Attention (MLA) with compressed KV cache and decoupled RoPE.",
    shape="x[B, T, D] -> out[B, T, D]",
    relation=_relation,
    args={
        "heads": Arg(int, min=1, help="Number of query attention heads."),
        "kv_lora_rank": Arg(
            int, min=1, help="Compressed KV latent dimension d_c (e.g. 512 or D // 4)."
        ),
        "q_lora_rank": Arg(
            int,
            0,
            min=0,
            positional=False,
            help="Low-rank Q compression rank; 0 disables Q compression.",
        ),
        "qk_nope_head_dim": Arg(
            int,
            0,
            min=0,
            positional=False,
            help="NoPE query/key head dimension; 0 defaults to D // heads.",
        ),
        "qk_rope_head_dim": Arg(
            int,
            0,
            min=0,
            positional=False,
            help="Decoupled RoPE head dimension; 0 enables NoPE mode (Kimi Linear), >0 must be even.",
        ),
        "v_head_dim": Arg(
            int,
            0,
            min=0,
            positional=False,
            help="Value head dimension; 0 defaults to qk_nope_head_dim.",
        ),
        "causal": Arg(bool, True, positional=False, help="Apply causal autoregressive attention mask."),
        "rope_theta": Arg(
            float,
            10000.0,
            min=1.0,
            exclusive_min=True,
            positional=False,
            help="RoPE base frequency theta.",
        ),
        "rope_scaling": Arg(
            str,
            "none",
            choices=("none", "linear", "ntk", "yarn", "llama3"),
            positional=False,
            since="0.10.0",
            help="Frequency scaling algorithm for RoPE context extension.",
        ),
        "rope_scale": Arg(
            float,
            1.0,
            min=0.0,
            exclusive_min=True,
            positional=False,
            since="0.10.0",
            help="Frequency scale factor for context extension.",
        ),
        "spatial_shape": Arg(
            PAIR,
            (0, 0),
            min=0,
            positional=False,
            since="0.10.0",
            help="Token grid (H, W) for 2D axial RoPE, row-major with H*W == T.",
        ),
        "bias": Arg(bool, False, positional=False, help="Add learned bias to all projections."),
        "softmax_scale": Arg(
            float,
            0.0,
            min=0.0,
            positional=False,
            help="Softmax scale factor; 0 defaults to 1 / sqrt(qk_nope_head_dim + qk_rope_head_dim).",
        ),
    },
    examples=[
        Example(
            "latent_attention(4, 32, qk_nope_head_dim=16, qk_rope_head_dim=16, causal=True)",
            ("B", 16, 64),
            ("B", 16, 64),
            "MLA with 4 heads, KV LoRA rank 32, and decoupled RoPE.",
        ),
        Example(
            "latent_attention(4, 32, qk_rope_head_dim=0, causal=True)",
            ("B", 16, 64),
            ("B", 16, 64),
            "NoPE MLA without positional embeddings for hybrid linear-attention models.",
        ),
        Example(
            "latent_attention(4, 32, q_lora_rank=32, qk_nope_head_dim=16, qk_rope_head_dim=16)",
            ("B", 16, 64),
            ("B", 16, 64),
            "Full low-rank Q and KV compression MLA.",
        ),
    ],
    reference=_reference,
    category="sequence",
)
class LatentAttention(nn.Module):
    """Multi-Head Latent Attention (MLA) with low-rank KV compression and decoupled RoPE.

    Introduced in DeepSeek-V2/V3 and Kimi Linear, MLA down-projects keys and
    values into a shared latent vector ``c_kv = RMSNorm(W_DKV x)`` of rank
    ``kv_lora_rank``, which is up-projected into non-positional content keys
    and values. A separate decoupled RoPE key vector ``k_rope`` is shared
    across all query heads when ``qk_rope_head_dim > 0``, while setting
    ``qk_rope_head_dim = 0`` activates position-free NoPE mode.
    """

    def __init__(
        self,
        heads,
        kv_lora_rank,
        q_lora_rank=0,
        qk_nope_head_dim=0,
        qk_rope_head_dim=0,
        v_head_dim=0,
        causal=True,
        rope_theta=10000.0,
        rope_scaling="none",
        rope_scale=1.0,
        spatial_shape=(0, 0),
        bias=False,
        softmax_scale=0.0,
        *,
        D,
    ):
        super().__init__()
        self.heads = int(heads)
        self.kv_lora_rank = int(kv_lora_rank)
        self.q_lora_rank = int(q_lora_rank)
        self.D = int(D)
        if qk_nope_head_dim == 0:
            if self.D % self.heads != 0:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"latent_attention heads={self.heads} must divide width D={self.D} when qk_nope_head_dim=0",
                )
            self.qk_nope_head_dim = self.D // self.heads
        else:
            self.qk_nope_head_dim = int(qk_nope_head_dim)
        self.qk_rope_head_dim = int(qk_rope_head_dim)
        if self.qk_rope_head_dim > 0 and self.qk_rope_head_dim % 2 != 0:
            raise HNDLError(
                "E_CONSTRAINT",
                f"latent_attention qk_rope_head_dim must be even (got {self.qk_rope_head_dim})",
            )
        self.v_head_dim = int(v_head_dim) if v_head_dim > 0 else self.qk_nope_head_dim
        self.causal = bool(causal)
        self.rope_theta = float(rope_theta)
        self.rope_scaling = str(rope_scaling)
        self.rope_scale = float(rope_scale)
        sh = spatial_shape if not isinstance(spatial_shape, int) else (spatial_shape, spatial_shape)
        self.spatial_shape = (int(sh[0]), int(sh[1]))
        if self.spatial_shape != (0, 0):
            if self.spatial_shape[0] < 1 or self.spatial_shape[1] < 1:
                raise HNDLError("E_ARGUMENT", "latent_attention spatial_shape must have positive height and width")
            if self.qk_rope_head_dim == 0:
                raise HNDLError("E_ARGUMENT", "latent_attention spatial_shape requires qk_rope_head_dim > 0")
            if self.qk_rope_head_dim % 4 != 0:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"latent_attention 2D axial RoPE requires qk_rope_head_dim divisible by 4 "
                    f"(got {self.qk_rope_head_dim})",
                )
        self.bias = bool(bias)
        self.softmax_scale = float(softmax_scale)

        total_qk_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.scale = (
            self.softmax_scale if self.softmax_scale > 0.0 else 1.0 / math.sqrt(total_qk_dim)
        )

        self.kv_down = nn.Linear(self.D, self.kv_lora_rank, bias=self.bias)
        self.kv_norm = nn.RMSNorm(self.kv_lora_rank, eps=1e-6)
        self.k_up = nn.Linear(self.kv_lora_rank, self.heads * self.qk_nope_head_dim, bias=self.bias)
        self.v_up = nn.Linear(self.kv_lora_rank, self.heads * self.v_head_dim, bias=self.bias)

        if self.qk_rope_head_dim > 0:
            self.k_rope_proj = nn.Linear(self.D, self.qk_rope_head_dim, bias=self.bias)
            self._cache = {}
        else:
            self.k_rope_proj = None

        if self.q_lora_rank > 0:
            self.q_down = nn.Linear(self.D, self.q_lora_rank, bias=self.bias)
            self.q_norm = nn.RMSNorm(self.q_lora_rank, eps=1e-6)
            self.q_up = nn.Linear(self.q_lora_rank, self.heads * total_qk_dim, bias=self.bias)
        else:
            self.q_down = None
            self.q_norm = None
            self.q_up = nn.Linear(self.D, self.heads * total_qk_dim, bias=self.bias)

        self.o_proj = nn.Linear(self.heads * self.v_head_dim, self.D, bias=self.bias)
        self._weight_absorption = False
        self._absorbed_W_uk = None
        self._absorbed_W_o = None
        self._absorbed_W_o_flat = None
        self.register_load_state_dict_post_hook(_refresh_absorbed_weights_hook)

    @property
    def _rope_cache(self):
        return getattr(self, "_cache", {})

    def _apply(self, fn, recurse=True):
        res = super()._apply(fn, recurse=recurse)
        if hasattr(self, "_cache"):
            self._cache.clear()
        if getattr(self, "_hndl_packing", False):
            clear_packed_cache(self)
        if getattr(self, "_absorbed_W_uk", None) is not None:
            with torch.inference_mode(False), torch.no_grad():
                self._absorbed_W_uk = fn(self._absorbed_W_uk).detach().contiguous()
        if getattr(self, "_absorbed_W_o", None) is not None:
            with torch.inference_mode(False), torch.no_grad():
                self._absorbed_W_o = fn(self._absorbed_W_o).detach().contiguous()
                self._absorbed_W_o_flat = self._absorbed_W_o.reshape(
                    self.D, self.heads * self.kv_lora_rank
                ).contiguous()
        return res

    def _tables(self, end, dim, device, dtype, *, start=0, capacity=None):
        frozen_cos = self._buffers.get("_frozen_rope_cos")
        frozen_sin = self._buffers.get("_frozen_rope_sin")
        if (
            frozen_cos is not None
            and frozen_sin is not None
            and frozen_cos.device == device
            and frozen_cos.shape[-1] == dim
            and (
                frozen_cos.shape[-2] == end
                if self.rope_scaling == "yarn"
                else frozen_cos.shape[-2] >= end
            )
        ):
            cos = frozen_cos[0, 0] if frozen_cos.ndim == 4 else frozen_cos
            sin = frozen_sin[0, 0] if frozen_sin.ndim == 4 else frozen_sin
            if start != 0 or cos.shape[0] != end:
                cos, sin = cos[start:end], sin[start:end]
            if cos.dtype != dtype:
                cos, sin = cos.to(dtype), sin.to(dtype)
            return cos, sin
        cos, sin = _cached_rope_tables(self._cache, end, dim, device, dtype, self.rope_theta,
                                       self.rope_scaling, self.rope_scale, self.spatial_shape,
                                       start=start, capacity=capacity)
        return cos[0, 0], sin[0, 0]

    def absorb_weights(self):
        """Absorb k_up into q_proj and v_up into o_proj for low-memory inference.

        Eliminates uncompressed keys and values from memory by evaluating attention
        directly over compressed latent tokens c_kv. Supported for unbiased projections.
        """
        if self.bias or self.k_up.bias is not None or self.v_up.bias is not None:
            raise HNDLError(
                "E_UNSUPPORTED",
                "LatentAttention weight absorption is only supported when bias=False",
            )
        with torch.inference_mode(False), torch.no_grad():
            W_uk = self.k_up.weight.detach().view(self.heads, self.qk_nope_head_dim, self.kv_lora_rank)
            W_uv = self.v_up.weight.detach().view(self.heads, self.v_head_dim, self.kv_lora_rank)
            W_o = self.o_proj.weight.detach().view(self.D, self.heads, self.v_head_dim)
            W_o_abs = torch.einsum("mhk,hkc->mhc", W_o, W_uv).detach().contiguous()

            self._absorbed_W_uk = W_uk.contiguous()
            self._absorbed_W_o = W_o_abs
            self._absorbed_W_o_flat = W_o_abs.reshape(self.D, self.heads * self.kv_lora_rank).contiguous()
        self._weight_absorption = True
        return self

    def unabsorb_weights(self):
        """Release absorbed weight matrices and restore standard projection execution."""
        self._absorbed_W_uk = None
        self._absorbed_W_o = None
        self._absorbed_W_o_flat = None
        self._weight_absorption = False
        return self

    absorb_for_inference = absorb_weights

    def _absorbed_weights(self):
        if torch.is_grad_enabled() and any(
            p.requires_grad for p in (self.k_up.weight, self.v_up.weight, self.o_proj.weight)
        ):
            W_uk = self.k_up.weight.view(self.heads, self.qk_nope_head_dim, self.kv_lora_rank)
            W_uv = self.v_up.weight.view(self.heads, self.v_head_dim, self.kv_lora_rank)
            W_o = self.o_proj.weight.view(self.D, self.heads, self.v_head_dim)
            W_o_flat = torch.einsum("mhk,hkc->mhc", W_o, W_uv).reshape(
                self.D, self.heads * self.kv_lora_rank
            )
            return W_uk, W_o_flat
        return self._absorbed_W_uk, self._absorbed_W_o_flat

    @property
    def is_weight_absorbed(self):
        return getattr(self, "_weight_absorption", False)

    _supports_inference_cache = True

    def _forward_cached(self, x, cache, node_id):
        if not self.causal:
            raise HNDLError("E_UNSUPPORTED", "incremental latent_attention requires causal=True")
        if self.spatial_shape != (0, 0) or (self.qk_rope_head_dim and self.rope_scaling == "yarn"):
            raise HNDLError("E_UNSUPPORTED", "incremental MLA requires a length-independent, one-dimensional RoPE schedule")
        absorbed = self.is_weight_absorbed
        state = cache._node(self, node_id, x, f"latent_attention:{absorbed}")
        b, t, _ = x.shape
        offset, end = state.position, state.position + t
        c_kv = self.kv_norm(self.kv_down(x))
        q_input = self.q_norm(self.q_down(x)) if self.q_lora_rank > 0 else x
        qk_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        q = self.q_up(q_input).view(b, t, self.heads, qk_dim).transpose(1, 2)
        if self.qk_rope_head_dim > 0:
            cos, sin = self._tables(end, self.qk_rope_head_dim, x.device, q.dtype,
                                    start=offset, capacity=cache.max_seq_len)
            kr_raw = self.k_rope_proj(x)
            kr = kr_raw * cos.unsqueeze(0) + _rotate_half(kr_raw) * sin.unsqueeze(0)
            qr_raw = q[..., self.qk_nope_head_dim:]
            qr = qr_raw * cos[None, None] + _rotate_half(qr_raw) * sin[None, None]
        else:
            kr = c_kv.new_empty(b, t, 0)
            qr = None
        if absorbed:
            # Store one latent vector and one shared rotary key per token,
            # rather than expanded per-head keys and values.
            latent, rotary = _kv_append(cache, state, c_kv[:, None], kr[:, None])
            W_uk, W_o_flat = self._absorbed_weights()
            q_abs = torch.matmul(q[..., :self.qk_nope_head_dim], W_uk)
            scores = torch.matmul(q_abs, latent.transpose(-2, -1))
            if qr is not None:
                scores = scores + torch.matmul(qr, rotary.transpose(-2, -1))
            scores = scores * self.scale
            if t > 1:
                mask = _decode_mask(offset, t, end, x.device)
                scores = scores.masked_fill(~mask, float("-inf"))
            attended = torch.matmul(scores.softmax(dim=-1), latent)
            result = F.linear(
                attended.transpose(1, 2).reshape(b, t, self.heads * self.kv_lora_rank),
                W_o_flat,
                self.o_proj.bias,
            )
        else:
            if getattr(self, "_hndl_packing", False):
                k_raw, v_raw = project(self, c_kv, ("k_up", "v_up"))
            else:
                k_raw, v_raw = self.k_up(c_kv), self.v_up(c_kv)
            kc = k_raw.view(b, t, self.heads, self.qk_nope_head_dim).transpose(1, 2)
            v = v_raw.view(b, t, self.heads, self.v_head_dim).transpose(1, 2)
            if qr is not None:
                k = torch.cat((kc, kr[:, None].expand(b, self.heads, t, self.qk_rope_head_dim)), dim=-1)
                q = torch.cat((q[..., :self.qk_nope_head_dim], qr), dim=-1)
            else:
                k = kc
            k, v = _kv_append(cache, state, k, v)
            if offset == 0:
                attended = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=None, is_causal=(t > 1), scale=self.scale
                )
            else:
                mask = _decode_mask(offset, t, end, x.device) if t > 1 else None
                attended = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, is_causal=False, scale=self.scale
                )
            result = self.o_proj(attended.transpose(1, 2).reshape(b, t, self.heads * self.v_head_dim))
        state.position = end
        return result

    def forward(self, x, *, cache=None, node_id=None):
        if cache is not None:
            return self._forward_cached(x, cache, node_id)
        b, t, _ = x.shape
        if self.spatial_shape != (0, 0):
            expected_tokens = self.spatial_shape[0] * self.spatial_shape[1]
            if t != expected_tokens:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"latent_attention spatial_shape={self.spatial_shape} covers {expected_tokens} tokens, "
                    f"but input carries T={t}",
                )
        c_kv = self.kv_norm(self.kv_down(x))
        # The head width cannot be inferred from a zero-element projection.
        qk_dim = self.qk_nope_head_dim + self.qk_rope_head_dim

        if getattr(self, "_weight_absorption", False):
            if self.q_lora_rank > 0:
                cq = self.q_norm(self.q_down(x))
                q_all = self.q_up(cq).view(b, t, self.heads, qk_dim).transpose(1, 2)
            else:
                q_all = self.q_up(x).view(b, t, self.heads, qk_dim).transpose(1, 2)

            qc = q_all[..., : self.qk_nope_head_dim]
            W_uk, W_o_flat = self._absorbed_weights()
            q_abs = torch.matmul(qc, W_uk)
            c_kv_b1 = c_kv.unsqueeze(1)
            scores_c = torch.matmul(q_abs, c_kv_b1.transpose(-2, -1))

            if self.qk_rope_head_dim > 0:
                qr_raw = q_all[..., self.qk_nope_head_dim :]
                cos, sin = self._tables(t, self.qk_rope_head_dim, x.device, q_all.dtype)
                cos_u = cos.unsqueeze(0).unsqueeze(0)
                sin_u = sin.unsqueeze(0).unsqueeze(0)
                qr = qr_raw * cos_u + _rotate_half(qr_raw) * sin_u
                kr_raw = self.k_rope_proj(x)
                kr = kr_raw * cos.unsqueeze(0) + _rotate_half(kr_raw) * sin.unsqueeze(0)
                scores_r = torch.matmul(qr, kr.unsqueeze(1).transpose(-2, -1))
                scores = (scores_c + scores_r) * self.scale
            else:
                scores = scores_c * self.scale

            if self.causal:
                causal_mask = torch.full((t, t), float("-inf"), device=x.device, dtype=scores.dtype).triu(1)
                scores = scores + causal_mask

            attn_weights = scores.softmax(dim=-1)
            attn_c = torch.matmul(attn_weights, c_kv_b1)
            return F.linear(
                attn_c.transpose(1, 2).reshape(b, t, self.heads * self.kv_lora_rank),
                W_o_flat,
                self.o_proj.bias,
            )

        if getattr(self, "_hndl_packing", False):
            k_raw, v_raw = project(self, c_kv, ("k_up", "v_up"))
        else:
            k_raw, v_raw = self.k_up(c_kv), self.v_up(c_kv)
        kc = k_raw.view(b, t, self.heads, self.qk_nope_head_dim).transpose(1, 2)
        v = v_raw.view(b, t, self.heads, self.v_head_dim).transpose(1, 2)

        if self.qk_rope_head_dim > 0:
            kr_raw = self.k_rope_proj(x)
            cos, sin = self._tables(t, self.qk_rope_head_dim, x.device, kc.dtype)
            kr = kr_raw * cos.unsqueeze(0) + _rotate_half(kr_raw) * sin.unsqueeze(0)
            kr = kr.unsqueeze(1).expand(b, self.heads, t, self.qk_rope_head_dim)
            k = torch.cat((kc, kr), dim=-1)
        else:
            k = kc

        if self.q_lora_rank > 0:
            cq = self.q_norm(self.q_down(x))
            q_all = self.q_up(cq).view(b, t, self.heads, qk_dim).transpose(1, 2)
        else:
            q_all = self.q_up(x).view(b, t, self.heads, qk_dim).transpose(1, 2)

        if self.qk_rope_head_dim > 0:
            qr_raw = q_all[..., self.qk_nope_head_dim :]
            cos_u = cos.unsqueeze(0).unsqueeze(0)
            sin_u = sin.unsqueeze(0).unsqueeze(0)
            qr = qr_raw * cos_u + _rotate_half(qr_raw) * sin_u
            q = torch.cat((q_all[..., : self.qk_nope_head_dim], qr), dim=-1)
        else:
            q = q_all

        out_attn = F.scaled_dot_product_attention(q, k, v, scale=self.scale, is_causal=self.causal)
        out = self.o_proj(out_attn.transpose(1, 2).contiguous().view(b, t, self.heads * self.v_head_dim))
        return out

    def extra_repr(self):
        extras = [
            f"heads={self.heads}",
            f"kv_lora_rank={self.kv_lora_rank}",
            f"qk_nope_head_dim={self.qk_nope_head_dim}",
            f"qk_rope_head_dim={self.qk_rope_head_dim}",
            f"v_head_dim={self.v_head_dim}",
            f"causal={self.causal}",
        ]
        if self.rope_scaling != "none":
            extras.append(f"rope_scaling='{self.rope_scaling}'")
        if self.rope_scale != 1.0:
            extras.append(f"rope_scale={self.rope_scale}")
        if self.spatial_shape != (0, 0):
            extras.append(f"spatial_shape={self.spatial_shape}")
        return ", ".join(extras)
