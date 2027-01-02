"""Associative O(N) kernelized linear self-attention with optional causal streaming."""

import torch
from torch import nn
from torch.nn import functional as F

from ..errors import HNDLError
from ..kernels._dispatch import dispatch_kernel, has_kernel_dispatch
from ..operator import Arg, Example, operator
from ._packing import clear_packed_cache, project

_CHUNK_SIZE = 64


def _split_heads(tensor, heads, head_dim):
    batch, positions, _ = tensor.shape
    return tensor.view(batch, positions, heads, head_dim).transpose(1, 2)


def _apply_feature_map(tensor, feature_map):
    if feature_map == "relu":
        return F.relu(tensor)
    if feature_map == "elu_plus_one":
        return F.elu(tensor) + 1.0
    if feature_map == "silu":
        return F.silu(tensor)
    raise HNDLError("E_ARGUMENT", f"Unsupported feature_map={feature_map!r}")


def _safe_denom(den, eps, feature_map):
    if feature_map == "silu":
        return den.abs().clamp_min(1.0) + eps
    return den + eps


def _relation(s):
    heads = s.args["heads"]
    kv_heads = s.args.get("kv_heads", 0)
    head_dim = s.args.get("head_dim", 0)
    if kv_heads > 0 and heads % kv_heads != 0:
        s.error("E_CONSTRAINT", f"heads={heads} must be divisible by kv_heads={kv_heads}")

    width = None
    for port in ("x", "out"):
        shape = s.shape(port)
        if shape is not None and len(shape) == 3 and shape[2] is not None:
            width = shape[2]
            break
    if width is not None and head_dim == 0 and width % heads != 0:
        s.error(
            "E_CONSTRAINT",
            f"linear_attention heads={heads} must divide model width D={width} when head_dim=0",
        )


def _reference(module):
    """Explicit associative (non-causal) or step-by-step recurrent (causal) reference."""
    heads = module.heads
    kv_heads = module.kv_heads
    head_dim = module.head_dim
    feature_map = module.feature_map
    causal = module.causal
    eps = module.eps

    def run(x):
        batch, positions, _ = x.shape
        if batch == 0 or positions == 0:
            return x * 0.0
        q = _split_heads(F.linear(x, module.q_proj.weight, module.q_proj.bias), heads, head_dim)
        k = _split_heads(F.linear(x, module.k_proj.weight, module.k_proj.bias), kv_heads, head_dim)
        v = _split_heads(F.linear(x, module.v_proj.weight, module.v_proj.bias), kv_heads, head_dim)
        if kv_heads != heads:
            repeats = heads // kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)

        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        q_f = _apply_feature_map(q.to(calc_dtype), feature_map)
        k_f = _apply_feature_map(k.to(calc_dtype), feature_map)
        v_f = v.to(calc_dtype)

        if not causal:
            state = torch.matmul(k_f.transpose(-2, -1), v_f)
            norm = k_f.sum(dim=-2)
            num = torch.matmul(q_f, state)
            den = torch.matmul(q_f, norm.unsqueeze(-1))
            out = num / _safe_denom(den, eps, feature_map)
        else:
            state = torch.zeros(batch, heads, head_dim, head_dim, device=x.device, dtype=calc_dtype)
            norm = torch.zeros(batch, heads, head_dim, device=x.device, dtype=calc_dtype)
            steps = []
            for step in range(positions):
                k_t = k_f[:, :, step]
                v_t = v_f[:, :, step]
                q_t = q_f[:, :, step]
                state = state + k_t.unsqueeze(-1) * v_t.unsqueeze(-2)
                norm = norm + k_t
                num_t = torch.matmul(q_t.unsqueeze(-2), state).squeeze(-2)
                den_t = (q_t * norm).sum(dim=-1, keepdim=True)
                steps.append(num_t / _safe_denom(den_t, eps, feature_map))
            out = torch.stack(steps, dim=2)

        merged = out.to(x.dtype).transpose(1, 2).reshape(batch, positions, heads * head_dim)
        return F.linear(merged, module.o_proj.weight, module.o_proj.bias)

    return run


@operator(
    "linear_attention",
    summary="Associative O(N) kernelized linear self-attention over a [B, T, D] sequence.",
    shape="x[B, T, D] -> out[B, T, D]",
    relation=_relation,
    shape_text="out matches x[B, T, D]; heads divides D when head_dim=0, and kv_heads divides heads when kv_heads>0",
    args={
        "heads": Arg(
            int,
            min=1,
            help="Number of query attention heads; must divide model width D when head_dim=0.",
        ),
        "kv_heads": Arg(
            int,
            0,
            min=0,
            positional=False,
            help="Number of key/value heads for GQA/MQA; 0 defaults to heads. Must divide heads.",
        ),
        "head_dim": Arg(
            int,
            0,
            min=0,
            positional=False,
            help="Per-head dimension override; 0 defaults to D // heads.",
        ),
        "feature_map": Arg(
            str,
            "relu",
            choices=("relu", "elu_plus_one", "silu"),
            positional=False,
            help='Kernel feature map applied to Q and K: "relu" (SANA), "elu_plus_one" (elu(x)+1), or "silu".',
        ),
        "causal": Arg(
            bool,
            False,
            positional=False,
            help="Use causal associative prefix sums; enables incremental InferenceCache streaming.",
        ),
        "qkv_bias": Arg(
            bool,
            False,
            positional=False,
            help="Add a learned bias to the query, key, and value projections.",
        ),
        "out_bias": Arg(
            bool,
            True,
            positional=False,
            help="Add a learned bias to the output projection.",
        ),
        "eps": Arg(
            float,
            1e-6,
            min=0,
            exclusive_min=True,
            positional=False,
            help="Epsilon stabilizing the kernel attention denominator.",
        ),
    },
    examples=[
        Example(
            "linear_attention(4)",
            ("B", 16, 32),
            ("B", 16, 32),
            "SANA-style bidirectional ReLU linear attention with 4 heads of width 8.",
        ),
        Example(
            'linear_attention(4, kv_heads=2, feature_map="elu_plus_one", causal=True)',
            ("B", 12, 32),
            ("B", 12, 32),
            "Causal grouped-query linear attention with ELU+1 feature map.",
        ),
        Example(
            'linear_attention(2, head_dim=12, feature_map="silu", qkv_bias=True, out_bias=False)',
            ("B", 8, 16),
            ("B", 8, 16),
            "Linear attention with explicit head_dim=12 and SiLU kernel.",
        ),
    ],
    reference=_reference,
    category="sequence",
)
class LinearAttention(nn.Module):
    """Associative O(N) kernelized linear self-attention on ``[B, T, D]`` sequences.

    Applies a kernel feature map ``phi`` to queries and keys and evaluates the
    associative contraction in float32 (or float64 for float64 inputs) for
    fp16/bf16 numerical stability:

    ```text
    # Non-causal (exact SANA when feature_map="relu"):
    S     = phi(K)^T @ V                        # [B, kv_heads, head_dim, head_dim]
    z     = sum_j phi(K_j)                      # [B, kv_heads, head_dim]
    out_i = (phi(Q_i) @ S) / denom(phi(Q_i) . z, eps)

    # Causal prefix sums (chunkwise parallel forward, O(1) recurrent step with InferenceCache):
    S_t   = sum_{j <= t} phi(K_j)^T V_j
    z_t   = sum_{j <= t} phi(K_j)
    out_t = (phi(Q_t) @ S_t) / denom(phi(Q_t) . z_t, eps)
    ```

    For non-negative maps (``"relu"`` and ``"elu_plus_one"``), ``denom(d, eps) = d + eps``.
    For signed ``"silu"``, ``denom(d, eps) = max(|d|, 1) + eps`` prevents pole instabilities
    and near-zero cancellation spikes when positive and negative kernel terms cancel.

    Submodules are ``q_proj``, ``k_proj``, ``v_proj``, and ``o_proj`` (``nn.Linear``).
    When ``causal=True``, ``_supports_inference_cache`` is enabled and ``InferenceCache``
    stores constant-size running ``S[B, kv_heads, head_dim, head_dim]`` and
    ``z[B, kv_heads, head_dim]`` tensors in accumulation precision.
    """

    def __init__(
        self,
        heads,
        kv_heads=0,
        head_dim=0,
        feature_map="relu",
        causal=False,
        qkv_bias=False,
        out_bias=True,
        eps=1e-6,
        *,
        D,
    ):
        super().__init__()
        self.D = int(D)
        self.heads = int(heads)
        if self.heads < 1:
            raise HNDLError("E_ARGUMENT", f"heads must be >= 1, got {heads!r}")
        self.kv_heads = self.heads if not kv_heads else int(kv_heads)
        if self.kv_heads < 1 or self.heads % self.kv_heads != 0:
            raise HNDLError(
                "E_CONSTRAINT",
                f"heads={self.heads} must be divisible by kv_heads={self.kv_heads}",
            )
        if not head_dim:
            if self.D % self.heads != 0:
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"linear_attention heads={self.heads} must divide model width D={self.D} when head_dim=0",
                )
            self.head_dim = self.D // self.heads
        else:
            self.head_dim = int(head_dim)
            if self.head_dim < 1:
                raise HNDLError("E_ARGUMENT", f"head_dim must be >= 1, got {head_dim!r}")
        if feature_map not in ("relu", "elu_plus_one", "silu"):
            raise HNDLError(
                "E_ARGUMENT",
                f"feature_map must be one of relu, elu_plus_one, silu; got {feature_map!r}",
            )
        self.feature_map = str(feature_map)
        self.causal = bool(causal)
        self.qkv_bias = bool(qkv_bias)
        self.out_bias = bool(out_bias)
        self.eps = float(eps)
        if self.eps <= 0.0:
            raise HNDLError("E_ARGUMENT", f"eps must be > 0, got {eps!r}")
        self._supports_inference_cache = self.causal

        q_dim = self.heads * self.head_dim
        kv_dim = self.kv_heads * self.head_dim
        self.q_proj = nn.Linear(self.D, q_dim, bias=self.qkv_bias)
        self.k_proj = nn.Linear(self.D, kv_dim, bias=self.qkv_bias)
        self.v_proj = nn.Linear(self.D, kv_dim, bias=self.qkv_bias)
        self.o_proj = nn.Linear(q_dim, self.D, bias=self.out_bias)

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        if getattr(self, "_hndl_packing", False):
            clear_packed_cache(self)
        return result

    def forward(self, x, *, cache=None, node_id=None):
        if cache is not None and not self.causal:
            raise HNDLError("E_UNSUPPORTED", "incremental linear_attention requires causal=True")
        batch, positions, _ = x.shape
        if batch == 0 or positions == 0:
            return x * 0.0

        if getattr(self, "_hndl_packing", False):
            qp, kp, vp = project(self, x, ("q_proj", "k_proj", "v_proj"))
        else:
            qp = self.q_proj(x)
            kp = self.k_proj(x)
            vp = self.v_proj(x)

        q = _split_heads(qp, self.heads, self.head_dim)
        k = _split_heads(kp, self.kv_heads, self.head_dim)
        v = _split_heads(vp, self.kv_heads, self.head_dim)

        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        q_f = _apply_feature_map(q.to(calc_dtype), self.feature_map)
        k_f = _apply_feature_map(k.to(calc_dtype), self.feature_map)
        v_f = v.to(calc_dtype)
        repeats = self.heads // self.kv_heads

        dispatched = False
        if has_kernel_dispatch("linear_attention", self):
            dispatched, out = dispatch_kernel(
                "linear_attention",
                self,
                tensors=(q_f, k_f, v_f),
                kwargs={
                    "causal": self.causal,
                    "feature_map": self.feature_map,
                    "eps": self.eps,
                    "heads": self.heads,
                    "kv_heads": self.kv_heads,
                    "head_dim": self.head_dim,
                    "cache": cache,
                    "in_dtype": x.dtype,
                },
            )
        if dispatched:
            pass
        elif not self.causal:
            kv_state = torch.matmul(k_f.transpose(-2, -1), v_f)
            k_sum = k_f.sum(dim=-2)
            if repeats == 1:
                num = torch.matmul(q_f, kv_state)
                den = torch.matmul(q_f, k_sum.unsqueeze(-1))
            else:
                q_g = q_f.view(batch, self.kv_heads, repeats, positions, self.head_dim)
                num = torch.matmul(q_g, kv_state.unsqueeze(2)).reshape(batch, self.heads, positions, self.head_dim)
                den = torch.matmul(q_g, k_sum.unsqueeze(2).unsqueeze(-1)).reshape(batch, self.heads, positions, 1)
            out = num / _safe_denom(den, self.eps, self.feature_map)
        else:
            state = cache._node(self, node_id, x, "linear_attention") if cache is not None else None
            if state is not None:
                kv_state = state.tensors.get("S")
                k_sum = state.tensors.get("z")
                if kv_state is None or k_sum is None:
                    kv_state = torch.zeros(
                        batch, self.kv_heads, self.head_dim, self.head_dim, device=x.device, dtype=calc_dtype
                    )
                    k_sum = torch.zeros(
                        batch, self.kv_heads, self.head_dim, device=x.device, dtype=calc_dtype
                    )
                    state.tensors["S"] = kv_state
                    state.tensors["z"] = k_sum
            else:
                kv_state = torch.zeros(
                    batch, self.kv_heads, self.head_dim, self.head_dim, device=x.device, dtype=calc_dtype
                )
                k_sum = torch.zeros(
                    batch, self.kv_heads, self.head_dim, device=x.device, dtype=calc_dtype
                )

            if positions == 1:
                k0 = k_f[:, :, 0]
                v0 = v_f[:, :, 0]
                kv_state = kv_state + k0.unsqueeze(-1) * v0.unsqueeze(-2)
                k_sum = k_sum + k0
                if repeats == 1:
                    num = torch.matmul(q_f, kv_state)
                    den = torch.matmul(q_f, k_sum.unsqueeze(-1))
                else:
                    q_g = q_f.view(batch, self.kv_heads, repeats, 1, self.head_dim)
                    num = torch.matmul(q_g, kv_state.unsqueeze(2)).reshape(batch, self.heads, 1, self.head_dim)
                    den = torch.matmul(q_g, k_sum.unsqueeze(2).unsqueeze(-1)).reshape(batch, self.heads, 1, 1)
                out = num / _safe_denom(den, self.eps, self.feature_map)
            else:
                chunks = []
                for start in range(0, positions, _CHUNK_SIZE):
                    end = min(start + _CHUNK_SIZE, positions)
                    chunk_len = end - start
                    qc = q_f[:, :, start:end]
                    kc = k_f[:, :, start:end]
                    vc = v_f[:, :, start:end]
                    if repeats == 1:
                        scores = torch.tril(torch.matmul(qc, kc.transpose(-2, -1)))
                        num_c = torch.matmul(scores, vc) + torch.matmul(qc, kv_state)
                        den_c = scores.sum(dim=-1, keepdim=True) + torch.matmul(qc, k_sum.unsqueeze(-1))
                    else:
                        qc_g = qc.view(batch, self.kv_heads, repeats, chunk_len, self.head_dim)
                        scores = torch.tril(torch.matmul(qc_g, kc.unsqueeze(2).transpose(-2, -1)))
                        num_c = (
                            torch.matmul(scores, vc.unsqueeze(2)) + torch.matmul(qc_g, kv_state.unsqueeze(2))
                        ).reshape(batch, self.heads, chunk_len, self.head_dim)
                        den_c = (
                            scores.sum(dim=-1, keepdim=True)
                            + torch.matmul(qc_g, k_sum.unsqueeze(2).unsqueeze(-1))
                        ).reshape(batch, self.heads, chunk_len, 1)
                    chunks.append(num_c / _safe_denom(den_c, self.eps, self.feature_map))
                    if end < positions or state is not None:
                        kv_state = kv_state + torch.matmul(kc.transpose(-2, -1), vc)
                        k_sum = k_sum + kc.sum(dim=-2)
                out = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=2)

            if state is not None:
                state.tensors["S"].copy_(kv_state)
                state.tensors["z"].copy_(k_sum)
                state.position += positions

        merged = out.to(x.dtype).transpose(1, 2).reshape(batch, positions, self.heads * self.head_dim)
        return self.o_proj(merged)

    def extra_repr(self):
        opts = ""
        if self.kv_heads != self.heads:
            opts += f", kv_heads={self.kv_heads}"
        if self.feature_map != "relu":
            opts += f", feature_map={self.feature_map!r}"
        if self.causal:
            opts += ", causal=True"
        if self.qkv_bias:
            opts += ", qkv_bias=True"
        if not self.out_bias:
            opts += ", out_bias=False"
        return f"heads={self.heads}, head_dim={self.head_dim}{opts}, eps={self.eps}"
