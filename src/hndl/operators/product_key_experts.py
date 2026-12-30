"""O(sqrt(N)) 2D product-key million-expert singleton memory layer (DeepMind PEER)."""

import torch
from torch import nn
from torch.nn import functional as F

from ..errors import HNDLError
from ..operator import Arg, Example, MAX_DIMENSION_LITERAL, operator

ACTIVATIONS = ("gelu", "silu", "relu")
QUERY_NORMS = ("layer_norm", "rms_norm", "none")
MAX_SUBKEYS = 46340  # floor(sqrt(2**31 - 1)) so subkeys**2 <= MAX_DIMENSION_LITERAL


def _apply_activation(tensor, name):
    if name == "gelu":
        return F.gelu(tensor)
    if name == "silu":
        return F.silu(tensor)
    return F.relu(tensor)


def _validate(args):
    subkeys = int(args["subkeys"])
    top_k = int(args["top_k"])
    key_dim = int(args["key_dim"])
    if key_dim % 2 != 0:
        raise HNDLError("E_ARGUMENT", f"product_key_experts key_dim={key_dim} must be even")
    num_experts = subkeys * subkeys
    if top_k > num_experts:
        raise HNDLError(
            "E_ARGUMENT",
            f"product_key_experts top_k={top_k} cannot exceed total experts subkeys**2={num_experts}",
        )


def _relation(s):
    shape = s.shape("x") or s.shape("out")
    if shape is not None and len(shape) not in (2, 3):
        s.error(
            "E_RANK",
            f"product_key_experts expects [B, D] or [B, T, D], got rank {len(shape)}",
        )


def _reference(module):
    """Brute-force full-N Cartesian key oracle proving O(sqrt(N)) top-k equivalence."""

    def run(x):
        orig_shape = x.shape
        flat_x = x.reshape(-1, module.d_model)
        n_tok = flat_x.shape[0]
        if n_tok == 0:
            return x.new_zeros(orig_shape)

        q = module.query_proj(flat_x).view(n_tok, module.heads, module.key_dim)
        if module.q_norm is not None:
            q = module.q_norm(q)

        work_dtype = q.dtype
        if torch.is_autocast_enabled(x.device.type):
            work_dtype = torch.get_autocast_dtype(x.device.type)
            if q.dtype != work_dtype:
                q = q.to(work_dtype)

        ka = module.keys_a if module.keys_a.dtype == work_dtype else module.keys_a.to(work_dtype)
        kb = module.keys_b if module.keys_b.dtype == work_dtype else module.keys_b.to(work_dtype)
        full_a = ka[:, :, None, :].expand(module.heads, module.subkeys, module.subkeys, module.half_key_dim)
        full_b = kb[:, None, :, :].expand(module.heads, module.subkeys, module.subkeys, module.half_key_dim)
        full_keys = torch.cat((full_a, full_b), dim=-1).reshape(module.heads, module.num_experts, module.key_dim)

        full_scores = torch.einsum("nhd,hed->nhe", q, full_keys)
        top_scores, idx = torch.topk(full_scores, module.top_k, dim=-1, largest=True, sorted=True)
        weights = torch.softmax(top_scores, dim=-1)

        x_work = flat_x if flat_x.dtype == work_dtype else flat_x.to(work_dtype)
        u_w = module.u_weights if module.u_weights.dtype == work_dtype else module.u_weights.to(work_dtype)
        v_w = module.v_weights if module.v_weights.dtype == work_dtype else module.v_weights.to(work_dtype)

        u = u_w[idx]  # [N_tok, H, top_k, D]
        v = v_w[idx]  # [N_tok, H, top_k, D]
        pre_act = (u * x_work[:, None, None, :]).sum(dim=-1)
        act = _apply_activation(pre_act, module.activation)
        out = ((weights * act).unsqueeze(-1) * v).sum(dim=(1, 2))
        if out.dtype != x.dtype and not torch.is_autocast_enabled(x.device.type):
            out = out.to(x.dtype)
        return out.reshape(orig_shape)

    return run


@operator(
    "product_key_experts",
    param_roles={
        "keys_a": "embedding",
        "keys_b": "embedding",
        "u_weights": "embedding",
        "v_weights": "embedding",
    },
    summary="O(sqrt(N)) 2D product-key routing over N = subkeys**2 sparse singleton rank-1 experts (PEER).",
    shape="x[B, ..., D] -> out[B, ..., D]",
    relation=_relation,
    validate=_validate,
    reference=_reference,
    shape_text="x[B, D] or x[B, T, D] -> out matching x",
    args={
        "subkeys": Arg(
            int,
            min=2,
            max=MAX_SUBKEYS,
            help="Number of sub-keys per 2D factor bank (K_sub >= 2); total singleton experts N = subkeys ** 2.",
        ),
        "heads": Arg(
            int,
            4,
            min=1,
            max=MAX_DIMENSION_LITERAL,
            positional=False,
            help="Number of independent product-key retrieval heads.",
        ),
        "top_k": Arg(
            int,
            8,
            min=1,
            max=MAX_DIMENSION_LITERAL,
            positional=False,
            help="Number of top singleton experts retrieved per head (1 <= top_k <= subkeys ** 2).",
        ),
        "key_dim": Arg(
            int,
            32,
            min=2,
            max=MAX_DIMENSION_LITERAL,
            positional=False,
            help="Per-head query/key dimension (must be even; split equally across both sub-key banks).",
        ),
        "activation": Arg(
            str,
            "gelu",
            choices=ACTIVATIONS,
            positional=False,
            help="Nonlinearity applied to each singleton expert projection u^T x.",
        ),
        "query_norm": Arg(
            str,
            "layer_norm",
            choices=QUERY_NORMS,
            positional=False,
            help="Per-head normalization applied to projected queries before sub-key scoring.",
        ),
        "eps": Arg(
            float,
            1e-6,
            min=0.0,
            exclusive_min=True,
            positional=False,
            help="Numerical stability epsilon for query_norm.",
        ),
    },
    examples=[
        Example(
            "product_key_experts(8, heads=4, top_k=6, key_dim=16)",
            ("B", 6, 16),
            ("B", 6, 16),
            "PEER sequence layer over 64 singleton experts (8x8 product keys) with 4 heads and top-6 retrieval.",
        ),
        Example(
            "product_key_experts(4, heads=2, top_k=6, key_dim=8, activation=\"silu\", query_norm=\"rms_norm\")",
            ("B", 16),
            ("B", 16),
            "Rank-2 [B, D] PEER layer with RMSNorm queries, SiLU experts, and top_k > subkeys.",
        ),
        Example(
            "linear(24)\n"
            "product_key_experts(16, heads=2, top_k=4, key_dim=12, activation=\"relu\", query_norm=\"none\")\n"
            "linear()",
            ("B", 6, 12),
            ("B", 6, 8),
            "256 singleton experts (16x16 product keys) sandwiched between linear projections.",
        ),
    ],
    category="memory",
)
class ProductKeyExperts(nn.Module):
    """Parameter Efficient Expert Retrieval (PEER, arXiv:2407.04153) layer
    performing exact $O(\\sqrt{N})$ 2D product-key top-k routing over
    $N = \\text{subkeys}^2$ singleton rank-1 experts.

    For each input token $x \\in \\mathbb{R}^D$:

    ```text
    q = query_norm(query_proj(x).view(..., heads, key_dim))
    q1, q2 = split(q, key_dim // 2, dim=-1)
    s1 = q1 @ keys_a.T                                # [..., heads, subkeys]
    s2 = q2 @ keys_b.T                                # [..., heads, subkeys]
    top_scores, idx = product_key_topk(s1, s2, top_k) # exact global top-k of N = subkeys**2 sums
    PEER(x) = sum_{h=1..heads} sum_{m=1..top_k} softmax_m(top_scores[h, m])
              * act(u_weights[idx[h, m]] . x) * v_weights[idx[h, m]]
    ```

    Taking the top $k_{\\text{sub}} = \\min(\\text{top\\_k}, \\text{subkeys})$
    entries from each sub-key bank, forming their $k_{\\text{sub}}^2$ Cartesian
    sums, and selecting the top ``top_k`` pairs is mathematically guaranteed to
    return the exact global top-``top_k`` composite keys among all
    $N = \\text{subkeys}^2$ product keys while reducing router cost from $O(N)$
    to $O(\\sqrt{N})$.

    Only the ``heads * top_k`` retrieved rows of ``u_weights[N, D]`` and
    ``v_weights[N, D]`` are fetched via ``F.embedding`` per token, allowing
    scaling to millions of singleton experts (e.g., ``subkeys=1024`` for
    $N = 1,048,576$) with sparse compute and active parameters.

    Operates independently per token on ``[B, D]`` and ``[B, T, D]`` inputs
    (tokenwise streaming-safe with zero ``InferenceCache`` overhead).
    """

    def __init__(
        self,
        subkeys,
        heads=4,
        top_k=8,
        key_dim=32,
        activation="gelu",
        query_norm="layer_norm",
        eps=1e-6,
        *,
        D,
    ):
        super().__init__()
        self.subkeys = int(subkeys)
        self.heads = int(heads)
        self.top_k = int(top_k)
        self.key_dim = int(key_dim)
        self.activation = str(activation)
        self.query_norm = str(query_norm)
        self.eps = float(eps)
        self.d_model = int(D)

        if self.subkeys < 2 or self.subkeys > MAX_SUBKEYS:
            raise HNDLError(
                "E_ARGUMENT",
                f"product_key_experts subkeys must be in [2, {MAX_SUBKEYS}], got {self.subkeys}",
            )
        if self.heads < 1:
            raise HNDLError("E_ARGUMENT", f"product_key_experts heads must be >= 1, got {self.heads}")
        if self.key_dim < 2 or self.key_dim % 2 != 0:
            raise HNDLError(
                "E_ARGUMENT",
                f"product_key_experts key_dim must be an even integer >= 2, got {self.key_dim}",
            )
        self.num_experts = self.subkeys * self.subkeys
        if self.top_k < 1 or self.top_k > self.num_experts:
            raise HNDLError(
                "E_ARGUMENT",
                f"product_key_experts top_k={self.top_k} must lie in [1, {self.num_experts}]",
            )
        if self.activation not in ACTIVATIONS:
            raise HNDLError(
                "E_ARGUMENT",
                f"product_key_experts activation must be one of {ACTIVATIONS}, got {self.activation!r}",
            )
        if self.query_norm not in QUERY_NORMS:
            raise HNDLError(
                "E_ARGUMENT",
                f"product_key_experts query_norm must be one of {QUERY_NORMS}, got {self.query_norm!r}",
            )

        self.half_key_dim = self.key_dim // 2
        self._k_sub = min(self.top_k, self.subkeys)

        self.query_proj = nn.Linear(self.d_model, self.heads * self.key_dim, bias=False)
        if self.query_norm == "layer_norm":
            self.q_norm = nn.LayerNorm(self.key_dim, eps=self.eps)
        elif self.query_norm == "rms_norm":
            self.q_norm = nn.RMSNorm(self.key_dim, eps=self.eps)
        else:
            self.q_norm = None

        key_scale = self.half_key_dim ** -0.5
        self.keys_a = nn.Parameter(torch.randn(self.heads, self.subkeys, self.half_key_dim) * key_scale)
        self.keys_b = nn.Parameter(torch.randn(self.heads, self.subkeys, self.half_key_dim) * key_scale)

        u_scale = self.d_model ** -0.5
        v_scale = (self.d_model * self.heads) ** -0.5
        self.u_weights = nn.Parameter(torch.randn(self.num_experts, self.d_model) * u_scale)
        self.v_weights = nn.Parameter(torch.randn(self.num_experts, self.d_model) * v_scale)

    def forward(self, x):
        if x.ndim not in (2, 3):
            raise HNDLError(
                "E_RANK",
                f"product_key_experts expects rank 2 [B, D] or rank 3 [B, T, D], got rank {x.ndim}",
            )
        if x.shape[-1] != self.d_model:
            raise HNDLError(
                "E_CONSTRAINT",
                f"product_key_experts input width {x.shape[-1]} does not match D={self.d_model}",
            )
        orig_shape = x.shape
        flat_x = x.reshape(-1, self.d_model)
        n_tok = flat_x.shape[0]
        if n_tok == 0:
            return x.new_zeros(orig_shape)

        q = self.query_proj(flat_x).view(n_tok, self.heads, self.key_dim)
        if self.q_norm is not None:
            q = self.q_norm(q)

        work_dtype = q.dtype
        if torch.is_autocast_enabled(x.device.type):
            work_dtype = torch.get_autocast_dtype(x.device.type)
            if q.dtype != work_dtype:
                q = q.to(work_dtype)

        keys_a = self.keys_a if self.keys_a.dtype == work_dtype else self.keys_a.to(work_dtype)
        keys_b = self.keys_b if self.keys_b.dtype == work_dtype else self.keys_b.to(work_dtype)

        q1, q2 = q.chunk(2, dim=-1)  # [N_tok, H, half_key_dim]
        s1 = torch.bmm(q1.transpose(0, 1), keys_a.transpose(-1, -2)).transpose(0, 1)  # [N_tok, H, K_sub]
        s2 = torch.bmm(q2.transpose(0, 1), keys_b.transpose(-1, -2)).transpose(0, 1)  # [N_tok, H, K_sub]

        k_sub = self._k_sub
        _, idx1_top = torch.topk(s1.detach(), k_sub, dim=-1, largest=True, sorted=True)
        _, idx2_top = torch.topk(s2.detach(), k_sub, dim=-1, largest=True, sorted=True)
        s1_top = s1.gather(-1, idx1_top)
        s2_top = s2.gather(-1, idx2_top)

        cand = (s1_top.unsqueeze(-1) + s2_top.unsqueeze(-2)).reshape(n_tok, self.heads, k_sub * k_sub)
        _, flat_pos = torch.topk(cand.detach(), self.top_k, dim=-1, largest=True, sorted=True)
        top_scores = cand.gather(-1, flat_pos)

        pos1 = torch.div(flat_pos, k_sub, rounding_mode="floor")
        pos2 = flat_pos - pos1 * k_sub
        idx1 = idx1_top.gather(-1, pos1)
        idx2 = idx2_top.gather(-1, pos2)
        expert_idx = idx1 * self.subkeys + idx2  # [N_tok, H, top_k] in [0, N)

        weights = torch.softmax(top_scores, dim=-1)

        x_work = flat_x if flat_x.dtype == work_dtype else flat_x.to(work_dtype)
        u_w = self.u_weights if self.u_weights.dtype == work_dtype else self.u_weights.to(work_dtype)
        v_w = self.v_weights if self.v_weights.dtype == work_dtype else self.v_weights.to(work_dtype)

        u = F.embedding(expert_idx, u_w)  # [N_tok, H, top_k, D]
        v = F.embedding(expert_idx, v_w)  # [N_tok, H, top_k, D]

        hk = self.heads * self.top_k
        pre_act = torch.bmm(u.reshape(n_tok, hk, self.d_model), x_work.unsqueeze(-1)).view(
            n_tok, self.heads, self.top_k
        )
        act = _apply_activation(pre_act, self.activation)
        coeff = (weights * act).reshape(n_tok, 1, hk)
        out = torch.bmm(coeff, v.reshape(n_tok, hk, self.d_model)).squeeze(1)

        if out.dtype != x.dtype and not torch.is_autocast_enabled(x.device.type):
            out = out.to(x.dtype)
        return out.reshape(orig_shape)

    def extra_repr(self):
        return (
            f"d_model={self.d_model}, subkeys={self.subkeys} (experts={self.num_experts}), "
            f"heads={self.heads}, top_k={self.top_k}, key_dim={self.key_dim}, "
            f"activation={self.activation!r}, query_norm={self.query_norm!r}"
        )
