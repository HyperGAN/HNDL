"""Differentiable Straight-Through Estimator (STE) quantization primitive."""

import math
import types

import torch
from torch import nn
from torch.nn import functional as F

from ..errors import HNDLError
from ..operator import Arg, Example, INTS, MAX_DIMENSION_LITERAL, Port, SUPPORTED_RANKS, operator


def _validate(args):
    mode = args["mode"]
    levels = args["levels"]
    num_codes = args["num_codes"]
    stages = args["stages"]
    bits = args.get("bits", 8)
    if mode == "fsq":
        if not levels:
            raise HNDLError("E_ARGUMENT", "quantize mode='fsq' requires a non-empty levels tuple of integers >= 2")
        if any(level < 2 for level in levels):
            raise HNDLError("E_ARGUMENT", f"quantize mode='fsq' requires every level >= 2, got {levels!r}")
    elif levels:
        raise HNDLError("E_ARGUMENT", f"quantize levels is only valid for mode='fsq', got mode={mode!r}")
    if mode != "vq":
        if num_codes != 256:
            raise HNDLError("E_ARGUMENT", f"quantize num_codes is only valid for mode='vq', got mode={mode!r}")
        if stages != 1:
            raise HNDLError("E_ARGUMENT", f"quantize stages is only valid for mode='vq', got mode={mode!r}")
    if mode != "absmax" and bits != 8:
        raise HNDLError("E_ARGUMENT", f"quantize bits is only valid for mode='absmax', got mode={mode!r}")


def _output_ports_for(self, args):
    if args.get("return_indices", False):
        return ("out", "indices")
    return ("out",)


def _returns_tuple(self, args):
    return bool(args.get("return_indices", False))


def _relation(s):
    mode = s.args["mode"]
    levels = s.args["levels"]
    stages = s.args["stages"]
    return_indices = bool(s.args["return_indices"])

    x_s = s.shape("x")
    out_s = s.shape("out")
    idx_s = s.shape("indices") if return_indices else None

    rank = None
    if x_s is not None:
        rank = len(x_s)
    elif out_s is not None:
        rank = len(out_s)
    elif idx_s is not None:
        if mode == "vq" and stages == 1:
            rank = len(idx_s) + 1
        else:
            rank = len(idx_s)

    if rank is None:
        return

    if rank not in SUPPORTED_RANKS:
        ranks = ", ".join(map(str, SUPPORTED_RANKS))
        s.error("E_CONSTRAINT", f"quantize input rank {rank} is unsupported; expected one of ({ranks})")

    s.rank("x", rank)
    s.rank("out", rank)
    s.equal("x", "out")

    if mode == "fsq":
        s.axis("x", rank - 1, len(levels))
        s.axis("out", rank - 1, len(levels))

    if not return_indices:
        return

    if mode == "vq" and stages == 1:
        idx_rank = rank - 1
        if idx_rank not in SUPPORTED_RANKS:
            s.error(
                "E_CONSTRAINT",
                f"quantize mode='vq' with stages=1 and return_indices=True on rank-{rank} input would produce "
                f"rank-{idx_rank} indices; use input rank >= 3 or stages > 1",
            )
        s.rank("indices", idx_rank)
        x_s = s.shape("x")
        out_s = s.shape("out")
        idx_s = s.shape("indices")
        for axis in range(1, idx_rank):
            extent = x_s[axis] if x_s[axis] is not None else (out_s[axis] if out_s[axis] is not None else idx_s[axis])
            if extent is not None:
                s.axis("x", axis, extent)
                s.axis("out", axis, extent)
                s.axis("indices", axis, extent)
    elif mode == "vq":
        idx_rank = rank
        if idx_rank not in SUPPORTED_RANKS:
            ranks = ", ".join(map(str, SUPPORTED_RANKS))
            s.error("E_CONSTRAINT", f"quantize indices rank {idx_rank} is unsupported; expected one of ({ranks})")
        s.rank("indices", idx_rank)
        x_s = s.shape("x")
        out_s = s.shape("out")
        idx_s = s.shape("indices")
        for axis in range(1, rank - 1):
            extent = x_s[axis] if x_s[axis] is not None else (out_s[axis] if out_s[axis] is not None else idx_s[axis])
            if extent is not None:
                s.axis("x", axis, extent)
                s.axis("out", axis, extent)
                s.axis("indices", axis, extent)
        s.axis("indices", rank - 1, stages)
    else:
        s.rank("indices", rank)
        s.equal("x", "indices")
        if mode == "fsq":
            s.axis("indices", rank - 1, len(levels))


def _quantize_bsq(x, eps, return_indices):
    d = x.shape[-1]
    if x.dtype in (torch.float16, torch.bfloat16):
        xf = x.float()
        norm = torch.linalg.vector_norm(xf, ord=2, dim=-1, keepdim=True)
        u = (xf / (norm + eps)).to(x.dtype)
    else:
        norm = torch.linalg.vector_norm(x, ord=2, dim=-1, keepdim=True)
        u = x / (norm + eps)
    bits = u >= 0
    inv_sqrt_d = 1.0 / math.sqrt(d)
    q = (bits.to(u.dtype) * 2.0 - 1.0) * inv_sqrt_d
    out = u + (q - u).detach()
    if return_indices:
        return out, bits.to(torch.int64)
    return out


def _quantize_lfq(x, return_indices):
    bits = x >= 0
    q = bits.to(x.dtype) * 2.0 - 1.0
    out = x + (q - x).detach()
    if return_indices:
        return out, bits.to(torch.int64)
    return out


def _quantize_fsq(x, levels_tensor, return_indices):
    calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    levels_f = levels_tensor.to(device=x.device, dtype=calc_dtype)
    half = (levels_f - 1.0) * 0.5
    z_norm = torch.tanh(x)
    z_f = half * z_norm.detach().to(calc_dtype)
    bin_idx = torch.round(z_f + half).clamp(torch.zeros_like(half), levels_f - 1.0)
    q = ((bin_idx - half) / half).to(x.dtype)
    out = z_norm + (q - z_norm).detach()
    if return_indices:
        return out, bin_idx.to(torch.int64)
    return out


def _quantize_vq(x, codebooks, stages, return_indices):
    orig_shape = x.shape
    prefix = orig_shape[:-1]
    d = orig_shape[-1]
    if x.ndim < 3 and stages == 1 and return_indices:
        raise HNDLError(
            "E_CONSTRAINT",
            f"quantize mode='vq' with stages=1 and return_indices=True requires input rank >= 3, got rank {x.ndim}",
        )
    flat_x = x.reshape(-1, d)
    if not torch.compiler.is_compiling() and flat_x.shape[0] == 0:
        q = x.new_zeros(orig_shape)
        out = x + (q - x).detach()
        if return_indices:
            idx_shape = prefix if stages == 1 else (*prefix, stages)
            return out, x.new_empty(idx_shape, dtype=torch.int64)
        return out

    calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    residual = flat_x.detach()
    q_flat = flat_x.new_zeros(flat_x.shape)
    stage_indices = []

    for s in range(stages):
        cb = codebooks[s]
        r_f = residual.to(calc_dtype)
        cb_f = cb.detach().to(calc_dtype)
        dist2 = (
            r_f.square().sum(dim=-1, keepdim=True)
            + cb_f.square().sum(dim=-1).unsqueeze(0)
            - 2.0 * (r_f @ cb_f.transpose(0, 1))
        )
        idx = dist2.argmin(dim=-1)
        e_s = F.embedding(idx, cb).to(x.dtype)
        q_flat = q_flat + e_s
        residual = residual - e_s.detach()
        if return_indices:
            stage_indices.append(idx)

    q = q_flat.reshape(orig_shape)
    out = x + (q - x).detach()
    if return_indices:
        if stages == 1:
            indices = stage_indices[0].reshape(prefix)
        else:
            indices = torch.stack(stage_indices, dim=-1).reshape(*prefix, stages)
        return out, indices
    return out


def _quantize_absmax(x, bits, eps, return_indices):
    q_max = float((1 << (bits - 1)) - 1)
    calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    x_f = x.to(calc_dtype) if x.dtype != calc_dtype else x
    scale = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=eps) / q_max
    q_int = torch.round(torch.clamp(x_f / scale, -q_max, q_max))
    q = (q_int * scale).to(x.dtype) if x.dtype != calc_dtype else (q_int * scale)
    out = x + (q - x).detach()
    if return_indices:
        return out, q_int.to(torch.int64)
    return out


def _reference(module):
    """Explicit straight-through reference implementation for all quantization modes."""

    def run(x):
        mode = module.mode
        if mode == "absmax":
            q_max = float((1 << (module.bits - 1)) - 1)
            calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
            x_f = x.to(calc_dtype)
            scale = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=module.eps) / q_max
            q_int = torch.round(torch.clamp(x_f / scale, -q_max, q_max))
            q = (q_int * scale).to(x.dtype)
            out = x + (q - x).detach()
            if module.return_indices:
                return out, q_int.to(torch.int64)
            return out

        if mode == "bsq":
            d = x.shape[-1]
            if x.dtype in (torch.float16, torch.bfloat16):
                xf = x.float()
                u = (xf / (torch.sqrt((xf * xf).sum(dim=-1, keepdim=True)) + module.eps)).to(x.dtype)
            else:
                u = x / (torch.sqrt((x * x).sum(dim=-1, keepdim=True)) + module.eps)
            sign = torch.where(u >= 0, torch.ones_like(u), -torch.ones_like(u))
            q = sign / math.sqrt(d)
            out = u + (q - u).detach()
            if module.return_indices:
                return out, (u >= 0).to(torch.int64)
            return out

        if mode == "lfq":
            sign = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
            out = x + (sign - x).detach()
            if module.return_indices:
                return out, (x >= 0).to(torch.int64)
            return out

        if mode == "fsq":
            calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
            levels_f = torch.tensor(module.levels, device=x.device, dtype=calc_dtype)
            half = (levels_f - 1.0) / 2.0
            z_norm = torch.tanh(x)
            z = half * z_norm.detach().to(calc_dtype)
            bins = torch.round(z + half).clamp(min=0.0)
            bins = torch.minimum(bins, levels_f - 1.0)
            q = ((bins - half) / half).to(x.dtype)
            out = z_norm + (q - z_norm).detach()
            if module.return_indices:
                return out, bins.to(torch.int64)
            return out

        # mode == "vq"
        orig_shape = x.shape
        prefix = orig_shape[:-1]
        d = orig_shape[-1]
        flat_x = x.reshape(-1, d)
        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        residual = flat_x.detach()
        q_flat = torch.zeros_like(flat_x)
        all_idx = []
        for s in range(module.stages):
            cb = module.codebooks[s]
            diff = residual.to(calc_dtype).unsqueeze(1) - cb.detach().to(calc_dtype).unsqueeze(0)
            dist2 = (diff * diff).sum(dim=-1)
            idx = dist2.argmin(dim=-1)
            e_s = cb[idx].to(x.dtype)
            q_flat = q_flat + e_s
            residual = residual - e_s.detach()
            all_idx.append(idx)
        q = q_flat.reshape(orig_shape)
        out = x + (q - x).detach()
        if module.return_indices:
            if module.stages == 1:
                return out, all_idx[0].reshape(prefix)
            return out, torch.stack(all_idx, dim=-1).reshape(*prefix, module.stages)
        return out

    return run


@operator(
    "quantize",
    param_roles={"codebooks": "embedding"},
    summary="Differentiable Straight-Through Estimator (STE) quantization supporting BSQ, LFQ, FSQ, Residual VQ, and per-token AbsMax.",
    shape="x[B, ..., D] -> out[B, ..., D]",
    relation=_relation,
    validate=_validate,
    shape_text="x[B, ..., D] -> out[B, ..., D] (and int64 indices when return_indices=True: "
               "[B, ..., D] for bsq/lfq/fsq/absmax, [B, ...] for vq stages=1, [B, ..., stages] for vq stages>1)",
    args={
        "mode": Arg(
            str,
            "bsq",
            choices=("bsq", "lfq", "fsq", "vq", "absmax"),
            positional=True,
            help="Quantization mode: 'bsq' (Binary Spherical), 'lfq' (Lookup-Free), "
                 "'fsq' (Finite Scalar), 'vq' (Vector / Residual Vector Quantization), "
                 "or 'absmax' (per-token symmetric signed integer activation STE, e.g. BitNet b1.58).",
        ),
        "levels": Arg(
            INTS,
            (),
            min=2,
            positional=False,
            help="Per-channel quantization levels for mode='fsq'; length must equal D and each level >= 2.",
        ),
        "num_codes": Arg(
            int,
            256,
            min=1,
            max=MAX_DIMENSION_LITERAL,
            positional=False,
            help="Codebook vocabulary size per stage for mode='vq'.",
        ),
        "stages": Arg(
            int,
            1,
            min=1,
            max=MAX_DIMENSION_LITERAL,
            positional=False,
            help="Number of sequential residual VQ stages for mode='vq'.",
        ),
        "eps": Arg(
            float,
            1e-6,
            min=0.0,
            exclusive_min=True,
            positional=False,
            help="Small positive stabilizer for L2 norm in mode='bsq' and absmax scale clamp in mode='absmax'.",
        ),
        "return_indices": Arg(
            bool,
            False,
            positional=False,
            help="Return discrete int64 quantization indices as a second output port alongside out.",
        ),
        "bits": Arg(
            int,
            8,
            min=2,
            max=16,
            positional=False,
            since="0.21.0",
            help="Signed symmetric integer bit-width (Q_max = 2^(bits-1) - 1) for mode='absmax'.",
        ),
    },
    reference=_reference,
    examples=[
        Example(
            'quantize("bsq")',
            ("B", 8, 16),
            ("B", 8, 16),
            "Binary Spherical Quantization (Infinity): L2-normalizes onto the unit hypersphere and quantizes bits with STE.",
        ),
        Example(
            'quantize("lfq")',
            ("B", 8, 16),
            ("B", 8, 16),
            "Lookup-Free Quantization mapping activations to {-1, +1} with identity STE gradients.",
        ),
        Example(
            'quantize("fsq", levels=(5, 5, 5, 3))',
            ("B", 8, 4),
            ("B", 8, 4),
            "Finite Scalar Quantization onto per-channel uniformly spaced grids normalized to [-1, 1].",
        ),
        Example(
            'quantize("vq", num_codes=32, stages=3)',
            ("B", 8, 16),
            ("B", 8, 16),
            "Three-stage Residual Vector Quantization (RVQ) with learned codebooks [3, 32, 16].",
        ),
        Example(
            'quantize("absmax", bits=8)',
            ("B", 8, 16),
            ("B", 8, 16),
            "Per-token symmetric INT8 activation STE quantization (BitNet b1.58).",
        ),
        Example(
            'q, idx = quantize("vq", num_codes=16, stages=1, return_indices=True)\nadd(q, embedding(idx, 16))',
            ("B", 8, 16),
            ("B", 8, 16),
            "Single-stage VQ returning discrete int64 codebook indices [B, T] routed into a downstream embedding.",
        ),
    ],
    category="core",
)
class Quantize(nn.Module):
    """Differentiable Straight-Through Estimator (STE) quantization on the last
    axis of rank 2--5 tensors ``x[B, ..., D]``.

    Five unified modes cover parameter-free bitwise/scalar/activation
    quantizers and learned multi-stage residual codebooks:

    - **``mode="bsq"`` (Binary Spherical Quantization, Infinity arXiv:2412.04431)**:
      L2-normalizes ``u = x / (||x||_2 + eps)``, quantizes each coordinate to
      ``q = sign_{>=0}(u) / sqrt(D)`` (where ``>= 0 -> +1`` and ``< 0 -> -1``),
      and applies the STE ``out = u + (q - u).detach()``. Zero parameters.
    - **``mode="lfq"`` (Lookup-Free Quantization)**:
      quantizes ``q = sign_{>=0}(x)`` in ``{-1, +1}`` with STE
      ``out = x + (q - x).detach()``. Zero parameters.
    - **``mode="fsq"`` (Finite Scalar Quantization)**:
      requires ``levels`` of length ``D`` with each ``L_i >= 2``. Sets
      ``half = (L - 1) / 2``, bounds via ``z_norm = tanh(x)``, rounds shifted
      bins ``bin = round(half * z_norm + half)`` in ``[0, L - 1]``, rescales
      ``q = (bin - half) / half`` in ``[-1, 1]``, and applies STE
      ``out = z_norm + (q - z_norm).detach()``. Zero parameters.
    - **``mode="vq"`` (Vector Quantization / Residual VQ, VAR & Mimi Split-RVQ)**:
      learns ``codebooks`` of shape ``[stages, num_codes, D]`` (parameter role
      ``embedding``). Sequentially matches the nearest L2 entry ``e_{s, k*}``
      to residual ``r_s``, accumulates ``q += e_{s, k*}``, updates
      ``r_{s+1} = r_s - e_{s, k*}``, and returns STE ``out = x + (q - x).detach()``.
    - **``mode="absmax"`` (Per-Token Symmetric Activation Quantization, BitNet b1.58 arXiv:2504.12285)**:
      computes per-token symmetric scale ``scale = max(|x|, dim=-1, keepdim=True).clamp(min=eps) / Q_max``
      with ``Q_max = 2^(bits - 1) - 1`` (default ``bits=8``, ``Q_max=127``),
      rounds ``q_int = round(clamp(x / scale, -Q_max, Q_max))``, rescales
      ``q = q_int * scale``, and returns STE ``out = x + (q - x).detach()``.
      Zero parameters.

    **Discrete indices.** Setting ``return_indices=True`` emits ``(out, indices)``
    where ``indices`` is ``int64``:

    - ``bsq`` / ``lfq``: ``[B, ..., D]`` binary bits in ``{0, 1}``.
    - ``fsq``: ``[B, ..., D]`` integer bins in ``[0, L_i - 1]``.
    - ``absmax``: ``[B, ..., D]`` signed integer codes in ``[-Q_max, Q_max]``.
    - ``vq`` (``stages == 1``): ``[B, ...]`` codebook ids in ``[0, num_codes - 1]``
      (requires input rank ``>= 3`` so ``indices`` has rank ``>= 2``).
    - ``vq`` (``stages > 1``): ``[B, ..., stages]`` per-stage codebook ids.

    The operator is strictly tokenwise along every non-feature axis and is safe
    for incremental ``InferenceCache`` streaming.
    """

    def __init__(
        self,
        mode="bsq",
        levels=(),
        num_codes=256,
        stages=1,
        eps=1e-6,
        return_indices=False,
        bits=8,
        *,
        D=None,
    ):
        super().__init__()
        mode = str(mode)
        if mode not in ("bsq", "lfq", "fsq", "vq", "absmax"):
            raise HNDLError("E_ARGUMENT", f"quantize mode must be 'bsq', 'lfq', 'fsq', 'vq', or 'absmax', got {mode!r}")
        levels_tuple = tuple(int(v) for v in levels)
        num_codes = int(num_codes)
        stages = int(stages)
        eps = float(eps)
        return_indices = bool(return_indices)
        bits = int(bits)
        if eps <= 0.0 or not math.isfinite(eps):
            raise HNDLError("E_ARGUMENT", f"quantize eps must be finite and > 0, got {eps!r}")
        if not 2 <= bits <= 16:
            raise HNDLError("E_ARGUMENT", f"quantize bits must be in [2, 16], got {bits}")
        if mode != "absmax" and bits != 8:
            raise HNDLError("E_ARGUMENT", f"quantize bits is only valid for mode='absmax', got mode={mode!r}")
        if mode == "fsq":
            if not levels_tuple or any(v < 2 for v in levels_tuple):
                raise HNDLError("E_ARGUMENT", f"quantize mode='fsq' requires non-empty levels >= 2, got {levels_tuple!r}")
            if D is not None and len(levels_tuple) != int(D):
                raise HNDLError(
                    "E_CONSTRAINT",
                    f"quantize mode='fsq' levels length {len(levels_tuple)} must match feature width D={D}",
                )
        elif levels_tuple:
            raise HNDLError("E_ARGUMENT", f"quantize levels is only valid for mode='fsq', got mode={mode!r}")
        if mode != "vq":
            if num_codes != 256:
                raise HNDLError("E_ARGUMENT", f"quantize num_codes is only valid for mode='vq', got mode={mode!r}")
            if stages != 1:
                raise HNDLError("E_ARGUMENT", f"quantize stages is only valid for mode='vq', got mode={mode!r}")
        else:
            if num_codes < 1:
                raise HNDLError("E_ARGUMENT", f"quantize num_codes must be >= 1, got {num_codes}")
            if stages < 1:
                raise HNDLError("E_ARGUMENT", f"quantize stages must be >= 1, got {stages}")
            if D is None or int(D) < 1:
                raise HNDLError("E_ARGUMENT", "quantize mode='vq' requires a positive feature width D")

        self.mode = mode
        self.levels = levels_tuple
        self.num_codes = num_codes
        self.stages = stages
        self.eps = eps
        self.return_indices = return_indices
        self.bits = bits
        self.D = int(D) if D is not None else (len(levels_tuple) if levels_tuple else None)

        if self.mode == "fsq":
            self.register_buffer("_fsq_levels", torch.tensor(self.levels, dtype=torch.int64), persistent=False)
        elif self.mode == "vq":
            self.codebooks = nn.Parameter(torch.empty(self.stages, self.num_codes, self.D))
            nn.init.normal_(self.codebooks, mean=0.0, std=1.0 / math.sqrt(self.D))

    def forward(self, x):
        if x.ndim not in SUPPORTED_RANKS:
            ranks = ", ".join(map(str, SUPPORTED_RANKS))
            raise HNDLError("E_RANK", f"quantize input rank {x.ndim} is unsupported; expected one of ({ranks})")
        if self.D is not None and x.shape[-1] != self.D:
            raise HNDLError(
                "E_CONSTRAINT",
                f"quantize input feature width {x.shape[-1]} does not match configured D={self.D}",
            )
        if self.mode == "bsq":
            return _quantize_bsq(x, self.eps, self.return_indices)
        if self.mode == "lfq":
            return _quantize_lfq(x, self.return_indices)
        if self.mode == "fsq":
            return _quantize_fsq(x, self._fsq_levels, self.return_indices)
        if self.mode == "absmax":
            return _quantize_absmax(x, self.bits, self.eps, self.return_indices)
        return _quantize_vq(x, self.codebooks, self.stages, self.return_indices)

    def extra_repr(self):
        parts = [f"mode={self.mode!r}"]
        if self.mode == "fsq":
            parts.append(f"levels={self.levels!r}")
        elif self.mode == "vq":
            parts.append(f"num_codes={self.num_codes}, stages={self.stages}, D={self.D}")
        elif self.mode == "bsq":
            parts.append(f"eps={self.eps}")
        elif self.mode == "absmax":
            parts.append(f"bits={self.bits}, eps={self.eps}")
        if self.return_indices:
            parts.append("return_indices=True")
        return ", ".join(parts)


_op = Quantize.__hndl_operator__
_indices_port = Port(name="indices", pattern=None, dtype="int64", variadic=False)
object.__setattr__(_op, "outputs", (_op.outputs[0], _indices_port))
object.__setattr__(_op, "output_ports", ("out", "indices"))
object.__setattr__(_op, "_port_dtypes", {p.name: p.dtype for p in (*_op.inputs, *_op.outputs)})
object.__setattr__(_op, "output_ports_for", types.MethodType(_output_ports_for, _op))
object.__setattr__(_op, "returns_tuple", types.MethodType(_returns_tuple, _op))
