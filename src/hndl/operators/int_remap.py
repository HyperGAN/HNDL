"""Deterministic integer vocabulary remapping and canonicalization lookup."""

import torch
from torch import nn

from ..errors import HNDLError
from ..operator import Arg, Example, MAX_DIMENSION_LITERAL, operator


def _relation(s):
    known = s.shape("ids") or s.shape("out")
    if known is None:
        return
    rank = len(known)
    if rank not in (2, 3, 4):
        s.error("E_CONSTRAINT", f"int_remap requires rank 2, 3, or 4, got rank {rank}")
    s.rank("ids", rank)
    s.rank("out", rank)
    in_shape = s.shape("ids")
    out_shape = s.shape("out")
    for axis in range(1, rank):
        extent = in_shape[axis] if in_shape[axis] is not None else out_shape[axis]
        s.axis("ids", axis, extent)
        s.axis("out", axis, extent)


def _reference(module):
    table = module.table

    def remap(ids):
        return table.to(ids.device)[ids]

    return remap


@operator(
    "int_remap",
    summary="Remap integer token IDs through a deterministic non-trainable lookup table.",
    shape="ids[B, ...]:int64 -> out[B, ...]:int64",
    relation=_relation,
    reference=_reference,
    shape_text="out has the same shape and int64 dtype as ids (ranks 2-4); maps [0, vocab_size) -> [0, target_size)",
    args={
        "vocab_size": Arg(
            int,
            min=1,
            max=MAX_DIMENSION_LITERAL,
            help="Input vocabulary size; input IDs must lie in [0, vocab_size).",
        ),
        "target_size": Arg(
            int,
            min=1,
            max=MAX_DIMENSION_LITERAL,
            help="Canonical output vocabulary size; remapped IDs lie in [0, target_size).",
        ),
    },
    examples=[
        Example(
            "int_remap(64, 32)\nembedding(32, 8)",
            ("B", 6),
            ("B", 6, 8),
            "Compresses a 64-token vocabulary into 32 canonical IDs before embedding lookup.",
            input_dtype="int64",
        ),
        Example(
            "int_remap(32, 16)",
            ("B", 4, 3),
            ("B", 4, 3),
            "Preserves rank-3 integer grids while remapping every entry through the table.",
            input_dtype="int64",
        ),
    ],
    category="core",
)
class IntRemap(nn.Module):
    """Deterministic integer vocabulary remapping / canonicalization lookup
    ``out = table[ids]`` (for example tokenizer compression ``P: V -> V'`` in
    DeepSeek Engram, arXiv:2601.07372).

    Accepts ``int64`` tensors of rank 2, 3, or 4 with entries in
    ``[0, vocab_size)`` and returns an ``int64`` tensor of identical shape with
    entries in ``[0, target_size)``.

    The mapping is stored in a persistent, non-trainable ``int64`` buffer
    ``table`` of shape ``[vocab_size]``, deterministically initialized to
    ``arange(vocab_size) % target_size``. Callers can install any custom
    tokenizer canonicalization table via ``module.set_table(mapping)`` or
    standard ``load_state_dict()``. The operator has zero trainable
    parameters, behaves identically in train and eval mode, and is tokenwise
    streaming-safe under ``InferenceCache``.
    """

    def __init__(self, vocab_size, target_size):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.target_size = int(target_size)
        if self.vocab_size < 1:
            raise HNDLError("E_ARGUMENT", f"vocab_size must be >= 1, got {self.vocab_size}")
        if self.target_size < 1:
            raise HNDLError("E_ARGUMENT", f"target_size must be >= 1, got {self.target_size}")
        self.register_buffer(
            "table",
            torch.arange(self.vocab_size, dtype=torch.int64) % self.target_size,
        )
        self._check_cuda_bounds = False

    def configure_bounds_check(self, enabled=True):
        """Enable or disable synchronous bounds checking on CUDA inputs.

        CPU inputs are always bounds-checked without GPU stalls. CUDA inputs
        skip host-synchronizing bounds checks by default (matching ``nn.Embedding``)
        to avoid stalling the CUDA stream on every forward pass; pass
        ``enabled=True`` when debugging out-of-range GPU indices.
        """
        self._check_cuda_bounds = bool(enabled)
        return self

    def set_table(self, mapping):
        """Replace the canonicalization table in-place after validating shape, dtype, and range."""
        if isinstance(mapping, torch.Tensor):
            if mapping.dtype == torch.bool or mapping.is_floating_point() or mapping.is_complex():
                raise HNDLError("E_ARGUMENT", f"int_remap table must have an integer dtype, got {mapping.dtype}")
            tensor = mapping.detach().to(dtype=torch.int64)
        else:
            if not isinstance(mapping, (list, tuple)):
                raise HNDLError("E_ARGUMENT", "int_remap mapping must be a 1D integer tensor or sequence")
            if any(type(v) is not int for v in mapping):
                raise HNDLError("E_ARGUMENT", "int_remap mapping entries must be integers")
            tensor = torch.tensor(mapping, dtype=torch.int64)
        if tensor.ndim != 1 or tensor.shape[0] != self.vocab_size:
            raise HNDLError(
                "E_ARGUMENT",
                f"int_remap table must have shape ({self.vocab_size},), got {tuple(tensor.shape)}",
            )
        if tensor.numel() > 0:
            lo_t, hi_t = tensor.aminmax()
            if tensor.is_cuda:
                lo, hi = torch.stack((lo_t, hi_t)).tolist()
            else:
                lo, hi = int(lo_t.item()), int(hi_t.item())
            if lo < 0 or hi >= self.target_size:
                raise HNDLError(
                    "E_ARGUMENT",
                    f"int_remap table values must lie in [0, {self.target_size}), got [{lo}, {hi}]",
                )
        with torch.no_grad():
            self.table.copy_(tensor.to(device=self.table.device, dtype=torch.int64))
        return self

    def forward(self, ids):
        if ids.ndim not in (2, 3, 4):
            raise HNDLError("E_RUNTIME", f"int_remap expects rank 2, 3, or 4 ids, got shape {tuple(ids.shape)}")
        if ids.dtype != torch.int64:
            raise HNDLError("E_RUNTIME", f"int_remap expects int64 ids, got {ids.dtype}")
        if not torch.compiler.is_compiling() and ids.numel() > 0:
            if not ids.is_cuda or (self._check_cuda_bounds and not torch.cuda.is_current_stream_capturing()):
                lo_t, hi_t = ids.aminmax()
                if ids.is_cuda:
                    lo, hi = torch.stack((lo_t, hi_t)).tolist()
                else:
                    lo, hi = int(lo_t.item()), int(hi_t.item())
                if lo < 0 or hi >= self.vocab_size:
                    raise HNDLError(
                        "E_RUNTIME",
                        f"int_remap received token IDs outside [0, {self.vocab_size})",
                    )
        return self.table[ids]

    def extra_repr(self):
        return f"vocab_size={self.vocab_size}, target_size={self.target_size}"
