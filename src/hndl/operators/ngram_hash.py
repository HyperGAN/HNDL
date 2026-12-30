"""Causal deterministic multi-head suffix N-gram prime hashing over integer token IDs."""

import math

import torch
from torch import nn

from ..errors import HNDLError
from ..operator import Arg, Example, MAX_DIMENSION_LITERAL, MAX_PORTS, operator


def _is_prime(n):
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    limit = math.isqrt(n)
    d = 3
    while d <= limit:
        if n % d == 0:
            return False
        d += 2
    return True


def _next_prime(start, used):
    candidate = start | 1
    while candidate in used or not _is_prime(candidate):
        candidate += 2
    used.add(candidate)
    return candidate


def _ngram_primes(heads, ngram):
    """Build deterministic distinct odd primes [heads, ngram] safe from int64 overflow."""
    used = set()
    rows = []
    for h in range(heads):
        row = []
        for k in range(ngram):
            base = 10_000_019 + h * 1_000_003 + k * 100_003
            row.append(_next_prime(base, used))
        rows.append(row)
    return torch.tensor(rows, dtype=torch.int64)


def _relation(s):
    ports = ("ids", *s.outputs)
    for port in ports:
        s.rank(port, 2)
    s.share_batch(*ports)
    length = next(
        (s.shape(port)[1] for port in ports if s.shape(port) is not None and s.shape(port)[1] is not None),
        None,
    )
    if length is not None:
        for port in ports:
            s.axis(port, 1, length)


def _reference(module):
    ngram = module.ngram
    buckets = module.buckets
    heads = module.heads
    pad_id = module.pad_id
    mode = module.mode
    primes = module.primes

    def run(ids):
        batch, seq_len = ids.shape
        p = primes.to(device=ids.device)
        pad = torch.full((batch, ngram - 1), pad_id, device=ids.device, dtype=torch.int64)
        padded = torch.cat((pad, ids), dim=1)
        outputs = []
        for h in range(heads):
            if mode == "poly":
                acc = torch.zeros((batch, seq_len), device=ids.device, dtype=torch.int64)
                for k in range(ngram):
                    tok = padded[:, ngram - 1 - k : ngram - 1 - k + seq_len]
                    acc = acc + tok * p[h, k]
            else:
                tok0 = padded[:, ngram - 1 : ngram - 1 + seq_len]
                acc = tok0 * p[h, 0]
                for k in range(1, ngram):
                    tok = padded[:, ngram - 1 - k : ngram - 1 - k + seq_len]
                    acc = torch.bitwise_xor(acc, tok * p[h, k])
            outputs.append(torch.remainder(acc, buckets))
        return tuple(outputs)

    return run


@operator(
    "ngram_hash",
    summary="Causal deterministic multi-head suffix N-gram hashing over integer token IDs.",
    shape="ids[B, T]:int64 -> out*:int64",
    outputs_from="heads",
    relation=_relation,
    reference=_reference,
    shape_text="each of the heads outputs has shape [B, T] and dtype int64 with values in [0, buckets)",
    args={
        "ngram": Arg(
            int,
            2,
            min=2,
            max=16,
            help="Suffix N-gram window length (n >= 2); positions t < n - 1 are left-padded with pad_id.",
        ),
        "buckets": Arg(
            int,
            min=2,
            max=MAX_DIMENSION_LITERAL,
            help="Hash table size S >= 2; output indices lie in [0, buckets).",
        ),
        "heads": Arg(
            int,
            1,
            min=1,
            max=MAX_PORTS,
            positional=False,
            help="Number of independent hash heads (1..32), matching the number of output ports.",
        ),
        "pad_id": Arg(
            int,
            0,
            positional=False,
            help="Causal left-padding token ID used for positions before index 0.",
        ),
        "mode": Arg(
            str,
            "xor",
            choices=("xor", "poly"),
            positional=False,
            help="Hash mixing rule across suffix offsets: 'xor' (multiplicative-XOR) or 'poly' (prime-weighted sum).",
        ),
    },
    examples=[
        Example(
            "h0, h1 = ngram_hash(2, 64, heads=2)\ne0 = embedding(h0, 64, 8)\ne1 = embedding(h1, 64, 8)\nconcat(e0, e1, axis=2)",
            ("B", 6),
            ("B", 6, 16),
            "Two-head bigram hashing feeding two embedding tables concatenated along the feature axis.",
            input_dtype="int64",
        ),
        Example(
            "h, = ngram_hash(3, 32, heads=1, mode='poly')\nembedding(h, 32, 8)",
            ("B", 6),
            ("B", 6, 8),
            "Single-head polynomial trigram hashing into an embedding lookup table.",
            input_dtype="int64",
        ),
    ],
    category="sequence",
)
class NgramHash(nn.Module):
    """Causal deterministic multi-head suffix N-gram hashing over ``int64``
    token IDs ``ids[B, T]`` (as used in DeepSeek Engram conditional memory,
    arXiv:2601.07372).

    At every sequence position ``t``, forms the causal suffix window
    ``(x_t, x_{t-1}, ..., x_{t-n+1})`` left-padded with ``pad_id`` for
    ``t < n - 1``. For each head ``m in [0, heads)``, mixes the window with
    distinct deterministic odd primes ``primes[m, k]`` and reduces modulo
    ``buckets`` via non-negative remainder:

    ```text
    xor:  out_m[b, t] = (XOR_{k=0}^{n-1} (x_{t-k} * primes[m, k])) mod buckets
    poly: out_m[b, t] = (SUM_{k=0}^{n-1} (x_{t-k} * primes[m, k])) mod buckets
    ```

    Each of the ``heads`` outputs has shape ``[B, T]`` and dtype ``int64`` with
    values guaranteed in ``[0, buckets)``, plugging directly into per-head
    ``embedding(buckets, d_head)`` layers. Like ``chunk``, ``ngram_hash``
    always returns a tuple of ``heads`` tensors (a 1-tuple when ``heads=1``)
    and clears the implicit current tensor.

    The module has zero trainable parameters; ``primes`` is registered as a
    non-persistent ``int64`` buffer so ``state_dict()`` stays empty while
    device transfers follow the module automatically. Under an
    ``InferenceCache``, maintains a ``[B, ngram - 1]`` ``int64`` causal history
    buffer initialized with ``pad_id`` so incremental token-by-token decoding
    produces bit-identical indices to full-sequence prefill.
    """

    _supports_inference_cache = True

    def __init__(self, ngram=2, buckets=2, heads=1, pad_id=0, mode="xor"):
        super().__init__()
        self.ngram = int(ngram)
        self.buckets = int(buckets)
        self.heads = int(heads)
        self.pad_id = int(pad_id)
        self.mode = str(mode)
        if self.ngram < 2 or self.ngram > 16:
            raise HNDLError("E_ARGUMENT", f"ngram must be between 2 and 16, got {self.ngram}")
        if self.buckets < 2:
            raise HNDLError("E_ARGUMENT", f"buckets must be >= 2, got {self.buckets}")
        if self.heads < 1 or self.heads > MAX_PORTS:
            raise HNDLError("E_ARGUMENT", f"heads must be between 1 and {MAX_PORTS}, got {self.heads}")
        if self.mode not in ("xor", "poly"):
            raise HNDLError("E_ARGUMENT", f"mode must be 'xor' or 'poly', got {self.mode!r}")
        self.register_buffer("primes", _ngram_primes(self.heads, self.ngram), persistent=False)

    def forward(self, ids, *, cache=None, node_id=None):
        if ids.ndim != 2:
            raise HNDLError("E_RUNTIME", f"ngram_hash expects rank-2 ids [B, T], got shape {tuple(ids.shape)}")
        if ids.dtype != torch.int64:
            raise HNDLError("E_RUNTIME", f"ngram_hash expects int64 ids, got {ids.dtype}")
        batch, seq_len = ids.shape
        n = self.ngram
        hist_len = n - 1
        if cache is not None:
            state = cache._node(self, node_id, ids, "ngram_hash")
            history = state.tensors.get("history")
            if history is None:
                history = torch.full((batch, hist_len), self.pad_id, device=ids.device, dtype=torch.int64)
                state.tensors["history"] = history
            padded = torch.cat((history, ids), dim=1)
            history.copy_(padded[:, -hist_len:])
            state.position += seq_len
        else:
            pad = torch.full((batch, hist_len), self.pad_id, device=ids.device, dtype=torch.int64)
            padded = torch.cat((pad, ids), dim=1)

        windows = torch.stack(
            [padded[:, hist_len - k : hist_len - k + seq_len] for k in range(n)],
            dim=-1,
        )
        products = windows.unsqueeze(0) * self.primes.view(self.heads, 1, 1, n)
        if self.mode == "poly":
            acc = products.sum(dim=-1)
        else:
            acc = products[..., 0]
            for k in range(1, n):
                acc = torch.bitwise_xor(acc, products[..., k])
        hashed = torch.remainder(acc, self.buckets)
        return hashed.unbind(dim=0)

    def extra_repr(self):
        return (
            f"ngram={self.ngram}, buckets={self.buckets}, heads={self.heads}, "
            f"pad_id={self.pad_id}, mode={self.mode!r}"
        )
