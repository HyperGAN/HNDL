# `ngram_hash`

Causal deterministic multi-head suffix N-gram hashing over integer token IDs.

**Category:** sequence · **Identity:** `ngram_hash@1`

## Shape

```text
ids[B, T]:int64 -> out*:int64
```

Relation: `each of the heads outputs has shape [B, T] and dtype int64 with values in [0, buckets)`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `ids` | input | `ids[B, T]:int64` | int64 |
| `out` | output | `out*` | int64 |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `ngram` (positional) | int | `2` | >= 2; <= 16 | Suffix N-gram window length (n >= 2); positions t < n - 1 are left-padded with pad_id. |
| `buckets` (positional) | int | required | >= 2; <= 2147483647 | Hash table size S >= 2; output indices lie in [0, buckets). |
| `heads` | int | `1` | >= 1; <= 32 | Number of independent hash heads (1..32), matching the number of output ports. |
| `pad_id` | int | `0` | — | Causal left-padding token ID used for positions before index 0. |
| `mode` | str | `"xor"` | one of `xor`, `poly` | Hash mixing rule across suffix offsets: 'xor' (multiplicative-XOR) or 'poly' (prime-weighted sum). |

## Description

Causal deterministic multi-head suffix N-gram hashing over ``int64``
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

## Examples

### Example 1

Two-head bigram hashing feeding two embedding tables concatenated along the feature axis.

```python
h0, h1 = ngram_hash(2, 64, heads=2)
e0 = embedding(h0, 64, 8)
e1 = embedding(h1, 64, 8)
concat(e0, e1, axis=2)
```

Input `['B', 6]` (`input_dtype="int64"`) → output `['B', 6, 16]`.

```text
Network: [B, 6] -> [B, 6, 16]  dtype=float32  input_dtype=int64
name  operation   input shapes                                        output shapes
n0    ngram_hash  ids=input:x:[B, 6]                                  out0=[B, 6], out1=[B, 6]
n1    embedding   ids=node:n0/out0:[B, 6]                             out=[B, 6, 8]
n2    embedding   ids=node:n0/out1:[B, 6]                             out=[B, 6, 8]
n3    concat      x0=node:n1/out:[B, 6, 8], x1=node:n2/out:[B, 6, 8]  out=[B, 6, 16]
```

Parameters: 1,024

### Example 2

Single-head polynomial trigram hashing into an embedding lookup table.

```python
h, = ngram_hash(3, 32, heads=1, mode='poly')
embedding(h, 32, 8)
```

Input `['B', 6]` (`input_dtype="int64"`) → output `['B', 6, 8]`.

```text
Network: [B, 6] -> [B, 6, 8]  dtype=float32  input_dtype=int64
name  operation   input shapes             output shapes
n0    ngram_hash  ids=input:x:[B, 6]       out0=[B, 6]
n1    embedding   ids=node:n0/out0:[B, 6]  out=[B, 6, 8]
```

Parameters: 256
