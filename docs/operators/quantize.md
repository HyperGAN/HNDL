# `quantize`

Differentiable Straight-Through Estimator (STE) quantization supporting BSQ, LFQ, FSQ, Residual VQ, and per-token AbsMax.

**Category:** core · **Identity:** `quantize@1`

## Shape

```text
x[B, ..., D] -> out[B, ..., D]
```

Relation: `x[B, ..., D] -> out[B, ..., D] (and int64 indices when return_indices=True: [B, ..., D] for bsq/lfq/fsq/absmax, [B, ...] for vq stages=1, [B, ..., stages] for vq stages>1)`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, ..., D]` | compute |
| `out` | output | `out[B, ..., D]` | compute |
| `indices` | output | `indices` | int64 |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `mode` (positional) | str | `"bsq"` | one of `bsq`, `lfq`, `fsq`, `vq`, `absmax` | Quantization mode: 'bsq' (Binary Spherical), 'lfq' (Lookup-Free), 'fsq' (Finite Scalar), 'vq' (Vector / Residual Vector Quantization), or 'absmax' (per-token symmetric signed integer activation STE, e.g. BitNet b1.58). |
| `levels` | ints | `()` | >= 2 | Per-channel quantization levels for mode='fsq'; length must equal D and each level >= 2. |
| `num_codes` | int | `256` | >= 1; <= 2147483647 | Codebook vocabulary size per stage for mode='vq'. |
| `stages` | int | `1` | >= 1; <= 2147483647 | Number of sequential residual VQ stages for mode='vq'. |
| `eps` | float | `1e-06` | > 0.0 | Small positive stabilizer for L2 norm in mode='bsq' and absmax scale clamp in mode='absmax'. |
| `return_indices` | bool | `False` | — | Return discrete int64 quantization indices as a second output port alongside out. |
| `bits` | int | `8` | >= 2; <= 16 | Signed symmetric integer bit-width (Q_max = 2^(bits-1) - 1) for mode='absmax'. |

## Parameter roles

| Parameter | Role |
| --- | --- |
| `codebooks` | `embedding` |

## Description

Differentiable Straight-Through Estimator (STE) quantization on the last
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

## Examples

### Example 1

Binary Spherical Quantization (Infinity): L2-normalizes onto the unit hypersphere and quantizes bits with STE.

```python
quantize("bsq")
```

Input `['B', 8, 16]` → output `['B', 8, 16]`.

```text
Network: [B, 8, 16] -> [B, 8, 16]  dtype=float32
name  operation  input shapes          output shapes
n0    quantize   x=input:x:[B, 8, 16]  out=[B, 8, 16]
```

Parameters: 0

### Example 2

Lookup-Free Quantization mapping activations to {-1, +1} with identity STE gradients.

```python
quantize("lfq")
```

Input `['B', 8, 16]` → output `['B', 8, 16]`.

```text
Network: [B, 8, 16] -> [B, 8, 16]  dtype=float32
name  operation  input shapes          output shapes
n0    quantize   x=input:x:[B, 8, 16]  out=[B, 8, 16]
```

Parameters: 0

### Example 3

Finite Scalar Quantization onto per-channel uniformly spaced grids normalized to [-1, 1].

```python
quantize("fsq", levels=(5, 5, 5, 3))
```

Input `['B', 8, 4]` → output `['B', 8, 4]`.

```text
Network: [B, 8, 4] -> [B, 8, 4]  dtype=float32
name  operation  input shapes         output shapes
n0    quantize   x=input:x:[B, 8, 4]  out=[B, 8, 4]
```

Parameters: 0

### Example 4

Three-stage Residual Vector Quantization (RVQ) with learned codebooks [3, 32, 16].

```python
quantize("vq", num_codes=32, stages=3)
```

Input `['B', 8, 16]` → output `['B', 8, 16]`.

```text
Network: [B, 8, 16] -> [B, 8, 16]  dtype=float32
name  operation  input shapes          output shapes
n0    quantize   x=input:x:[B, 8, 16]  out=[B, 8, 16]
```

Parameters: 1,536

### Example 5

Per-token symmetric INT8 activation STE quantization (BitNet b1.58).

```python
quantize("absmax", bits=8)
```

Input `['B', 8, 16]` → output `['B', 8, 16]`.

```text
Network: [B, 8, 16] -> [B, 8, 16]  dtype=float32
name  operation  input shapes          output shapes
n0    quantize   x=input:x:[B, 8, 16]  out=[B, 8, 16]
```

Parameters: 0

### Example 6

Single-stage VQ returning discrete int64 codebook indices [B, T] routed into a downstream embedding.

```python
q, idx = quantize("vq", num_codes=16, stages=1, return_indices=True)
add(q, embedding(idx, 16))
```

Input `['B', 8, 16]` → output `['B', 8, 16]`.

```text
Network: [B, 8, 16] -> [B, 8, 16]  dtype=float32
name  operation  input shapes                                        output shapes
n0    quantize   x=input:x:[B, 8, 16]                                out=[B, 8, 16], indices=[B, 8]
n1    embedding  ids=node:n0/indices:[B, 8]                          out=[B, 8, 16]
n2    add        a=node:n0/out:[B, 8, 16], b=node:n1/out:[B, 8, 16]  out=[B, 8, 16]
```

Parameters: 512
