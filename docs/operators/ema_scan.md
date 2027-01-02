# `ema_scan`

Causal first-order data-dependent diagonal EMA scan with parallel prefix evaluation and O(1) streaming state.

**Category:** sequence · **Identity:** `ema_scan@1`

## Shape

```text
x[B, T, D], alpha -> out[B, T, D]
```

Relation: `x[B, T, D], alpha[B, T, 1] or [B, T, D] -> out[B, T, D]`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, T, D]` | compute |
| `alpha` | input | `alpha` | compute |
| `out` | output | `out[B, T, D]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `init_from_first` | bool | `True` | — | Initialize h_0 = x_0 (matching H-Net EMA smoothing) when True, or h_0 = alpha_0 * x_0 (zero initial state, matching MinGRU/RG-LRU) when False. |

## Description

First-order causal data-dependent diagonal recurrence:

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

## Examples

### Example 1

H-Net style scalar-gate EMA smoothing with h_0 = x_0.

```python
p = sigmoid(linear(x, 1, bias=False))
ema_scan(x, p)
```

Input `['B', 16, 32]` → output `['B', 16, 32]`.

```text
Network: [B, 16, 32] -> [B, 16, 32]  dtype=float32
name  operation  input shapes                                         output shapes
n0    linear     x=input:x:[B, 16, 32]                                out=[B, 16, 1]
n1    sigmoid    x=node:n0/out:[B, 16, 1]                             out=[B, 16, 1]
n2    ema_scan   x=input:x:[B, 16, 32], alpha=node:n1/out:[B, 16, 1]  out=[B, 16, 32]
```

Parameters: 32

### Example 2

Channel-wise gated recurrence (MinGRU / RG-LRU style) starting from zero state.

```python
a = sigmoid(linear(x, 32, bias=False))
ema_scan(x, a, init_from_first=False)
```

Input `['B', 16, 32]` → output `['B', 16, 32]`.

```text
Network: [B, 16, 32] -> [B, 16, 32]  dtype=float32
name  operation  input shapes                                          output shapes
n0    linear     x=input:x:[B, 16, 32]                                 out=[B, 16, 32]
n1    sigmoid    x=node:n0/out:[B, 16, 32]                             out=[B, 16, 32]
n2    ema_scan   x=input:x:[B, 16, 32], alpha=node:n1/out:[B, 16, 32]  out=[B, 16, 32]
```

Parameters: 1,024
