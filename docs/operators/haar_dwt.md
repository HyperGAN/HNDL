# `haar_dwt`

Orthonormal invertible 2D or 3D Haar discrete wavelet transform.

**Category:** spatial · **Identity:** `haar_dwt@1`

## Shape

```text
x -> out
```

Relation: `dims=2: x[B, C, 2H, 2W] -> out[B, 4C, H, W]; dims=3: x[B, C, 2T, 2H, 2W] -> out[B, 8C, T, H, W]. Subbands are ordered lexicographically along (H, W) or (T, H, W) with the low-pass band first.`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x` | compute |
| `out` | output | `out` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `dims` (positional) | int | `3` | >= 2; <= 3 | Number of transformed axes: 2 for 4D images [B, C, 2H, 2W], 3 for 5D video [B, C, 2T, 2H, 2W]. |

## Description

Parameter-free orthonormal 2D (``dims=2``) or 3D (``dims=3``) Haar
Discrete Wavelet Transform (DWT).

Applies the orthonormal 1D Haar filter bank ``L = (x_even + x_odd) / sqrt(2)``,
``H = (x_even - x_odd) / sqrt(2)`` separably across ``(H, W)`` for
``dims=2`` or ``(T, H, W)`` for ``dims=3``. Subbands are packed along the
channel axis in lexicographic low/high order:

- ``dims=2``: ``[LL, LH, HL, HH]`` of shape ``[B, 4*C, H, W]``.
- ``dims=3``: ``[LLL, LLH, LHL, LHH, HLL, HLH, HHL, HHH]`` of shape
  ``[B, 8*C, T, H, W]``.

The transform is strictly orthogonal (Parseval energy preservation
``||haar_dwt(x)||_2^2 == ||x||_2^2``) and exactly inverted by
:class:`HaarIDWT` (``haar_idwt(haar_dwt(x)) == x``). It has no trainable
parameters, identical train and eval behavior, and supports ``fwAD`` and
``torch.compile(fullgraph=True)``.

## Examples

### Example 1

Cosmos-style 3D Haar wavelet front-end trading 2x(T,H,W) resolution for 8x subband channels.

```python
haar_dwt(dims=3)
```

Input `['B', 3, 4, 8, 8]` → output `['B', 24, 2, 4, 4]`.

```text
Network: [B, 3, 4, 8, 8] -> [B, 24, 2, 4, 4]  dtype=float32
index  name  operation  input shape      output shape
0      n0    haar_dwt   [B, 3, 4, 8, 8]  [B, 24, 2, 4, 4]
```

Parameters: 0

### Example 2

2D Haar wavelet decomposition mapping [B, C, 2H, 2W] to [B, 4C, H, W] (LL, LH, HL, HH).

```python
haar_dwt(dims=2)
```

Input `['B', 3, 8, 8]` → output `['B', 12, 4, 4]`.

```text
Network: [B, 3, 8, 8] -> [B, 12, 4, 4]  dtype=float32
index  name  operation  input shape   output shape
0      n0    haar_dwt   [B, 3, 8, 8]  [B, 12, 4, 4]
```

Parameters: 0

### Example 3

Exact orthonormal round-trip with haar_idwt.

```python
haar_dwt(dims=3)
haar_idwt(dims=3)
```

Input `['B', 3, 4, 8, 8]` → output `['B', 3, 4, 8, 8]`.

```text
Network: [B, 3, 4, 8, 8] -> [B, 3, 4, 8, 8]  dtype=float32
index  name  operation  input shape       output shape
0      n0    haar_dwt   [B, 3, 4, 8, 8]   [B, 24, 2, 4, 4]
1      n1    haar_idwt  [B, 24, 2, 4, 4]  [B, 3, 4, 8, 8]
```

Parameters: 0

### Example 4

Backward inference fixes the preceding convolution output to 4 channels.

```python
conv(kernel_size=3, padding=1)
haar_dwt(dims=2)
```

Input `['B', 3, 8, 8]` → output `['B', 16, 4, 4]`.

```text
Network: [B, 3, 8, 8] -> [B, 16, 4, 4]  dtype=float32
index  name  operation  input shape   output shape
0      n0    conv       [B, 3, 8, 8]  [B, 4, 8, 8]
1      n1    haar_dwt   [B, 4, 8, 8]  [B, 16, 4, 4]
```

Parameters: 112
