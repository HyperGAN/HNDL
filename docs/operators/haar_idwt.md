# `haar_idwt`

Orthonormal inverse 2D or 3D Haar discrete wavelet transform.

**Category:** spatial · **Identity:** `haar_idwt@1`

## Shape

```text
x -> out
```

Relation: `dims=2: x[B, 4C, H, W] -> out[B, C, 2H, 2W]; dims=3: x[B, 8C, T, H, W] -> out[B, C, 2T, 2H, 2W]. Exact inverse of haar_dwt.`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x` | compute |
| `out` | output | `out` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `dims` (positional) | int | `3` | >= 2; <= 3 | Number of reconstructed axes: 2 for 4D images [B, 4C, H, W], 3 for 5D video [B, 8C, T, H, W]. |

## Description

Parameter-free orthonormal 2D (``dims=2``) or 3D (``dims=3``) Inverse
Haar Discrete Wavelet Transform (IDWT).

Reconstructs ``[B, C, 2H, 2W]`` from ``[B, 4*C, H, W]`` (``dims=2``) or
``[B, C, 2T, 2H, 2W]`` from ``[B, 8*C, T, H, W]`` (``dims=3``) by applying
the separable 1D inverse Haar transform ``x_even = (L + H) / sqrt(2)``,
``x_odd = (L - H) / sqrt(2)`` in reverse axis order.

Exact inverse of :class:`HaarDWT` satisfying ``haar_idwt(haar_dwt(x)) == x``
and Parseval energy preservation ``||haar_idwt(y)||_2^2 == ||y||_2^2``.
Implemented purely out-of-place for full compatibility with autograd,
``fwAD``, ``torch.compile(fullgraph=True)``, and static export.

## Examples

### Example 1

Cosmos-style 3D inverse Haar wavelet synthesis mapping 8 subbands back to [B, C, 2T, 2H, 2W].

```python
haar_idwt(dims=3)
```

Input `['B', 24, 2, 4, 4]` → output `['B', 3, 4, 8, 8]`.

```text
Network: [B, 24, 2, 4, 4] -> [B, 3, 4, 8, 8]  dtype=float32
index  name  operation  input shape       output shape
0      n0    haar_idwt  [B, 24, 2, 4, 4]  [B, 3, 4, 8, 8]
```

Parameters: 0

### Example 2

2D inverse Haar wavelet transform reconstructing [B, C, 2H, 2W] from [LL, LH, HL, HH].

```python
haar_idwt(dims=2)
```

Input `['B', 12, 4, 4]` → output `['B', 3, 8, 8]`.

```text
Network: [B, 12, 4, 4] -> [B, 3, 8, 8]  dtype=float32
index  name  operation  input shape    output shape
0      n0    haar_idwt  [B, 12, 4, 4]  [B, 3, 8, 8]
```

Parameters: 0

### Example 3

Backward inference fixes the preceding conv3d output to 24 subband channels.

```python
conv3d(kernel_size=3, padding=1)
haar_idwt(dims=3)
```

Input `['B', 8, 2, 4, 4]` → output `['B', 3, 4, 8, 8]`.

```text
Network: [B, 8, 2, 4, 4] -> [B, 3, 4, 8, 8]  dtype=float32
index  name  operation  input shape       output shape
0      n0    conv3d     [B, 8, 2, 4, 4]   [B, 24, 2, 4, 4]
1      n1    haar_idwt  [B, 24, 2, 4, 4]  [B, 3, 4, 8, 8]
```

Parameters: 5,208
