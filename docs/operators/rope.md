# `rope`

Standalone rotary position embedding supporting 1D, N-D axial, RoPE-ViT Mixed, and ComRoPE Lie-group modes.

**Category:** sequence · **Identity:** `rope@1`

## Shape

```text
x[B, ...], coords?:any -> out[B, ...]
```

Relation: `D % heads == 0 and head_dim even; optional coords[B, T, N] float/int; out matches x`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, ...]` | compute |
| `coords` | input (optional) | `coords?` | any |
| `out` | output | `out[B, ...]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `heads` (positional) | int | `1` | >= 1 | Number of heads to split D into before rotating. |
| `theta` | float | `10000.0` | > 1.0 | Base frequency for rotary embeddings. |
| `rope_scaling` | str | `"none"` | one of `none`, `linear`, `ntk`, `yarn`, `llama3` | Frequency scaling algorithm for RoPE context extension. |
| `rope_scale` | float | `1.0` | > 0.0 | Frequency scale factor for context extension. |
| `spatial_shape` | pair | `(0, 0)` | >= 0 | Token grid (H, W) for 2D axial RoPE, row-major with H*W == T. |
| `grid_shape` | ints | `()` | >= 1 | N-D static coordinate grid shape (e.g. (F, H, W) for 3D video/M-RoPE), row-major with prod(grid_shape) == T. |
| `mode` | str | `"axial"` | one of `axial`, `mixed`, `commuting_ap`, `commuting_ld` | Rotary parameterization: 'axial' (N-D axial), 'mixed' (RoPE-ViT Mixed), 'commuting_ap' (ComRoPE-AP), or 'commuting_ld' (ComRoPE-LD). |
| `block_size` | int | `2` | >= 2 | Even skew-symmetric block dimension b for commuting_ap/commuting_ld Lie-group RoPE (must divide rotary_dim). |
| `axes_dims` | ints | `()` | >= 2 | Non-uniform per-axis even rotary dimension splits for N-D axial RoPE (e.g. (16, 56, 56) or (32, 32, 32, 32) for FLUX.1/2, Wan2.1, HunyuanVideo); sum must equal rotary_dim. |
| `partial_rotary_factor` | float | `1.0` | > 0.0; <= 1.0 | Fraction of head_dim to rotate (e.g. 0.25 for Qwen3-Next/3.5); trailing dims pass through unchanged. |
| `skip_prefix` | int | `0` | >= 0 | Number of leading prefix tokens (e.g. [CLS] + register tokens in DINOv3) left unrotated; grid_shape, spatial_shape, or coords cover the remaining T - skip_prefix tokens. |

## Parameter roles

| Parameter | Role |
| --- | --- |
| `freqs` | `operator_state` |
| `skew_bases` | `operator_state` |
| `axis_scales` | `operator_state` |

## Description

Standalone rotary position embedding (RoPE) for ``[B, T, D]`` or
``[B, H, T, D_h]`` sequences, supporting 1D, N-D static ``grid_shape``,
dynamic N-D ``coords[B, T, N]``, and four rotary parameterizations:

- ``mode="axial"`` (default): fixed 1D/2D/N-D axial rotary embeddings
  splitting feature pairs evenly across the ``N`` coordinate axes (exact
  generalization to 3D M-RoPE / Wan2.1 / arbitrary N-D).
- ``mode="mixed"`` (RoPE-ViT Mixed, arXiv:2403.13298): learnable per-head
  N-D frequency vectors ``freqs[H, D_h // 2, N]`` computing angle
  ``sum_i x_i * theta_{h, k, i}`` for each 2D rotation plane.
- ``mode="commuting_ap"`` (ComRoPE-AP, arXiv:2506.03737): trainable
  commuting block-diagonal skew-symmetric Lie-algebra generators
  ``R(x) = exp(sum_i x_i A_i)`` with ``B_{ij} = P_j - P_j^T`` for
  ``j == i (mod N)`` and ``0`` otherwise, using ``b x b`` blocks
  (``block_size`` even, dividing ``head_dim``).
- ``mode="commuting_ld"`` (ComRoPE-LD, arXiv:2506.03737): trainable
  linearly-dependent commuting generators ``B_{ij} = theta_{ij} (P_j - P_j^T)``
  with shared skew base per block so ``[A_i, A_k] = 0`` and exact relative
  invariance ``R(x)^T R(y) = R(y - x)`` hold identically.

Matrix exponentials for commuting modes execute in float32 (float64 for
float64 inputs) and cast back to the compute dtype.

## Examples

### Example 1

Rotates 4 heads of dimension 16 along the length axis.

```python
linear(64)
rope(4)
linear()
```

Input `['B', 16, 32]` → output `['B', 16, 10]`.

```text
Network: [B, 16, 32] -> [B, 16, 10]  dtype=float32
index  name  operation  input shape  output shape
0      n0    linear     [B, 16, 32]  [B, 16, 64]
1      n1    rope       [B, 16, 64]  [B, 16, 64]
2      n2    linear     [B, 16, 64]  [B, 16, 10]
```

Parameters: 2,762

### Example 2

3D axial N-D RoPE (M-RoPE / video grid) splitting 12-dim heads across (F, H, W).

```python
rope(2, grid_shape=(2, 2, 2))
```

Input `['B', 8, 24]` → output `['B', 8, 24]`.

```text
Network: [B, 8, 24] -> [B, 8, 24]  dtype=float32
index  name  operation  input shape  output shape
0      n0    rope       [B, 8, 24]   [B, 8, 24]
```

Parameters: 0

### Example 3

DINOv3-style 2D axial RoPE keeping 3 prefix tokens ([CLS] + registers) unrotated.

```python
rope(2, spatial_shape=(2, 4), skip_prefix=3)
```

Input `['B', 11, 16]` → output `['B', 11, 16]`.

```text
Network: [B, 11, 16] -> [B, 11, 16]  dtype=float32
index  name  operation  input shape  output shape
0      n0    rope       [B, 11, 16]  [B, 11, 16]
```

Parameters: 0

### Example 4

Non-uniform per-axis rotary split (FLUX/Wan2.1 style) across 3 axes summing to head_dim=12.

```python
rope(2, grid_shape=(2, 2, 2), axes_dims=(2, 6, 4))
```

Input `['B', 8, 24]` → output `['B', 8, 24]`.

```text
Network: [B, 8, 24] -> [B, 8, 24]  dtype=float32
index  name  operation  input shape  output shape
0      n0    rope       [B, 8, 24]   [B, 8, 24]
```

Parameters: 0

### Example 5

Partial RoPE rotating the first half of each 8-dim head while passing trailing dims unchanged.

```python
rope(2, partial_rotary_factor=0.5)
```

Input `['B', 8, 16]` → output `['B', 8, 16]`.

```text
Network: [B, 8, 16] -> [B, 8, 16]  dtype=float32
index  name  operation  input shape  output shape
0      n0    rope       [B, 8, 16]   [B, 8, 16]
```

Parameters: 0

### Example 6

ComRoPE-AP trainable commuting 4x4 Lie-group rotation driven by dynamic 3D coordinates.

```python
coords = linear(x, 3)
rope(x, 2, coords=coords, mode="commuting_ap", block_size=4)
```

Input `['B', 6, 24]` → output `['B', 6, 24]`.

```text
Network: [B, 6, 24] -> [B, 6, 24]  dtype=float32
name  operation  input shapes                                        output shapes
n0    linear     x=input:x:[B, 6, 24]                                out=[B, 6, 3]
n1    rope       x=input:x:[B, 6, 24], coords=node:n0/out:[B, 6, 3]  out=[B, 6, 24]
```

Parameters: 171

### Example 7

ComRoPE-LD linearly-dependent commuting Lie-group rotation over a 2D grid.

```python
rope(2, grid_shape=(2, 4), mode="commuting_ld", block_size=2)
```

Input `['B', 8, 16]` → output `['B', 8, 16]`.

```text
Network: [B, 8, 16] -> [B, 8, 16]  dtype=float32
index  name  operation  input shape  output shape
0      n0    rope       [B, 8, 16]   [B, 8, 16]
```

Parameters: 48

### Example 8

RoPE-ViT Mixed with learnable per-head 2D frequency vectors.

```python
rope(2, grid_shape=(2, 4), mode="mixed")
```

Input `['B', 8, 16]` → output `['B', 8, 16]`.

```text
Network: [B, 8, 16] -> [B, 8, 16]  dtype=float32
index  name  operation  input shape  output shape
0      n0    rope       [B, 8, 16]   [B, 8, 16]
```

Parameters: 16
