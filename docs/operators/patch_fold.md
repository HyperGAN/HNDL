# `patch_fold`

Fold [B, T, C*p_h*p_w] patch tokens back into a [B, C, H, W] image.

**Category:** spatial · **Identity:** `patch_fold@1`

## Shape

```text
x[B, T, D] -> out[B, C, H, W]
```

Relation: `D == C * p_h * p_w, T == (H // p_h) * (W // p_w); patch_size=(p_h, p_w) must divide H and W`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, T, D]` | compute |
| `out` | output | `out[B, C, H, W]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `patch_size` (positional) | pair | required | >= 1; <= 2147483647 | Patch height and width (p_h, p_w); an int applies to both axes. Must divide H and W. |
| `spatial_shape` | pair | `(0, 0)` | >= 0; <= 2147483647 | Target output image size (H, W); (0, 0) infers (H, W) from the output contract. |

## Description

Parameter-free lossless rearrangement from ``[B, T, C * p_h * p_w]`` patch
token sequences back to ``[B, C, H, W]`` images, exact spatial inverse of
``patch_unfold``.

Token ``r * (W // p_w) + q`` populates spatial tile
``[r*p_h:(r+1)*p_h, q*p_w:(q+1)*p_w]`` with channels ordered ``(C, p_h, p_w)``,
matching ``F.fold(x.transpose(1, 2), output_size=(H, W), kernel_size=(p_h, p_w), stride=(p_h, p_w))``:

```text
out[b, c, r * p_h + i, q * p_w + j] == x[b, r * (W // p_w) + q, c * (p_h * p_w) + i * p_w + j]
```

When ``spatial_shape=(0, 0)`` (the default), ``(H, W)`` is inferred from the
output contract or any downstream spatial constraint; if neither spatial axis
is constrained and ``T > 1``, the resolver reports ``E_AMBIGUOUS`` instead of
guessing. Zero parameters, zero arithmetic, identical in train and eval mode,
and fully compatible with forward-mode AD and ``torch.compile``.

## Examples

### Example 1

Fold 16 patch tokens of width 48 into a 16x16 RGB image; (H, W) follows from the output contract.

```python
patch_fold(4)
```

Input `['B', 16, 48]` → output `['B', 3, 16, 16]`.

```text
Network: [B, 16, 48] -> [B, 3, 16, 16]  dtype=float32
index  name  operation   input shape  output shape
0      n0    patch_fold  [B, 16, 48]  [B, 3, 16, 16]
```

Parameters: 0

### Example 2

Explicit rectangular target spatial_shape=(8, 16) with (2, 4) patches.

```python
patch_fold((2, 4), spatial_shape=(8, 16))
```

Input `['B', 16, 24]` → output `['B', 3, 8, 16]`.

```text
Network: [B, 16, 24] -> [B, 3, 8, 16]  dtype=float32
index  name  operation   input shape  output shape
0      n0    patch_fold  [B, 16, 24]  [B, 3, 8, 16]
```

Parameters: 0

### Example 3

The linear width 48 = 3 * 4 * 4 is inferred backward from the folded output.

```python
linear()
patch_fold(4)
```

Input `['B', 16, 32]` → output `['B', 3, 16, 16]`.

```text
Network: [B, 16, 32] -> [B, 3, 16, 16]  dtype=float32
index  name  operation   input shape  output shape
0      n0    linear      [B, 16, 32]  [B, 16, 48]
1      n1    patch_fold  [B, 16, 48]  [B, 3, 16, 16]
```

Parameters: 1,584
