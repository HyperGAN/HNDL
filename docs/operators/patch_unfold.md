# `patch_unfold`

Unfold a [B, C, H, W] image into non-overlapping [B, T, C*p_h*p_w] patch tokens.

**Category:** spatial · **Identity:** `patch_unfold@1`

## Shape

```text
x[B, C, H, W] -> out[B, T, D]
```

Relation: `T == (H // p_h) * (W // p_w), D == C * p_h * p_w; patch_size=(p_h, p_w) must divide H and W`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, C, H, W]` | compute |
| `out` | output | `out[B, T, D]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `patch_size` (positional) | pair | required | >= 1; <= 2147483647 | Patch height and width (p_h, p_w); an int applies to both axes. Must divide H and W. |

## Description

Parameter-free lossless rearrangement from ``[B, C, H, W]`` images to
``[B, T, C * p_h * p_w]`` patch token sequences, exact spatial inverse of
``patch_fold``.

Patches are ordered row-major over the ``(H // p_h) x (W // p_w)`` patch
grid and elements within each patch follow ``(C, p_h, p_w)`` order, matching
``F.unfold(x, kernel_size=(p_h, p_w), stride=(p_h, p_w)).transpose(1, 2)``:

```text
out[b, r * (W // p_w) + q, c * (p_h * p_w) + i * p_w + j] == x[b, c, r * p_h + i, q * p_w + j]
```

Zero parameters, zero arithmetic, identical in train and eval mode, and
fully compatible with forward-mode AD and ``torch.compile``.

## Examples

### Example 1

Unfold a 16x16 RGB image into 4x4 = 16 patch tokens of width 3*4*4 = 48.

```python
patch_unfold(4)
```

Input `['B', 3, 16, 16]` → output `['B', 16, 48]`.

```text
Network: [B, 3, 16, 16] -> [B, 16, 48]  dtype=float32
index  name  operation     input shape     output shape
0      n0    patch_unfold  [B, 3, 16, 16]  [B, 16, 48]
```

Parameters: 0

### Example 2

Rectangular (2, 4) patches over an 8x16 image yield 4x4 = 16 tokens of width 24.

```python
patch_unfold((2, 4))
```

Input `['B', 3, 8, 16]` → output `['B', 16, 24]`.

```text
Network: [B, 3, 8, 16] -> [B, 16, 24]  dtype=float32
index  name  operation     input shape    output shape
0      n0    patch_unfold  [B, 3, 8, 16]  [B, 16, 24]
```

Parameters: 0

### Example 3

The convolution output width C=8 is inferred backward from the unfolded token width 32.

```python
conv(kernel_size=3, padding=1)
patch_unfold(2)
```

Input `['B', 3, 8, 8]` → output `['B', 16, 32]`.

```text
Network: [B, 3, 8, 8] -> [B, 16, 32]  dtype=float32
index  name  operation     input shape   output shape
0      n0    conv          [B, 3, 8, 8]  [B, 8, 8, 8]
1      n1    patch_unfold  [B, 8, 8, 8]  [B, 16, 32]
```

Parameters: 224
