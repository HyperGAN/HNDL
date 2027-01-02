# `pixel_unshuffle`

Trade spatial (or spatiotemporal) resolution for channels: exact inverse of pixel_shuffle.

**Category:** spatial · **Identity:** `pixel_unshuffle@1`

## Shape

```text
x -> out
```

Relation: `4D: [B, C, H*r, W*r] -> [B, C*r^2, H, W]; 5D: [B, C, T*tf, H*r, W*r] -> [B, C*tf*r^2, T, H, W]`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x` | compute |
| `out` | output | `out` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `downscale_factor` (positional) | int | required | >= 1 | Spatial downscale factor r: packs r x r spatial blocks into r^2 channels. |
| `temporal_factor` | int | `1` | >= 1 | Optional temporal downscale factor tf for rank-5 [B, C, T, H, W] video tensors. |

## Description

Exact inverse of ``pixel_shuffle`` (and its 5D spatiotemporal extension).

- **4D image tensor** (``temporal_factor=1``): rearranges
  ``[B, C, H*r, W*r]`` into ``[B, C*r^2, H, W]`` using
  ``F.pixel_unshuffle(x, r)`` so that
  ``out[b, c*r^2 + i*r + j, h, w] == x[b, c, h*r + i, w*r + j]``.
- **5D video tensor**: rearranges ``[B, C, T*tf, H*r, W*r]`` into
  ``[B, C*tf*r^2, T, H, W]`` so that
  ``out[b, c*tf*r^2 + k*r^2 + i*r + j, t, h, w] == x[b, c, t*tf + k, h*r + i, w*r + j]``.

Pure view/permutation with zero parameters and zero FLOPs; preserves dtype,
supports bidirectional shape inference, forward-mode AD (``fwAD``),
``torch.compile(fullgraph=True)``, and static ``torch.export``.

## Examples

### Example 1

2x spatial space-to-channel packing: exact inverse of pixel_shuffle(2).

```python
pixel_unshuffle(2)
```

Input `['B', 3, 8, 8]` → output `['B', 12, 4, 4]`.

```text
Network: [B, 3, 8, 8] -> [B, 12, 4, 4]  dtype=float32
index  name  operation        input shape   output shape
0      n0    pixel_unshuffle  [B, 3, 8, 8]  [B, 12, 4, 4]
```

Parameters: 0

### Example 2

5D spatiotemporal unshuffle packing 2x2x2 video blocks into channels.

```python
pixel_unshuffle(2, temporal_factor=2)
```

Input `['B', 3, 4, 8, 8]` → output `['B', 24, 2, 4, 4]`.

```text
Network: [B, 3, 4, 8, 8] -> [B, 24, 2, 4, 4]  dtype=float32
index  name  operation        input shape      output shape
0      n0    pixel_unshuffle  [B, 3, 4, 8, 8]  [B, 24, 2, 4, 4]
```

Parameters: 0

### Example 3

Backward inference solves the preceding conv width 4 = 16 / 2^2.

```python
conv(kernel_size=3, padding=1)
pixel_unshuffle(2)
```

Input `['B', 3, 8, 8]` → output `['B', 16, 4, 4]`.

```text
Network: [B, 3, 8, 8] -> [B, 16, 4, 4]  dtype=float32
index  name  operation        input shape   output shape
0      n0    conv             [B, 3, 8, 8]  [B, 4, 8, 8]
1      n1    pixel_unshuffle  [B, 4, 8, 8]  [B, 16, 4, 4]
```

Parameters: 112
