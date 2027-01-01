# `upsample`

Enlarge spatial or volumetric axes by integer factors with a fixed interpolation kernel.

**Category:** spatial · **Identity:** `upsample@1`

## Shape

```text
x -> out
```

Relation: `x[B, C, H, W] -> out[B, C, H*sH, W*sW] or x[B, C, T, H, W] -> out[B, C, T*sT, H*sH, W*sW]; channels unchanged`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x` | compute |
| `out` | output | `out` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `scale_factor` (positional) | int | `2` | >= 1 | Uniform integer factor applied to spatial/volumetric axes. |
| `mode` | str | `"nearest"` | one of `nearest`, `bilinear`, `bicubic`, `trilinear` | Interpolation kernel: nearest, bilinear, bicubic (rank-4), or trilinear (rank-5). |
| `align_corners` | bool | `False` | — | Align the corner pixels/voxels of input and output; bilinear, bicubic, and trilinear only. |
| `scale_factors` | ints | `()` | >= 1 | Optional per-axis integer scale factors (sH, sW) for rank-4 or (sT, sH, sW) for rank-5; overrides scale_factor. |

## Description

Resamples the spatial axes of a ``[B, C, H, W]`` image or the volumetric
axes of a ``[B, C, T, H, W]`` video by exact integer factors. The channel
axis is untouched and there are no parameters, so train and eval behave
identically and the layer is a pure function of its input.

Supply uniform ``scale_factor`` or per-axis ``scale_factors`` (``(sH, sW)``
for rank-4, ``(sT, sH, sW)`` for rank-5). Modes:

- ``nearest`` repeats each input pixel or voxel along each scaled axis.
- ``bilinear`` and ``bicubic`` interpolate rank-4 ``[B, C, H, W]`` images.
- ``trilinear`` interpolates rank-5 ``[B, C, T, H, W]`` volumes.

``align_corners`` is meaningful only for ``bilinear``, ``bicubic``, and
``trilinear``; with ``nearest`` it must stay ``False``, and the underlying
PyTorch call receives ``None`` so no warning is emitted.

Resolution is bidirectional: a known input extent fixes the output, and a
known output extent fixes the input when it divides by the scale factor,
otherwise ``E_CONSTRAINT`` is reported.

## Examples

### Example 1

Nearest-neighbour doubling followed by a convolution that smooths the blocks.

```python
upsample(2)
conv(3, kernel_size=3, padding=1)
```

Input `['B', 3, 8, 8]` → output `['B', 3, 16, 16]`.

```text
Network: [B, 3, 8, 8] -> [B, 3, 16, 16]  dtype=float32
index  name  operation  input shape     output shape
0      n0    upsample   [B, 3, 8, 8]    [B, 3, 16, 16]
1      n1    conv       [B, 3, 16, 16]  [B, 3, 16, 16]
```

Parameters: 84

### Example 2

Bilinear doubling with align_corners=False, the PyTorch default.

```python
upsample(2, mode="bilinear")
```

Input `['B', 4, 8, 8]` → output `['B', 4, 16, 16]`.

```text
Network: [B, 4, 8, 8] -> [B, 4, 16, 16]  dtype=float32
index  name  operation  input shape   output shape
0      n0    upsample   [B, 4, 8, 8]  [B, 4, 16, 16]
```

Parameters: 0

### Example 3

A single stage that quadruples both spatial axes.

```python
conv(8, kernel_size=3, padding=1)
upsample(4)
```

Input `['B', 3, 4, 4]` → output `['B', 8, 16, 16]`.

```text
Network: [B, 3, 4, 4] -> [B, 8, 16, 16]  dtype=float32
index  name  operation  input shape   output shape
0      n0    conv       [B, 3, 4, 4]  [B, 8, 4, 4]
1      n1    upsample   [B, 8, 4, 4]  [B, 8, 16, 16]
```

Parameters: 224

### Example 4

The 4x4 seed and the projection width 256 are inferred backward through the upsampling.

```python
linear()
reshape(16)
upsample(2)
```

Input `['B', 32]` → output `['B', 16, 8, 8]`.

```text
Network: [B, 32] -> [B, 16, 8, 8]  dtype=float32
index  name  operation  input shape    output shape
0      n0    linear     [B, 32]        [B, 256]
1      n1    reshape    [B, 256]       [B, 16, 4, 4]
2      n2    upsample   [B, 16, 4, 4]  [B, 16, 8, 8]
```

Parameters: 8,448

### Example 5

Wan-VAE style spatial-only 2x upsampling on 5D video preserving temporal length T.

```python
upsample(scale_factors=(1, 2, 2), mode="nearest")
```

Input `['B', 8, 5, 4, 4]` → output `['B', 8, 5, 8, 8]`.

```text
Network: [B, 8, 5, 4, 4] -> [B, 8, 5, 8, 8]  dtype=float32
index  name  operation  input shape      output shape
0      n0    upsample   [B, 8, 5, 4, 4]  [B, 8, 5, 8, 8]
```

Parameters: 0

### Example 6

Trilinear 2x volumetric upsampling across (T, H, W).

```python
upsample(2, mode="trilinear")
```

Input `['B', 4, 2, 4, 4]` → output `['B', 4, 4, 8, 8]`.

```text
Network: [B, 4, 2, 4, 4] -> [B, 4, 4, 8, 8]  dtype=float32
index  name  operation  input shape      output shape
0      n0    upsample   [B, 4, 2, 4, 4]  [B, 4, 4, 8, 8]
```

Parameters: 0
