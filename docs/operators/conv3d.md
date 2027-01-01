# `conv3d`

Three-dimensional volumetric convolution over [B, C, T, H, W] video tensors with optional causal temporal padding.

**Category:** convolution · **Identity:** `conv3d@1`

## Shape

```text
x[B, C_in, T_in, H_in, W_in] -> out[B, C_out, T_out, H_out, W_out]
```

Relation: `Standard Conv3d arithmetic on (T, H, W); with causal_temporal=True, left-only temporal pad dilation_T * (kernel_T - 1) gives T_out = floor((T_in - 1) / stride_T) + 1 (bijective T_out == T_in when stride_T == 1).`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, C_in, T_in, H_in, W_in]` | compute |
| `out` | output | `out[B, C_out, T_out, H_out, W_out]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `out_channels` (positional) | int | inferred | >= 1; <= 2147483647 | Output channels. Omit to infer from the consumer. |
| `in_channels` | int | inferred | >= 1; <= 2147483647 | Input channels. Normally inferred from the incoming tensor. |
| `kernel_size` | ints | required | >= 1 | Kernel depth, height, and width (kT, kH, kW); a single int applies to all three axes. |
| `stride` | ints | `(1, 1, 1)` | >= 1 | Step along (T, H, W); a single int applies to all three axes. |
| `padding` | ints | `(0, 0, 0)` | >= 0 | Symmetric padding along (T, H, W); temporal padding must be 0 when causal_temporal=True. |
| `dilation` | ints | `(1, 1, 1)` | >= 1 | Spacing between kernel taps along (T, H, W); a single int applies to all three axes. |
| `groups` | int | `1` | >= 1 | Channel groups; must divide input and output channels. Supports 'depthwise'. |
| `bias` | bool | `True` | — | Add a learned per-channel bias. |
| `padding_mode` | str | `"zeros"` | one of `zeros`, `reflect`, `replicate`, `circular` | Padding fill rule: 'zeros', 'reflect', 'replicate', or 'circular'. |
| `causal_temporal` | bool | `False` | — | Apply left-only temporal zero padding of dilation_T * (kernel_T - 1) with zero right pad. |
| `spectral_norm` | bool | `False` | — | Divide the weight by its largest singular value, estimated by power iteration. |

## Parameter roles

| Parameter | Role |
| --- | --- |
| `weight` | `projection_weight` |
| `bias` | `bias` |

## Description

Three-dimensional cross-correlation over ``[B, C, T, H, W]`` volumetric
tensors with learned kernels of shape ``[out_channels, in_channels / groups,
kT, kH, kW]`` and optional per-channel ``bias`` of shape ``[out_channels]``.

With ``causal_temporal=True``, the temporal axis ``T`` receives left-only
zero padding of ``dilation_T * (kernel_T - 1)`` frames and zero right
padding, matching Wan-VAE, Cosmos Tokenizer, HunyuanVideo, and MAGVIT-v2 so
output frame ``t`` depends only on input frames ``<= t * stride_T``.

## Incremental Video Streaming (``feat_cache``)

When ``causal_temporal=True`` and ``stride_T == 1``, ``Conv3d`` supports
bounded-memory chunked/frame-by-frame streaming via :class:`InferenceCache`,
retaining only the trailing ``dilation_T * (kernel_T - 1)`` input frames in
``state.tensors["feat_cache"]`` along axis 2 so chunked execution reproduces
full-clip execution exactly.

## Examples

### Example 1

Symmetric 3x3x3 volumetric convolution preserving (T, H, W).

```python
conv3d(8, kernel_size=3, padding=1)
```

Input `['B', 3, 4, 8, 8]` → output `['B', 8, 4, 8, 8]`.

```text
Network: [B, 3, 4, 8, 8] -> [B, 8, 4, 8, 8]  dtype=float32
index  name  operation  input shape      output shape
0      n0    conv3d     [B, 3, 4, 8, 8]  [B, 8, 4, 8, 8]
```

Parameters: 656

### Example 2

Wan-VAE style temporally causal 3D convolution preserving T bijectively.

```python
conv3d(8, kernel_size=(3, 3, 3), padding=(0, 1, 1), causal_temporal=True)
```

Input `['B', 3, 5, 8, 8]` → output `['B', 8, 5, 8, 8]`.

```text
Network: [B, 3, 5, 8, 8] -> [B, 8, 5, 8, 8]  dtype=float32
index  name  operation  input shape      output shape
0      n0    conv3d     [B, 3, 5, 8, 8]  [B, 8, 5, 8, 8]
```

Parameters: 656

### Example 3

V-JEPA 2 style 3D tubelet patchification stem.

```python
conv3d(16, kernel_size=(2, 4, 4), stride=(2, 4, 4))
```

Input `['B', 3, 4, 16, 16]` → output `['B', 16, 2, 4, 4]`.

```text
Network: [B, 3, 4, 16, 16] -> [B, 16, 2, 4, 4]  dtype=float32
index  name  operation  input shape        output shape
0      n0    conv3d     [B, 3, 4, 16, 16]  [B, 16, 2, 4, 4]
```

Parameters: 1,552

### Example 4

Strided causal temporal downsampling mapping 1 + 4N frames (5 -> 3).

```python
conv3d(8, kernel_size=(3, 3, 3), stride=(2, 2, 2), padding=(0, 1, 1), causal_temporal=True)
```

Input `['B', 4, 5, 8, 8]` → output `['B', 8, 3, 4, 4]`.

```text
Network: [B, 4, 5, 8, 8] -> [B, 8, 3, 4, 4]  dtype=float32
index  name  operation  input shape      output shape
0      n0    conv3d     [B, 4, 5, 8, 8]  [B, 8, 3, 4, 4]
```

Parameters: 872
