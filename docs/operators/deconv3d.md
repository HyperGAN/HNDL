# `deconv3d`

Transposed three-dimensional convolution for volumetric upsampling with optional causal temporal cropping.

**Category:** convolution · **Identity:** `deconv3d@1`

## Shape

```text
x[B, C_in, T_in, H_in, W_in] -> out[B, C_out, T_out, H_out, W_out]
```

Relation: `Standard ConvTranspose3d arithmetic on (T, H, W); with causal_temporal=True, trailing temporal causal padding is cropped so T_out == T_in * stride_T exactly.`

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
| `stride` | ints | `(1, 1, 1)` | >= 1 | Upsampling step along (T, H, W); a single int applies to all three axes. |
| `padding` | ints | `(0, 0, 0)` | >= 0 | Implicit zero padding removed from each side of (T, H, W); temporal pad must be 0 when causal_temporal=True. |
| `dilation` | ints | `(1, 1, 1)` | >= 1 | Spacing between kernel taps along (T, H, W); a single int applies to all three axes. |
| `output_padding` | ints | `(0, 0, 0)` | >= 0 | Extra size added to one side of each output axis (T, H, W). |
| `groups` | int | `1` | >= 1 | Channel groups; must divide input and output channels. |
| `bias` | bool | `True` | — | Add a learned per-channel bias. |
| `causal_temporal` | bool | `False` | — | Crop trailing temporal causal padding so T_out == T_in * stride_T strictly causally. |
| `spectral_norm` | bool | `False` | — | Divide the weight by its largest singular value, estimated by power iteration. |

## Parameter roles

| Parameter | Role |
| --- | --- |
| `weight` | `projection_weight` |
| `bias` | `bias` |

## Description

Transposed three-dimensional convolution over ``[B, C, T, H, W]``
volumetric tensors with parameters ``weight`` of shape
``[in_channels, out_channels / groups, kT, kH, kW]`` and optional ``bias``
of shape ``[out_channels]``.

With ``causal_temporal=True``, ``padding_T`` must be ``0`` and
``dilation_T * (kernel_T - 1) + output_padding_T + 1 >= stride_T``. Because
every input frame ``t`` in a transposed convolution only scatters to output
indices ``>= t * stride_T``, cropping the trailing temporal excess to
``out[:, :, :T_in * stride_T, :, :]`` is strictly temporally causal and
establishes the exact bidirectional relation ``T_out == T_in * stride_T``.

## Examples

### Example 1

Exact 2x volumetric upsampling along (T, H, W).

```python
deconv3d(8, kernel_size=2, stride=2)
```

Input `['B', 16, 2, 4, 4]` → output `['B', 8, 4, 8, 8]`.

```text
Network: [B, 16, 2, 4, 4] -> [B, 8, 4, 8, 8]  dtype=float32
index  name  operation  input shape       output shape
0      n0    deconv3d   [B, 16, 2, 4, 4]  [B, 8, 4, 8, 8]
```

Parameters: 1,032

### Example 2

Temporally causal 2x upsampling cropping trailing causal excess symmetrically.

```python
deconv3d(8, kernel_size=(4, 4, 4), stride=(2, 2, 2), padding=(0, 1, 1), causal_temporal=True)
```

Input `['B', 16, 2, 4, 4]` → output `['B', 8, 4, 8, 8]`.

```text
Network: [B, 16, 2, 4, 4] -> [B, 8, 4, 8, 8]  dtype=float32
index  name  operation  input shape       output shape
0      n0    deconv3d   [B, 16, 2, 4, 4]  [B, 8, 4, 8, 8]
```

Parameters: 8,200

### Example 3

Backward shape inference solves the linear seed width through 3D transposed convolution.

```python
linear()
reshape(8, 2, 2, 2)
deconv3d(4, kernel_size=4, stride=2, padding=1)
```

Input `['B', 16]` → output `['B', 4, 4, 4, 4]`.

```text
Network: [B, 16] -> [B, 4, 4, 4, 4]  dtype=float32
index  name  operation  input shape      output shape
0      n0    linear     [B, 16]          [B, 64]
1      n1    reshape    [B, 64]          [B, 8, 2, 2, 2]
2      n2    deconv3d   [B, 8, 2, 2, 2]  [B, 4, 4, 4, 4]
```

Parameters: 3,140
