# `parameter`

Emit a learnable tensor of fixed non-batch shape broadcast across the batch.

**Category:** core · **Identity:** `parameter@1`

## Shape

```text
x[B, ...]:any -> out
```

Relation: `out == [B, *shape]; x contributes only its batch extent and device`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, ...]:any` | any |
| `out` | output | `out` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `shape` (positional) | ints | `()` | >= 1; <= 2147483647 | Non-batch dimensions of the learnable parameter. Omit to infer from the output contract. |
| `init_std` | float | `0.02` | >= 0.0 | Standard deviation for normal initialization when init_kind='normal'. |
| `init_kind` | str | `"normal"` | one of `normal`, `constant` | Initialization scheme for the parameter: 'normal' (zero-mean) or 'constant'. |
| `init_value` | float | `0.0` | — | Fill value when init_kind='constant'. |
| `role` | str | `"embedding"` | one of `bias`, `embedding`, `norm_bias`, `norm_scale`, `operator_state`, `projection_weight`, `residual_gate` | Parameter role used by HNDL initialization and weight-decay policies. |

Positional values fill `shape`.

## Parameter roles

| Parameter | Role |
| --- | --- |
| `weight` | `embedding` |

## Description

Learnable parameter tensor of shape ``[1, *shape]`` broadcast over batch ``B``.

```text
out = weight.expand(B, *shape)
```

Give the non-batch dimensions positionally (``parameter(5, 64)``) or as
``shape=(5, 64)``, or omit them to infer from downstream contracts. The
incoming tensor ``x`` supplies only the runtime batch size and device (any
rank and dtype are accepted, including integer token ids). Gradients flow
into ``weight`` while ``x`` receives no gradient from this node.

Useful for learnable ``[CLS]`` + register tokens (DINOv3, ViT-5), in-context
conditioning tokens (JiT, iMF), attentive pooler / Perceiver / DETR queries
(V-JEPA 2), and general learned basis or bias tensors.

## Examples

### Example 1

Prepend a learnable [CLS] plus 4 register tokens to a patch sequence.

```python
regs = parameter(5, 16)
concat(regs, x, axis=1)
```

Input `['B', 8, 16]` → output `['B', 13, 16]`.

```text
Network: [B, 8, 16] -> [B, 13, 16]  dtype=float32
name  operation  input shapes                                      output shapes
n0    parameter  x=input:x:[B, 8, 16]                              out=[B, 5, 16]
n1    concat     x0=node:n0/out:[B, 5, 16], x1=input:x:[B, 8, 16]  out=[B, 13, 16]
```

Parameters: 80

### Example 2

A learnable constant-initialized per-feature bias vector.

```python
bias = parameter(8, init_kind="constant", init_value=0.1, role="bias")
add(x, bias)
```

Input `['B', 8]` → output `['B', 8]`.

```text
Network: [B, 8] -> [B, 8]  dtype=float32
name  operation  input shapes                            output shapes
n0    parameter  x=input:x:[B, 8]                        out=[B, 8]
n1    add        a=input:x:[B, 8], b=node:n0/out:[B, 8]  out=[B, 8]
```

Parameters: 8

### Example 3

An omitted shape is inferred from the output contract imposed by add.

```python
h = linear(12)
p = parameter()
add(h, p)
```

Input `['B', 4, 6]` → output `['B', 4, 12]`.

```text
Network: [B, 4, 6] -> [B, 4, 12]  dtype=float32
name  operation  input shapes                                        output shapes
n0    linear     x=input:x:[B, 4, 6]                                 out=[B, 4, 12]
n1    parameter  x=node:n0/out:[B, 4, 12]                            out=[B, 4, 12]
n2    add        a=node:n0/out:[B, 4, 12], b=node:n1/out:[B, 4, 12]  out=[B, 4, 12]
```

Parameters: 132
