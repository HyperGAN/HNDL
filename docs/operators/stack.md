# `stack`

Stack two or more equal-shape tensors along a new non-batch axis.

**Category:** shape · **Identity:** `stack@1`

## Shape

```text
x* -> out
```

Relation: `all inputs share the same shape; out inserts a new axis of length input_count at axis (rank <= 5)`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x*` | compute |
| `out` | output | `out` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `input_count` | int | required | >= 2; <= 32 | Number of tensors stacked; set from the call. |
| `axis` | int | `-2` | >= -5; <= 4 | New axis to insert in the output; negative indices count from the output rank and axis 0 is forbidden. |

## Description

``torch.stack(inputs, dim=axis)``: joins ``input_count`` tensors of
identical shape along a newly inserted non-batch axis, raising the rank by
one.

Peer of ``concat``: whereas ``concat`` joins tensors along an existing
axis without changing rank, ``stack`` creates a new branch or stream axis
of extent ``input_count`` (between 2 and 32). Negative ``axis`` indices
count backward from the output rank, so the default ``axis=-2`` stacks
``[B, T, D]`` sequences into ``[B, T, K, D]`` and ``[B, D]`` vectors into
``[B, K, D]``.

Inserting at the batch axis ``0`` (whether via ``axis=0`` or a negative
index that resolves to ``0``) is rejected with ``E_ARGUMENT`` so the batch
axis always remains axis 0. Stacking rank-5 tensors would exceed HNDL's
maximum supported rank of 5 and is rejected with ``E_CONSTRAINT``.

Shape inference is bidirectional across all inputs and the output. The
operator has no parameters and no buffers, behaves identically in train
and eval mode, and is tokenwise streaming-safe whenever the inserted axis
is at least 2 (preserving the sequence axis 1).

## Examples

### Example 1

Default axis=-2 stacks two [B, T, D] branches into [B, T, 2, D].

```python
a = linear(8)
b = linear(x, 8)
stack(a, b)
```

Input `['B', 4, 6]` → output `['B', 4, 2, 8]`.

```text
Network: [B, 4, 6] -> [B, 4, 2, 8]  dtype=float32
name  operation  input shapes                                        output shapes
n0    linear     x=input:x:[B, 4, 6]                                 out=[B, 4, 8]
n1    linear     x=input:x:[B, 4, 6]                                 out=[B, 4, 8]
n2    stack      x0=node:n0/out:[B, 4, 8], x1=node:n1/out:[B, 4, 8]  out=[B, 4, 2, 8]
```

Parameters: 112

### Example 2

Backward inference fixes both projection widths to 10.

```python
a = linear()
b = linear(x)
stack(a, b, axis=-1)
```

Input `['B', 6]` → output `['B', 10, 2]`.

```text
Network: [B, 6] -> [B, 10, 2]  dtype=float32
name  operation  input shapes                                    output shapes
n0    linear     x=input:x:[B, 6]                                out=[B, 10]
n1    linear     x=input:x:[B, 6]                                out=[B, 10]
n2    stack      x0=node:n0/out:[B, 10], x1=node:n1/out:[B, 10]  out=[B, 10, 2]
```

Parameters: 140

### Example 3

Stacks two rank-4 feature maps into a rank-5 tensor along axis 1.

```python
a = conv(4, kernel_size=1)
b = conv(x, 4, kernel_size=1)
stack(a, b, axis=1)
```

Input `['B', 3, 4, 4]` → output `['B', 2, 4, 4, 4]`.

```text
Network: [B, 3, 4, 4] -> [B, 2, 4, 4, 4]  dtype=float32
name  operation  input shapes                                              output shapes
n0    conv       x=input:x:[B, 3, 4, 4]                                    out=[B, 4, 4, 4]
n1    conv       x=input:x:[B, 3, 4, 4]                                    out=[B, 4, 4, 4]
n2    stack      x0=node:n0/out:[B, 4, 4, 4], x1=node:n1/out:[B, 4, 4, 4]  out=[B, 2, 4, 4, 4]
```

Parameters: 32
