# `repeat`

Repeat or tile a tensor along one axis, including the symbolic batch axis.

**Category:** shape · **Identity:** `repeat@1`

## Shape

```text
x -> out
```

Relation: `out[dim] == repeats * x[dim] (including symbolic batch multiple k*B when dim == 0); every other axis is unchanged`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x` | compute |
| `out` | output | `out` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `repeats` (positional) | int | required | >= 1; <= 2147483647 | Positive number of times to repeat along dim. |
| `dim` (positional) | int | `1` | >= -5; <= 4 | Axis to repeat along; defaults to 1 and supports negative indexing, including axis 0 (batch). |
| `interleave` | bool | `False` | — | When True, repeat each element consecutively (repeat_interleave); when False, tile the entire axis blockwise (repeat). |

## Description

Repeats a tensor ``repeats`` times along axis ``dim`` across ranks 2--5.

When ``interleave=False`` (default), tiles the full axis blockwise via
``x.repeat(...)`` (e.g. ``[a, b] -> [a, b, a, b]``). When
``interleave=True``, repeats each slice consecutively via
``x.repeat_interleave(repeats, dim=dim)`` (e.g. ``[a, b] -> [a, a, b, b]``).

When ``dim`` resolves to axis 0 (the batch axis), the output carries the
multiplied symbolic batch dimension ``(repeats * m)*B`` (matching
`fold_batch`). In particular, ``repeat(bias, N, dim=0, interleave=True)``
maps ``[B, H, N, N] -> [N*B, H, N, N]`` so sample ``b``'s bias aligns with
every ``(b, i)`` slice produced by ``fold_batch(z, 1)``.

Shape inference is fully bidirectional on every axis (including symbolic
batch multiples): an output extent not divisible by ``repeats`` fails with
``E_CONSTRAINT`` at resolution time. Stateless with zero parameters and
zero FLOPs; supports ``torch.compile(fullgraph=True)``, ``torch.export``,
and forward-mode AD.

## Examples

### Example 1

Expands [B, N, 1, D] to [B, N, N, D] for pairwise edge feature construction.

```python
h = reshape(x, 4, 1, 6)
repeat(h, 4, dim=2)
```

Input `['B', 4, 6]` → output `['B', 4, 4, 6]`.

```text
Network: [B, 4, 6] -> [B, 4, 4, 6]  dtype=float32
index  name  operation  input shape   output shape
0      n0    reshape    [B, 4, 6]     [B, 4, 1, 6]
1      n1    repeat     [B, 4, 1, 6]  [B, 4, 4, 6]
```

Parameters: 0

### Example 2

Interleaves each feature element 3 times along the last axis via negative indexing.

```python
repeat(x, 3, dim=-1, interleave=True)
```

Input `['B', 4, 2]` → output `['B', 4, 6]`.

```text
Network: [B, 4, 2] -> [B, 4, 6]  dtype=float32
index  name  operation  input shape  output shape
0      n0    repeat     [B, 4, 2]    [B, 4, 6]
```

Parameters: 0

### Example 3

Tiles a [B, H, N, N] pair bias to [N*B, H, N, N] with interleave=True to align with fold_batch(1) and sdpa(..., attn_bias=...) for Triangle Self-Attention.

```python
z = fold_batch(x, 1)
b = linear(z, 2)
b = permute(unfold_batch(b, 4, 1), 3, 1, 2)
b_tiled = repeat(b, 4, dim=0, interleave=True)
q = linear(z, 8)
k = linear(z, 8)
v = linear(z, 8)
y = sdpa(q, k, v, 2, attn_bias=b_tiled)
unfold_batch(y, 4, 1)
```

Input `['B', 4, 4, 8]` → output `['B', 4, 4, 8]`.

```text
Network: [B, 4, 4, 8] -> [B, 4, 4, 8]  dtype=float32
name  operation     input shapes                                                                                                           output shapes
n0    fold_batch    x=input:x:[B, 4, 4, 8]                                                                                                 out=[4*B, 4, 8]
n1    linear        x=node:n0/out:[4*B, 4, 8]                                                                                              out=[4*B, 4, 2]
n2    unfold_batch  x=node:n1/out:[4*B, 4, 2]                                                                                              out=[B, 4, 4, 2]
n3    permute       x=node:n2/out:[B, 4, 4, 2]                                                                                             out=[B, 2, 4, 4]
n4    repeat        x=node:n3/out:[B, 2, 4, 4]                                                                                             out=[4*B, 2, 4, 4]
n5    linear        x=node:n0/out:[4*B, 4, 8]                                                                                              out=[4*B, 4, 8]
n6    linear        x=node:n0/out:[4*B, 4, 8]                                                                                              out=[4*B, 4, 8]
n7    linear        x=node:n0/out:[4*B, 4, 8]                                                                                              out=[4*B, 4, 8]
n8    sdpa          q=node:n5/out:[4*B, 4, 8], k=node:n6/out:[4*B, 4, 8], v=node:n7/out:[4*B, 4, 8], attn_bias=node:n4/out:[4*B, 2, 4, 4]  out=[4*B, 4, 8]
n9    unfold_batch  x=node:n8/out:[4*B, 4, 8]                                                                                              out=[B, 4, 4, 8]
```

Parameters: 234

### Example 4

Bidirectional shape inference divides the output width 16 by repeats=2 to infer linear width 8.

```python
linear()
repeat(2, dim=2)
```

Input `['B', 4, 6]` → output `['B', 4, 16]`.

```text
Network: [B, 4, 6] -> [B, 4, 16]  dtype=float32
index  name  operation  input shape  output shape
0      n0    linear     [B, 4, 6]    [B, 4, 8]
1      n1    repeat     [B, 4, 8]    [B, 4, 16]
```

Parameters: 56
