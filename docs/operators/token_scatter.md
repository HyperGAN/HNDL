# `token_scatter`

Scatter processed active tokens back into a full sequence via residual add or out-of-place replace.

**Category:** sequence · **Identity:** `token_scatter@1`

## Shape

```text
base[B, T, D], update[B, K, D], indices[B, K]:int64, weights? -> out[B, T, D]
```

Relation: `base[B, T, D], update[B, K, D], indices[B, K]:int64, optional weights[B, K, 1] or [B, K] -> out[B, T, D] with K <= T`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `base` | input | `base[B, T, D]` | compute |
| `update` | input | `update[B, K, D]` | compute |
| `indices` | input | `indices[B, K]:int64` | int64 |
| `weights` | input (optional) | `weights?` | compute |
| `out` | output | `out[B, T, D]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `mode` | str | `"add"` | one of `add`, `replace` | How scattered updates merge into base: 'add' (residual scatter-add) or 'replace' (overwrite selected slots). |

## Description

Inverse of ``token_select``: merges a packed active token tensor
``update[B, K, D]`` back into the untouched residual stream
``base[B, T, D]`` at positions ``indices[B, K]:int64``.

```text
weighted = update * weights if weights is bound else update
out = base.scatter_add(1, indices, weighted)    # mode="add" (default)
out = base.scatter(1, indices, weighted)        # mode="replace"
```

When the optional ``weights`` port (shape ``[B, K, 1]`` or ``[B, K]``) is
connected, ``update`` is scaled elementwise by ``weights`` before
scattering, placing the router weight cleanly on the residual output path
so gradients propagate into ``base``, ``update``, ``weights``, and upstream
router logits.

- ``mode="add"`` adds ``weighted`` into ``base`` at ``indices``, leaving
  unselected positions equal to ``base`` (Mixture-of-Depths and
  Mixture-of-Recursions residual routing).
- ``mode="replace"`` overwrites the selected slots of ``base`` out of place
  with ``weighted`` while preserving all unselected positions of ``base``.
  Positions in ``indices`` should be unique per batch element in replace
  mode.

The operator is stateless with zero learnable parameters and supports
reverse-mode autograd, forward-mode AD (``fwAD``), ``torch.compile``,
``prepare_for_export``, and standalone PyTorch export.

## Examples

### Example 1

Weighted residual scatter-add (Mixture-of-Depths / Mixture-of-Recursions pattern).

```python
scores = linear(x, 1, bias=False)
packed, idx, w = token_select(x, scores, 4)
y = linear(packed, 16)
token_scatter(x, y, idx, weights=w)
```

Input `['B', 8, 16]` → output `['B', 8, 16]`.

```text
Network: [B, 8, 16] -> [B, 8, 16]  dtype=float32
name  operation      input shapes                                                                                                               output shapes
n0    linear         x=input:x:[B, 8, 16]                                                                                                       out=[B, 8, 1]
n1    token_select   x=input:x:[B, 8, 16], scores=node:n0/out:[B, 8, 1]                                                                         packed=[B, 4, 16], indices=[B, 4], weights=[B, 4, 1]
n2    linear         x=node:n1/packed:[B, 4, 16]                                                                                                out=[B, 4, 16]
n3    token_scatter  base=input:x:[B, 8, 16], update=node:n2/out:[B, 4, 16], indices=node:n1/indices:[B, 4], weights=node:n1/weights:[B, 4, 1]  out=[B, 8, 16]
```

Parameters: 288

### Example 2

Unweighted residual scatter-add omitting the optional weights port.

```python
scores = linear(x, 1, bias=False)
packed, idx, w = token_select(x, scores, 4, gate="none")
y = linear(packed, 16)
token_scatter(x, y, idx)
```

Input `['B', 8, 16]` → output `['B', 8, 16]`.

```text
Network: [B, 8, 16] -> [B, 8, 16]  dtype=float32
name  operation      input shapes                                                                            output shapes
n0    linear         x=input:x:[B, 8, 16]                                                                    out=[B, 8, 1]
n1    token_select   x=input:x:[B, 8, 16], scores=node:n0/out:[B, 8, 1]                                      packed=[B, 4, 16], indices=[B, 4], weights=[B, 4, 1]
n2    linear         x=node:n1/packed:[B, 4, 16]                                                             out=[B, 4, 16]
n3    token_scatter  base=input:x:[B, 8, 16], update=node:n2/out:[B, 4, 16], indices=node:n1/indices:[B, 4]  out=[B, 8, 16]
```

Parameters: 288

### Example 3

Out-of-place overwrite of selected positions leaving unselected tokens unchanged.

```python
scores = linear(x, 1, bias=False)
packed, idx, w = token_select(x, scores, 1)
y = linear(packed, 16)
token_scatter(x, y, idx, weights=w, mode="replace")
```

Input `['B', 8, 16]` → output `['B', 8, 16]`.

```text
Network: [B, 8, 16] -> [B, 8, 16]  dtype=float32
name  operation      input shapes                                                                                                               output shapes
n0    linear         x=input:x:[B, 8, 16]                                                                                                       out=[B, 8, 1]
n1    token_select   x=input:x:[B, 8, 16], scores=node:n0/out:[B, 8, 1]                                                                         packed=[B, 1, 16], indices=[B, 1], weights=[B, 1, 1]
n2    linear         x=node:n1/packed:[B, 1, 16]                                                                                                out=[B, 1, 16]
n3    token_scatter  base=input:x:[B, 8, 16], update=node:n2/out:[B, 1, 16], indices=node:n1/indices:[B, 1], weights=node:n1/weights:[B, 1, 1]  out=[B, 8, 16]
```

Parameters: 288
