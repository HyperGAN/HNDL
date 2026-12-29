# `token_select`

Select top-k tokens per sequence from router logits, returning packed tokens, positions, and router weights.

**Category:** sequence · **Identity:** `token_select@1`

## Shape

```text
x[B, T, D], scores -> packed[B, K, D], indices[B, K]:int64, weights[B, K, 1]
```

Relation: `x[B, T, D], scores[B, T, 1] or [B, T] -> packed[B, k, D], indices[B, k]:int64, weights[B, k, 1] with 1 <= k <= T`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, T, D]` | compute |
| `scores` | input | `scores` | compute |
| `packed` | output | `packed[B, K, D]` | compute |
| `indices` | output | `indices[B, K]:int64` | int64 |
| `weights` | output | `weights[B, K, 1]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `k` (positional) | int | required | >= 1; <= 2147483647; binds `K` | Number of tokens selected per batch item (1 <= k <= T). |
| `preserve_order` | bool | `True` | — | Sort selected token positions into ascending temporal order so causal subgraphs never leak future tokens. |
| `gate` | str | `"sigmoid"` | one of `sigmoid`, `softmax`, `none` | Router gate producing weights for selected tokens: 'sigmoid', 'softmax' (over sequence logits), or 'none' (unit weights). |

## Description

Expert-choice static-capacity token selector for dynamic token compute
architectures such as Mixture-of-Depths (MoD, arXiv:2404.02258) and
Mixture-of-Recursions (MoR, arXiv:2507.10524).

Given a sequence ``x[B, T, D]`` and per-token scalar router logits
``scores[B, T, 1]`` (or ``[B, T]``), selects the ``k`` highest-scoring
positions per batch element and returns three tensors:

```text
top_idx = topk(scores, k, dim=1).indices             # [B, k]
indices = sort(top_idx, dim=1) if preserve_order else top_idx
packed  = gather(x, dim=1, index=indices)            # [B, k, D]
weights = gate(scores)[indices]                      # [B, k, 1]
```

When ``preserve_order=True`` (the default), ``indices`` is sorted in
strictly ascending temporal order along axis 1 so downstream causal
attention or recurrent blocks operating on ``packed[B, k, D]`` never leak
future token information into earlier positions.

``gate`` controls how router weights are computed from ``scores``:

- ``"sigmoid"``: ``sigmoid(scores[b, indices[b, j]])`` independently per
  selected token.
- ``"softmax"``: ``softmax(scores, dim=1)[b, indices[b, j]]`` normalized
  over all ``T`` positions before gathering the selected ``k`` weights.
- ``"none"``: unit weights ``ones([B, k, 1])`` in ``x.dtype`` (hard
  selection with no gradient path into ``scores``).

The operator is stateless with zero learnable parameters. Gradients flow
through ``packed`` into the selected positions of ``x`` and through
``weights`` into ``scores`` (when ``gate != "none"``). Pair with
``token_scatter`` to merge processed active tokens back into the full
``[B, T, D]`` residual stream.

## Examples

### Example 1

Expert-choice selection of 4 of 8 tokens with causal order preservation and sigmoid router weights.

```python
scores = linear(x, 1, bias=False)
packed, idx, weights = token_select(x, scores, 4)
broadcast_mul(packed, weights)
```

Input `['B', 8, 16]` → output `['B', 4, 16]`.

```text
Network: [B, 8, 16] -> [B, 4, 16]  dtype=float32
name  operation      input shapes                                              output shapes
n0    linear         x=input:x:[B, 8, 16]                                      out=[B, 8, 1]
n1    token_select   x=input:x:[B, 8, 16], scores=node:n0/out:[B, 8, 1]        packed=[B, 4, 16], indices=[B, 4], weights=[B, 4, 1]
n2    broadcast_mul  a=node:n1/packed:[B, 4, 16], b=node:n1/weights:[B, 4, 1]  out=[B, 4, 16]
```

Parameters: 16

### Example 2

Rank-2 [B, T] scores with softmax weights ordered by descending router logit.

```python
scores = mean(x, dim=2)
packed, idx, weights = token_select(x, scores, 3, preserve_order=False, gate="softmax")
broadcast_mul(packed, weights)
```

Input `['B', 8, 16]` → output `['B', 3, 16]`.

```text
Network: [B, 8, 16] -> [B, 3, 16]  dtype=float32
name  operation      input shapes                                              output shapes
n0    mean           x=input:x:[B, 8, 16]                                      out=[B, 8]
n1    token_select   x=input:x:[B, 8, 16], scores=node:n0/out:[B, 8]           packed=[B, 3, 16], indices=[B, 3], weights=[B, 3, 1]
n2    broadcast_mul  a=node:n1/packed:[B, 3, 16], b=node:n1/weights:[B, 3, 1]  out=[B, 3, 16]
```

Parameters: 0

### Example 3

Unweighted hard capacity routing paired with token_scatter.

```python
scores = linear(x, 1, bias=False)
packed, idx, weights = token_select(x, scores, 4, gate="none")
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
