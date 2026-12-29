# `birkhoff_mix`

Map permutation logits to an exact doubly-stochastic matrix via Birkhoff-von Neumann mixing.

**Category:** arithmetic · **Identity:** `birkhoff_mix@1`

## Shape

```text
x -> out
```

Relation: `x[B, ..., n!] -> out[B, ..., n, n] for n in {2, 3, 4} (ranks 2-4 to ranks 3-5)`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x` | compute |
| `out` | output | `out` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `n` (positional) | int | `4` | >= 2; <= 4 | Matrix order n in {2, 3, 4}; input last axis must equal n! (2, 6, or 24). |
| `temperature` | float | `1.0` | > 0.0 | Positive softmax temperature dividing input logits before convex combination. |

## Description

Exact Birkhoff-von Neumann parameterization of the Birkhoff polytope
(as used in mHC-lite, Yang & Gao 2026).

By the Birkhoff-von Neumann theorem, every ``n x n`` doubly-stochastic
matrix is a convex combination of the ``n!`` permutation matrices
``{P_0, ..., P_{n!-1}}``. Given mixing logits ``x`` of shape
``[B, ..., n!]`` (rank 2, 3, or 4) for ``n in {2, 3, 4}`` (``n!`` in
``{2, 6, 24}``), computes:

```text
w   = softmax(x / temperature, dim=-1)
out = sum_k w[..., k] * P_k              # shape [B, ..., n, n]
```

Permutations follow lexicographic order (``itertools.permutations(range(n))``),
so index ``0`` is always the identity matrix ``I_n``. The permutation basis
is stored as a deterministic non-persistent buffer ``perm_basis`` of shape
``[n!, n * n]`` so the layer remains stateless in ``state_dict()`` while
following device moves automatically. Softmax and contraction accumulate in
``float32`` (or ``float64`` for ``float64`` inputs) before casting back to
the input dtype, yielding exact row and column sums of 1 with zero iterative
approximation error.

The operator has no learned parameters, behaves identically in train and
eval mode, supports ``torch.autograd.forward_ad`` and
``torch.compile(fullgraph=True)``, and acts independently per leading index
so rank-3/4 sequence inputs ``[B, T, ..., n!]`` are tokenwise streaming-safe.

## Examples

### Example 1

Infers 4! = 24 logits backward and produces exact 4x4 doubly-stochastic matrices per token.

```python
linear()
birkhoff_mix(4)
```

Input `['B', 8, 16]` → output `['B', 8, 4, 4]`.

```text
Network: [B, 8, 16] -> [B, 8, 4, 4]  dtype=float32
index  name  operation     input shape  output shape
0      n0    linear        [B, 8, 16]   [B, 8, 24]
1      n1    birkhoff_mix  [B, 8, 24]   [B, 8, 4, 4]
```

Parameters: 408

### Example 2

Maps 3! = 6 logits to an exact 3x3 doubly-stochastic matrix.

```python
birkhoff_mix(3)
```

Input `['B', 6]` → output `['B', 3, 3]`.

```text
Network: [B, 6] -> [B, 3, 3]  dtype=float32
index  name  operation     input shape  output shape
0      n0    birkhoff_mix  [B, 6]       [B, 3, 3]
```

Parameters: 0

### Example 3

Rank-4 logits produce rank-5 exact 2x2 doubly-stochastic matrices.

```python
birkhoff_mix(2, temperature=0.5)
```

Input `['B', 2, 4, 2]` → output `['B', 2, 4, 2, 2]`.

```text
Network: [B, 2, 4, 2] -> [B, 2, 4, 2, 2]  dtype=float32
index  name  operation     input shape   output shape
0      n0    birkhoff_mix  [B, 2, 4, 2]  [B, 2, 4, 2, 2]
```

Parameters: 0
