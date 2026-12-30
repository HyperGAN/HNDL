# `sinkhorn`

Project square logit matrices onto the Birkhoff polytope of doubly-stochastic matrices.

**Category:** normalization · **Identity:** `sinkhorn@1`

## Shape

```text
x[B, ..., N, N] -> out[B, ..., N, N]
```

Relation: `x and out share shape [B, ..., N, N] with rank 3, 4, or 5`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x[B, ..., N, N]` | compute |
| `out` | output | `out[B, ..., N, N]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `iters` (positional) | int | `20` | >= 1; <= 1000 | Number of alternating row and column log-normalization iterations. |
| `temperature` | float | `1.0` | > 0.0 | Positive softmax temperature dividing input logits before normalization. |
| `eps` | float | `1e-06` | > 0.0 | Minimum shifted-exponential denominator floor for numerical stability. |

## Description

Log-domain Sinkhorn-Knopp projection onto the Birkhoff polytope of
doubly-stochastic matrices (non-negative entries with every row and column
summing to 1).

Given square logit matrices ``x`` of shape ``[B, ..., N, N]`` (rank 3, 4,
or 5), initializes ``log_p = x / temperature`` in ``float32`` (or
``float64`` for ``float64`` inputs) and runs ``iters`` alternating row
(``dim=-1``) and column (``dim=-2``) shifted log-sum-exp normalizations:

```text
log_p <- log_p - logsumexp(log_p, dim=-1, keepdim=True)
log_p <- log_p - logsumexp(log_p, dim=-2, keepdim=True)
out    = exp(log_p)
```

Intermediate reductions accumulate in ``float32`` for ``float16`` and
``bfloat16`` numerical stability before casting back to the input dtype.
Max shifts are detached so forward-mode AD (``torch.autograd.forward_ad``),
double backward, and ``torch.compile(fullgraph=True)`` all remain exact
even under tied maxima.

The operator has no parameters and no buffers, behaves identically in train
and eval mode, and acts independently per leading index so rank-4/5
sequences ``[B, T, ..., N, N]`` are tokenwise streaming-safe.

## Examples

### Example 1

Projects a batch of 4x4 logit matrices onto doubly-stochastic matrices.

```python
sinkhorn()
```

Input `['B', 4, 4]` → output `['B', 4, 4]`.

```text
Network: [B, 4, 4] -> [B, 4, 4]  dtype=float32
index  name  operation  input shape  output shape
0      n0    sinkhorn   [B, 4, 4]    [B, 4, 4]
```

Parameters: 0

### Example 2

Per-token 4x4 doubly-stochastic stream-mixing matrices for mHC.

```python
linear(16)
reshape(8, 4, 4)
sinkhorn(20)
```

Input `['B', 8, 12]` → output `['B', 8, 4, 4]`.

```text
Network: [B, 8, 12] -> [B, 8, 4, 4]  dtype=float32
index  name  operation  input shape   output shape
0      n0    linear     [B, 8, 12]    [B, 8, 16]
1      n1    reshape    [B, 8, 16]    [B, 8, 4, 4]
2      n2    sinkhorn   [B, 8, 4, 4]  [B, 8, 4, 4]
```

Parameters: 208

### Example 3

Projection width 16 flows backward through reshape and sinkhorn.

```python
linear()
reshape(4, 4)
sinkhorn(10, temperature=0.5)
```

Input `['B', 12]` → output `['B', 4, 4]`.

```text
Network: [B, 12] -> [B, 4, 4]  dtype=float32
index  name  operation  input shape  output shape
0      n0    linear     [B, 12]      [B, 16]
1      n1    reshape    [B, 16]      [B, 4, 4]
2      n2    sinkhorn   [B, 4, 4]    [B, 4, 4]
```

Parameters: 208
