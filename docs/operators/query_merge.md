# `query_merge`

Content-dependent softmax attention pooling across equal-shape branch or depth tensors.

**Category:** sequence · **Identity:** `query_merge@1`

## Shape

```text
x* -> out
```

Relation: `all inputs and out share shape [B, ..., D]; weights are softmax(key_norm(x_i) @ query / temperature)`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `x` | input | `x*` | compute |
| `out` | output | `out` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `input_count` | int | required | >= 2; <= 32 | Number of branch tensors merged; set from the call. |
| `norm` | str | `"rms_norm"` | one of `rms_norm`, `none` | Key normalization applied to each input before scoring: 'rms_norm' (AttnRes) or 'none'. |
| `eps` | float | `1e-06` | > 0.0 | Epsilon added to the RMSNorm denominator when norm='rms_norm'. |
| `temperature` | float | `1.0` | > 0.0 | Positive softmax temperature dividing query-key scores before pooling. |

## Parameter roles

| Parameter | Role |
| --- | --- |
| `query` | `residual_gate` |

## Description

Content-dependent softmax attention pooling across ``input_count``
equal-shape branch tensors ``x_0, ..., x_{K-1}`` of shape ``[B, ..., D]``,
implementing the depth-wise Attention Residuals (AttnRes, Kimi Team 2026)
primitive.

```text
V = stack([x_0, ..., x_{K-1}], dim=-2)       # [B, ..., K, D]
K = RMSNorm(V, eps) if norm == "rms_norm" else V
alpha = softmax((K @ query) / temperature, dim=-1)   # [B, ..., K]
out = sum_i alpha[..., i] * x_i              # [B, ..., D]
```

The sole learned parameter is the pseudo-query vector ``query`` of shape
``[D]`` (role ``residual_gate``), initialized to zeros so that training
starts with uniform ``1/K`` weights across all branches, preventing early
depth collapse. Key normalization (``norm="rms_norm"`` by default) stops
branches with larger activation norms from dominating the softmax logits.

Normalization, scoring, softmax, and weighted summation accumulate in
``float32`` (or ``float64`` for ``float64`` inputs) before casting back to
the input dtype, supporting ``float16``/``bfloat16`` stability,
``torch.autograd.forward_ad``, and ``torch.compile(fullgraph=True)``.
There are no buffers, train and eval behave identically, and pooling acts
independently per token so sequence graphs remain streaming-safe.

## Examples

### Example 1

Pools two [B, T, D] branches with RMSNorm-keyed softmax depth attention (AttnRes).

```python
b0 = linear(16)
b1 = linear(x, 16)
query_merge(b0, b1)
```

Input `['B', 8, 12]` → output `['B', 8, 16]`.

```text
Network: [B, 8, 12] -> [B, 8, 16]  dtype=float32
name  operation    input shapes                                          output shapes
n0    linear       x=input:x:[B, 8, 12]                                  out=[B, 8, 16]
n1    linear       x=input:x:[B, 8, 12]                                  out=[B, 8, 16]
n2    query_merge  x0=node:n0/out:[B, 8, 16], x1=node:n1/out:[B, 8, 16]  out=[B, 8, 16]
```

Parameters: 432

### Example 2

Backward inference fixes both branch widths to 16; non-zero query tests content-dependent weights.

```python
b0 = linear()
b1 = linear(x)
query_merge(b0, b1, init={'query': normal(std=0.5)})
```

Input `['B', 12]` → output `['B', 16]`.

```text
Network: [B, 12] -> [B, 16]  dtype=float32
name  operation    input shapes                                    output shapes
n0    linear       x=input:x:[B, 12]                               out=[B, 16]
n1    linear       x=input:x:[B, 12]                               out=[B, 16]
n2    query_merge  x0=node:n0/out:[B, 16], x1=node:n1/out:[B, 16]  out=[B, 16]
```

Parameters: 432

### Example 3

Pools three branches without key normalization and with sharper softmax temperature.

```python
b0 = linear(8)
b1 = linear(x, 8)
b2 = linear(x, 8)
query_merge(b0, b1, b2, norm='none', temperature=0.5)
```

Input `['B', 4, 6]` → output `['B', 4, 8]`.

```text
Network: [B, 4, 6] -> [B, 4, 8]  dtype=float32
name  operation    input shapes                                                                  output shapes
n0    linear       x=input:x:[B, 4, 6]                                                           out=[B, 4, 8]
n1    linear       x=input:x:[B, 4, 6]                                                           out=[B, 4, 8]
n2    linear       x=input:x:[B, 4, 6]                                                           out=[B, 4, 8]
n3    query_merge  x0=node:n0/out:[B, 4, 8], x1=node:n1/out:[B, 4, 8], x2=node:n2/out:[B, 4, 8]  out=[B, 4, 8]
```

Parameters: 176
