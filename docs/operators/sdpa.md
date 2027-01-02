# `sdpa`

Standalone scaled dot-product attention on pre-projected Q, K, V sequences with optional bias, causal log-decay, and PaTH Householder transitions.

**Category:** sequence · **Identity:** `sdpa@1`

## Shape

```text
q[B, T, D_q], k[B, T_kv, D_k], v[B, T_kv, D_v], attn_bias?, log_decay?, path_w?, path_beta? -> out[B, T, D_o]
```

Relation: `q[B, T, heads*head_dim], k[B, T_kv, kv_heads*head_dim], v[B, T_kv, kv_heads*v_head_dim], optional attn_bias[B, (1|heads), T, T_kv] or [B, T, T_kv], optional log_decay[B, T, heads], optional path_w[B, T, kv_heads*head_dim], optional path_beta[B, T, kv_heads] -> out[B, T, heads*v_head_dim]`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `q` | input | `q[B, T, D_q]` | compute |
| `k` | input | `k[B, T_kv, D_k]` | compute |
| `v` | input | `v[B, T_kv, D_v]` | compute |
| `attn_bias` | input (optional) | `attn_bias?` | compute |
| `log_decay` | input (optional) | `log_decay?` | compute |
| `path_w` | input (optional) | `path_w?` | compute |
| `path_beta` | input (optional) | `path_beta?` | compute |
| `out` | output | `out[B, T, D_o]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `heads` (positional) | int | required | >= 1 | Number of query attention heads. |
| `kv_heads` | int | `0` | >= 0 | Number of key/value heads for GQA/MQA; 0 means kv_heads == heads. Must divide heads. |
| `head_dim` | int | `0` | >= 0 | Per-head Q/K dimension override; 0 infers from q/k widths. |
| `v_head_dim` | int | `0` | >= 0 | Per-head value/output dimension override; 0 infers from v/out widths and may differ from head_dim. |
| `causal` | bool | `False` | — | Mask out future positions so each token attends only to positions <= its own; requires T_kv == T. |
| `window_size` | int | `0` | >= 0 | 1D sliding-window size; 0 means full context. Requires T_kv == T. |
| `qk_scale` | float | `0.0` | >= 0.0 | Explicit dot-product scale overriding 1 / sqrt(head_dim); 0.0 uses 1 / sqrt(head_dim). |
| `logit_softcap` | float | `0.0` | >= 0.0 | Logit soft-capping value C applied before bias/masking; 0.0 disables soft-capping. |
| `dropout` | float | `0.0` | >= 0.0; < 1.0 | Dropout probability on attention weights, applied in training mode only. |
| `attention_sinks` | bool | `False` | — | Learn a per-head sink logit sinks[heads] concatenated onto the softmax denominator with zero value (OpenAI gpt-oss). |
| `chunk_size` | int | `0` | >= 0 | Non-overlapping local attention chunk length (Llama 4 iRoPE); 0 disables chunking. Cannot combine with window_size. |

## Parameter roles

| Parameter | Role |
| --- | --- |
| `sinks` | `operator_state` |

## Description

Standalone Scaled Dot-Product Attention on pre-projected sequences
``q[B, T, heads*head_dim]``, ``k[B, T_kv, kv_heads*head_dim]``, and
``v[B, T_kv, kv_heads*v_head_dim]``.

```text
Q -> [B, heads, T, head_dim]
K -> [B, kv_heads, T_kv, head_dim]
V -> [B, kv_heads, T_kv, v_head_dim]
H_tau = I - beta_tau w_tau w_tau^T                       # when path_w, path_beta supplied
P_{i<-j} = H_i H_{i-1} ... H_{j+1}  (P_{i<-i} = I)       # causal Householder path product
S_{i,j} = scale * (q_i^T P_{i<-j} k_j)                   # or scale * (Q @ K^T) without PaTH
S = C * tanh(S / C)                                      # when logit_softcap > 0
S = S + attn_bias + D(log_decay) + mask
out = (softmax(S, dim=-1) @ V) -> [B, T, heads*v_head_dim]
```

Decoupling SDPA from its surrounding projections unlocks composable
attention architectures without specialized monoliths:

- **PaTH Attention & PaTH-FoX (arXiv:2505.16381)**: connect per-KV-head
  Householder vectors ``path_w[B, T, kv_heads*head_dim]`` and reflection
  strengths ``path_beta[B, T, kv_heads]`` (both supplied together, with
  ``causal=True`` and ``T_kv == T``) to transform each causal inner product
  by the non-commutative path product ``P_{i<-j} = H_i ... H_{j+1}`` where
  ``H_tau = I - beta_tau w_tau w_tau^T``. Evaluated via a differentiable
  chunkwise WY/UT triangular-solve representation in ``float32`` (or
  ``float64`` for ``float64`` inputs), composing seamlessly with
  ``log_decay`` (PaTH-FoX), ``attention_sinks``, ``window_size``,
  ``chunk_size``, ``logit_softcap``, GQA, and decoupled ``v_head_dim``.
- **Gated Attention (arXiv:2505.06708)**: apply a learned sigmoid gate
  between ``sdpa`` and the output projection.
- **Forgetting Transformer / FoX (arXiv:2503.02130)**: connect per-head
  ``log_decay[B, T, heads]`` (with ``causal=True``) to inject the
  factorized causal log-forget bias ``D[i, j] = c[i] - c[j]`` where
  ``c[t] = sum_{tau <= t} log_decay[tau]``, accumulated in float32 (or
  float64 for float64 inputs) to avoid reduced-precision drift.
- **Differential Transformer (arXiv:2410.05258)**: run two ``sdpa`` heads
  with half-width ``Q_1, K_1`` and ``Q_2, K_2`` sharing full-width ``V``
  (``v_head_dim = 2 * head_dim``) and subtract with a learned scale.
- **Value Residual / ResFormer (arXiv:2410.17897)**: blend current-layer
  and layer-0 values before ``sdpa``.
- **nGPT cosine attention (arXiv:2410.01131)**: L2-normalize and scale
  queries/keys and set ``qk_scale=1.0``.

**Optional ports.** ``attn_bias`` adds an explicit additive logit bias of
shape ``[B, T, T_kv]``, ``[B, 1, T, T_kv]``, or ``[B, heads, T, T_kv]``.
``log_decay`` requires ``causal=True`` and ``T_kv == T`` and accepts shape
``[B, T, heads]``. ``path_w[B, T, kv_heads*head_dim]`` and
``path_beta[B, T, kv_heads]`` must be supplied together and require
``causal=True`` and ``T_kv == T``.

**Attention sinks & chunked local attention.** Setting
``attention_sinks=True`` (OpenAI ``gpt-oss``, arXiv:2508.10925) registers a
learnable per-head sink logit parameter ``sinks[heads]`` (parameter role
``operator_state``) appended to the softmax denominator with a zero value
vector so heads can shed excess probability mass without perturbing values.
Setting ``chunk_size > 0`` (Llama 4 iRoPE, mutually exclusive with
``window_size > 0``) partitions queries and keys into non-overlapping chunks
of length ``chunk_size`` (causal within each chunk when ``causal=True``).

**Incremental decoding.** With ``causal=True`` and without ``attn_bias``,
``SDPA`` supports ``InferenceCache``, caching head-major ``(K, V)``
(window-bounded when ``window_size > 0``, chunk-reset to ``O(chunk_size)``
when ``chunk_size > 0``) plus the running scalar ``c_t[B, heads, 1]`` and
per-key cumulative log-decay values when ``log_decay`` is connected. When
``path_w`` and ``path_beta`` are connected, each decode step applies the
rank-1 Householder reflection ``k_s <- H_t k_s`` to all cached past keys
before appending raw ``k_t`` (and chunked multi-token prefill uses the
exact chunkwise WY update), requiring zero additional cache state tensors.

## Examples

### Example 1

Composable causal GQA with pre-projected Q, K, V tensors.

```python
q = linear(x, 32, bias=False)
k = linear(x, 16, bias=False)
v = linear(x, 16, bias=False)
sdpa(q, k, v, 4, kv_heads=2, causal=True)
```

Input `['B', 8, 32]` → output `['B', 8, 32]`.

```text
Network: [B, 8, 32] -> [B, 8, 32]  dtype=float32
name  operation  input shapes                                                                  output shapes
n0    linear     x=input:x:[B, 8, 32]                                                          out=[B, 8, 32]
n1    linear     x=input:x:[B, 8, 32]                                                          out=[B, 8, 16]
n2    linear     x=input:x:[B, 8, 32]                                                          out=[B, 8, 16]
n3    sdpa       q=node:n0/out:[B, 8, 32], k=node:n1/out:[B, 8, 16], v=node:n2/out:[B, 8, 16]  out=[B, 8, 32]
```

Parameters: 2,048

### Example 2

Forgetting Transformer (FoX) causal attention with factorized per-head log-decay bias.

```python
q = linear(x, 32, bias=False)
k = linear(x, 32, bias=False)
v = linear(x, 32, bias=False)
f = linear(x, 4)
log_f = scale(softplus(scale(f, -1.0)), -1.0)
sdpa(q, k, v, 4, log_decay=log_f, causal=True)
```

Input `['B', 8, 32]` → output `['B', 8, 32]`.

```text
Network: [B, 8, 32] -> [B, 8, 32]  dtype=float32
name  operation  input shapes                                                                                                   output shapes
n0    linear     x=input:x:[B, 8, 32]                                                                                           out=[B, 8, 32]
n1    linear     x=input:x:[B, 8, 32]                                                                                           out=[B, 8, 32]
n2    linear     x=input:x:[B, 8, 32]                                                                                           out=[B, 8, 32]
n3    linear     x=input:x:[B, 8, 32]                                                                                           out=[B, 8, 4]
n4    scale      x=node:n3/out:[B, 8, 4]                                                                                        out=[B, 8, 4]
n5    softplus   x=node:n4/out:[B, 8, 4]                                                                                        out=[B, 8, 4]
n6    scale      x=node:n5/out:[B, 8, 4]                                                                                        out=[B, 8, 4]
n7    sdpa       q=node:n0/out:[B, 8, 32], k=node:n1/out:[B, 8, 32], v=node:n2/out:[B, 8, 32], log_decay=node:n6/out:[B, 8, 4]  out=[B, 8, 32]
```

Parameters: 3,204

### Example 3

Decoupled Q/K head_dim=8 and value v_head_dim=16 (Differential Attention / MLA pattern).

```python
q = linear(x, 16, bias=False)
k = linear(x, 16, bias=False)
v = linear(x, 32, bias=False)
sdpa(q, k, v, 2, causal=True)
```

Input `['B', 8, 32]` → output `['B', 8, 32]`.

```text
Network: [B, 8, 32] -> [B, 8, 32]  dtype=float32
name  operation  input shapes                                                                  output shapes
n0    linear     x=input:x:[B, 8, 32]                                                          out=[B, 8, 16]
n1    linear     x=input:x:[B, 8, 32]                                                          out=[B, 8, 16]
n2    linear     x=input:x:[B, 8, 32]                                                          out=[B, 8, 32]
n3    sdpa       q=node:n0/out:[B, 8, 16], k=node:n1/out:[B, 8, 16], v=node:n2/out:[B, 8, 32]  out=[B, 8, 32]
```

Parameters: 2,048

### Example 4

OpenAI gpt-oss learnable softmax attention sinks on causal GQA.

```python
q = linear(x, 32, bias=False)
k = linear(x, 16, bias=False)
v = linear(x, 16, bias=False)
sdpa(q, k, v, 4, kv_heads=2, causal=True, attention_sinks=True)
```

Input `['B', 8, 32]` → output `['B', 8, 32]`.

```text
Network: [B, 8, 32] -> [B, 8, 32]  dtype=float32
name  operation  input shapes                                                                  output shapes
n0    linear     x=input:x:[B, 8, 32]                                                          out=[B, 8, 32]
n1    linear     x=input:x:[B, 8, 32]                                                          out=[B, 8, 16]
n2    linear     x=input:x:[B, 8, 32]                                                          out=[B, 8, 16]
n3    sdpa       q=node:n0/out:[B, 8, 32], k=node:n1/out:[B, 8, 16], v=node:n2/out:[B, 8, 16]  out=[B, 8, 32]
```

Parameters: 2,052

### Example 5

Llama 4 non-overlapping chunked local causal attention (chunk_size=4).

```python
q = linear(x, 32, bias=False)
k = linear(x, 16, bias=False)
v = linear(x, 16, bias=False)
sdpa(q, k, v, 4, kv_heads=2, causal=True, chunk_size=4)
```

Input `['B', 8, 32]` → output `['B', 8, 32]`.

```text
Network: [B, 8, 32] -> [B, 8, 32]  dtype=float32
name  operation  input shapes                                                                  output shapes
n0    linear     x=input:x:[B, 8, 32]                                                          out=[B, 8, 32]
n1    linear     x=input:x:[B, 8, 32]                                                          out=[B, 8, 16]
n2    linear     x=input:x:[B, 8, 32]                                                          out=[B, 8, 16]
n3    sdpa       q=node:n0/out:[B, 8, 32], k=node:n1/out:[B, 8, 16], v=node:n2/out:[B, 8, 16]  out=[B, 8, 32]
```

Parameters: 2,048

### Example 6

PaTH-FoX causal GQA combining data-dependent Householder path transitions with FoX log-decay.

```python
q = linear(x, 16, bias=False)
k = linear(x, 8, bias=False)
v = linear(x, 8, bias=False)
w = l2_norm(linear(x, 8, bias=False))
beta = scale(sigmoid(linear(x, 2)), 2.0)
f = linear(x, 4)
log_f = scale(softplus(scale(f, -1.0)), -1.0)
sdpa(q, k, v, 4, kv_heads=2, log_decay=log_f, path_w=w, path_beta=beta, causal=True)
```

Input `['B', 4, 16]` → output `['B', 4, 16]`.

```text
Network: [B, 4, 16] -> [B, 4, 16]  dtype=float32
name  operation  input shapes                                                                                                                                                                 output shapes
n0    linear     x=input:x:[B, 4, 16]                                                                                                                                                         out=[B, 4, 16]
n1    linear     x=input:x:[B, 4, 16]                                                                                                                                                         out=[B, 4, 8]
n2    linear     x=input:x:[B, 4, 16]                                                                                                                                                         out=[B, 4, 8]
n3    linear     x=input:x:[B, 4, 16]                                                                                                                                                         out=[B, 4, 8]
n4    l2_norm    x=node:n3/out:[B, 4, 8]                                                                                                                                                      out=[B, 4, 8]
n5    linear     x=input:x:[B, 4, 16]                                                                                                                                                         out=[B, 4, 2]
n6    sigmoid    x=node:n5/out:[B, 4, 2]                                                                                                                                                      out=[B, 4, 2]
n7    scale      x=node:n6/out:[B, 4, 2]                                                                                                                                                      out=[B, 4, 2]
n8    linear     x=input:x:[B, 4, 16]                                                                                                                                                         out=[B, 4, 4]
n9    scale      x=node:n8/out:[B, 4, 4]                                                                                                                                                      out=[B, 4, 4]
n10   softplus   x=node:n9/out:[B, 4, 4]                                                                                                                                                      out=[B, 4, 4]
n11   scale      x=node:n10/out:[B, 4, 4]                                                                                                                                                     out=[B, 4, 4]
n12   sdpa       q=node:n0/out:[B, 4, 16], k=node:n1/out:[B, 4, 8], v=node:n2/out:[B, 4, 8], log_decay=node:n11/out:[B, 4, 4], path_w=node:n4/out:[B, 4, 8], path_beta=node:n7/out:[B, 4, 2]  out=[B, 4, 16]
```

Parameters: 742

### Example 7

Cross-attention with different query (T=4) and key/value (T_kv=6) lengths.

```python
q, kv = split(4)
sdpa(q, kv, kv, 2)
```

Input `['B', 10, 16]` → output `['B', 4, 16]`.

```text
Network: [B, 10, 16] -> [B, 4, 16]  dtype=float32
name  operation  input shapes                                                                      output shapes
n0    split      x=input:x:[B, 10, 16]                                                             first=[B, 4, 16], rest=[B, 6, 16]
n1    sdpa       q=node:n0/first:[B, 4, 16], k=node:n0/rest:[B, 6, 16], v=node:n0/rest:[B, 6, 16]  out=[B, 4, 16]
```

Parameters: 0
