# `mesa_scan`

MesaNet (arXiv:2506.05233) causal exponentially-weighted ridge regression scan solved via Conjugate Gradient.

**Category:** sequence · **Identity:** `mesa_scan@1`

## Shape

```text
q[B, T, D_k], k[B, T, D_k], v[B, T, D_v], forget[B, T, H], beta[B, T, H] -> out[B, T, D_v]
```

Relation: `q, k[B, T, heads*head_dim], v[B, T, heads*v_head_dim], forget[B, T, heads], beta[B, T, heads] -> out[B, T, heads*v_head_dim]`

| Port | Direction | Pattern | dtype |
| --- | --- | --- | --- |
| `q` | input | `q[B, T, D_k]` | compute |
| `k` | input | `k[B, T, D_k]` | compute |
| `v` | input | `v[B, T, D_v]` | compute |
| `forget` | input | `forget[B, T, H]` | compute |
| `beta` | input | `beta[B, T, H]` | compute |
| `out` | output | `out[B, T, D_v]` | compute |

## Arguments

| Name | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `heads` (positional) | int | required | >= 1; binds `H` | Number of attention heads H. |
| `cg_steps` | int | `4` | >= 1; <= 128 | Default number of Conjugate Gradient iterations K (runtime-tunable via configure_cg_steps). |
| `init_lambda` | float | `0.0` | — | Initial value of raw per-head diagonal ridge parameter lambda_raw (regularization = softplus(lambda_raw)). |
| `eps` | float | `1e-06` | > 0 | Numerical epsilon stabilizing Conjugate Gradient divisions. |
| `head_dim` | int | `0` | >= 0 | Per-head Q/K dimension D_k override; 0 infers from q/k width // heads. |
| `v_head_dim` | int | `0` | >= 0 | Per-head value/output dimension D_v override; 0 infers from v/out width // heads. |
| `chunk_size` | int | `64` | >= 1; <= 512 | Chunk size C for parallel chunkwise CG matvec evaluation during forward(). |

## Parameter roles

| Parameter | Role |
| --- | --- |
| `lambda_raw` | `operator_state` |

## Description

Composable MesaNet scan (arXiv:2506.05233) solving causal
exponentially-weighted ridge regression at every position via ``K``
Conjugate Gradient (CG) iterations:

```text
H_t = gamma_t * H_{t-1} + beta_t * k_t k_t^T          in R^{D_k x D_k}
G_t = gamma_t * G_{t-1} + beta_t * v_t k_t^T          in R^{D_v x D_k}
x_t = CG_K(H_t + diag(softplus(lambda_raw)), q_t)
o_t = G_t x_t                                          in R^{D_v}
```

- **Chunked parallel training forward**: avoids materializing ``O(T D_k^2)``
  per-token Hessian states by keeping only chunk-boundary states
  ``H_prev[B, H, N_c, D_k, D_k]`` and evaluating ``(H_t + Lambda) p_t`` via
  gated causal linear attention inside each of the ``K`` CG iterations.
  Intra-chunk decay factors are computed branchlessly in ``O(log C)``
  parallel multiplications (exact even at ``forget = 0``). Gates ``forget``
  and ``beta`` are clamped to ``[0, 1]`` and ``[0, +inf)`` respectively
  (exact identity on ``sigmoid`` / ``softplus`` gates) so ``H_t + Lambda``
  is always strictly symmetric positive definite.
- **Runtime-tunable test-time compute**: call ``configure_cg_steps(K)`` (or
  pass ``cg_steps=K`` to ``forward``) to scale CG iterations smoothly at
  inference time; as ``K -> D_k``, ``x_t`` converges to the exact ridge
  solution ``torch.linalg.solve(H_t + diag(softplus(lambda_raw)), q_t)``.
- **Constant-memory ``InferenceCache`` streaming**: stores exact ``O(1)``
  recurrent state ``H[B, H, D_k, D_k]`` and ``G[B, H, D_v, D_k]`` in
  float32/float64, matching full-sequence evaluation across arbitrary chunk
  splits.

## Examples

### Example 1

2-head causal MesaNet ridge-regression scan across multiple chunks.

```python
q = l2_norm(linear(x, 8, bias=False))
k = l2_norm(linear(x, 8, bias=False))
v = linear(x, 8, bias=False)
forget = sigmoid(linear(x, 2))
beta = sigmoid(linear(x, 2))
mesa_scan(q, k, v, forget, beta, 2, cg_steps=2, chunk_size=4)
```

Input `['B', 6, 8]` → output `['B', 6, 8]`.

```text
Network: [B, 6, 8] -> [B, 6, 8]  dtype=float32
name  operation  input shapes                                                                                                                         output shapes
n0    linear     x=input:x:[B, 6, 8]                                                                                                                  out=[B, 6, 8]
n1    l2_norm    x=node:n0/out:[B, 6, 8]                                                                                                              out=[B, 6, 8]
n2    linear     x=input:x:[B, 6, 8]                                                                                                                  out=[B, 6, 8]
n3    l2_norm    x=node:n2/out:[B, 6, 8]                                                                                                              out=[B, 6, 8]
n4    linear     x=input:x:[B, 6, 8]                                                                                                                  out=[B, 6, 8]
n5    linear     x=input:x:[B, 6, 8]                                                                                                                  out=[B, 6, 2]
n6    sigmoid    x=node:n5/out:[B, 6, 2]                                                                                                              out=[B, 6, 2]
n7    linear     x=input:x:[B, 6, 8]                                                                                                                  out=[B, 6, 2]
n8    sigmoid    x=node:n7/out:[B, 6, 2]                                                                                                              out=[B, 6, 2]
n9    mesa_scan  q=node:n1/out:[B, 6, 8], k=node:n3/out:[B, 6, 8], v=node:n4/out:[B, 6, 8], forget=node:n6/out:[B, 6, 2], beta=node:n8/out:[B, 6, 2]  out=[B, 6, 8]
```

Parameters: 236

### Example 2

Decoupled D_k=4 / D_v=8 MesaNet scan with inferred forget/beta head widths.

```python
q = l2_norm(linear(x, 16, bias=False))
k = l2_norm(linear(x, 16, bias=False))
v = linear(x, 32, bias=False)
forget = sigmoid(linear(x))
beta = sigmoid(linear(x))
mesa_scan(q, k, v, forget, beta, 4, cg_steps=3, init_lambda=1.0, chunk_size=4)
```

Input `['B', 6, 32]` → output `['B', 6, 32]`.

```text
Network: [B, 6, 32] -> [B, 6, 32]  dtype=float32
name  operation  input shapes                                                                                                                            output shapes
n0    linear     x=input:x:[B, 6, 32]                                                                                                                    out=[B, 6, 16]
n1    l2_norm    x=node:n0/out:[B, 6, 16]                                                                                                                out=[B, 6, 16]
n2    linear     x=input:x:[B, 6, 32]                                                                                                                    out=[B, 6, 16]
n3    l2_norm    x=node:n2/out:[B, 6, 16]                                                                                                                out=[B, 6, 16]
n4    linear     x=input:x:[B, 6, 32]                                                                                                                    out=[B, 6, 32]
n5    linear     x=input:x:[B, 6, 32]                                                                                                                    out=[B, 6, 4]
n6    sigmoid    x=node:n5/out:[B, 6, 4]                                                                                                                 out=[B, 6, 4]
n7    linear     x=input:x:[B, 6, 32]                                                                                                                    out=[B, 6, 4]
n8    sigmoid    x=node:n7/out:[B, 6, 4]                                                                                                                 out=[B, 6, 4]
n9    mesa_scan  q=node:n1/out:[B, 6, 16], k=node:n3/out:[B, 6, 16], v=node:n4/out:[B, 6, 32], forget=node:n6/out:[B, 6, 4], beta=node:n8/out:[B, 6, 4]  out=[B, 6, 32]
```

Parameters: 2,328
