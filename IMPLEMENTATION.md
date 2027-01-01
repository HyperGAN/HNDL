# Implementation notes: 0.20.0

This release implements the contract in [SPEC.md](SPEC.md). [README.md](README.md)
introduces the APIs with examples; the [operator catalog](docs/operators/index.md)
and the [authored networks](docs/networks.md) are generated from the code.

## Available

- Prepared generated execution sharing model parameters, bounded CUDA graph
  replay with explicit output ownership, optional packed projections and fused
  attention, incremental causal decoding, and cached native deployment. See
  [prepared execution](docs/prepared-execution.md),
  [incremental decoding](docs/incremental-decoding.md),
  [optimized operators](docs/optimized-operators.md),
  [native deployment](docs/deployment.md), and
  [performance measurements](docs/performance.md).
- Declarative source and bounded UTF-8 file loading: `resolve`, `resolve_file`,
  `network`, and `network_file`.
- Trusted Python authoring: `ops`, `resolve_callable`, and
  `network_from_callable`, with one capture per construction.
- Implicit current tensor, explicit tensor arguments, assignments, comments,
  names, split/remainder, branches, explicit joins, structured recurrent
  `loop(...)` subgraphs (`loop@1`), structured higher-order block-level
  Mixture of Experts `moe(expert_macro, ...)` / `ops.moe_block(...)`
  (`moe_block@1`, composing freely with `loop()` and supporting sample/token
  routing, sparse expert skipping, and smooth `fwAD`-compatible dense routing
  when `top_k == experts`), structured higher-order deterministic dispatch
  `route((branch_0, ...), x, route_ids, ...)` / `ops.route(...)`
  (`route_block@1`, supporting heterogeneous single- or multi-output branch
  subgraphs, token/sample granularity, sparse skipping on absent modalities,
  static dense-masked export/compile lowering, `InferenceCache` tokenwise
  streaming, bidirectional shape inference, and composition with `loop()`),
  structured higher-order fast-weight test-time training memory
  `ttt_memory(mem_macro, q, k, v, ...)` / `ops.ttt_memory(...)` (`ttt_block@1`,
  turning any pure-functional rank-2 HNDL subgraph into per-example fast weights
  updated chunkwise via outer-differentiable `torch.func.vmap(grad(...))` with
  L2/Huber associative losses, optional gradient clipping, surprise momentum and
  forgetting gates, exact chunk-aligned and token-by-token `InferenceCache`
  streaming, static fast-weight state profiling, IR alignment, and standalone
  PyTorch codegen), structured higher-order invertible autoregressive
  normalizing flows `affine_flow(cond_macro, x, ...)` / `ops.affine_flow(...)`
  (`flow_block@1` / `FlowBlockModule` / `invert_flow`, supporting arbitrary
  causal conditioner subgraphs with single `[B, T, 2*D]` or 2-output
  `(mu, log_scale)` outputs, alternating `reverse` scan directions, smooth
  `scale_clamp`, fp32/fp64 Jacobian accumulation, fast `InferenceCache`
  KV-cached and exact prefix-fallback `.inverse()` sampling, `const`
  conditioning, `prepare_for_export`, and standalone PyTorch codegen with
  both `forward` and `.inverse()`), structured higher-order explicit
  input-gradient / energy-based blocks `input_grad(fn_macro, x, ...)` /
  `ops.input_grad(...)` (`grad_block@1` / `GradBlockModule`, returning
  `(out, grad_x)` for arbitrary rank-2–5 subgraphs with `const` conditioning,
  `create_graph="auto"|"always"|"never"`, `SDPBackend.MATH` double-backward
  and activation-checkpoint recomputation safety, `loop()` composition,
  Torch-free 3× FLOP and conditional-tie profiling, `prepare_for_export`, and
  standalone zero-HNDL `_GradBlock` codegen), and structured higher-order
  forward-mode Jacobian-vector product blocks `jvp(fn_macro, primals, tangents, ...)` /
  `ops.jvp(...)` (`jvp_block@1` / `JVPBlockModule`, returning `(out, dout)` for
  1–8 paired `(primals, tangents)` plus `const` conditioning across ranks 2–5,
  `stop_tangent_grad=True` single-pass `forward_ad.dual_level()` and
  `stop_tangent_grad=False` differentiable `torch.func.jvp`, CUDA fp16/bf16
  dual-tangent alignment, `checkpoint=True` parity, Torch-free 3× FLOP and
  conditional-tie profiling, `prepare_for_export`, and standalone zero-HNDL
  `_JVPBlock` codegen).
- Bidirectional inference for widths, reshape products, convolution and pooling
  arithmetic, split/concat extents, sequence lengths, and the exact `up2` and
  `down2` policies. Contradictions fail; the resolver does not choose arbitrary
  missing sizes.
- One `@operator` declaration per operation, on the `nn.Module` that
  implements it: alias and version, a shape relation written as
  `x[B, C, H, W], params[B, 2*C] -> out[B, C, H, W]` (shared symbols, integer
  scales, literals, `...` for shared middle axes, `x*` variadic inputs, `out*`
  variadic outputs counted from a declared sequence argument, port dtypes) or a relation function over a bounded node view, scalar arguments
  with help text, runnable examples, and hooks for positional rest arguments,
  policies, validation, and finalization. Built-ins are discovered from
  `hndl.operators`; custom operators use the same decorator on a `Registry`.
  See [docs/ADDING_OPERATORS.md](docs/ADDING_OPERATORS.md).
- One hundred thirty-three (133) operators across activation, arithmetic, convolution, core, memory,
  normalization, pretrained, regularization, sequence, shape, spatial, and vision
  categories, each with tests against PyTorch references.
- `pretrained(source)`: a generic loader for transformers and timm checkpoints
  from local paths or `hf://` repositories. See [docs/pretrained.md](docs/pretrained.md).
- PyTorch modules, shape tables, name lookup, sequence indexing and shared
  slices, ordinary autograd, state dictionaries, and CPU/CUDA construction in
  float32, float16, or bfloat16.
- Persisted constant and random initializer schemes (xavier_uniform, xavier_normal,
  kaiming_uniform, kaiming_normal, truncated_normal, normal, uniform, orthogonal, icnr under
  torch_default@2) and trainability overrides, shared by both frontends and applied when building or rebuilding a plan.
- Immutable resolved graph data, canonical JSON plan persistence, digests,
  exact operator-version checks, and `build(plan)` without recapturing an
  author function. JSON is a persistence format, not an authoring language.
- Generated documentation (`python -m hndl.docs`, checked in CI), MIT license,
  wheel/source builds, CI, and a release publishing workflow.

## Runtime and operation arguments

The tested platform is Linux, on Python 3.11–3.14. Config parsing uses a
Python 3.11 grammar with an explicit AST allowlist, in process; it compiles and
executes nothing and does not depend on the platform. Native authoring executes
trusted Python; it is not sandboxed.

The backend requires PyTorch 2.6 or newer in the 2.x series. Tensors have
rank two `[B, F]`, rank three `[B, T, D]` (a sequence of `T` positions with
`D` features; `linear`, normalizations, and activations act on the last axis),
or rank four `[B, C, H, W]`. One-dimensional convolution and pooling use rank
three as `[B, C, L]`; `transpose(1, 2)` moves between the conventions. Only
the batch axis may be symbolic (`"B"`). Other dimensions and runtime batch
sizes must be positive integers. `concat(..., axis=0)` stacks examples, so an
intermediate contract may hold several batches at once, written `"2*B"`;
`chunk(..., dim=0)` divides them again. External contracts stay one plan
batch. The device is always caller-selected.

Plans carry a compute `dtype` of `float32` (default), `float16`, or
`bfloat16`; parameters are constructed in that dtype and every floating tensor
port must match it at runtime. Operators can declare integer ports, such as
`embedding`'s `ids[B, T]:int64` input; pass `input_dtype="int64"` when the
graph input is integer. Edge dtypes are checked at resolution (`E_DTYPE`), so
an integer tensor cannot reach a floating-point port. Reduced precision is
qualified on CUDA.

A built model checks its contracts once per input signature, not on every
call. The first call whose inputs have a given shape, dtype and device (in a
given training mode and autocast state) checks every node's ports and that no
module created or removed registered state; later calls with the same
signature compare only the inputs and run the layers back to back. Moving or
casting the model, or registering a parameter, buffer or submodule on any of
its modules, makes the next call check everything again. Failures are
`E_RUNTIME` errors that name the node, its operation and its source line and
print the contract beside the tensor that arrived, for example
`linear 'head' input 'x' (from node:hidden/out): expected shape [B=32, 64], got [32, 63]`;
an exception raised inside a layer propagates unchanged (a `RuntimeError`
stays a `RuntimeError`) with a note, printed under its message in the
traceback, that names the node, its operation and source line, the tensors it
received, and any registered-state change that explains it. Edits PyTorch
runs no registration hook for --- `del` of a registered name, assigning `None`
over a registered parameter, writing `_parameters`/`_buffers`/`_modules`
directly --- are caught on the next call as well when they remove an entry,
set one to `None`, add one, or replace a submodule: each call compares, in C,
which names those mappings hold and which of them are `None`, and which
submodules, with a record taken when the state last matched the build. That is
an `E_RUNTIME` naming the node. A tensor swapped in under a registered name is
not a change and stays on the unchecked path, like an in-place update, so
`torch.func.functional_call`, which swaps tensors in that way on every call,
runs no extra checks; the record holds no tensors, so nothing a functional
call passed in outlives it. Not caught: a whole mapping replaced
(`module._parameters = {...}`), a mapping reordered, one name removed and
another added in the same `_parameters` or `_buffers` between two calls, and
a submodule swapped for one whose `__eq__` says it equals the old one.

Built-in unary operations take an optional leading tensor or `x=`. Custom
unary operations use their declared input-port keyword. Every operator's
arguments, defaults, bounds, shape relation, and examples are listed in
[docs/operators](docs/operators/index.md). Convolution spatial arguments
accept an integer or a pair of integers. `split` axes are positive, non-batch
indices; `concat` and `chunk` also accept axis 0, which joins or divides the
batch. Negative axes are rejected. `name=` sets a stable node ID
independently of Python variable names. Operator aliases are reserved names
in configurations.

`dropout` is stochastic in training mode using PyTorch's global RNG, the one
documented deviation from the rule that forward passes draw no hidden
randomness. `pretrained` reads its checkpoint's `config.json` (downloading it
for `hf://` sources) and traces the architecture on the meta device during
resolution, the one documented exception to allocation-free resolution.

## Loading and allocation limits

Both string and file loading use the same in-process parser
(`hndl/_parser.py`). It bounds source at 64 KiB of UTF-8; operator argument
schemas bound literal values. On CPython 3.11–3.13, `ast.parse` of a few
thousand chained operators (`-----1`, `relu()()()`, `lambda: lambda: ...`)
exhausts a small thread stack and the process dies with SIGSEGV rather than
raising, so before parsing the loader screens the token stream: more than 50
levels of bracket nesting or more than 8 levels of loop indentation fails with
`E_RESOURCE`, and more than 32 Python operators or keywords (valid configs use
none besides a loop's `for` and `in`) with `E_SYNTAX`. With the
screen, every adversarial source tried at the size cap parses or fails with
an `HNDLError` in a 256 KiB thread on 3.11–3.14, and the test suite keeps a
set of them. Parsing never invokes `compile`, `eval`, `exec`, or a
configuration-provided import or callback. Each statement kind is one handler
in the parser's `Validator.STATEMENTS` and one in the interpreter's
`_Interpreter.STATEMENTS` (`hndl/config.py`). A `for _ in range(N):` loop
stays one record, with its body and its multiplied-out node count; the
interpreter checks that count against `max_nodes`, then runs the body `N`
times, adding the iteration to each node's source metadata and to explicit
names.

The resolver and builder additionally bound graph size, dimensions, element
counts, and registered parameter/buffer storage. Defaults are 4,096 nodes,
16,384 input edges, 1,048,576 per dimension, 268,435,456 elements per
example, 64 GiB of registered state, and 256 solver iterations. Each stops a
real failure (a runaway graph, a typo that asks for a huge tensor or model, a
relation that never settles) rather than budgeting ordinary networks. Pass a
`limits` dictionary to resolution or construction to override these limits
explicitly; keys are `max_nodes`, `max_edges`, `max_dimension`,
`max_elements`, `max_state_bytes`, and `max_iterations`. Storage is measured
by constructing every module on PyTorch's allocation-free `meta` device before
real construction. The builder counts tied storage once in both the limit
and `build_receipt["state_bytes"]`. These
bounds do not estimate peak training memory or bound arbitrary native Python
authoring code.

## Custom operation scope

`@operator` declarations are data: registration parses the shape string and
argument schema without constructing modules. Shared dimension names impose
equality within one node, `2*C` imposes an exact integer multiple in either
direction, literals fix an axis, and `...` shares a run of middle axes across
the ports that use it. Rules the string cannot express use a `relation`
function over a bounded node view; relations are trusted code. See
[docs/ADDING_OPERATORS.md](docs/ADDING_OPERATORS.md) and the
[technical contract](SPEC.md#8-custom-operators-and-minimal-graphs).

Each declaration permits at most 32 input ports, 32 output ports, 64 scalar
arguments, and 64 distinct dimension symbols. Port, argument, and dimension
names are limited to 64 characters. Dimension literals and scales are capped
at `2**31 - 1`; the usually lower runtime `max_dimension` still applies to
resolved extents. Integer scalar arguments are bounded by `abs(value) <=
2**63 - 1`, and string arguments by 16,384 UTF-8 bytes. Float values must be
finite. Schemas may apply tighter numeric bounds. Omitted scalar arguments
need an explicit default unless marked `inferable`, in which case a shape
symbol or relation must determine them.

## Saving a resolved plan

Use the plan alongside the model's ordinary PyTorch state dictionary:

```python
from pathlib import Path
from hndl import ResolvedPlan
from hndl.torch import build

Path("architecture.json").write_text(model.plan.to_json(), encoding="utf-8")
plan = ResolvedPlan.from_json(
    Path("architecture.json").read_text(encoding="utf-8")
)
restored = build(plan, device="cpu")
restored.load_state_dict(model.state_dict())
# build() returns the lower-level named-input/dictionary-output module:
result = restored(x=batch)["output"]
```

Custom plans require the matching explicit registry at restore/build time.
Saved data cannot import its own implementations. Restoration verifies the
saved concrete equations, dimensions, and operator versions without executing
source or an author function. The ordinary PyTorch state dictionary does not
contain the architecture; keep both together. Plans that use `pretrained`
record the resolved checkpoint revision and fail to restore if the source has
changed.

Schema 1 uses sorted JSON object keys, compact separators, UTF-8 without ASCII
escaping, arrays for tuples, finite numbers, and SHA-256 digests. Node order,
identities, arguments, shapes, dtypes, initialization, trainability, and
resolved parameter ties participate in the semantic digest. The artifact
digest also covers source locations, frontend metadata and argument provenance. The
digests detect corruption and hand edits. Restoring re-resolves the saved
arguments and fails with a per-node list of mismatches; a plan missing only an
operator default or a dimension-bound argument loads completed, with a warning
(SPEC §12). Restoring arbitrary third-party artifacts is not the same boundary
as loading declarative source.

## Profiling a resolved plan

`plan.profile(batch_size=2).summary()` reports logical activation bytes using
each port's resolved dtype. The peak counts live graph inputs and outputs.
Kernel workspace, allocator overhead, aliasing, and tensors saved by autograd
are outside this estimate. Each node reports its own logical parameter count.
The graph total counts shared parameters once, including transitive ties.
When routed experts share weights across nodes, the active count is an upper
bound on the number of distinct parameters used by a token.

The KV and recurrent state estimate defaults to each node's sequence length
and expanded latent-attention keys and values. For a session with capacity
4096 and an absorbed MLA node named `attn`, use
`plan.profile(batch_size=2, cache_capacity=4096, absorbed_mla={"attn"})`.
Pass `absorbed_mla=True` when every MLA layer has absorbed its weights.
The summary records these assumptions. Causal local attention retains up
to the window length. Recurrent operators include their convolution history
and accumulation dtype. Rotary tables belong to the model. For attention
operators without an incremental implementation, the estimate describes
the size of the corresponding projected keys and values.

## Construction settings

Set `tie={"weight": "encoder.weight"}` to share a parameter with an earlier
node named `encoder`. Nested parameter paths are supported. Both tensors
must have the same shape and dtype.

`init={"weight": 0, "bias": 0}` selects constant parameter overrides after
normal module construction, and `init={"weight": xavier_uniform(gain=1.0)}`
selects a random initializer scheme for that parameter instead.
`trainable=False` freezes all parameters in the
operation, while `trainable={"weight": False}` changes only named parameters.
Omitting either option preserves the constructor's values or `requires_grad`
flags. Empty mappings have the same meaning as omission. Explicit `None` is
not supported. Both options are reserved frontend metadata, alongside `name`
and `policy`, and are never passed as operator constructor arguments.

Targets are exact, relative parameter paths (including nested paths such as
`projection.weight`), with at most 256 entries per mapping and 256 characters
per path. Buffers and nonexistent targets are rejected at build time.
Constants must be numbers other than booleans and must round to finite
float32 values; the plan stores those rounded values and fills them into the
parameter's dtype. Trainability values must be booleans. Aliased parameters
cannot receive conflicting declarations. Initialization targets cannot share
storage with a distinct parameter or a registered buffer.

The scheme calls are `xavier_uniform`, `xavier_normal`, `kaiming_uniform`,
`kaiming_normal`, `truncated_normal`, `normal`, `uniform`, `orthogonal`, and
`icnr`. The first eight map onto the `torch.nn.init` function of the same name
with torch's keyword names and defaults, while `icnr` initializes a sub-kernel
of dim-0 size `shape[0] // scale**2` using a matrix `base` scheme and repeats
each slice `scale**2` times along dim 0 to match `nn.PixelShuffle(scale)`. They
are keyword-only, take numeric literals plus the `mode`/`nonlinearity`/`base`
choice strings (and integer `scale >= 1` for `icnr`), and are accepted only as
a direct value of an `init` mapping; declarative source rejects them anywhere
else. Trusted Python imports the same names from `hndl` (or
`hndl.initializers`), and both frontends build the same canonical record, so
equivalent declarations share a semantic digest. The nine names are reserved
operator aliases. A node with at least one scheme override records
`initialization.kind = "torch_default@2"`; constant-only nodes keep
`"torch_default@1"` byte for byte.

Initialization overrides run under `no_grad` after parameters are materialized,
inside the construction RNG scope and in a fixed order, so a scheme fill is
reproducible from `initialization_seed`. `initialization_seed=None` uses the
caller's RNG; an explicit seed isolates construction and restores the caller's
RNG afterward. A scheme that cannot apply to a parameter's shape — Xavier,
Kaiming, orthogonal, or ICNR on a parameter of fewer than two dimensions, or
ICNR when `shape[0]` is not divisible by `scale**2` — fails with
`E_INITIALIZATION` before any node is initialized. Freezing affects
parameter gradients, not input gradients or train/eval mode.

## Limits of this release

- Custom shape relations beyond the DSL are trusted Python functions; there is
  no declarative form for arithmetic relations, and inferable custom scalars
  must be bound to a shape symbol or set by a relation.
- Vision checkpoints load at their native resolution only.
- Full derivation chains for every inferred value, published machine-readable
  plan schemas, and strict checkpoint-compatibility tooling beyond ordinary
  PyTorch state loading remain future work.
- Training loops, metric optimization, optimizer state, and complete experiment
  recovery remain owned by the application.

## Development and publication

See [CONTRIBUTING.md](CONTRIBUTING.md) for local checks and publishing setup.
CI tests the CPU backend on Python 3.11 and 3.14, checks that the generated
documentation is current, checks the built distributions, and exercises a
wheel installation outside the checkout. CUDA and network-dependent tests run
locally; CPU CI does not qualify CUDA execution or checkpoint downloads.
