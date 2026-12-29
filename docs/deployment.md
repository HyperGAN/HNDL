# Native inference deployment

HNDL can compile an eval-mode model into a native PyTorch AOTInductor `.pt2`
package. Loading the package runs the compiled graph without rebuilding or
interpreting the HNDL definition. Export is explicit: ordinary model
construction and `import hndl` do not invoke a compiler.

```python
import torch
from hndl.torch import network
from hndl.deployment import export, load

model = network(
    "linear(128); relu(); linear(10)",
    input_shape=("B", 64),
    output_shape=("B", 10),
    device="cpu",
).eval()
x = torch.randn(8, 64)

artifact = export(model, (x,), "./deployment-cache")
predict = load(artifact)
scores = predict(x)
```

Export uses the generated prepared executor when available. It shares the
original modules while tracing, so the package contains the model's current
weights. It does not randomly initialize a replacement model. Exporting again
after training or loading another checkpoint creates a different artifact.

Named examples are accepted as a mapping, and loaded models accept positional
or named tensors in the original input order. Multiple outputs retain their
named dictionary interface. Single outputs are tensors.

```python
artifact = export(model, {"x": x}, "./deployment-cache")
scores = load(artifact)(x=x)
print(artifact.cache_hit, artifact.path)
```

## Input and runtime contracts

Each artifact specializes one exact input signature: shapes, strides, dtypes,
and devices. A different batch size or layout requires another export. The
loaded Python callable checks these contracts before entering native code.
Input storage offsets may differ when shape and strides agree.

Deployment is inference-only. Call `model.eval()` before export, detach inputs
that require gradients, and continue using the original HNDL model for
training. The loaded callable disables gradient recording itself. Stateful
incremental decoding caches are not part of a deployment artifact.

Export the original `GraphModule` or `Network`. Root forward/pre-forward hooks,
global forward hooks, and custom root forward overrides are rejected because a
generated tensor executor cannot preserve their original root-call semantics.
Put that computation in a registered operator instead. Ordinary hooks on
individual node modules remain part of captured operator behavior.

Compilation needs the C++ toolchain used by PyTorch; CUDA compilation also
needs a compatible CUDA toolchain and GPU. Set `CUDA_HOME` to a complete CUDA
toolkit with runtime, CRT and CCCL headers and linkable CUDA runtime libraries.
Install Python development headers as well so Triton can build its CUDA
helper extensions.
The `.pt2` archive contains native
code, weights, and compiled kernels. The JSON manifest next to it records the
environment that produced it. Load checks the package checksum, PyTorch build,
Python version, CPU capabilities or GPU architecture, and numerical execution
settings before loading native code. Rebuild when these differ. An application
that independently establishes compatibility can explicitly pass
`check_environment=False` to `load`.

Keep the `.pt2` archive and its adjacent `.json` manifest together when copying
them to another directory. Standalone packages can be loaded from a read-only
directory. Loads from a managed cache use its shared lock and update recency
when writable. `inspect_artifact(path)` reads the manifest without
importing PyTorch or loading executable code. C++ applications can use
[PyTorch's AOTInductor package loader](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_aot_inductor.html);
they must enforce the same input and environment contracts themselves.

The C++ compiler identity, Triton version, and build environment also
participate in export cache keys. Loading a package does not query the C++
compiler, so the compiler need not be present solely for this compatibility
check.

## Exclusive inference execution

PyTorch versions whose AOTInductor loader supports `run_single_threaded` can
skip the native runner pool's thread synchronization:

```python
predict = load(artifact, run_single_threaded=True)
scores = predict(x)
```

Use this mode for one caller and, on CUDA, one stream per loaded instance.
Overlapping host calls raise an error. A CUDA instance binds to its first
call's stream and rejects later calls on another stream. These checks avoid a
GPU synchronization on each call; outputs retain their normal independent
lifetime. Load another instance for a different CUDA stream. CPU calls also
reject overlapping execution.

The default loader preserves the native runner's synchronization behavior.
An explicit exclusive-mode request on an older loader produces an unsupported
feature error. This option can matter substantially for tiny CUDA workloads;
measure it separately from exported computation and package startup.

## Artifact reuse and storage bounds

`export` uses a content-addressed cache beneath the directory you provide. Its
key includes:

- The resolved plan and generated executor implementation.
- Every parameter and buffer, including non-persistent buffers.
- Operator implementation files, forward functions, closures, Python settings,
  forward hooks, and the captured computation and constants.
- Input signatures, compiler options, and the target runtime and hardware.

Derived built-in RoPE tables and attention mask caches do not change the key.
Custom module attributes are fingerprinted; settings that cannot be
fingerprinted produce an explicit error. Do not mutate the source model while
an export is in progress. Model state and settings are checked again after
compilation, and changes discard that build.

Every export captures the graph, including a cache hit. This makes a changed
helper or Python setting visible before reusing a native package; the expensive
native compilation is skipped on a hit.

```python
artifact = export(
    model, (x,), "./deployment-cache",
    max_entries=4,
    max_bytes=512 * 1024**2,
    inductor_configs={"max_autotune": True},
)
```

The defaults retain up to eight packages and two GiB. Least recently used
packages are evicted when necessary. A single package larger than the byte
limit is rejected. `cache=False` forces recompilation of the selected
signature. Package and manifest replacement are protected by a directory lock;
failed compilation leaves no visible partial package.

An evicted artifact must be exported again before it can be loaded. Callables
already loaded remain usable after eviction. These limits cover retained
deployment packages and manifests. Temporary compiler workspace and PyTorch's
separate Inductor cache have their own lifetimes and settings.

## Static export preparation (`prepare_for_export`)

To export an HNDL model through `torch.export` or ONNX without dynamic routing,
data-dependent control flow, or runtime cache recomputation, call
`hndl.prepare_for_export` (also available as `model.prepare_for_export()` and
from `hndl.torch` and `hndl.deployment`):

```python
import torch
import hndl
from hndl.torch import network

model = network(
    'linear(32)\nmoe(4, 64, top_k=2, scoring="sigmoid")\nlinear(3)',
    input_shape=("B", 16, 32),
    output_shape=("B", 16, 3),
    device="cpu",
).eval()
x = torch.randn(2, 16, 32)

export_mod = hndl.prepare_for_export(
    model,
    (x,),
    moe_dispatch="dense",
    window_2d_mode="local",
    unroll_loops=True,
    fold_weights=True,
    strip_training_ops=True,
    strip_checks=True,
    freeze_caches=True,
)
```

`prepare_for_export` deep-copies the model into eval mode and never mutates the
caller's live `GraphModule`, `state_dict()`, or `PreparedNetwork` caches. It
returns an `ExportModule` with:

- **Explicit named `forward` arguments** matching `plan.inputs` (no `*inputs`
  varargs), enabling standard `torch.export.export(..., dynamic_shapes=...)`
  for both positional and keyword calls.
- **Writable `nodes` and read-only `export_metadata`**: every node retains its
  `nodes["n_<id>"]` path (and nested loop/expert paths) with metadata entries
  `{"node_id", "binding", "op", "folded", "input_shapes", "output_shapes"}`,
  making selective mixed-precision wrapping straightforward without triggering
  HNDL's runtime dtype guards.
- **Static MoE & route lowering (`moe_dispatch="dense"`)**: lowers token-level
  `MixtureOfExperts` (pre-stacking expert weights to eliminate `aten.stack`),
  block-level `MoEBlockModule` (`top_k < experts`), and deterministic
  `RouteBlockModule` to static dense-masked execution with zero `sort`,
  `searchsorted`, `index_put_`, `index_add`, `nonzero`, `where`, or
  `_grouped_mm` ops. `moe_dispatch="padded"` is supported for token MoE only
  and raises `E_UNSUPPORTED` when sparse block-MoE is present.
- **2-step separable 2D window attention (`window_2d_mode="local"`)**: lowers
  `attention(..., window_mode="2d")` (when `window_size < max(H, W)`) to two
  rank-<=4 `index_select`/`Gather` passes over compact `O(H*K + W*K)` buffers
  instead of materializing an `O((H*W)^2)` dense mask, supporting GQA,
  `logit_softcap`, and shift-invariant `relative_position_bias`. The alias
  `window_2d_mode="unfold"` selects the same separable gather lowering;
  `window_2d_mode="dense"` retains an explicit frozen mask.
- **Fixed-step loop unrolling (`unroll_loops=True`, `loop_steps=...`)**:
  unrolls `LoopModule` bodies (sharing weights across iterations) for fixed,
  `step_input`, `kv_mode="reuse_first"`, `ponder`, and static masked
  `early_exit` loops.
- **Weight & BatchNorm folding (`fold_weights=True`)**: folds `spectral_norm`
  parametrizations, folds `EqualLinear` scale factors into plain `nn.Linear`,
  fuses eval-mode `BatchNorm` (`track_running_stats=True`) into single-consumer
  `Conv2d`, `Conv1d` (when channels-first), `ConvTranspose2d`,
  `ConvTranspose1d` (including grouped transposed convolutions), rank-2
  `Linear`, and `ResBlock` branches, and folds remaining standalone eval
  `BatchNorm` layers into static channel-wise affine buffers. Shared/tied
  parameters are detached into new parameters before folding so unrelated
  consumers are never corrupted.
- **Training-op stripping & cache freezing**: replaces eval `Dropout`,
  `DropPath`, and `StopGrad` with `nn.Identity()`, and freezes RoPE, 2D-window,
  attention mask/bias, and `SinusoidalEmbed` frequency tables as registered
  buffers.

Operator-level runtime controls are also available directly on live modules:
`MixtureOfExperts.configure_dispatch("auto" | "sparse" | "padded" | "dense")`,
`MoEBlockModule.configure_dispatch("auto" | "sparse" | "dense")`,
`RouteBlockModule.configure_dispatch("auto" | "sparse" | "dense")`, and
`Attention.configure_window_2d("auto" | "dense" | "local")`.

## Exporting `ExportedProgram` and ONNX

`hndl.deployment` remains Torch-free on import and provides lazy helpers for
`torch.export` and Dynamo ONNX export (default Opset 20):

```python
from hndl.deployment import export_onnx, export_program

program = export_program(model, (x,), dynamic_batch=True)

# Requires optional ONNX extras: pip install 'hndl[onnx]'
artifact = export_onnx(
    model,
    (x,),
    "./generator.onnx",
    opset_version=20,
    dynamic_batch=True,
    verify=True,
)
print(artifact.path, artifact.sha256, artifact.inputs, artifact.outputs)
```

When `dynamic_batch=True`, example inputs with batch size `B == 1` are
automatically expanded to `B == 2` while tracing so PyTorch does not specialize
dimension 0, while preserving `min_batch` (default `1`). `export_onnx` stages
both `.onnx` and any external `.data` file in a temporary directory next to the
destination, optionally verifies numerical parity with `onnxruntime` before
publishing, records SHA-256 digests in the returned `OnnxArtifact`, and moves
files into place atomically.

Native AOTInductor `export(...)` also accepts an optional `prepare_options`
mapping to run `prepare_for_export` before tracing.
