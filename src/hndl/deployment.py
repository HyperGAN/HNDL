"""Content-addressed, ahead-of-time inference packages.

Importing this module does not import PyTorch. Compilation and loading are
explicit operations; the resulting packages contain native executable code.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
import contextvars
from dataclasses import dataclass
import errno
import functools
import hashlib
from importlib import metadata
import inspect
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import types

from .errors import HNDLError
from .operator import COMPUTE_DTYPES, INDEX_DTYPES, SUPPORTED_RANKS
from .types import MAX_EXTERNAL_PORTS, _validate_port_name

__all__ = [
    "DeploymentArtifact",
    "DeploymentModel",
    "OnnxArtifact",
    "export",
    "export_onnx",
    "export_program",
    "inspect_artifact",
    "load",
    "prepare_for_export",
]

_SCHEMA = 1
_INPUT_DTYPES = frozenset(f"torch.{name}" for name in (*COMPUTE_DTYPES, *INDEX_DTYPES, "float64"))
_DEFAULT_MAX_BYTES = 2 * 1024**3
_MODULE_INTERNALS = frozenset({
    "_parameters", "_buffers", "_modules", "_non_persistent_buffers_set",
    "_backward_pre_hooks", "_backward_hooks", "_is_full_backward_hook",
    "_forward_hooks", "_forward_hooks_with_kwargs", "_forward_hooks_always_called",
    "_forward_pre_hooks", "_forward_pre_hooks_with_kwargs", "_state_dict_hooks",
    "_state_dict_pre_hooks", "_load_state_dict_pre_hooks", "_load_state_dict_post_hooks",
    "_compiled_call_impl",
})
# These are derived tables, not operator settings. Unknown custom caches are
# deliberately included: a custom operator may use them as semantic state.
_DERIVED_TABLES = {
    "hndl.operators.attention": {"_rope_cache", "_mask_cache", "_causal_cache", "_win2d_cache"},
    "hndl.operators.block_sparse_attention": {"_mask_cache"},
    "hndl.operators.cross_attention": {"_mask_cache"},
    "hndl.operators.sdpa": {"_mask_cache", "_causal_cache"},
    "hndl.operators.mesa_scan": {"_strict_tril_cache"},
    "hndl.operators.rope": {"_cache"},
    "hndl.operators.latent_attention": {"_cache"},
    "hndl.operators.sinusoidal_embed": {"_freq_cache"},
}
_PREPARED_METADATA = frozenset({
    "_hndl_packed_layouts", "_hndl_packing_blocked", "_hndl_project_cache",
    "_hndl_attention_masks", "_hndl_attention_failures",
    "_hndl_attention_backend", "_hndl_attention_fallback_reason", "_hndl_attention_softcap",
    "_hndl_packing_owner", "_hndl_packing_module_id",
    "_hndl_kernel_requested", "_hndl_kernel_ops", "_hndl_kernel_provider", "_hndl_kernel_fallback_reason",
    "_hndl_triton_moe",
})


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _tensor_digest(value):
    import ctypes
    import torch

    if value.layout != torch.strided or value.is_quantized or value.device.type == "meta":
        raise HNDLError("E_UNSUPPORTED", "deployment requires dense, materialized tensors")
    # Hash raw contiguous CPU storage bytes directly (zero NumPy, supports
    # bfloat16/float16/etc.). For contiguous views, data_ptr() already accounts
    # for storage_offset and nbytes covers only this tensor's elements.
    tensor = value.detach()
    if tensor.device.type != "cpu" or not tensor.is_contiguous():
        tensor = tensor.cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(f"{tensor.dtype}:{tuple(tensor.shape)}:".encode())
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes:
        buf = (ctypes.c_ubyte * nbytes).from_address(tensor.data_ptr())
        digest.update(memoryview(buf))
    return digest.hexdigest()


def _file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source(value):
    try:
        path = inspect.getsourcefile(value)
        return _file_digest(path) if path and os.path.isfile(path) else None
    except (TypeError, OSError):
        return None


_IGNORED_FUNCTION_GLOBALS = frozenset({
    ("hndl.operators._attention_backend", "_compiled_flex"),
    ("hndl.operators._attention_backend", "_DEVICE_CAP_CACHE"),
    ("hndl.operators.moe", "_CUDA_ASYNC_GROUPED_MM"),
    ("hndl.operators._packing", "_layout_storage_matches_const"),
})


def _semantic(value, seen=None):
    """Fingerprint Python settings, closures, and custom callable behavior."""
    import torch

    if value is None or type(value) in (str, int, bool):
        return value
    if value is Ellipsis:
        return {"singleton": "Ellipsis"}
    if isinstance(value, slice):
        return {"slice": _semantic((value.start, value.stop, value.step), seen)}
    if type(value) is float:
        # repr also handles NaN/Inf settings without non-standard JSON.
        return {"float": repr(value)}
    if isinstance(value, torch.Tensor):
        return {"tensor": _tensor_digest(value)}
    if isinstance(value, (torch.dtype, torch.device)):
        return str(value)
    seen = set() if seen is None else seen
    if id(value) in seen:
        return {"recursive": f"{type(value).__module__}.{type(value).__qualname__}"}
    seen = seen | {id(value)}
    if isinstance(value, Mapping):
        entries = [(_semantic(k, seen), _semantic(v, seen)) for k, v in value.items()]
        return {"mapping": sorted(entries, key=lambda item: _json(item[0]))}
    if isinstance(value, (tuple, list)):
        return [_semantic(v, seen) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_semantic(v, seen) for v in value), key=_json)
    if isinstance(value, contextvars.ContextVar):
        return {"contextvar": value.name, "value": _semantic(value.get(None), seen)}
    if isinstance(value, types.CodeType):
        return {"code": value.co_code.hex(), "constants": _semantic(value.co_consts, seen),
                "names": value.co_names, "freevars": value.co_freevars}
    if isinstance(value, types.ModuleType):
        return {"module": value.__name__, "source": _source(value)}
    if isinstance(value, functools.partial):
        return {"partial": _semantic(value.func, seen), "args": _semantic(value.args, seen),
                "kwargs": _semantic(value.keywords, seen)}
    if inspect.ismethod(value):
        return {"method": _semantic(value.__func__, seen), "self": _semantic(value.__self__, seen)}
    if inspect.isfunction(value):
        globals_used = {name: value.__globals__[name] for name in value.__code__.co_names
                        if name in value.__globals__ and not name.startswith("__")
                        and (value.__module__, name) not in _IGNORED_FUNCTION_GLOBALS}
        return {"function": f"{value.__module__}.{value.__qualname__}",
                "code": _semantic(value.__code__, seen), "source": _source(value),
                "defaults": _semantic(value.__defaults__, seen),
                "kwdefaults": _semantic(value.__kwdefaults__, seen),
                "closure": _semantic(tuple(c.cell_contents for c in value.__closure__ or ()), seen),
                "globals": _semantic(globals_used, seen)}
    if inspect.isclass(value) or inspect.isbuiltin(value):
        return {"symbol": f"{value.__module__}.{value.__qualname__}", "source": _source(value)}
    if hasattr(value, "__dict__"):
        return {"class": _semantic(type(value), seen), "attributes": _semantic(vars(value), seen)}
    raise HNDLError("E_UNSUPPORTED", f"cannot fingerprint deployment setting of type {type(value).__qualname__}")


def _implementation(model):
    modules = []
    for name, module in model.nodes.named_modules():
        ignored = _MODULE_INTERNALS | _PREPARED_METADATA | _DERIVED_TABLES.get(type(module).__module__, set())
        attrs = {key: value for key, value in vars(module).items() if key not in ignored}
        # Forward hooks are inference behavior; serialization/backward hooks are
        # not. Include code and closure state rather than registration IDs.
        hooks = [*module._forward_pre_hooks.values(), *module._forward_hooks.values()]
        modules.append({"name": name, "class": _semantic(type(module)),
                        "forward": _semantic(type(module).forward),
                        "attributes": _semantic(attrs), "hooks": _semantic(hooks)})
    return _digest(modules)


def _state(model):
    values = []
    # Include non-persistent buffers, which state_dict() intentionally omits.
    for kind, tensors in (("parameter", model.named_parameters()), ("buffer", model.named_buffers())):
        values.extend((kind, name, _tensor_digest(tensor)) for name, tensor in tensors)
    return _digest(values)


def _state_snapshot(model):
    """Lightweight metadata snapshot to detect mid-export state mutations without re-hashing."""
    snap = []
    for kind, tensors in (("parameter", model.named_parameters()), ("buffer", model.named_buffers())):
        for name, tensor in tensors:
            try:
                version = tensor._version
            except RuntimeError:
                return None
            snap.append((kind, name, id(tensor), version, tensor.data_ptr(),
                         tensor.shape, tensor.stride(), tensor.dtype, tensor.device))
    return tuple(snap)


def _environment(device):
    import torch

    result = {
        "python": platform.python_version(), "implementation": platform.python_implementation(),
        "system": platform.system(), "machine": platform.machine(),
        "libc": list(platform.libc_ver()),
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "hip": torch.version.hip, "torch_build": hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cuda_matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
    }
    if device.type == "cuda":
        result["gpu"] = {"name": torch.cuda.get_device_name(device),
                         "capability": list(torch.cuda.get_device_capability(device))}
    else:
        try:
            flags = next(line for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("flags"))
        except (OSError, StopIteration):
            flags = platform.processor()
        result["cpu_flags"] = hashlib.sha256(flags.encode()).hexdigest()
    return result


def _toolchain(device):
    command = shlex.split(os.environ.get("CXX") or shutil.which("g++") or "c++")
    try:
        result = subprocess.run([*command, "--version"], capture_output=True, text=True, timeout=5)
        version = (result.stdout or result.stderr).strip()
    except (OSError, subprocess.TimeoutExpired):
        version = None
    try:
        triton = metadata.version("triton")
    except metadata.PackageNotFoundError:
        triton = None
    result = {"cxx": command, "version": version, "triton": triton,
              "environment": {name: os.environ[name] for name in
                              ("CC", "CXX", "CFLAGS", "CXXFLAGS", "LDFLAGS", "CPATH", "C_INCLUDE_PATH",
                               "CPLUS_INCLUDE_PATH", "LIBRARY_PATH", "CUDA_HOME", "CUDA_PATH",
                               "TORCH_CUDA_ARCH_LIST") if name in os.environ}}
    if device.type == "cuda":
        from torch.utils.cpp_extension import CUDA_HOME

        if CUDA_HOME is not None:
            result["cuda_headers"] = {
                name: _file_digest(Path(CUDA_HOME) / "include" / name)
                for name in ("cuda.h", "cuda_runtime_api.h", "crt/host_defines.h", "nv/target")
                if (Path(CUDA_HOME) / "include" / name).is_file()}
    return result


def _inputs(model, example_inputs):
    import torch

    names = tuple(model.plan.inputs)
    if isinstance(example_inputs, Mapping):
        if set(example_inputs) != set(names):
            raise HNDLError("E_BINDING", f"deployment examples must provide exactly {names}")
        values = tuple(example_inputs[name] for name in names)
    elif isinstance(example_inputs, torch.Tensor):
        values = (example_inputs,)
    elif isinstance(example_inputs, (tuple, list)):
        values = tuple(example_inputs)
    else:
        raise HNDLError("E_BINDING", "deployment examples must be tensors, a tuple, or a named mapping")
    if len(values) != len(names) or not all(isinstance(v, torch.Tensor) for v in values):
        raise HNDLError("E_BINDING", f"deployment requires tensor inputs {names}")
    if any(value.requires_grad for value in values):
        raise HNDLError("E_UNSUPPORTED", "deployment is inference-only; detach the example inputs")
    if len({v.device for v in values}) != 1 or values[0].device.type not in {"cpu", "cuda"}:
        raise HNDLError("E_UNSUPPORTED", "deployment requires inputs on one CPU or CUDA device")
    return values


def _contract(name, value):
    return {"name": name, "shape": list(value.shape), "stride": list(value.stride()),
            "dtype": str(value.dtype), "device": str(value.device)}


@dataclass(frozen=True)
class DeploymentArtifact:
    """A retained native package and its adjacent compatibility manifest."""

    path: Path
    manifest_path: Path
    cache_key: str
    cache_hit: bool = False


@dataclass(frozen=True)
class OnnxArtifact:
    """An exported ONNX graph, optional external data file, and SHA-256 digests."""

    path: Path
    data_path: Path | None
    sha256: str
    data_sha256: str | None
    opset_version: int
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]


def _paths(artifact):
    path = Path(artifact.path if isinstance(artifact, DeploymentArtifact) else artifact)
    return path, path.with_suffix(".json")


def _validate_manifest(manifest):
    """Check the schema written by export without invoking the native runtime."""
    spec = manifest["specification"]
    if type(manifest["schema_version"]) is not int or manifest["schema_version"] != _SCHEMA:
        raise ValueError("unsupported schema version")
    if not isinstance(spec, dict):
        raise ValueError("specification must be an object")
    if _digest(spec) != manifest["cache_key"]:
        raise ValueError("content digest mismatch")
    if not re.fullmatch(r"[0-9a-f]{64}", manifest["package_sha256"]):
        raise ValueError("invalid package checksum")
    for key in ("plan", "implementation", "state", "graph"):
        if not re.fullmatch(r"[0-9a-f]{64}", spec[key]):
            raise ValueError(f"invalid {key} digest")
    for key in ("environment", "toolchain", "exporter", "inductor_configs"):
        if not isinstance(spec[key], dict):
            raise ValueError(f"{key} must be an object")
    for key in ("python", "system", "machine", "torch"):
        if not isinstance(spec["environment"].get(key), str):
            raise ValueError(f"missing or invalid environment field {key!r}")
    if "prepare_options" in spec and not isinstance(spec["prepare_options"], dict):
        raise ValueError("prepare_options must be an object")

    for key in ("inputs", "outputs"):
        ports = spec[key]
        if not isinstance(ports, list) or not 1 <= len(ports) <= MAX_EXTERNAL_PORTS:
            raise ValueError(f"{key} must be a nonempty list of at most {MAX_EXTERNAL_PORTS} ports")
        names = set()
        for port in ports:
            name = port["name"] if key == "inputs" else port
            _validate_port_name(name, key)
            if name in names:
                raise ValueError(f"duplicate name {name!r} in {key}")
            names.add(name)

    device = spec["inputs"][0]["device"]
    # PyTorch stores a device index in a signed byte. Reject overflow before
    # constructing a torch.device, which can otherwise wrap the index.
    if device != "cpu" and (not re.fullmatch(r"cuda:(0|[1-9][0-9]{0,2})", device) or int(device[5:]) > 127):
        raise ValueError(f"invalid deployment device {device!r}")
    for contract in spec["inputs"]:
        name = contract["name"]
        if contract["device"] != device:
            raise ValueError("deployment inputs must share one device")
        if contract["dtype"] not in _INPUT_DTYPES:
            raise ValueError(f"invalid dtype for input {name!r}")
        shape, stride = contract["shape"], contract["stride"]
        if (not isinstance(shape, list) or len(shape) not in SUPPORTED_RANKS
                or any(type(d) is not int or not 0 < d < 2**63 for d in shape)):
            raise ValueError(f"invalid shape for input {name!r}")
        if (not isinstance(stride, list) or len(stride) != len(shape)
                or any(type(s) is not int or not 0 <= s < 2**63 for s in stride)):
            raise ValueError(f"invalid stride for input {name!r}")


def inspect_artifact(artifact):
    """Read a package's manifest without importing PyTorch or loading native code."""
    _, manifest_path = _paths(artifact)
    try:
        manifest = json.loads(manifest_path.read_text())
        _validate_manifest(manifest)
        return manifest
    except (OSError, ValueError, KeyError, TypeError, RecursionError) as error:
        raise HNDLError("E_DEPLOYMENT", f"invalid deployment manifest {manifest_path}: {error}") from error


@contextmanager
def _locked(directory, *, reader=False):
    import fcntl

    with (directory / ".hndl-deployment.lock").open("rb" if reader else "a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH if reader else fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _checked_manifest(path):
    manifest = inspect_artifact(path)
    try:
        checksum = _file_digest(path)
    except OSError as error:
        raise HNDLError("E_DEPLOYMENT", f"cannot read deployment package {path}: {error}") from error
    if checksum != manifest.get("package_sha256"):
        raise HNDLError("E_DEPLOYMENT", f"deployment package checksum mismatch: {path}")
    return manifest


def _evict(directory, keep, max_entries, max_bytes):
    entries = []
    for manifest in directory.glob("*/model.json"):
        if len(manifest.parent.name) != 64 or any(c not in "0123456789abcdef" for c in manifest.parent.name):
            continue
        package = manifest.with_suffix(".pt2")
        if package.is_file():
            mstat = manifest.stat()
            entries.append((mstat.st_mtime_ns, manifest.parent,
                            mstat.st_size + package.stat().st_size))
    total = sum(size for _, _, size in entries)
    remaining = len(entries)
    for _, path, size in sorted(entries):
        if remaining <= max_entries and total <= max_bytes:
            break
        if path == keep:
            continue
        shutil.rmtree(path)
        total -= size
        remaining -= 1


def export(model, example_inputs, directory, *, cache=True, max_entries=8,
           max_bytes=_DEFAULT_MAX_BYTES, inductor_configs=None, prepare_options=None):
    """Compile a fixed input signature into a cached, weight-specific .pt2 package.

    ``model`` must be an eval-mode HNDL model. The cache limits cover retained
    packages and manifests, not PyTorch's separate compiler cache. A package
    larger than ``max_bytes`` is rejected. Loading an evicted artifact requires
    exporting it again; already loaded callables remain usable.
    """
    import torch
    import torch._inductor as inductor

    if not hasattr(inductor, "aoti_compile_and_package") or not hasattr(inductor, "aoti_load_package"):
        raise HNDLError("E_UNSUPPORTED", "this PyTorch build does not provide AOTInductor packaging")
    if not hasattr(model, "plan") or not hasattr(model, "nodes"):
        raise HNDLError("E_ARGUMENT", "export expects a built HNDL model")
    from .torch import GraphModule, Network
    from torch.nn.modules import module as torch_module

    if (type(model) not in (GraphModule, Network)
            or getattr(model.forward, "__func__", None) not in (GraphModule.forward, Network.forward)):
        raise HNDLError("E_UNSUPPORTED", "deployment requires the original GraphModule or Network forward; put custom root behavior in a registered operator")
    if (model._forward_hooks or model._forward_pre_hooks
            or torch_module._global_forward_hooks or torch_module._global_forward_pre_hooks):
        raise HNDLError("E_UNSUPPORTED", "deployment cannot preserve root or global forward hooks; put their computation in a registered operator")
    if any(module.training for module in model.modules()):
        raise HNDLError("E_UNSUPPORTED", "call model.eval() before inference deployment export")
    if type(max_entries) is not int or max_entries < 1 or type(max_bytes) is not int or max_bytes < 1:
        raise HNDLError("E_ARGUMENT", "deployment cache limits must be positive integers")
    configs = {} if inductor_configs is None else dict(inductor_configs)
    try:
        _json(configs)
    except (ValueError, TypeError) as error:
        raise HNDLError("E_ARGUMENT", "inductor_configs must contain JSON-serializable values") from error
    prep_opts = None if prepare_options is None else dict(prepare_options)
    if prep_opts is not None:
        try:
            _json(prep_opts)
        except (ValueError, TypeError) as error:
            raise HNDLError("E_ARGUMENT", "prepare_options must contain JSON-serializable values") from error
    values = _inputs(model, example_inputs)
    with torch.no_grad():
        model(*values)  # validate contracts and materialize derived lookup tables
    state_snap = _state_snapshot(model)
    specification = {
        "plan": model.plan.semantic_digest, "implementation": _implementation(model),
        "state": _state(model), "environment": _environment(values[0].device),
        "toolchain": _toolchain(values[0].device),
        "inputs": [_contract(name, value) for name, value in zip(model.plan.inputs, values)],
        "outputs": list(model.plan.outputs), "inductor_configs": configs,
        "exporter": {"deployment": _file_digest(__file__),
                     "runtime": _file_digest(Path(__file__).with_name("torch.py")),
                     "prepared": (_file_digest(Path(__file__).with_name("prepared.py"))
                                  if Path(__file__).with_name("prepared.py").is_file() else None)},
    }
    if prep_opts is not None:
        specification["prepare_options"] = prep_opts
        specification["exporter"]["export"] = _file_digest(Path(__file__).with_name("export.py"))
        from .export import prepare_for_export as _prepare_for_export

        module = _prepare_for_export(model, values, **prep_opts)
    else:
        module = model.prepare(values, backend="generated")._export_module if hasattr(model, "prepare") else model
    with torch.no_grad():
        program = torch.export.export(module, values, strict=False)
    # The captured graph closes a gap left by source/settings hashes: mutable
    # settings accessed through imported modules or a monkey-patched helper can
    # change execution while the operator's own source file stays unchanged.
    specification["graph"] = _digest({"code": program.graph_module.code,
                                      "signature": str(program.graph_signature),
                                      "constants": _semantic(program.constants)})
    state_changed = state_snap is None or _state_snapshot(model) != state_snap
    if (state_changed and _state(model) != specification["state"]) or _implementation(model) != specification["implementation"]:
        raise HNDLError("E_DEPLOYMENT", "model state or Python settings changed during deployment export")
    cache_key = _digest(specification)
    directory = Path(directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / cache_key
    package_path, manifest_path = target / "model.pt2", target / "model.json"
    with _locked(directory):
        if cache and package_path.is_file() and manifest_path.is_file():
            try:
                manifest = _checked_manifest(package_path)
            except HNDLError:
                pass  # a damaged cache entry is rebuilt
            else:
                if manifest["specification"] == specification:
                    if package_path.stat().st_size + manifest_path.stat().st_size > max_bytes:
                        raise HNDLError("E_RESOURCE", "cached deployment package exceeds max_bytes")
                    os.utime(manifest_path, None)
                    _evict(directory, target, max_entries, max_bytes)
                    return DeploymentArtifact(package_path, manifest_path, cache_key, True)
    with tempfile.TemporaryDirectory(prefix=".hndl-build-", dir=directory) as staging_name:
        staging = Path(staging_name)
        with torch.no_grad():
            inductor.aoti_compile_and_package(program, package_path=str(staging / "model.pt2"),
                                              inductor_configs=dict(configs))
        state_changed = state_snap is None or _state_snapshot(model) != state_snap
        if (state_changed and _state(model) != specification["state"]) or _implementation(model) != specification["implementation"]:
            raise HNDLError("E_DEPLOYMENT", "model state or Python settings changed during deployment compilation")
        manifest = {"schema_version": _SCHEMA, "cache_key": cache_key, "specification": specification,
                    "package_sha256": _file_digest(staging / "model.pt2")}
        (staging / "model.json").write_text(_json(manifest) + "\n")
        size = sum(path.stat().st_size for path in staging.iterdir())
        if size > max_bytes:
            raise HNDLError("E_RESOURCE", f"deployment package needs {size} bytes, exceeding max_bytes={max_bytes}")
        with _locked(directory):
            # All package readers take the same lock, so they cannot observe a
            # package/manifest pair from different builds during replacement.
            if target.exists():
                shutil.rmtree(target)
            os.replace(staging, target)
            _evict(directory, target, max_entries, max_bytes)
    return DeploymentArtifact(package_path, manifest_path, cache_key)


class DeploymentModel:
    """A loaded native inference callable with fixed shape/dtype/stride guards."""

    def __init__(self, runner, manifest, *, run_single_threaded=False):
        import torch

        self._runner = runner
        self.manifest = manifest
        self._inputs = tuple({**contract, "shape": list(contract["shape"]), "stride": list(contract["stride"])}
                             for contract in manifest["specification"]["inputs"])
        self._names = tuple(contract["name"] for contract in self._inputs)
        self._n_inputs = len(self._inputs)
        self._specs = tuple(
            (
                contract["name"],
                torch.Size(contract["shape"]),
                tuple(contract["stride"]),
                getattr(torch, contract["dtype"].removeprefix("torch.")),
                torch.device(contract["device"]),
                contract,
            )
            for contract in self._inputs
        )
        self._Tensor = torch.Tensor
        self._is_grad_enabled = torch.is_grad_enabled
        self._no_grad = torch.no_grad
        self._cuda = torch.cuda
        self._serial_lock = threading.Lock() if run_single_threaded else None
        self._serial_stream = None

    def __call__(self, *inputs, **named):
        if not named and len(inputs) == self._n_inputs:
            bound = inputs
        else:
            if len(inputs) > self._n_inputs:
                raise HNDLError("E_BINDING", f"deployment expects inputs {self._names}")
            values = dict(zip(self._names, inputs))
            if values.keys() & named.keys():
                raise HNDLError("E_BINDING", "deployment input was supplied twice")
            values.update(named)
            if set(values) != set(self._names):
                raise HNDLError("E_BINDING", f"deployment expects inputs {self._names}")
            bound = tuple(values[name] for name in self._names)
        _Tensor = self._Tensor
        for value, (name, shape, stride, dtype, device, contract) in zip(bound, self._specs):
            if (not isinstance(value, _Tensor)
                    or value.shape != shape
                    or value.dtype is not dtype
                    or value.device != device
                    or value.stride() != stride):
                raise HNDLError("E_RUNTIME", f"deployment input {name!r} must match {contract}")
            if value.requires_grad:
                raise HNDLError("E_UNSUPPORTED", "deployment is inference-only; detach the inputs")
        if self._serial_lock is None:
            if self._is_grad_enabled():
                with self._no_grad():
                    return self._runner(*bound)
            return self._runner(*bound)
        if not self._serial_lock.acquire(blocking=False):
            raise HNDLError("E_RUNTIME", "single-threaded deployment cannot execute overlapping host calls")
        try:
            device = bound[0].device
            # The native serial path also omits its ordinary CUDA device
            # guard. Preserve explicit cuda:N input semantics when another
            # device happens to be current on the caller's host thread.
            guard = (self._cuda.device(device) if device.type == "cuda"
                     and self._cuda.current_device() != device.index else nullcontext())
            with guard:
                if device.type == "cuda":
                    stream = self._cuda.current_stream(device).cuda_stream
                    if self._serial_stream is not None and self._serial_stream != stream:
                        raise HNDLError("E_RUNTIME", "single-threaded deployment is bound to its first CUDA stream; load another instance for another stream")
                    self._serial_stream = stream
                if self._is_grad_enabled():
                    with self._no_grad():
                        return self._runner(*bound)
                return self._runner(*bound)
        finally:
            self._serial_lock.release()


def load(artifact, *, check_environment=True, run_single_threaded=False):
    """Load a native package after validating its checksum and runtime ABI.

    Set ``check_environment=False`` only when the caller has independently
    established compatibility of the compiler/runtime and target hardware.
    ``run_single_threaded=True`` skips the native model pool's synchronization
    on supporting PyTorch versions. Host calls must not overlap, and a CUDA
    instance is bound to the stream used by its first call. These restrictions
    are checked without synchronizing the GPU.
    """
    import torch
    import torch._inductor as inductor

    if type(run_single_threaded) is not bool:
        raise HNDLError("E_ARGUMENT", "run_single_threaded must be a boolean")
    options = {}
    if run_single_threaded:
        try:
            supported = "run_single_threaded" in inspect.signature(inductor.aoti_load_package).parameters
        except (AttributeError, TypeError, ValueError):
            supported = False
        if not supported:
            raise HNDLError("E_UNSUPPORTED", "this PyTorch loader does not support run_single_threaded; use the default loader")
        options["run_single_threaded"] = True

    path, _ = _paths(artifact)
    path = path.expanduser().resolve()
    cache_root = path.parent.parent
    managed = (len(path.parent.name) == 64
               and all(c in "0123456789abcdef" for c in path.parent.name)
               and (cache_root / ".hndl-deployment.lock").is_file())
    with _locked(cache_root, reader=True) if managed else nullcontext():
        manifest = _checked_manifest(path)
        contract = manifest["specification"]["inputs"][0]
        device = torch.device(contract["device"])
        if device.type == "cuda" and device.index >= torch.cuda.device_count():
            raise HNDLError("E_DEPLOYMENT", f"deployment device {device} is unavailable")
        if check_environment and _environment(device) != manifest["specification"]["environment"]:
            raise HNDLError("E_DEPLOYMENT", "deployment runtime or hardware differs from the compilation environment; rebuild the package")
        if not hasattr(inductor, "aoti_load_package"):
            raise HNDLError("E_UNSUPPORTED", "this PyTorch build does not provide AOTInductor package loading")
        with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
            runner = inductor.aoti_load_package(str(path), **options)
        if managed:
            try:
                os.utime(path.with_suffix(".json"), None)
            except OSError as error:
                if error.errno not in (errno.EROFS, errno.EACCES, errno.EPERM):
                    raise
    return DeploymentModel(runner, manifest, run_single_threaded=run_single_threaded)


def prepare_for_export(model, example_inputs=None, **options):
    """Lazily prepare an HNDL model for static ``torch.export`` / ONNX export."""
    from .export import prepare_for_export as _prepare_for_export

    return _prepare_for_export(model, example_inputs, **options)


def _prepare_target_and_dynamic_shapes(
    model,
    example_inputs,
    *,
    dynamic_batch=False,
    batch_dim_name="batch",
    min_batch=1,
    max_batch=None,
    prepare=True,
    prepare_options=None,
):
    import torch
    from .export import ExportModule, _valid_arg_names, prepare_for_export as _prepare_for_export
    from .types import batch_multiple

    if type(dynamic_batch) is not bool:
        raise HNDLError("E_ARGUMENT", "dynamic_batch must be a boolean")
    if type(prepare) is not bool:
        raise HNDLError("E_ARGUMENT", "prepare must be a boolean")
    if not isinstance(batch_dim_name, str) or not batch_dim_name:
        raise HNDLError("E_ARGUMENT", "batch_dim_name must be a nonempty string")
    if type(min_batch) is not int or min_batch < 1:
        raise HNDLError("E_ARGUMENT", "min_batch must be a positive integer")
    if max_batch is not None and (type(max_batch) is not int or max_batch < min_batch):
        raise HNDLError("E_ARGUMENT", "max_batch must be None or an integer >= min_batch")
    if not hasattr(model, "plan"):
        raise HNDLError("E_ARGUMENT", "export expects a built HNDL model or ExportModule")

    values = _inputs(model, example_inputs)

    if isinstance(model, ExportModule):
        if prepare_options is not None:
            raise HNDLError("E_ARGUMENT", "prepare_options cannot be passed when model is already an ExportModule")
        target = model
    elif prepare:
        opts = {} if prepare_options is None else dict(prepare_options)
        target = _prepare_for_export(model, values, **opts)
    else:
        if any(m.training for m in model.modules()):
            raise HNDLError("E_UNSUPPORTED", "call model.eval() before static export when prepare=False")
        if dynamic_batch:
            raise HNDLError(
                "E_UNSUPPORTED",
                "dynamic_batch=True requires prepare=True or an ExportModule (GraphModule.forward uses *inputs)",
            )
        target = model

    input_names = tuple(target.input_names) if hasattr(target, "input_names") else tuple(target.plan.inputs)
    output_names = tuple(target.output_names) if hasattr(target, "output_names") else tuple(target.plan.outputs)

    trace_values = values
    dynamic_shapes = None
    base_batch = None
    if dynamic_batch:
        plan_inputs = target.plan.inputs
        multiples = []
        for name in input_names:
            dim0 = plan_inputs[name]["shape"][0]
            mult = batch_multiple(dim0) if isinstance(dim0, str) else None
            multiples.append(mult)
        if not any(m is not None for m in multiples):
            raise HNDLError("E_UNSUPPORTED", "dynamic_batch=True requires a plan with a symbolic batch dimension")

        for val, mult in zip(values, multiples):
            if mult is not None:
                if val.shape[0] <= 0 or val.shape[0] % mult != 0:
                    raise HNDLError(
                        "E_ARGUMENT",
                        f"example input batch dimension {val.shape[0]} is not a positive multiple of {mult}",
                    )
                cand = val.shape[0] // mult
                if base_batch is None:
                    base_batch = cand
                elif cand != base_batch:
                    raise HNDLError(
                        "E_ARGUMENT",
                        f"example inputs disagree on batch size ({base_batch} vs {cand})",
                    )

        # Guard against PyTorch 0/1 specialization by auto-expanding B == 1 example inputs
        # to max(2, min_batch), while validating explicit B >= 2 against [min_batch, max_batch].
        if max_batch is not None and max_batch < 2:
            raise HNDLError("E_ARGUMENT", "dynamic_batch=True requires max_batch >= 2 or None")
        if base_batch == 1:
            target_batch = max(2, min_batch)
            if max_batch is not None and max_batch < target_batch:
                raise HNDLError(
                    "E_ARGUMENT",
                    f"dynamic_batch=True with min_batch={min_batch} requires max_batch >= {target_batch}",
                )
            trace_values = tuple(
                torch.cat((val,) * target_batch, dim=0) if mult is not None else val
                for val, mult in zip(values, multiples)
            )
        elif base_batch is not None:
            if base_batch < min_batch or (max_batch is not None and base_batch > max_batch):
                raise HNDLError(
                    "E_ARGUMENT",
                    f"example input batch size {base_batch} is outside dynamic range [{min_batch}, {max_batch}]",
                )

        dim_kwargs = {"min": min_batch}
        if max_batch is not None:
            dim_kwargs["max"] = max_batch
        batch_dim = torch.export.Dim(batch_dim_name, **dim_kwargs)
        arg_names = _valid_arg_names(input_names)
        dynamic_shapes = {}
        for arg_name, mult in zip(arg_names, multiples):
            if mult is None:
                dynamic_shapes[arg_name] = None
            elif mult == 1:
                dynamic_shapes[arg_name] = {0: batch_dim}
            else:
                dynamic_shapes[arg_name] = {0: mult * batch_dim}

    return target, values, trace_values, dynamic_shapes, input_names, output_names, base_batch


def export_program(
    model,
    example_inputs,
    *,
    dynamic_batch=False,
    batch_dim_name="batch",
    min_batch=1,
    max_batch=None,
    prepare=True,
    prepare_options=None,
):
    """Export an HNDL model to a ``torch.export.ExportedProgram``.

    When ``dynamic_batch=True``, example inputs with ``B == 1`` are
    automatically expanded to ``B == 2`` during tracing to prevent PyTorch
    0/1 specialization while keeping ``min=min_batch``.
    """
    import torch

    target, _, trace_values, dynamic_shapes, _, _, _ = _prepare_target_and_dynamic_shapes(
        model,
        example_inputs,
        dynamic_batch=dynamic_batch,
        batch_dim_name=batch_dim_name,
        min_batch=min_batch,
        max_batch=max_batch,
        prepare=prepare,
        prepare_options=prepare_options,
    )
    with torch.no_grad():
        return torch.export.export(target, trace_values, dynamic_shapes=dynamic_shapes, strict=False)


def _verify_onnx_parity(
    onnx_path,
    target_module,
    test_batches,
    onnx_input_names,
    plan_output_names,
    onnx_output_names,
    *,
    atol,
    rtol,
):
    import torch

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise HNDLError(
            "E_UNSUPPORTED",
            "ONNX verification requires onnxruntime: pip install 'hndl[onnx]'",
        ) from exc

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    for batch_values in test_batches:
        with torch.no_grad():
            ref = target_module(*batch_values)
        if isinstance(ref, Mapping):
            ref_tensors = [ref[name].detach().cpu() for name in plan_output_names]
        elif isinstance(ref, (tuple, list)):
            ref_tensors = [t.detach().cpu() for t in ref]
        else:
            ref_tensors = [ref.detach().cpu()]
        feed = {name: val.detach().cpu().numpy() for name, val in zip(onnx_input_names, batch_values)}
        ort_outs = session.run(None, feed)
        if len(ort_outs) != len(ref_tensors):
            raise HNDLError(
                "E_DEPLOYMENT",
                f"ONNX Runtime returned {len(ort_outs)} outputs, expected {len(ref_tensors)}",
            )
        for out_name, got_np, expected in zip(onnx_output_names, ort_outs, ref_tensors):
            got = torch.from_numpy(got_np)
            try:
                torch.testing.assert_close(got, expected, atol=atol, rtol=rtol)
            except AssertionError as exc:
                raise HNDLError(
                    "E_DEPLOYMENT",
                    f"ONNX Runtime numerical parity failed on output {out_name!r}: {exc}",
                ) from exc


def export_onnx(
    model,
    example_inputs,
    path,
    *,
    opset_version=20,
    dynamic_batch=False,
    batch_dim_name="batch",
    min_batch=1,
    max_batch=None,
    external_data=None,
    external_data_threshold_bytes=512 * 1024 * 1024,
    verify=False,
    verify_atol=1e-4,
    verify_rtol=1e-4,
    prepare=True,
    prepare_options=None,
    **onnx_kwargs,
) -> OnnxArtifact:
    """Export an HNDL model to ONNX (``dynamo=True``, default Opset 20) atomically.

    Stages the ``.onnx`` graph (and any external ``.data`` file) inside a
    temporary directory beside ``path``, optionally verifies numerical parity
    against ``onnxruntime``, computes SHA-256 checksums, and atomically moves
    the files into place.
    """
    try:
        import onnx  # noqa: F401
        import onnxscript  # noqa: F401
    except ImportError as exc:
        raise HNDLError(
            "E_UNSUPPORTED",
            "ONNX export requires onnx and onnxscript: pip install 'hndl[onnx]'",
        ) from exc

    import torch

    if type(opset_version) is not int or opset_version < 14:
        raise HNDLError("E_ARGUMENT", f"opset_version must be an integer >= 14, got {opset_version!r}")
    if type(verify) is not bool:
        raise HNDLError("E_ARGUMENT", "verify must be a boolean")
    if external_data is not None and type(external_data) is not bool:
        raise HNDLError("E_ARGUMENT", "external_data must be a boolean or None")
    if type(external_data_threshold_bytes) is not int or external_data_threshold_bytes < 0:
        raise HNDLError("E_ARGUMENT", "external_data_threshold_bytes must be a nonnegative integer")

    target_path = Path(path).expanduser().resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    target, orig_values, trace_values, dynamic_shapes, plan_input_names, plan_output_names, base_batch = (
        _prepare_target_and_dynamic_shapes(
            model,
            example_inputs,
            dynamic_batch=dynamic_batch,
            batch_dim_name=batch_dim_name,
            min_batch=min_batch,
            max_batch=max_batch,
            prepare=prepare,
            prepare_options=prepare_options,
        )
    )

    if external_data is None:
        state_bytes = sum(t.numel() * t.element_size() for t in (*target.parameters(), *target.buffers()))
        use_external_data = state_bytes >= external_data_threshold_bytes
    else:
        use_external_data = external_data

    export_kwargs = dict(onnx_kwargs)
    raw_in_names = export_kwargs.get("input_names")
    if raw_in_names is None:
        onnx_input_names = plan_input_names
    else:
        if (
            isinstance(raw_in_names, (str, bytes))
            or not hasattr(raw_in_names, "__iter__")
            or not all(isinstance(n, str) and n for n in raw_in_names)
        ):
            raise HNDLError("E_ARGUMENT", "input_names must be a sequence of nonempty strings")
        onnx_input_names = tuple(raw_in_names)
        if len(onnx_input_names) != len(plan_input_names) or len(set(onnx_input_names)) != len(onnx_input_names):
            raise HNDLError(
                "E_ARGUMENT",
                f"input_names must provide {len(plan_input_names)} unique names, got {onnx_input_names!r}",
            )
    raw_out_names = export_kwargs.get("output_names")
    if raw_out_names is None:
        onnx_output_names = plan_output_names
    else:
        if (
            isinstance(raw_out_names, (str, bytes))
            or not hasattr(raw_out_names, "__iter__")
            or not all(isinstance(n, str) and n for n in raw_out_names)
        ):
            raise HNDLError("E_ARGUMENT", "output_names must be a sequence of nonempty strings")
        onnx_output_names = tuple(raw_out_names)
        if len(onnx_output_names) != len(plan_output_names) or len(set(onnx_output_names)) != len(onnx_output_names):
            raise HNDLError(
                "E_ARGUMENT",
                f"output_names must provide {len(plan_output_names)} unique names, got {onnx_output_names!r}",
            )

    export_kwargs["input_names"] = list(onnx_input_names)
    export_kwargs["output_names"] = list(onnx_output_names)
    export_kwargs["dynamo"] = True
    export_kwargs["opset_version"] = opset_version
    export_kwargs["external_data"] = use_external_data
    if dynamic_shapes is not None:
        export_kwargs["dynamic_shapes"] = dynamic_shapes

    with tempfile.TemporaryDirectory(prefix=".hndl-onnx-", dir=target_path.parent) as staging_name:
        staging = Path(staging_name)
        staged_onnx = staging / target_path.name
        with torch.no_grad():
            torch.onnx.export(target, trace_values, str(staged_onnx), **export_kwargs)

        data_files = sorted(p for p in staging.iterdir() if p != staged_onnx and p.is_file())
        staged_data = data_files[0] if data_files else None

        if verify:
            batches = [trace_values]
            orig_in_range = (
                not dynamic_batch
                or base_batch is None
                or (base_batch >= min_batch and (max_batch is None or base_batch <= max_batch))
            )
            if orig_values is not trace_values and orig_in_range:
                batches.insert(0, orig_values)
            _verify_onnx_parity(
                staged_onnx,
                target,
                batches,
                onnx_input_names,
                plan_output_names,
                onnx_output_names,
                atol=verify_atol,
                rtol=verify_rtol,
            )

        sha256 = _file_digest(staged_onnx)
        data_sha256 = _file_digest(staged_data) if staged_data is not None else None
        final_data = (target_path.parent / staged_data.name) if staged_data is not None else None

        if staged_data is not None and final_data is not None:
            os.replace(staged_data, final_data)
        os.replace(staged_onnx, target_path)

    return OnnxArtifact(
        path=target_path,
        data_path=final_data,
        sha256=sha256,
        data_sha256=data_sha256,
        opset_version=opset_version,
        inputs=onnx_input_names,
        outputs=onnx_output_names,
    )
