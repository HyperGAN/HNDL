"""Checkpoint sources and architecture providers behind the ``pretrained`` operator.

A source is a local directory holding ``config.json`` and safetensors weights,
a single ``.safetensors`` file plus a ``config.json`` path, ``hf://repo[@revision]``,
or a local ``.pth`` state dict named together with a registered provider. The
architecture comes from the checkpoint's own configuration through
``transformers`` or ``timm``, or — for a ``.pth`` file, which describes no
architecture at all — from a builder the host registered on its ``Registry``.
HNDL never defines network layouts here, and nothing in a checkpoint is
executed as code: ``.pth`` files are read with ``weights_only=True`` after
their ``sha256`` has been verified.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import inspect
import json
from numbers import Integral
import os
from pathlib import Path
from typing import Any

import torch

from .errors import HNDLError
from .operator import SUPPORTED_RANKS
from .registry import Registry
from .types import Immutable


OUTPUTS = ("features", "pooled", "logits", "embeds")
_HF_PREFIX = "hf://"
_STATE_DICT_SUFFIXES = (".pth", ".pt")
_HEX = "0123456789abcdef"
_MAX_LISTED_MODULES = 40


def _fail(message: str) -> None:
    raise HNDLError("E_PRETRAINED", message)


def _require(module_name: str) -> Any:
    try:
        return __import__(module_name)
    except ImportError:
        _fail(f"The pretrained operator needs the optional extra: pip install 'hndl[pretrained]' ({module_name} missing)")


@dataclass(frozen=True)
class Source(Immutable):
    """A resolved checkpoint location."""

    kind: str            # "hf", "directory", "file", or "state_dict"
    location: str        # repo id, directory, safetensors file, or .pth file path
    revision: str        # commit hash for hf; content digest otherwise
    config: dict[str, Any]  # parsed config.json, or {"provider", "sha256"} for a .pth file
    config_path: str     # where config.json was read from ("" for a .pth file)
    provider: str        # "transformers", "timm", or "local"

    @property
    def spec(self):
        return f"{_HF_PREFIX}{self.location}@{self.revision}" if self.kind == "hf" else self.location


def _digest(*parts):
    hasher = sha256()
    for part in parts:
        hasher.update(part.encode("utf-8") if isinstance(part, str) else part)
    return hasher.hexdigest()[:16]


@lru_cache(maxsize=256)
def _memoized_file_sha256(path_str: str, st_size: int, st_mtime_ns: int) -> str:
    hasher = sha256()
    try:
        with open(path_str, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                hasher.update(block)
    except OSError as exc:
        _fail(f"Cannot read checkpoint file {path_str}: {exc}")
    return hasher.hexdigest()


_file_digests = _memoized_file_sha256


def file_sha256(path: str | os.PathLike[str]) -> str:
    """The full hex digest of a file, memoized while its size and mtime hold."""
    path = Path(path)
    try:
        stat = path.stat()
    except OSError as exc:
        _fail(f"Cannot stat checkpoint file {path}: {exc}")
    return _memoized_file_sha256(str(path), stat.st_size, stat.st_mtime_ns)


def _verify_digest(path, expected):
    """Hash the file and compare it with the pinned digest, failing loudly."""
    actual = file_sha256(path)
    if actual != expected:
        _fail(f"{path}: sha256 is {actual}, not the pinned {expected}; the checkpoint file changed")
    return actual


def _provider_for(config):
    if "model_type" in config:
        return "transformers"
    if "architecture" in config:
        return "timm"
    _fail("config.json declares neither a transformers model_type nor a timm architecture")


def _load_config_json(config_file):
    """Read the shared config.json contract before dispatching to a provider."""
    try:
        content = config_file.read_bytes()
        config = json.loads(content.decode("utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        _fail(f"Cannot read config {config_file}: {exc}")
    if not isinstance(config, dict):
        _fail(f"{config_file}: config.json must contain a JSON object")
    for key in ("model_type", "architecture"):
        if key in config and (not isinstance(config[key], str) or not config[key].strip()):
            _fail(f"{config_file}: config.json field {key!r} must be a nonempty string")
    return content, config


def _local_checkpoint_meta(source, config_path, provider):
    """Collect (st_mtime_ns, st_size) metadata for all files relevant to a local checkpoint."""
    p = Path(source).expanduser()
    if provider or p.suffix in _STATE_DICT_SUFFIXES:
        if p.is_file():
            try:
                st = p.stat()
                return (("file", st.st_mtime_ns, st.st_size),)
            except OSError:
                pass
        return ()

    if p.is_dir():
        items = []
        cfg = p / "config.json"
        if cfg.is_file():
            try:
                st = cfg.stat()
                items.append(("config", st.st_mtime_ns, st.st_size))
            except OSError:
                pass
        idx = p / "model.safetensors.index.json"
        if idx.is_file():
            try:
                st = idx.stat()
                items.append((idx.name, st.st_mtime_ns, st.st_size))
            except OSError:
                pass
        try:
            safetensors_files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix == ".safetensors")
            for sf in safetensors_files:
                st = sf.stat()
                items.append((sf.name, st.st_mtime_ns, st.st_size))
        except OSError:
            pass
        return tuple(items)

    if p.is_file() and p.suffix == ".safetensors":
        items = []
        try:
            st = p.stat()
            items.append(("file", st.st_mtime_ns, st.st_size))
        except OSError:
            pass
        if config_path:
            cfg = Path(config_path).expanduser()
            if cfg.is_file():
                try:
                    cst = cfg.stat()
                    items.append(("config", cst.st_mtime_ns, cst.st_size))
                except OSError:
                    pass
        return tuple(items)

    return ()


@lru_cache(maxsize=64)
def _cached_resolve_hf(source, config_path, provider, checksum):
    if config_path:
        _fail("config= applies to local checkpoints; hf:// repositories carry their own config.json")
    if checksum:
        _fail("sha256= pins a local .pth checkpoint; transformers and timm checkpoints record a revision instead")
    repo, _, revision = source[len(_HF_PREFIX):].partition("@")
    if not repo or repo.count("/") != 1:
        _fail(f"hf:// sources are written hf://owner/repo[@revision], got {source!r}")
    hub = _require("huggingface_hub")
    try:
        path = hub.hf_hub_download(repo, "config.json", revision=revision or None)
    except Exception as exc:  # network, auth, missing repo
        _fail(f"Cannot fetch config.json for {repo!r}: {type(exc).__name__}: {exc}")
    # Cache layout: .../snapshots/<commit>/config.json (a symlink into blobs/).
    snapshot = Path(path)
    content, config = _load_config_json(snapshot)
    commit = snapshot.parent.name if snapshot.parent.parent.name == "snapshots" else _digest(content)
    return Source("hf", repo, commit, config, str(snapshot), _provider_for(config))


@lru_cache(maxsize=64)
def _cached_resolve_local(source, config_path, provider, checksum, meta):
    if provider or Path(source).expanduser().suffix in _STATE_DICT_SUFFIXES:
        return _resolve_state_dict(source, config_path, provider, checksum)
    if checksum:
        _fail("sha256= pins a local .pth checkpoint; transformers and timm checkpoints record a revision instead")
    path = Path(source).expanduser()
    if path.is_dir():
        if config_path:
            _fail("config= applies to a bare .safetensors file; a checkpoint directory holds its own config.json")
        config_file = path / "config.json"
        if not config_file.is_file():
            _fail(f"{path} has no config.json; pass a bare .safetensors file with config=")
        config_bytes, config = _load_config_json(config_file)
        parts = [config_bytes]
        idx_file = path / "model.safetensors.index.json"
        if idx_file.is_file():
            parts.append(idx_file.name)
            try:
                parts.append(idx_file.read_bytes())
            except OSError as exc:
                _fail(f"Cannot read index file {idx_file}: {exc}")
        try:
            safetensors_files = sorted(f for f in path.iterdir() if f.is_file() and f.suffix == ".safetensors")
        except OSError as exc:
            _fail(f"Cannot list directory {path}: {exc}")
        for sf in safetensors_files:
            parts.append(sf.name)
            parts.append(file_sha256(sf))
        revision = _digest(*parts)
        return Source("directory", str(path), revision, config, str(config_file), _provider_for(config))
    if path.is_file() and path.suffix == ".safetensors":
        if not config_path:
            _fail("A bare .safetensors file needs config=<path to config.json>; tensors alone do not describe an architecture")
        config_file = Path(config_path).expanduser()
        if not config_file.is_file():
            _fail(f"config file {config_file} does not exist")
        config_bytes, config = _load_config_json(config_file)
        revision = _digest(config_bytes, file_sha256(path))
        return Source("file", str(path), revision, config, str(config_file), _provider_for(config))
    _fail(f"{source!r} is not an hf:// repository, a checkpoint directory, or a .safetensors file")


def resolve_source(
    source: str,
    config_path: str = "",
    provider: str = "",
    checksum: str = "",
) -> Source:
    """Locate a checkpoint and read its configuration without loading weights."""
    if type(source) is not str or not source:
        _fail("source must be a non-empty string: a local path or hf://repo[@revision]")
    if source.startswith(_HF_PREFIX):
        return _cached_resolve_hf(source, config_path, provider, checksum)
    meta = _local_checkpoint_meta(source, config_path, provider)
    return _cached_resolve_local(source, config_path, provider, checksum, meta)


def _resolve_source_cache_clear():
    _cached_resolve_hf.cache_clear()
    _cached_resolve_local.cache_clear()
    _memoized_file_sha256.cache_clear()


def _resolve_source_cache_info():
    return _cached_resolve_local.cache_info()


resolve_source.cache_clear = _resolve_source_cache_clear
resolve_source.cache_info = _resolve_source_cache_info


def _resolve_state_dict(source, config_path, provider, checksum):
    """Pin a local ``.pth`` state dict to a registered architecture provider."""
    if config_path:
        _fail("config= applies to transformers and timm checkpoints; a .pth file names its architecture with provider=")
    if not provider:
        _fail(f"{source!r} is a bare state dict and describes no architecture; "
              "pass provider=<name registered with registry.pretrained_provider(...)>")
    path = Path(source).expanduser()
    if path.suffix not in _STATE_DICT_SUFFIXES:
        _fail(f"provider= loads a local state dict; {source!r} does not end in {' or '.join(_STATE_DICT_SUFFIXES)}")
    if not path.is_file():
        _fail(f"{path} does not exist")
    if not checksum:
        _fail(f"{path} needs sha256=<64 hex characters>; a local checkpoint is only loaded when its digest is pinned "
              f"(its digest today is {file_sha256(path)})")
    if len(checksum) != 64 or any(character not in _HEX for character in checksum):
        _fail(f"sha256 must be 64 lowercase hex characters, got {checksum!r}")
    # Resolution verifies the pinned digest, so a restored plan whose file changed fails here.
    digest = _verify_digest(path, checksum)
    provider_build(provider)
    return Source("state_dict", str(path), digest[:16], {"provider": provider, "sha256": digest}, "", "local")


def unverified_state_dict_source(source, provider, checksum, revision):
    """Rebuild a ``.pth`` source from concrete plan arguments without touching the file.

    The allocation-free meta probe needs only the architecture; the digest was
    verified when the plan resolved and is verified again before any weights
    are read, so the probe never hashes or opens the checkpoint.
    """
    provider_build(provider)
    return Source("state_dict", str(Path(source).expanduser()), revision,
                  {"provider": provider, "sha256": checksum}, "", "local")


def provider_build(name):
    """The trusted builder registered for ``name`` on the active registry."""
    from .registry import Registry
    registry = Registry.active()
    build = registry.pretrained_builder(name) if registry is not None else None
    if build is None:
        known = ", ".join(registry.pretrained_providers) if registry is not None else ""
        _fail(f"No pretrained provider named {name!r} is registered{' (known: ' + known + ')' if known else ''}; "
              "register one with registry.pretrained_provider(name, build) and pass that registry to resolve/build")
    return build


def provider_readout(provider, name):
    """The trusted readout callable the active registry binds to ``provider``."""
    from .registry import Registry
    registry = Registry.active()
    readouts = registry.pretrained_readouts(provider) if registry is not None else {}
    readout = readouts.get(name)
    if readout is None:
        known = ", ".join(sorted(readouts)) or "(none)"
        _fail(f"Pretrained provider {provider!r} has no readout named {name!r} (registered: {known}); "
              "register one with registry.pretrained_provider(name, build, readouts={\"<name>\": fn}) "
              "or registry.pretrained_readout(provider, name, fn)")
    return readout


def provider_shape_fn(name: str):
    """The optional shape_fn registered for ``name`` on the active registry."""
    registry = Registry.active()
    if registry is None:
        return None
    getter = getattr(registry, "pretrained_shape_fn", None)
    if getter is not None:
        return getter(name)
    return getattr(registry, "_pretrained_shape_fns", {}).get(name)


def provider_contract(name: str):
    """The contract registered for ``name`` on the active registry."""
    registry = Registry.active()
    if registry is None:
        return "tensor"
    getter = getattr(registry, "pretrained_contract", None)
    if getter is not None:
        return getter(name)
    return getattr(registry, "_pretrained_contracts", {}).get(name, "tensor")


def _invoke_shape_fn(shape_fn, input_shape, output="features", layer="", readout="", layers=()):
    """Invoke provider shape_fn callback supporting flexible positional or keyword signatures."""
    kwargs = {"output": output, "layer": layer, "readout": readout, "layers": layers}
    try:
        sig = inspect.signature(shape_fn)
    except (ValueError, TypeError):
        sig = None

    if sig is not None:
        params = list(sig.parameters.values())
        has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        pos_params = [p for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        positional = [input_shape]
        consumed = {pos_params[0].name} if pos_params else set()
        for index, parameter in enumerate(pos_params[1:], 1):
            if parameter.kind == inspect.Parameter.POSITIONAL_ONLY:
                if parameter.name in kwargs:
                    value = kwargs[parameter.name]
                elif index == 1:
                    value = output
                    consumed.add("output")
                elif parameter.default is not inspect.Parameter.empty:
                    value = parameter.default
                else:
                    break
                positional.append(value)
                consumed.add(parameter.name)
            elif index == 1 and parameter.name not in kwargs:
                # Preserve the legacy (shape, arbitrary_output_name) callback.
                positional.append(output)
                consumed.update((parameter.name, "output"))
            else:
                break
        accepted_kwargs = {
            key: value for key, value in kwargs.items()
            if key not in consumed and (has_var_keyword or (
                key in sig.parameters and sig.parameters[key].kind != inspect.Parameter.POSITIONAL_ONLY))
        }
        return shape_fn(*positional, **accepted_kwargs)

    return shape_fn(input_shape, **kwargs)


@dataclass(frozen=True)
class Contract(Immutable):
    """What the wrapped model consumes."""

    kind: str                 # "ids", "pixels", or "tensor" (a provider model, contract unknown)
    channels: object = None   # for pixels
    image_size: object = None  # (H, W) for pixels when the architecture fixes it


def _load_safetensors_state(location: str) -> dict[str, torch.Tensor]:
    _require("safetensors")
    from safetensors.torch import load_file
    try:
        return load_file(location)
    except Exception as exc:
        _fail(f"Cannot load weights from {location}: {exc}")


@contextmanager
def _loading_weights(source):
    """Translate optional library errors at the point of materialization."""
    try:
        yield
    except HNDLError:
        raise
    except Exception as exc:
        _fail(f"Cannot load weights from {source.spec}: {type(exc).__name__}: {exc}")


class TransformersProvider(Immutable):
    name = "transformers"
    _heads = ("AutoModelForCausalLM", "AutoModelForImageClassification",
              "AutoModelForSequenceClassification", "AutoModelForMaskedLM")

    def __init__(self, source, output, component):
        self.source, self.output, self.component = source, output, component
        transformers = _require("transformers")
        self.transformers = transformers
        try:
            self.config = transformers.AutoConfig.from_pretrained(source.config_path)
        except Exception as exc:
            _fail(f"Cannot load transformers config {source.config_path}: {exc}")
        towers = [name for name in ("vision", "text") if hasattr(self.config, f"{name}_config")]
        if towers and not component:
            _fail(f"{source.location} has {' and '.join(towers)} towers; pass component=\"vision\" or component=\"text\"")
        if component and component not in towers:
            _fail(f"component must be one of {towers or ['(none)']} for {source.location}, got {component!r}")
        self.tower = getattr(self.config, f"{component}_config") if component else self.config
        if output not in OUTPUTS and not output.isidentifier():
            _fail(f"output must be one of {', '.join(OUTPUTS)} or an output attribute name, got {output!r}")

    def contract(self):
        image_size = getattr(self.tower, "image_size", None)
        channels = getattr(self.tower, "num_channels", 3)
        if image_size is not None and getattr(self.tower, "vocab_size", None) is None or self.component == "vision":
            size = image_size if isinstance(image_size, (tuple, list)) else (image_size, image_size)
            if len(size) != 2 or any(type(d) is not int or d <= 0 for d in (channels, *size)):
                _fail(f"{self.source.config_path}: invalid num_channels or image_size for a vision checkpoint")
            return Contract("pixels", channels, tuple(size))
        return Contract("ids")

    def _class(self):
        transformers = self.transformers
        if self.component:
            prefix = type(self.config).__name__.removesuffix("Config")
            suffix = "WithProjection" if self.output == "embeds" else ""
            name = f"{prefix}{self.component.capitalize()}Model{suffix}"
            cls = getattr(transformers, name, None)
            if cls is None:
                _fail(f"transformers has no {name}; output={self.output!r} is unavailable for this component")
            return cls, None
        if self.output == "logits":
            for name in self._heads:
                auto = getattr(transformers, name)
                try:
                    if type(self.config) in auto._model_mapping:
                        return auto, name
                except Exception:
                    continue
            _fail(f"No transformers head with logits is registered for model_type {self.config.model_type!r}")
        if self.output == "embeds":
            _fail("output=\"embeds\" needs a projection model; use component=\"vision\" or \"text\" on a CLIP-style checkpoint")
        return transformers.AutoModel, "AutoModel"

    def _from_config(self, cls):
        config = self.tower if self.component else self.config
        # Auto classes dispatch with from_config; concrete tower classes take the config directly.
        return cls.from_config(config) if hasattr(cls, "from_config") else cls(config)

    def instantiate(self, weights):
        cls, _ = self._class()
        if not weights:
            return self._from_config(cls)
        with _loading_weights(self.source):
            if self.source.kind == "file":
                model = self._from_config(cls)
                self._load_safetensors(model)
                return model
            kwargs = {"revision": self.source.revision} if self.source.kind == "hf" else {}
            # Load on CPU and let the backend move the module. Transformers
            # may initialize missing tensors and only warn, even on success.
            with torch.device("cpu"):
                model, report = cls.from_pretrained(self.source.location, output_loading_info=True, **kwargs)
            for field in ("mismatched_keys", "error_msgs"):
                if report.get(field):
                    _fail(f"{self.source.spec}: {field} {list(report[field])[:5]}")
            self._check_keys(model, report["missing_keys"], report["unexpected_keys"])
            return model

    def _load_safetensors(self, model):
        state = _load_safetensors_state(self.source.location)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if hasattr(model, "tie_weights"):
            model.tie_weights()
        self._check_keys(model, missing, unexpected)

    def _check_keys(self, model, missing, unexpected):
        if missing:
            # A tied alias can be absent only if another name for the same
            # tensor was loaded. Missing the entire group leaves random state.
            state = model.state_dict(keep_vars=True)
            missing = set(missing)
            loaded = {id(value) for key, value in state.items() if key not in missing}
            missing = [key for key in missing if key not in state or id(state[key]) not in loaded]
        if unexpected and not missing and self.output != "logits":
            unexpected = set(unexpected) - self._checkpoint_keys()
        if missing or unexpected:
            _fail(f"{self.source.spec}: missing keys {sorted(missing)[:5]}, unexpected keys {sorted(unexpected)[:5]}")

    def _checkpoint_keys(self):
        """Recognize unused towers or task heads without permitting arbitrary extra keys."""
        if self.component:
            auto = self.transformers.AutoModel
        else:
            declared = getattr(self.config, "architectures", None)
            if not declared:
                return set()
            # Select only a registered library class, never import a class
            # named by checkpoint data. Match the full declared architecture.
            for name in self._heads:
                auto = getattr(self.transformers, name)
                mapping = auto._model_mapping
                if type(self.config) in mapping and mapping[type(self.config)].__name__ in declared:
                    break
            else:
                return set()
        with torch.device("meta"):
            full = auto.from_config(self.config, trust_remote_code=False)
            keys = set(full.state_dict())
            if self.component:
                # Older CLIP checkpoints saved both towers' position IDs.
                # Transformers 4 can report the unused tower's buffer even
                # though it is now registered as non-persistent.
                keys.update(name for name, _ in full.named_buffers() if name.endswith(".position_ids"))
            return keys

    def select(self, result):
        embeds = {"vision": "image_embeds", "text": "text_embeds"}.get(self.component, "embeds")
        attribute = {"features": "last_hidden_state", "pooled": "pooler_output", "logits": "logits",
                     "embeds": embeds}.get(self.output, self.output)
        value = getattr(result, attribute, None) if not isinstance(result, dict) else result.get(attribute)
        if value is None:
            available = [key for key in (result.keys() if hasattr(result, "keys") else []) if getattr(result, key, None) is not None]
            _fail(f"Output {self.output!r} ({attribute}) is not produced by this model; available: {available}")
        return value

    def call(self, model, x, kind):
        return model(**{"input_ids" if kind == "ids" else "pixel_values": x})


class TimmProvider(Immutable):
    name = "timm"

    def __init__(self, source, output, component=""):
        self.source, self.output = source, output
        if component:
            _fail("component= applies to multi-tower transformers checkpoints, not timm models")
        if output not in ("features", "pooled", "logits"):
            _fail(f"timm checkpoints support output features, pooled, or logits, got {output!r}")
        self.timm = _require("timm")
        self.architecture = source.config.get("architecture", "")
        pretrained_cfg = source.config.get("pretrained_cfg", {})
        if not isinstance(pretrained_cfg, dict):
            _fail(f"{source.config_path}: pretrained_cfg must be an object")
        size = pretrained_cfg.get("input_size", (3, 224, 224))
        if not isinstance(size, (tuple, list)) or len(size) != 3 or any(type(d) is not int or d <= 0 for d in size):
            _fail(f"{source.config_path}: pretrained_cfg.input_size must be three positive integers")
        self.input_size = tuple(size)
        self.num_classes = source.config.get("num_classes", pretrained_cfg.get("num_classes"))

    def contract(self):
        return Contract("pixels", self.input_size[0], tuple(self.input_size[1:]))

    def instantiate(self, weights):
        kwargs = {} if self.num_classes is None else {"num_classes": self.num_classes}
        if not weights or self.source.kind == "file":
            model = self.timm.create_model(self.architecture, pretrained=False, **kwargs)
            if not weights:
                return model
            with _loading_weights(self.source):
                state = _load_safetensors_state(self.source.location)
                missing, unexpected = model.load_state_dict(state, strict=False)
                if missing or unexpected:
                    _fail(f"{self.source.location}: missing keys {sorted(missing)[:5]}, unexpected keys {sorted(unexpected)[:5]}")
            return model
        with _loading_weights(self.source), torch.device("cpu"):
            _require("safetensors")
            if self.source.kind == "hf":
                model_name = f"hf-hub:{self.source.location}"
                if self.source.revision:
                    model_name = f"{model_name}@{self.source.revision}"
                return self.timm.create_model(model_name, pretrained=True, **kwargs)
            # Tell timm the local checkpoint's class count as well as the
            # model's. Otherwise it may discard a perfectly matching head.
            overlay = {"file": str(Path(self.source.location) / "model.safetensors"), **kwargs}
            return self.timm.create_model(self.architecture, pretrained=True, **kwargs, pretrained_cfg_overlay=overlay)

    def select(self, result):
        return result

    def call(self, model, x, kind):
        if self.output == "logits":
            return model(x)
        features = model.forward_features(x)
        if self.output == "features":
            return features
        return model.forward_head(features, pre_logits=True)


class _Captured(BaseException):
    """Unwinds a forward pass once the requested submodule has produced its output."""

    def __init__(self, value):
        super().__init__()
        self.value = value


def submodule(model, name, location):
    """The submodule at a dotted ``named_modules()`` path, or an ``E_PRETRAINED`` failure."""
    try:
        return model.get_submodule(name)
    except AttributeError:
        available = [candidate for candidate, _ in model.named_modules() if candidate]
        listed = ", ".join(available[:_MAX_LISTED_MODULES]) or "(none)"
        more = f", ... ({len(available)} submodules)" if len(available) > _MAX_LISTED_MODULES else ""
        _fail(f"{location} has no submodule {name!r}; available: {listed}{more}")


def capture_layer(model, name, x, location, target=None):
    """Run ``model(x)`` and return the named submodule's output, stopping there."""
    target = target if target is not None else submodule(model, name, location)

    def hook(module, inputs, output):
        raise _Captured(output)

    handle = target.register_forward_hook(hook)
    try:
        model(x)
    except _Captured as captured:
        value = captured.value
    else:
        _fail(f"{location}: submodule {name!r} did not run during the forward pass")
    finally:
        handle.remove()
    if not isinstance(value, torch.Tensor):
        _fail(f"{location}: submodule {name!r} returns {type(value).__name__}, not a tensor")
    return value


def capture_layers(model, names, x, location, targets=None):
    """Run ``model(x)`` once and return every named submodule's output, in order.

    One pass, one hook per requested submodule, and the pass unwinds as soon as
    the last requested submodule has produced its output, so the unused tail of
    the network never runs. Every captured tensor is cloned: an
    ``nn.ReLU(inplace=True)`` --- torchvision's ResNets use them --- or a
    residual ``+=`` further along the pass writes through the same storage, so
    an uncloned capture would hand back the overwritten values, and fail with a
    version-counter error wherever autograd had saved that tensor. The clone is
    differentiable, so gradients and second derivatives still reach the input.
    A submodule that runs twice before the pass stops fails rather than
    silently returning one of its calls.
    """
    targets = targets if targets is not None else {name: submodule(model, name, location) for name in names}
    captured = {}
    handles = []

    def hook_for(name):
        def hook(module, inputs, output):
            if name in captured:
                _fail(f"{location}: submodule {name!r} runs more than once in the captured part of the forward "
                      "pass, so layers= cannot say which of its outputs it means; name a submodule that runs "
                      "once, such as the block that contains it")
            if not isinstance(output, torch.Tensor):
                _fail(f"{location}: submodule {name!r} returns {type(output).__name__}, not a tensor")
            captured[name] = output.clone()
            if len(captured) == len(targets):
                raise _Captured(None)
        return hook

    try:
        for name, target in targets.items():
            handles.append(target.register_forward_hook(hook_for(name)))
        try:
            model(x)
        except _Captured:
            pass
    finally:
        for handle in handles:
            handle.remove()
    missing = [name for name in names if name not in captured]
    if missing:
        _fail(f"{location}: submodule(s) {', '.join(repr(name) for name in missing)} did not run during the "
              "forward pass")
    return tuple(captured[name] for name in names)


def call_readout(model, readout, name, x, location):
    """Run a host-registered readout and require exactly one tensor back."""
    value = readout(model, x)
    if not isinstance(value, torch.Tensor):
        _fail(f"{location}: readout {name!r} returned {type(value).__name__}, not a tensor; a readout must return "
              "one tensor — combine several with torch.cat or torch.stack inside the readout, or register one "
              "readout per tensor you need")
    return value


class LocalProvider:
    """A ``.pth`` state dict loaded into an architecture the host registered."""

    name = "local"

    def __init__(self, source, output, component, layer, readout="", layers=()):
        self.source, self.layer, self.readout, self.layers = source, layer, readout, tuple(layers)
        if component:
            _fail("component= applies to multi-tower transformers checkpoints, not provider checkpoints")
        selected = [(name, value) for name, value in
                    (("layer", layer), ("readout", readout), ("layers", self.layers)) if value]
        if len(selected) > 1:
            rendered = " and ".join(f"{name}={value!r}" for name, value in selected)
            _fail(f"{rendered} {'both' if len(selected) == 2 else 'all'} say what the node returns; "
                  "pass one of them")
        if output != "features":
            _fail(f'provider checkpoints take an intermediate tensor with layer="<dotted submodule path>", '
                  f'layers=("<path>", "<path>") or readout="<registered readout>"; output={output!r} applies '
                  "to transformers and timm checkpoints")
        if any(not name for name in self.layers):
            _fail("layers= entries are dotted named_modules() paths; an empty entry names nothing")
        duplicates = sorted({name for name in self.layers if self.layers.count(name) > 1})
        if duplicates:
            _fail(f"layers= names {', '.join(repr(name) for name in duplicates)} more than once; each entry is "
                  "one output of the node, in order")
        self.build = provider_build(source.config["provider"])
        self.read = provider_readout(source.config["provider"], readout) if readout else None
        self._contract = provider_contract(source.config["provider"])
        self.shape_fn = provider_shape_fn(source.config["provider"])

    def contract(self):
        contract = self._contract
        if isinstance(contract, Contract):
            return contract
        return Contract(contract)

    def instantiate(self, weights):
        model = self.build()
        if not isinstance(model, torch.nn.Module):
            _fail(f"Pretrained provider {self.source.config['provider']!r} returned "
                  f"{type(model).__name__}, not an nn.Module")
        if weights:
            path = Path(self.source.location)
            _verify_digest(path, self.source.config["sha256"])
            # weights_only=True: tensors and plain containers, never arbitrary pickled objects.
            try:
                state = torch.load(path, map_location="cpu", weights_only=True)
            except Exception as exc:
                _fail(f"Cannot load weights from {path}: {exc}")
            if not isinstance(state, dict):
                _fail(f"{path} holds {type(state).__name__}, not a state_dict mapping names to tensors")
            try:
                model.load_state_dict(state, strict=True)
            except RuntimeError as exc:
                _fail(f"{path} does not fit provider {self.source.config['provider']!r}: {exc}")
        targets = {name: submodule(model, name, self.source.location)
                   for name in (self.layer, *self.layers) if name}
        model._hndl_targets = targets
        return model

    def select(self, result):
        return result

    def call(self, model, x, kind):
        if self.readout:
            return call_readout(model, self.read, self.readout, x, self.source.location)
        targets = getattr(model, "_hndl_targets", None)
        if self.layers:
            sub_targets = {name: targets[name] for name in self.layers} if targets else None
            return capture_layers(model, self.layers, x, self.source.location, targets=sub_targets)
        if not self.layer:
            return model(x)
        sub_target = targets.get(self.layer) if targets else None
        return capture_layer(model, self.layer, x, self.source.location, target=sub_target)


def provider_for(source, output, component, layer="", readout="", layers=()):
    if source.provider == "local":
        return LocalProvider(source, output, component, layer, readout, layers)
    if layer or layers:
        _fail("layer= and layers= name submodules of a provider checkpoint; transformers and timm checkpoints "
              "select output=")
    if readout:
        _fail("readout= names a readout the host registered with a provider checkpoint's builder; "
              "transformers and timm checkpoints select output=")
    if source.provider == "timm":
        return TimmProvider(source, output, component)
    return TransformersProvider(source, output, component)


def output_shape(source_key, config_path, output, component, input_shape, provider="", checksum="", layer="",
                 readout=""):
    """Trace the wrapped model on the meta device to learn its output shape."""
    return _traced(source_key, config_path, output, component, input_shape, provider, checksum, layer,
                   readout, ())[0]


def output_shapes(source_key, config_path, output, component, input_shape, provider="", checksum="", layers=()):
    """One meta-device trace of the whole model, one shape per entry of ``layers``."""
    return _traced(source_key, config_path, output, component, input_shape, provider, checksum, "", "",
                   tuple(layers))


def _traced(source_key, config_path, output, component, input_shape, provider, checksum, layer, readout, layers):
    # The builder and readout are part of the cache key: two registries may bind the same names.
    build = provider_build(provider) if provider else None
    read = provider_readout(provider, readout) if provider and readout else None
    shape_fn = provider_shape_fn(provider) if provider else None
    source = resolve_source(source_key, config_path, provider, checksum)
    return _traced_output_shapes(source_key, config_path, output, component, input_shape, provider, checksum, layer,
                                 readout, layers, build, read, source.revision, shape_fn)


def _normalize_callback_shapes(raw, batch, count):
    """Validate every output before the solver binds any ports."""
    nested = isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], (list, tuple, torch.Tensor))
    results = raw if nested else (raw,)
    if len(results) != count:
        raise ValueError(f"expected {count} output shapes, got {len(results)}")
    shapes = []
    for index, shape in enumerate(results):
        if isinstance(shape, torch.Tensor):
            shape = shape.shape
        if not isinstance(shape, (list, tuple)) or len(shape) not in SUPPORTED_RANKS:
            raise ValueError(f"output {index} must be a shape including the batch axis")
        for axis, dim in enumerate(shape):
            if axis == 0 and ((isinstance(dim, str) and dim in ("B", batch)) or dim is batch is None):
                continue
            if isinstance(dim, bool) or not isinstance(dim, Integral) or dim <= 0:
                raise ValueError(f"output {index} axis {axis} must be a positive integer")
        # As in a meta trace, a concrete example batch never fixes the graph batch.
        shapes.append((batch, *(int(dim) for dim in shape[1:])))
    return tuple(shapes)


@lru_cache(maxsize=256)
def _traced_output_shapes(source_key, config_path, output, component, input_shape, provider_name, checksum, layer,
                          readout, layers, build, read, revision="", shape_fn=None):
    source = resolve_source(source_key, config_path, provider_name, checksum)
    provider = provider_for(source, output, component, layer, readout, layers)
    kind = provider.contract().kind
    fn = shape_fn if shape_fn is not None else (provider_shape_fn(provider_name) if provider_name else None)
    if fn is not None:
        try:
            raw = _invoke_shape_fn(fn, input_shape, output=output, layer=layer, readout=readout, layers=layers)
            return _normalize_callback_shapes(raw, input_shape[0], len(layers) or 1)
        except HNDLError:
            raise
        except Exception as exc:
            through = (f" through readout {readout!r}" if readout
                       else f" through layers {list(layers)}" if layers else "")
            _fail(f"{source.location}: shape_fn failed for input shape {list(input_shape)}{through}: "
                  f"{type(exc).__name__}: {exc}")

    with torch.device("meta"):
        try:
            model = provider.instantiate(weights=False)
            model.eval()
            dtype = torch.long if kind == "ids" else torch.float32
            probe = torch.zeros((2, *input_shape[1:]), dtype=dtype)
            result = provider.select(provider.call(model, probe, kind))
        except HNDLError:
            raise
        except Exception as exc:
            through = (f" through readout {readout!r}" if readout
                       else f" through layers {list(layers)}" if layers else "")
            _fail(f"{source.location}: the checkpoint's model cannot consume input shape {list(input_shape)}{through}: "
                  f"{type(exc).__name__}: {exc}")
    results = result if layers else (result,)
    if any(not isinstance(value, torch.Tensor) for value in results):
        _fail(f"{source.location}: output {output!r} is not a tensor")
    # The trace fixes the non-batch dimensions; the batch entry passes through
    # unchanged, so a node fed a "2*B" tensor reports "2*B" outputs.
    return tuple((input_shape[0], *tuple(int(dimension) for dimension in value.shape[1:])) for value in results)


output_shape.cache_clear = output_shapes.cache_clear = _traced_output_shapes.cache_clear
output_shape.cache_info = output_shapes.cache_info = _traced_output_shapes.cache_info


def is_offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "") not in ("", "0")
