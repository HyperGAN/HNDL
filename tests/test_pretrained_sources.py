"""Checkpoint validation without optional libraries or network access."""

import json
from types import SimpleNamespace

import pytest
from torch import nn

from hndl import HNDLError, resolve
from hndl import pretrained as sources


@pytest.mark.parametrize("config", [
    42, None, True, "model_type", ["architecture"], {},
    {"model_type": 123}, {"model_type": None}, {"model_type": ["gpt2"]},
    {"model_type": "  "}, {"architecture": False}, {"architecture": ""},
    {"model_type": "gpt2", "architecture": []},
])
def test_invalid_checkpoint_configuration(tmp_path, config):
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(HNDLError, match=r"E_PRETRAINED.*config\.json"):
        sources.resolve_source(str(tmp_path))


def test_invalid_config_uses_same_checks_for_file_and_hub(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text('{"architecture": null}')
    weights = tmp_path / "model.safetensors"
    weights.touch()
    with pytest.raises(HNDLError, match="E_PRETRAINED.*architecture"):
        sources.resolve_source(str(weights), config_path=str(config))
    hub = SimpleNamespace(hf_hub_download=lambda *args, **kwargs: str(config))
    monkeypatch.setattr(sources, "_require", lambda name: hub)
    with pytest.raises(HNDLError, match="E_PRETRAINED.*architecture"):
        sources.resolve_source("hf://example/invalid-config")


def test_unrecognized_transformers_config_is_a_pretrained_error(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text('{"model_type": "unknown_model"}')

    def reject(path):
        raise ValueError("unknown model type")

    library = SimpleNamespace(AutoConfig=SimpleNamespace(from_pretrained=reject))
    monkeypatch.setattr(sources, "_require", lambda name: library)
    with pytest.raises(HNDLError, match="E_PRETRAINED.*unknown model type"):
        resolve(f'pretrained("{tmp_path}")', input_shape=("B", 5), output_shape=("B", 5, 8), input_dtype="int64")


@pytest.mark.parametrize("size", [[], [8], [8, False], -1])
def test_transformers_vision_config_requires_image_dimensions(tmp_path, monkeypatch, size):
    (tmp_path / "config.json").write_text('{"model_type": "vit"}')
    config = SimpleNamespace(image_size=size, num_channels=3)
    library = SimpleNamespace(AutoConfig=SimpleNamespace(from_pretrained=lambda path: config))
    monkeypatch.setattr(sources, "_require", lambda name: library)
    with pytest.raises(HNDLError, match="E_PRETRAINED.*image_size"):
        sources.provider_for(sources.resolve_source(str(tmp_path)), "features", "").contract()


@pytest.mark.parametrize("cfg", [None, [], {"input_size": []}, {"input_size": 224}, {"input_size": [3, "x", 4]}])
def test_timm_config_requires_image_dimensions(tmp_path, monkeypatch, cfg):
    (tmp_path / "config.json").write_text(json.dumps({"architecture": "resnet18", "pretrained_cfg": cfg}))
    monkeypatch.setattr(sources, "_require", lambda name: SimpleNamespace())
    with pytest.raises(HNDLError, match="E_PRETRAINED.*pretrained_cfg"):
        sources.provider_for(sources.resolve_source(str(tmp_path)), "features", "")


@pytest.mark.parametrize("field", ["missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"])
def test_transformers_hub_load_checks_pinned_revision_and_report(monkeypatch, field):
    calls = []

    def load(location, **kwargs):
        calls.append((location, kwargs))
        model = nn.Linear(2, 2)
        report = {"missing_keys": [], "unexpected_keys": [], field: ["weight"]}
        return (model, report) if kwargs.get("output_loading_info") else model

    library = SimpleNamespace(AutoConfig=SimpleNamespace(from_pretrained=lambda path: SimpleNamespace()),
                              AutoModel=SimpleNamespace(from_pretrained=load))
    monkeypatch.setattr(sources, "_require", lambda name: library)
    source = sources.Source("hf", "example/test", "pinned", {"model_type": "test"}, "config.json", "transformers")
    provider = sources.TransformersProvider(source, "features", "")
    with pytest.raises(HNDLError, match="E_PRETRAINED.*example/test.*weight"):
        provider.instantiate(weights=True)
    assert calls == [("example/test", {"revision": "pinned", "output_loading_info": True})]


@pytest.mark.parametrize("kind", ["hf", "directory"])
def test_timm_unreadable_checkpoint_is_a_pretrained_error(monkeypatch, kind):
    def fail(*args, **kwargs):
        raise FileNotFoundError("model.safetensors")

    monkeypatch.setattr(sources, "_require", lambda name: SimpleNamespace(create_model=fail))
    source = sources.Source(kind, "example/test", "pinned", {"architecture": "resnet18"}, "config.json", "timm")
    with pytest.raises(HNDLError, match="E_PRETRAINED.*example/test.*model.safetensors"):
        sources.TimmProvider(source, "logits").instantiate(weights=True)
