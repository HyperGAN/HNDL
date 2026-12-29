"""Every authored network in examples/networks resolves, builds, runs, and round-trips."""

import json

import pytest
import torch

from hndl import ResolvedPlan, resolve
from hndl.docs import contract_value
from hndl.torch import DTYPES, build, parameter_counts
from tests._network_examples import DEVICES, NETWORKS, load, names


def test_every_network_has_a_complete_sidecar():
    assert names(), "examples/networks is empty"
    for name in names():
        meta = json.loads((NETWORKS / f"{name}.json").read_text(encoding="utf-8"))
        for key in ("title", "description", "input_shape", "output_shape", "reference"):
            assert meta.get(key), f"{name}.json lacks {key}"


@pytest.mark.parametrize("name", names())
def test_network_resolves_and_round_trips(name):
    source, meta, kwargs = load(name)
    plan = resolve(source, **kwargs)
    expected = contract_value(meta["output_shape"])
    if isinstance(expected, dict):
        assert {name: entry["shape"] for name, entry in plan.outputs.items()} == expected
    else:
        assert tuple(plan.output_shape) == expected
    assert ResolvedPlan.from_json(plan.to_json()).semantic_digest == plan.semantic_digest
    if meta.get("parameters") is not None:
        counts = parameter_counts(plan, unique=True)
        assert sum(counts.values()) == meta["parameters"], f"{name}: {sum(counts.values()):,} parameters"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", names())
def test_network_builds_and_runs(name, device):
    source, meta, kwargs = load(name)
    plan = resolve(source, **kwargs)
    model = build(plan, device=device, initialization_seed=1)
    inputs = {}
    for port_name, entry in plan.inputs.items():
        shape = (2, *entry["shape"][1:])
        if entry["dtype"] in ("int64", "int32"):
            inputs[port_name] = torch.randint(0, 8, shape, device=device, dtype=getattr(torch, entry["dtype"]))
        elif entry["dtype"] == "bool":
            inputs[port_name] = torch.randint(0, 2, shape, device=device, dtype=torch.bool)
        else:
            inputs[port_name] = torch.randn(shape, device=device, dtype=DTYPES[plan.dtype], requires_grad=True)
    outputs = model(**inputs)
    assert set(outputs) == set(plan.outputs)
    for port_name, entry in plan.outputs.items():
        assert tuple(outputs[port_name].shape) == (2, *entry["shape"][1:])
        assert outputs[port_name].isfinite().all()
    sum(output.float().square().mean() for output in outputs.values()).backward()
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable and all(p.grad is not None for p in trainable)
    if meta.get("parameters") is not None:
        assert sum(p.numel() for p in model.parameters()) == meta["parameters"]
