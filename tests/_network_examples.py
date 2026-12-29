"""Shared loader for the authored networks in examples/networks."""

import json
from pathlib import Path

from typing import Any

import torch

from hndl.docs import contract_value
from hndl.torch import DTYPES
from hndl.types import ROUTE_BLOCK_OP

NETWORKS = Path(__file__).resolve().parents[1] / "examples" / "networks"
DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])


def load(name):
    meta = json.loads((NETWORKS / f"{name}.json").read_text(encoding="utf-8"))
    source = (NETWORKS / f"{name}.hndl").read_text(encoding="utf-8")
    kwargs = {"input_shape": contract_value(meta["input_shape"]),
              "output_shape": contract_value(meta["output_shape"])}
    for key in ("input_dtype", "dtype"):
        if key in meta:
            kwargs[key] = meta[key]
    return source, meta, kwargs


def names():
    return sorted(path.stem for path in NETWORKS.glob("*.hndl"))


def route_id_limits(plan: Any) -> dict[str, int]:
    """Return the upper bound (branch count) for external integer inputs feeding route_ids."""
    limits: dict[str, int] = {}

    def _walk(subplan: Any, input_map: dict[str, str]) -> None:
        for node in subplan.nodes:
            if node.op == ROUTE_BLOCK_OP and node.branches:
                ref = node.inputs.get("route_ids", "")
                if ref.startswith("input:"):
                    ext = input_map.get(ref.removeprefix("input:"))
                    if ext is not None:
                        n_br = len(node.branches)
                        limits[ext] = min(limits.get(ext, n_br), n_br)
                sub_map = {}
                for port, p_ref in node.inputs.items():
                    if port != "route_ids" and p_ref.startswith("input:"):
                        ext = input_map.get(p_ref.removeprefix("input:"))
                        if ext is not None:
                            sub_map[port] = ext
                for branch in node.branches:
                    _walk(branch, sub_map)
            elif node.body is not None:
                sub_map = {}
                for port, p_ref in node.inputs.items():
                    if p_ref.startswith("input:"):
                        ext = input_map.get(p_ref.removeprefix("input:"))
                        if ext is not None:
                            sub_map[port] = ext
                _walk(node.body, sub_map)

    _walk(plan, {name: name for name in plan.inputs})
    return limits


def random_inputs(
    plan: Any,
    device: str | torch.device = "cpu",
    batch_size: int = 2,
    generator: torch.Generator | None = None,
    requires_grad: bool = False,
) -> dict[str, torch.Tensor]:
    """Generate random input tensors matching ``plan.inputs`` for testing and benchmarking.

    Args:
        plan: ResolvedPlan instance describing inputs and their shapes/dtypes.
        device: PyTorch device (str or torch.device).
        batch_size: Batch size to replace the leading batch dimension (default: 2).
        generator: Optional torch.Generator for reproducible random generation.
        requires_grad: Whether generated float tensors should require gradients.

    Returns:
        Dict[str, torch.Tensor] mapping input port names to randomly initialized tensors.
    """
    if isinstance(device, torch.Generator):
        generator = device
        device = "cpu"

    dtype_map = {
        **DTYPES,
        "float64": torch.float64,
    }

    gen_kw = {"generator": generator} if generator is not None else {}
    id_limits = route_id_limits(plan)
    inputs: dict[str, torch.Tensor] = {}
    for name, entry in plan.inputs.items():
        shape = (batch_size, *entry["shape"][1:])
        entry_dtype = entry.get("dtype")
        plan_dtype = getattr(plan, "dtype", "float32")
        dtype_str = entry_dtype or plan_dtype
        torch_dtype = dtype_map.get(dtype_str)
        if torch_dtype is None:
            torch_dtype = getattr(torch, dtype_str, torch.float32)

        if torch_dtype in (torch.int64, torch.int32):
            upper = id_limits.get(name, 8)
            if name in id_limits and upper > 0:
                numel = 1
                for dim in shape:
                    numel *= dim
                vals = torch.randint(0, upper, (numel,), device=device, dtype=torch_dtype, **gen_kw)
                if numel >= upper:
                    vals[:upper] = torch.arange(upper, device=device, dtype=torch_dtype)
                inputs[name] = vals.reshape(shape)
            else:
                inputs[name] = torch.randint(0, upper, shape, device=device, dtype=torch_dtype, **gen_kw)
        elif torch_dtype == torch.bool:
            inputs[name] = torch.randint(0, 2, shape, device=device, dtype=torch.bool, **gen_kw)
        else:
            inputs[name] = torch.randn(
                shape, device=device, dtype=torch_dtype, requires_grad=requires_grad, **gen_kw
            )
    return inputs

