from pathlib import Path
import subprocess
import sys

from hndl import Registry, resolve
from hndl.__main__ import _load_plan, main
from hndl._inspection import InspectionRegistry
from tests._network_examples import load, names


RECIPES = Path(__file__).resolve().parents[1] / "examples" / "networks"


def test_static_catalog_matches_runtime():
    from hndl.operators._activations import ACTIVATION_NAMES
    from hndl.operators.feed_forward import ACTIVATIONS

    assert ACTIVATION_NAMES == tuple(ACTIVATIONS)
    registry = InspectionRegistry()
    runtime = Registry.builtins()
    assert set(registry.aliases) == set(runtime.aliases)
    for alias in runtime.aliases:
        schema, op = registry.get(alias), runtime.get(alias)
        for attr in ("key", "args", "inputs", "outputs", "init_symbols", "init_shapes", "examples"):
            assert getattr(schema, attr) == getattr(op, attr), (alias, attr)
    for name in names():
        source, _, kwargs = load(name)
        plan = _load_plan(RECIPES / f"{name}.hndl")
        eager = resolve(source, **kwargs)
        assert plan.semantic_digest == eager.semantic_digest
        assert plan.profile() == eager.profile()


def test_static_profile_constructs_real_parameters_for_ties():
    registry = InspectionRegistry()
    plan = resolve('linear(8, name="a"); linear(8, tie={"weight":"a.weight"})', input_shape=("B", 8),
                   output_shape=("B", 8), registry=registry)
    assert plan.profile().total_parameters == 80


def test_cold_profile_resolves_builtin_ties_without_torch():
    code = """
import sys
from hndl import resolve
from hndl._inspection import InspectionRegistry

reg = InspectionRegistry()
cases = [
    ('linear(8, name="a"); linear(8, tie={"weight": "a.weight"})', ("B", 8), ("B", 8), None, 80, 80),
    ('rms_norm(name="a"); rms_norm(tie="a")', ("B", 4, 16), ("B", 4, 16), None, 16, 16),
    (
        'e = embedding(32, 8, name="e"); linear(e, 32, bias=False, tie={"weight": "e.weight"})',
        ("B", 4), ("B", 4, 32), "int64", 256, 256,
    ),
    (
        'a = transformer_block(x, 2, name="a"); transformer_block(a, 2, tie={"attn.*": "a.attn.*"})',
        ("B", 4, 8), ("B", 4, 8), None, None, None,
    ),
    (
        'a = moe(x, 4, 8, top_k=2, name="a"); moe(a, 4, 8, top_k=2, tie="a")',
        ("B", 4, 8), ("B", 4, 8), None, None, None,
    ),
]
for src, ish, osh, idt, exp_total, exp_active in cases:
    kw = {"input_dtype": idt} if idt is not None else {}
    plan = resolve(src, input_shape=ish, output_shape=osh, registry=reg, **kw)
    prof = plan.profile()
    if exp_total is not None:
        assert prof.total_parameters == exp_total
    if exp_active is not None:
        assert prof.active_parameters == exp_active
assert "torch" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_cold_cli_skips_torch_and_device_has_a_diagnostic(capsys):
    subprocess.run([sys.executable, "-c",
                    "from hndl.__main__ import main; import sys;"
                    "assert main(['check', sys.argv[1]]) == 0; assert 'torch' not in sys.modules", str(RECIPES)],
                   check=True, stdout=subprocess.DEVNULL)
    args = ["inspect", str(RECIPES / "mlp.hndl"), "--profile", "--device"]
    assert main([*args, "cpu"]) == 0
    assert "Deprecated" in capsys.readouterr().err
    assert main([*args, "nonsense"]) != 0
    assert "unknown device" in capsys.readouterr().err
