import pytest

from hndl import HNDLError, ResolvedPlan, resolve


SHAPES = {"input_shape": ("B", 4, 3, 3), "output_shape": ("B", 4, 3, 3)}
BLOCK = """\
EXPANSION = 2 + 2
def convnext(h, c, expansion=EXPANSION, residual_scale=0.33):
    b = conv(h, c, kernel_size=7, padding=3, groups=c, name="dw")
    b = group_norm(b, 1, affine=False, name="ln")
    b = conv(b, c * expansion, kernel_size=1, name="pw1")
    b = gelu(b)
    b = conv(b, c, kernel_size=1, name="pw2")
    b = scale(b, residual_scale)
    return add(h, b)
"""


def test_convnext_keyword_defaults_names_and_source_round_trip():
    plan = resolve(BLOCK + """\
h = convnext(x, 4, name="g_s1_b0")
out = convnext(h=h, c=4, residual_scale=0.25, name="g_s1_b1")
""", **SHAPES)
    assert [n.id for n in plan.nodes if n.id.endswith("_dw")] == ["g_s1_b0_dw", "g_s1_b1_dw"]
    assert plan.nodes[2].args["out_channels"] == 16
    assert [plan.nodes[i].args["factor"] for i in (5, 12)] == [0.33, 0.25]
    source = ResolvedPlan.from_json(plan.to_json()).nodes[0].source
    assert source["line"] == 3
    assert source["macros"] == ({"macro": "convnext", "scope": "g_s1_b0", "line": 10, "column": 5},)
    assert "macro convnext (g_s1_b0) at line 10" in plan.describe()


def test_nested_stage_and_block_loops_bind_and_restore_targets():
    plan = resolve(BLOCK + """\
def stage(h, c, n):
    for _ in range(n):
        h = convnext(h, c, expansion=c // 2, name="blk")
    return h
h = x
for c, n in ((4, 1), (4, 2)):
    h = stage(h, c, n, name="stage")
    for c in (1,):
        h = scale(h, c)
    h = scale(h, (c - 2) / 2 + 1)
""", **SHAPES)
    blocks = [n for n in plan.nodes if n.id.endswith("_pw1")]
    assert [n.id for n in blocks] == ["stage_0_blk_0_pw1", "stage_1_blk_0_pw1", "stage_1_blk_1_pw1"]
    assert [n.args["out_channels"] for n in blocks] == [8] * 3
    assert blocks[-1].source["iterations"] == ((1, 2), (1, 2))
    assert [c["macro"] for c in blocks[-1].source["macros"]] == ["stage", "convnext"]
    assert plan.nodes[-1].args["factor"] == 2


@pytest.mark.parametrize("source,code", [
    ("scale(1 / 0)", "E_ARGUMENT"),
    ("scale(1e300 * 1e300)", "E_ARGUMENT"),
    ("scale(9223372036854775807 + 1)", "E_RESOURCE"),
    ("scale(1 ** 100000)", "E_SYNTAX"),
    ("scale(x * 4)", "E_SYNTAX"),
    ("scale(4 * relu(x))", "E_SYNTAX"),
    ("def f(c):\n    return scale(4 * c)\nf(x)", "E_ARGUMENT"),
    ("def f(c=relu()):\n    return scale(c)", "E_SYNTAX"),
    ("def f(h):\n    return f(h)", "E_SYNTAX"),
    ("def f(c):\n    return scale(c)\nf(1, c=2)", "E_ARGUMENT"),
    ("for c, n in ((4,),):\n    relu()", "E_SYNTAX"),
    ("for n in (True,):\n    for _ in range(n):\n        relu()", "E_ARGUMENT"),
    ("def f(n):\n    for _ in range(n):\n        relu()\nf(10000000000)", "E_RESOURCE"),
    ("def f():\n    return x\n    relu()\nfor _ in range(1000000000):\n    f()", "E_SYNTAX"),
])
def test_invalid_or_unbounded_expansion(source, code):
    with pytest.raises(HNDLError, match=code):
        resolve(source, limits={"max_nodes": 16}, **SHAPES)


def test_macro_local_scalar_temporaries_and_constants_are_reusable():
    source = """def project(h, c):
    K = 2
    hidden = c * K
    b = linear(h, hidden + 1)
    return linear(b, c)
project(x, 4)
project(x, 3)
"""
    from hndl.config import capture_config
    graph = capture_config(source, input_shape=("B", 4), output_shape=("B", 3))
    assert [node.args["out_features"] for node in graph.nodes] == [9, 4, 7, 3]
