#!/usr/bin/env python3
"""Q-69 regression guard: no test leg may pass `dim=None`/`axis=None`
to an aten op where dim is required.

torch raises on `sort`/`mode`/`topk`/`kthvalue`/`cummax`/`cummin`
without dim, so a leg asserting parity there can never pass (or worse,
asserts against a lowering-only default and hides divergence). The
audit over tools/torch-mlx-vulkan/ and tests/ found zero such legs;
this guard keeps it that way by AST-scanning call sites that name a
dim-required op with a literal None in a dim/axis position.
"""

import ast
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCAN_DIRS = [REPO_ROOT / "tools" / "torch-mlx-vulkan", REPO_ROOT / "tests"]

# ops where aten requires dim (no dim=None overload/leg).
DIM_REQUIRED = frozenset({
    "cummax", "cummin", "sort", "kthvalue", "mode", "topk",
    "cumsum", "cumprod", "logcumsumexp",
})


def _op_name(func):
    """The op a call targets: T["x"](), ATEN_TABLE["x"](), or .x()."""
    if isinstance(func, ast.Subscript):
        sl = func.slice
        if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
            return sl.value
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _impossible_legs(path):
    tree = ast.parse(path.read_text())
    hits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _op_name(node.func)
        if name not in DIM_REQUIRED:
            continue
        for kw in node.keywords:
            if (kw.arg in ("dim", "axis") and isinstance(kw.value, ast.Constant)
                    and kw.value.value is None):
                hits.append(f"{path.name}:{node.lineno} {name}({kw.arg}=None)")
        # positional None: any bare None arg on a dim-required op is
        # worth a flag - dims are the only arg aten feeds as None here.
        for i, a in enumerate(node.args):
            if isinstance(a, ast.Constant) and a.value is None:
                hits.append(f"{path.name}:{node.lineno} {name}(arg{i}=None)")
    return hits


class TestNoImpossibleDimLegs(unittest.TestCase):

    def test_no_dim_none_legs_on_dim_required_ops(self):
        hits = []
        for d in SCAN_DIRS:
            for path in sorted(d.glob("test_*.py")):
                hits.extend(_impossible_legs(path))
        self.assertEqual(hits, [], f"{len(hits)} impossible leg(s): {hits}")


if __name__ == "__main__":
    unittest.main()
