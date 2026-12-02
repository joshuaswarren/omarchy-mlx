#!/usr/bin/env python3
"""Q-66 regression guard: every test_* function in the script-style suite
under tools/torch-mlx-vulkan/ must be reachable via `python3 file.py`.

Those files run outside pytest (CI collects tests/, not tools/), so a
test_* def that sits after the `if __name__ == "__main__":` block, or
that the runner never calls, silently never runs. The audit pass over
the 43 files found zero unreachable tests; this guard keeps it that way.

Reachable means the __main__ block either iterates globals() (the
self-collecting runner) or calls the function by name. Files whose
checks live at module level (no test_* defs at all) are script-style and
fine by construction.
"""

import ast
import unittest
from pathlib import Path

SUITE = Path(__file__).resolve().parent.parent / "tools" / "torch-mlx-vulkan"


def _audit(path):
    """Returns (style, uncalled, after_main) for one test file."""
    tree = ast.parse(path.read_text())
    top_funcs = [n.name for n in tree.body
                 if isinstance(n, ast.FunctionDef) and n.name.startswith("test")]
    main_node = main_pos = None
    for i, node in enumerate(tree.body):
        if (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                and isinstance(node.test.left, ast.Name)
                and node.test.left.id == "__name__"):
            main_node, main_pos = node, i
    if main_node is None:
        return ("no-runner" if top_funcs else "script-style", top_funcs, [])
    iterates_globals = "globals" in ast.dump(main_node)
    calls = {x.func.id for x in ast.walk(main_node)
             if isinstance(x, ast.Call) and isinstance(x.func, ast.Name)}
    uncalled = ([] if iterates_globals
                else [f for f in top_funcs if f not in calls])
    after = [n.name for i, n in enumerate(tree.body)
             if i > main_pos and isinstance(n, ast.FunctionDef)
             and n.name.startswith("test")]
    return ("ok", uncalled, after)


class TestToolsSuiteReachability(unittest.TestCase):

    def test_every_test_function_is_reachable(self):
        problems = []
        styles = {}
        for path in sorted(SUITE.glob("test_*.py")):
            style, uncalled, after = _audit(path)
            styles[style] = styles.get(style, 0) + 1
            for f in uncalled:
                problems.append(f"{path.name}: {f} defined but never called")
            for f in after:
                problems.append(f"{path.name}: {f} defined after __main__ block")
        self.assertEqual(problems, [],
                         f"{len(problems)} unreachable test(s); "
                         f"styles seen: {styles}")


if __name__ == "__main__":
    unittest.main()
