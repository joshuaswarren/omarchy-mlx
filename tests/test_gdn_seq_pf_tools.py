"""The gdn-seq-pf tools against a fake mlx: shape keyword, build guard,
every rep evaluated.

The real scripts need a Metal build with the prefetch flag, which no CI
runner has. These tests run the scripts as subprocesses with a fake `mlx`
package on PYTHONPATH that records what was called, so the three defects
found on an M1 Ultra host (mask shape passed as `low`, a build without the
flag timing two identical kernels, only the last rep evaluated) have a
test that fails without MLX installed.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "scripts" / "check-gdn-seq-slc-pf-exact.py"
ABBA = ROOT / "tools" / "gdn-seq-pf-abba.py"
FLAG = "MLX_OMARCHY_GDN_SEQ_PF"

FAKE_MLX = r'''
import atexit
import builtins
import contextlib
import json
import os

RECORD = os.environ["FAKE_RECORD"]
MISMATCH = os.environ.get("FAKE_MISMATCH") == "1"
state = {"uniform": [], "calls": [], "scoped": [], "evaluated": 0, "pf": 0}
arrays = []
scope_active = False


class A:
    def __init__(self, shape):
        self.shape = tuple(shape)
        self.size = 1
        for d in self.shape:
            self.size *= d
        self.pf = state["pf"]
        self.evaluated = False
        self.differs = False
        self.from_op = False
        arrays.append(self)

    def astype(self, dtype):
        return self

    view = astype

    def __gt__(self, other):
        return self

    def __ne__(self, other):
        out = A(())
        out.differs = self.pf != other.pf
        return out


def normal(shape):
    return A(shape)


def uniform(*args, **kwargs):
    if args or "shape" not in kwargs:
        raise TypeError(
            "uniform() got the shape as its first positional argument, "
            "which is `low`; pass shape=")
    state["uniform"].append(list(kwargs["shape"]))
    return A(kwargs["shape"])


@contextlib.contextmanager
def scoped_update(**kwargs):
    global scope_active
    state["scoped"].append(kwargs)
    saved = state["pf"]
    saved_active = scope_active
    scope_active = True
    state["pf"] = kwargs.get("MLX_OMARCHY_GDN_SEQ_PF", 0)
    try:
        yield
    finally:
        state["pf"] = saved
        scope_active = saved_active


class Fast:
    @staticmethod
    def gated_delta_update(q, k, v, g, beta, initial_state=None, mask=None):
        state["calls"].append(state["pf"])
        out, st = A((1, 2)), A((3, 4))
        out.from_op = st.from_op = True
        return out, st


def eval(*xs):
    for x in xs:
        if x.from_op:
            state.setdefault("op_eval_flags", []).append(state["pf"])
            state.setdefault("op_eval_scoped", []).append(scope_active)
            x.pf = state["pf"]
        x.evaluated = True
        state["evaluated"] += 1


def sum(x):
    class S:
        def item(self):
            return int(MISMATCH and x.differs)
    return S()


array = lambda *a, **k: A((1,))


def dump():
    state["arrays"] = len(arrays)
    # builtins: this module's `sum` is the fake mx.sum.
    state["op_arrays"] = builtins.sum(a.from_op for a in arrays)
    state["op_evaluated"] = builtins.sum(a.from_op and a.evaluated for a in arrays)
    with open(RECORD, "w") as f:
        json.dump(state, f)


atexit.register(dump)

float32 = uint32 = bfloat16 = "dtype"
__version__ = "0.0.0-fake"


class _Namespace:
    pass


random = _Namespace()
random.seed = lambda s: None
random.normal = normal
random.uniform = uniform
config = _Namespace()
config.scoped_update = scoped_update
fast = Fast()
'''


def write_fake(root, with_flag):
    """A fake `mlx` package whose library file carries the flag or not."""
    pkg = root / "fake" / "mlx"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "core.py").write_text(FAKE_MLX)
    lib = pkg / "libmlx.dylib"
    lib.write_bytes(b"MLX_OMARCHY_OTHER_KEY\x00" + (FLAG.encode() if with_flag else b"") + b"\x00")


def run(script, root, with_flag, args=(), env=None):
    record = root / "record.json"
    if record.exists():
        record.unlink()
    e = dict(os.environ)
    e.pop("PYTHONPATH", None)
    e["PYTHONPATH"] = str(root / "fake")
    e["FAKE_RECORD"] = str(record)
    e["FAKE_MISMATCH"] = "0"
    if env:
        e.update(env)
    p = subprocess.run([sys.executable, str(script), *args],
                       capture_output=True, text=True, env=e, cwd=str(root),
                       timeout=120)
    data = json.loads(record.read_text()) if record.exists() else {}
    return p, data


class BuildGuard(unittest.TestCase):
    def test_scripts_refuse_a_build_without_the_flag(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_fake(root, with_flag=False)
            for script in (CHECK, ABBA):
                p, data = run(script, root, with_flag=False)
                self.assertEqual(p.returncode, 1, (script.name, p.stderr))
                self.assertIn("this MLX build has no " + FLAG, p.stderr)
                self.assertEqual(data["calls"], [], script.name)

    def test_scripts_run_against_a_build_with_the_flag(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_fake(root, with_flag=True)
            p, _ = run(CHECK, root, with_flag=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            p, _ = run(ABBA, root, with_flag=True)
            self.assertEqual(p.returncode, 0, p.stderr)


class PatchWiring(unittest.TestCase):
    def test_prefetch_scratch_is_guarded_and_save_pass_disables_fc204(self):
        patch = (ROOT / "patches" / "mlx-gdn-seq-slc-prefetch.patch").read_text()
        self.assertIn(
            '+      if (slc_pf) {\n'
            '+        array slc_sink = scratch_alloc({B * Hv * 128}, uint32, compute_encoder);\n'
            '+        compute_encoder.set_output_array(slc_sink, 13);\n'
            '+      }', patch)
        self.assertEqual(patch.count('scratch_alloc({B * Hv * 128}'), 1)
        save = patch[patch.index('   bool save_state = true;'):]
        self.assertIn('+  bool slc_pf = false;', save)
        self.assertIn('+      {&slc_pf, MTL::DataType::DataTypeBool, 204},', save)
        self.assertNotIn('scratch_alloc', save)
        self.assertIn('function_constant(slc_prefetch)', patch)


class ScopeMutations(unittest.TestCase):
    def test_moving_eval_outside_scope_is_detected(self):
        for script, inside, outside in (
            (CHECK, "        mx.eval(out, state)", "    mx.eval(out, state)"),
            (ABBA, "        mx.eval(*outs)", "    mx.eval(*outs)"),
        ):
            with self.subTest(script=script.name), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                write_fake(root, with_flag=True)
                source = script.read_text()
                self.assertEqual(source.count(inside), 1)
                mutant = root / script.name
                mutant.write_text(source.replace(inside, outside))
                p, data = run(mutant, root, with_flag=True,
                              env={"PYTHONPATH": os.pathsep.join(
                                  (str(root / "fake"), str(ROOT / "scripts")))})
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertFalse(all(data["op_eval_scoped"]))
                self.assertNotIn(1, data["op_eval_flags"])


class Check(unittest.TestCase):
    def test_eval_runs_inside_each_arm_scope(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_fake(root, with_flag=True)
            p, data = run(CHECK, root, with_flag=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(data["op_eval_flags"], [0, 0, 1, 1] * 4)
            self.assertEqual(data["op_eval_scoped"], [True] * 16)

    def test_mask_shape_is_a_keyword_and_both_arms_run_per_shape(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_fake(root, with_flag=True)
            p, data = run(CHECK, root, with_flag=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            # Four shapes; the two masked ones build a mask each.
            self.assertEqual(data["uniform"], [[2, 4], [2, 4]])
            self.assertEqual(data["calls"], [0, 1, 0, 1, 0, 1, 0, 1])
            self.assertIn("total mismatched bits: 0", p.stdout)

    def test_a_differing_arm_exits_one(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_fake(root, with_flag=True)
            p, _ = run(CHECK, root, with_flag=True, env={"FAKE_MISMATCH": "1"})
            self.assertEqual(p.returncode, 1, p.stderr)
            self.assertNotIn("total mismatched bits: 0", p.stdout)


class Abba(unittest.TestCase):
    def test_every_rep_is_evaluated_under_the_pinned_flag(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_fake(root, with_flag=True)
            p, data = run(ABBA, root, with_flag=True,
                          args=["--reps", "5", "--legs", "4", "--masked"])
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(data["uniform"], [[1, 4]])
            # warm-up (2 reps per arm) + 4 legs x 5 reps, each rep two arrays
            expected = 2 * (2 + 2 * 5)
            self.assertEqual(len(data["calls"]), expected)
            # each call returns two arrays, and every one of them ran
            self.assertEqual(data["op_arrays"], 2 * expected)
            self.assertEqual(data["op_evaluated"], 2 * expected)
            self.assertEqual(data["op_eval_flags"],
                             [0] * 4 + [1] * 4 + [0] * 10 + [1] * 20 + [0] * 10)
            self.assertEqual(data["op_eval_scoped"], [True] * (2 * expected))
            self.assertTrue(all(c in (0, 1) for c in data["calls"]))
            # Every dispatch of an arm happened inside that arm's scope.
            self.assertEqual(len(data["scoped"]), 2 + 4)
            receipt = json.loads(p.stdout[p.stdout.index("{"):])
            self.assertEqual(receipt["legs"], 4)
            self.assertEqual(receipt["shape"]["masked"], True)

    def test_reps_and_legs_have_a_floor(self):
        # --reps 0 divided a leg's wall by zero; --legs outside a whole
        # A B B A block either indexed an empty median or timed a lopsided
        # interleave that is not the ABBA the receipt claims
        for args in (["--reps", "0"], ["--reps", "-1"],
                     ["--legs", "0"], ["--legs", "1"], ["--legs", "3"], ["--legs", "6"]):
            with self.subTest(args=args), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                write_fake(root, with_flag=True)
                p, data = run(ABBA, root, with_flag=True, args=args)
                self.assertEqual(p.returncode, 2, (args, p.stderr))
                self.assertIn("--", p.stderr)
                self.assertEqual(data["calls"], [], "a refused run timed no kernel")

    def test_one_block_of_abba_is_the_smallest_run(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_fake(root, with_flag=True)
            p, data = run(ABBA, root, with_flag=True,
                          args=["--reps", "1", "--legs", "4"])
            self.assertEqual(p.returncode, 0, p.stderr)
            receipt = json.loads(p.stdout[p.stdout.index("{"):])
            self.assertEqual(receipt["pattern"], [0, 1, 1, 0])


if __name__ == "__main__":
    unittest.main()
