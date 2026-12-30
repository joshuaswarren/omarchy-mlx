import contextlib
import io
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/ci"))
import kernel_numerics_scope as scope  # noqa: E402


def verdict(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = scope.main(argv)
    return code, out.getvalue()


class KernelInputsTests(unittest.TestCase):
    def test_every_listed_input_exists_in_the_checkout(self):
        # A renamed or deleted input would silently stop triggering the build.
        missing = [i for i in scope.KERNEL_INPUTS if not (ROOT / i.rstrip("/")).exists()]
        self.assertEqual(missing, [])

    def test_kernel_inputs_and_everything_under_them_count(self):
        changed = ["overlay/mlx/backend/omarchy/shaders/qmm.comp", "overlay/tests/omarchy/fused_parity.json",
                   "patches/mlx-build.patch", "mlx.lock", "scripts/prepare-mlx.sh", "overlay/benchmarks/x",
                   "tools/kernel_recheck/sources/ssm_kernel.msl", "tools/kernel_recheck/sources",
                   "scripts/ci/fused_parity_gate.py", "tests/test_fused_parity_gate.py",
                   ".github/workflows/kernel-numerics.yml"]
        self.assertEqual(scope.kernel_inputs(changed), sorted(changed))

    def test_every_path_prepare_mlx_sh_reads_is_a_kernel_input(self):
        # The skip rule is sound only while it knows each input of the build. A change to a reviewed MSL
        # body that the rule did not list skipped the parity job, counted as passed, and broke the build.
        script = (ROOT / "scripts/prepare-mlx.sh").read_text()
        used = set(re.findall(r"\$\{?ROOT\}?/([A-Za-z0-9_./-]+)", script))
        written = {p for p in used if p == ".work" or p.startswith(".work/")}
        self.assertEqual(written, {".work"}, written)  # the one place the script writes
        read = used - written
        self.assertIn("tools/kernel_recheck/sources", read)
        self.assertIn("overlay/.", read)
        self.assertEqual(scope.kernel_inputs(sorted(read)), sorted(read))
        self.assertEqual(scope.kernel_inputs(["tools/kernel_recheck/README.md"]), [])

    def test_unrelated_paths_do_not_count(self):
        changed = ["README.md", "docs/parity-contract.md", "tools/bench_decode.py",
                   "omarchy_mlx/kv_stage12.py", "scripts/collect_common.py",
                   "receipts/2026-12-13-kvarn-k4v2-sdpa-parity.md",
                   ".github/workflows/omarchy-syntax.yml", ".github/workflows/collectors.yml"]
        self.assertEqual(scope.kernel_inputs(changed), [])

    def test_a_prefix_match_stops_at_a_slash(self):
        # overlay/ is an input; overlay_notes.md is not. mlx.lock is one; mlx.lock.json is not.
        self.assertEqual(scope.kernel_inputs(["overlay/mlx/backend/omarchy/device.h"]),
                         ["overlay/mlx/backend/omarchy/device.h"])
        self.assertEqual(scope.kernel_inputs(["overlay_readme.md", "mlx.lock.json",
                                              "scripts/ci/fused_parity_gate.py.bak",
                                              "tests/test_fused_parity_gate_helpers.py"]), [])


class ChangedFilesTests(unittest.TestCase):
    def test_changed_files_diffs_the_two_trees_without_history_or_rename_detection(self):
        # Two commits, not base...head: a shallow checkout has no merge base to find.
        run = mock.Mock(return_value=mock.Mock(returncode=0, stdout="a.md\noverlay/x.comp\n", stderr=""))
        with mock.patch.object(scope.subprocess, "run", run):
            self.assertEqual(scope.changed_files("base", "head", "/repo"), ["a.md", "overlay/x.comp"])
        run.assert_called_once_with(["git", "-C", "/repo", "diff", "--name-only", "--no-renames", "base", "head"],
                                    capture_output=True, text=True, check=False)

    def test_changed_files_refuses_a_failed_diff(self):
        run = mock.Mock(return_value=mock.Mock(returncode=128, stdout="", stderr="fatal: bad revision"))
        with mock.patch.object(scope.subprocess, "run", run):
            with self.assertRaises(RuntimeError) as refused:
                scope.changed_files("nope", "head", "/repo")
        self.assertIn("bad revision", str(refused.exception))

    def test_changed_files_against_the_real_checkout(self):
        head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=False).stdout.strip()
        self.assertEqual(scope.changed_files(head, head), [])
        parent = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--verify", "HEAD~1"], capture_output=True,
                                text=True, check=False)
        if parent.returncode != 0:
            self.skipTest("a shallow checkout has no parent commit to diff")
        files = scope.changed_files(parent.stdout.strip(), head)
        self.assertIsInstance(files, list)
        self.assertTrue(all(isinstance(p, str) and p for p in files), files)


class ScopeVerdictTests(unittest.TestCase):
    def decide(self, changed, base="a" * 40):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "output")
            with mock.patch.object(scope, "changed_files", return_value=changed) as diff:
                code, out = verdict(["--head", "b" * 40, "--base-ref", base, "--github-output", target])
            written = Path(target).read_text() if os.path.exists(target) else None
        return code, out, written, diff

    def test_a_kernel_input_change_decides_true_and_names_it(self):
        code, out, written, _ = self.decide(["docs/a.md", "overlay/mlx/backend/omarchy/compute.h"])
        self.assertEqual(code, 0)
        self.assertIn("kernel input changed: overlay/mlx/backend/omarchy/compute.h", out)
        self.assertNotIn("docs/a.md", out)
        self.assertIn("kernels=true", out)
        self.assertEqual(written, "kernels=true\n")

    def test_a_change_outside_every_kernel_input_decides_false(self):
        code, out, written, _ = self.decide(["docs/a.md", "tools/bench_decode.py"])
        self.assertEqual(code, 0)
        self.assertEqual(out, "kernel-numerics: kernels=false\n")
        self.assertEqual(written, "kernels=false\n")

    def test_an_unknown_base_is_a_change_and_is_not_diffed(self):
        for base in ("", "0" * 40):
            code, out, written, diff = self.decide([], base=base)
            self.assertEqual(code, 0)
            self.assertIn("unknown base", out)
            self.assertIn("kernels=true", out)
            self.assertEqual(written, "kernels=true\n")
            diff.assert_not_called()

    def test_a_diff_that_cannot_be_computed_exits_two_and_decides_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "output")
            err = io.StringIO()
            with mock.patch.object(scope, "changed_files", side_effect=RuntimeError("bad object")):
                with contextlib.redirect_stderr(err):
                    code, out = verdict(["--head", "b" * 40, "--base-ref", "a" * 40, "--github-output", target])
            self.assertFalse(os.path.exists(target))
        self.assertEqual(code, 2)
        self.assertNotIn("kernels=", out)
        self.assertIn("cannot decide", err.getvalue())

    def test_without_github_output_the_verdict_is_only_printed(self):
        with mock.patch.object(scope, "changed_files", return_value=["overlay/x.comp"]):
            code, out = verdict(["--head", "b" * 40, "--base-ref", "a" * 40])
        self.assertEqual(code, 0)
        self.assertEqual(out, "kernel-numerics: kernel input changed: overlay/x.comp\n"
                              "kernel-numerics: kernels=true\n")


if __name__ == "__main__":
    unittest.main()
