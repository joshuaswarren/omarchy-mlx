"""collectors.yml starts for the code trees that its steps run or read.

A PR that touched only serve/ (#753) started no collectors job, so the
serve and assistant tests in tests/ never ran on it.
"""

import shlex
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "collectors.yml"

# Whole trees, so one narrowed entry fails here rather than in a skipped PR.
REQUIRED_PATHS = {
    "requirements-dev.txt",
    "patches/**",
    "scripts/**",
    "serve/**",
    "tools/**",
    "overlay/**",
    "harness/**",
    "tests/**",
    "qualification-kit/**",
    ".github/workflows/community-data.yml",
    ".github/workflows/release-cadence-check.yml",
    ".github/workflows/serve-catalog-refresh.yml",
}


# scripts/test_*.py that the collectors job cannot run, each with its reason.
SCRIPT_TESTS_NOT_RUN = {
    # imports mlx at module level; the runners have no MLX build
    "scripts/test_qmm_residual_norm.py",
}


class CollectorsWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        cls.triggers = data.get("on", data.get(True))
        cls.script_steps = [
            s["run"] for s in data["jobs"]["test"]["steps"]
            if s.get("run", "").startswith("python scripts/test_")]
        cls.qkit_steps = [
            s["run"] for s in data["jobs"]["test"]["steps"]
            if s.get("run", "").startswith("python -m pytest -q qualification-kit/")]
        cls.steps = data["jobs"]["test"]["steps"]

    def test_code_trees_trigger_the_workflow(self):
        for event in ("pull_request", "push"):
            with self.subTest(event=event):
                missing = REQUIRED_PATHS - set(self.triggers[event]["paths"])
                self.assertFalse(missing, f"{event} misses {sorted(missing)}")

    def test_qualification_kit_step_runs_the_cpu_tests(self):
        self.assertEqual(len(self.qkit_steps), 1)
        targets = {a for a in shlex.split(self.qkit_steps[0])
                   if a.startswith("qualification-kit/")}
        cpu_tests = {f"qualification-kit/{t.name}"
                     for t in (ROOT / "qualification-kit").glob("test_*.py")}
        self.assertTrue(cpu_tests)
        self.assertEqual(targets, cpu_tests)

    def test_scan_rows_spirv_has_a_toolchain_controlled_step(self):
        """test_scan_rows_spirv.py must not vacuously pass in collectors."""
        names = [s.get("name", "") for s in self.steps]
        runs = [s.get("run", "") for s in self.steps]
        whole_suite = runs.index("pytest tests -q --ignore=tests/test_scan_rows_spirv.py")
        toolchain = names.index("Install scan rows shader toolchain")
        contract = names.index("Run scan rows SPIR-V contract")
        self.assertLess(whole_suite, toolchain)
        self.assertLess(toolchain, contract)
        self.assertEqual(runs[contract], "python -m pytest -q tests/test_scan_rows_spirv.py")
        for index in (toolchain, contract):
            self.assertEqual(self.steps[index].get("if"), "runner.os == 'Linux'")
        for package in ("glslc", "glslang-tools", "spirv-tools"):
            self.assertIn(package, runs[toolchain])

    def test_every_test_beside_a_script_is_run(self):
        """`pytest tests` does not collect scripts/. The request_key tests of
        WB #331 (#2789) and the adapter-switch patcher tests (#2787) sat there
        and no job ran them."""
        run = {shlex.split(step)[1] for step in self.script_steps}
        on_disk = {f"scripts/{t.name}"
                   for t in (ROOT / "scripts").glob("test_*.py")}
        self.assertTrue(SCRIPT_TESTS_NOT_RUN <= on_disk,
                        sorted(SCRIPT_TESTS_NOT_RUN - on_disk))
        self.assertFalse(run & SCRIPT_TESTS_NOT_RUN)
        self.assertEqual(run, on_disk - SCRIPT_TESTS_NOT_RUN)
        for step in self.script_steps:
            self.assertEqual(len(shlex.split(step)), 2, step)


if __name__ == "__main__":
    unittest.main()
