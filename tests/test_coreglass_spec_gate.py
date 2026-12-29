"""The Coreglass bundle must gate even a docs-only pull request."""
import subprocess
import unittest
from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/kernel-numerics.yml"
GATE = "coreglass-spec-gate"


class CoreglassWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workflow = yaml.safe_load(WORKFLOW.read_text())
        cls.events = workflow.get("on", workflow.get(True))
        cls.jobs = workflow["jobs"]

    def test_every_pr_runs_the_gate_without_optional_steps(self):
        self.assertIsNone(self.events["pull_request"])
        job = self.jobs[GATE]
        self.assertEqual(job.get("name", GATE), GATE)
        self.assertNotIn("needs", job)
        for item in [job, *job["steps"]]:
            self.assertNotIn("if", item)
            self.assertNotIn("continue-on-error", item)

    def test_pinned_bundle_and_repository_checks_run_together(self):
        steps = self.jobs[GATE]["steps"]
        refs = [s["with"]["ref"] for s in steps
                if s.get("with", {}).get("repository") == "joshuaswarren/coreglass"]
        self.assertEqual(len(refs), 1)
        self.assertRegex(refs[0], r"^[0-9a-f]{40}$")
        commands = "\n".join(s.get("run", "") for s in steps)
        for command in ("coreglass check-specs", "specs/evidence/ci.json",
                        "scripts/ci/coreglass_evidence.py", "test_coreglass_evidence.py",
                        "check_compute_kernel_wiring.py", "fused_parity_gate.py check",
                        "fused_parity_gate.py check --negative-control",
                        "coreglass xray", "spill_occupancy_gate.py compare",
                        "spill_occupancy_gate.py check", "test_spill_occupancy_gate.py"):
            self.assertIn(command, commands)

    def test_required_check_propagates_unsuccessful_gate(self):
        job = self.jobs["spec"]
        self.assertEqual(job["name"], "numerics spec")
        self.assertEqual(job["needs"], GATE)
        self.assertEqual(job["if"], "${{ !cancelled() }}")
        guard = job["steps"][0]["run"]
        for result in ("success", "failure", "skipped", "cancelled"):
            with self.subTest(result=result):
                command = guard.replace("${{ needs.coreglass-spec-gate.result }}", result)
                run = subprocess.run(["bash", "-ec", command], check=False)
                self.assertEqual(run.returncode == 0, result == "success")


if __name__ == "__main__":
    unittest.main()
