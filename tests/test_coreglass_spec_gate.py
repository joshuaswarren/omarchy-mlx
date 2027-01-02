"""The Coreglass bundle must gate even a docs-only pull request."""
import itertools
import subprocess
import unittest
from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parents[1] / ".github/workflows/kernel-numerics.yml"
GATE = "coreglass-spec-gate"
SPILL_GATE = "coreglass-spill-occupancy-spec"
PROOF_GATE = "coreglass-kernel-proof-receipts"
EGPU_GATE = "egpu-pool-health"
REQUIRED_GATES = (GATE, SPILL_GATE, PROOF_GATE, EGPU_GATE)


class CoreglassWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        workflow = yaml.safe_load(WORKFLOW.read_text())
        cls.events = workflow.get("on", workflow.get(True))
        cls.jobs = workflow["jobs"]

    def test_every_pr_runs_the_gates_without_optional_steps(self):
        self.assertIsNone(self.events["pull_request"])
        for gate in REQUIRED_GATES:
            with self.subTest(gate=gate):
                job = self.jobs[gate]
                self.assertEqual(job.get("name", gate), gate)
                self.assertNotIn("needs", job)
                for item in [job, *job["steps"]]:
                    self.assertNotIn("if", item)
                    self.assertNotIn("continue-on-error", item)

    def test_the_spill_gate_checks_the_pinned_pack_and_its_control(self):
        steps = self.jobs[SPILL_GATE]["steps"]
        refs = [s["with"]["ref"] for s in steps
                if s.get("with", {}).get("repository") == "joshuaswarren/coreglass"]
        self.assertEqual(len(refs), 1)
        self.assertRegex(refs[0], r"^[0-9a-f]{40}$")
        commands = "\n".join(s.get("run", "") for s in steps)
        for command in ("check", "negative-control"):
            self.assertIn(f"coreglass_spec_bundle.py {command} --pack gpu-registers", commands)

    def test_the_proof_gate_checks_the_receipt_and_its_control(self):
        commands = "\n".join(s.get("run", "") for s in self.jobs[PROOF_GATE]["steps"])
        for command in ("check", "negative-control"):
            self.assertIn(f"coreglass_kernel_proof_receipts.py {command}", commands)

    def test_the_proof_gate_asserts_it_is_not_muted(self):
        """The freshness checks are deterministic, so a mute in
        tests/quarantine.txt or a skip/xfail mark would hide exactly the
        staleness the gate exists to report (issue #3220). The workflow
        step is pinned here because no other test requires it."""
        commands = "\n".join(s.get("run", "") for s in self.jobs[PROOF_GATE]["steps"])
        self.assertIn("coreglass_kernel_proof_receipts.py mute-audit", commands)

    def test_the_numerics_gate_checks_the_pinned_pack_and_its_control(self):
        """Without this step the numerics pack is unguarded: the gate's own
        verdict logic runs inside the step (test_coreglass_spec_bundle.py),
        so no other test requires the workflow to keep it."""
        lines = [line.strip() for step in self.jobs[GATE]["steps"]
                 for line in step.get("run", "").splitlines()]
        for command in ("python3 -P scripts/ci/coreglass_spec_bundle.py check --specs .work/coreglass/specs",
                        "python3 -P scripts/ci/coreglass_spec_bundle.py negative-control",
                        "python3 -P tests/test_coreglass_spec_bundle.py -v"):
            self.assertIn(command, lines)

    def test_the_egpu_gate_runs_the_pinned_health_check_and_its_control(self):
        steps = self.jobs[EGPU_GATE]["steps"]
        refs = [s["with"]["ref"] for s in steps
                if s.get("with", {}).get("repository") == "joshuaswarren/neuralsplice"]
        self.assertEqual(len(refs), 1)
        self.assertRegex(refs[0], r"^[0-9a-f]{40}$")
        commands = "\n".join(s.get("run", "") for s in steps)
        for command in ("check", "negative-control"):
            self.assertIn(f"egpu_pool_health_gate.py {command}", commands)

    def test_pinned_bundle_and_repository_checks_run_together(self):
        steps = self.jobs[GATE]["steps"]
        refs = [s["with"]["ref"] for s in steps
                if s.get("with", {}).get("repository") == "joshuaswarren/coreglass"]
        self.assertEqual(len(refs), 1)
        self.assertRegex(refs[0], r"^[0-9a-f]{40}$")
        commands = "\n".join(s.get("run", "") for s in steps)
        for command in ("coreglass check-specs", "specs/evidence/ci.json",
                        "coreglass_spec_bundle.py check --pack ane-hardware",
                        "coreglass_spec_bundle.py negative-control --pack ane-hardware",
                        "scripts/ci/coreglass_evidence.py", "test_coreglass_evidence.py",
                        "check_compute_kernel_wiring.py", "fused_parity_gate.py check",
                        "fused_parity_gate.py check --negative-control",
                        "coreglass xray", "spill_occupancy_gate.py compare",
                        "spill_occupancy_gate.py check", "test_spill_occupancy_gate.py"):
            self.assertIn(command, commands)

    def test_required_check_propagates_unsuccessful_gate(self):
        job = self.jobs["spec"]
        self.assertEqual(job["name"], "numerics spec")
        self.assertEqual(job["needs"], list(REQUIRED_GATES))
        self.assertEqual(job["if"], "${{ !cancelled() }}")
        guard = job["steps"][0]["run"]
        outcomes = ("success", "failure", "skipped", "cancelled")
        for results in itertools.product(outcomes, repeat=len(REQUIRED_GATES)):
            with self.subTest(results=results):
                command = guard
                for gate, result in zip(REQUIRED_GATES, results):
                    command = command.replace(f"${{{{ needs.{gate}.result }}}}", result)
                run = subprocess.run(["bash", "-ec", command], check=False)
                self.assertEqual(run.returncode == 0, set(results) == {"success"})


if __name__ == "__main__":
    unittest.main()
