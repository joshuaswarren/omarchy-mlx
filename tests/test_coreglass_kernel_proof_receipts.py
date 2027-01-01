# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Offline coverage for the coreglass-kernel-proof-receipts gate
(scripts/ci/coreglass_kernel_proof_receipts.py): receipt shape and
freshness rules, the planted failures of the negative control, and the
committed receipt itself, so it cannot rot past the suite."""

import copy
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ci"))
import coreglass_kernel_proof_receipts as gate

GATE = ROOT / "scripts" / "ci" / "coreglass_kernel_proof_receipts.py"


def live_state():
    kernels = gate.registry()
    proofs = gate.proof_modules()
    digests = {p: gate.sha256(p) for p in kernels}
    live_proofs = {p: gate.sha256(p) for p in proofs}
    return kernels, proofs, digests, live_proofs


def receipt_path():
    found = sorted(ROOT.glob(f"receipts/**/{gate.RECEIPT_NAME}"))
    if len(found) == 1:
        return found[0]
    return None


class RegistryTest(unittest.TestCase):
    def test_registry_is_the_verify_pin_table(self):
        sys.path.insert(0, str(ROOT))
        try:
            from proofs.verify_pin import PINS
        finally:
            sys.path.remove(str(ROOT))
        self.assertEqual(gate.registry(), dict(sorted(PINS.items())))
        self.assertGreaterEqual(len(PINS), 3)

    def test_proof_modules_are_the_lakefile_lean_libs(self):
        modules = gate.proof_modules()
        self.assertTrue(modules)
        for path in modules:
            self.assertTrue((ROOT / path).is_file(), path)
        self.assertIn("proofs/Replay.lean", modules)

    def test_registered_kernel_files_exist(self):
        for path in gate.registry():
            self.assertTrue((ROOT / path).is_file(), path)


class VerdictTest(unittest.TestCase):
    """The pure verdict on mutated copies: no filesystem tricks."""

    def setUp(self):
        self.kernels, self.proofs, self.digests, self.live_proofs = live_state()
        path = receipt_path()
        self.assertIsNotNone(path, "the committed receipt must exist for these cases")
        self.doc = json.loads(path.read_text(encoding="utf-8"))

    def verdict(self, doc):
        return gate.verdict(doc, self.digests, self.live_proofs,
                            self.kernels, self.proofs, "test")

    def test_committed_receipt_is_fresh(self):
        self.assertEqual(self.verdict(copy.deepcopy(self.doc)), [])

    def test_stale_kernel_digest_fails(self):
        kernel = min(self.kernels)
        doc = copy.deepcopy(self.doc)
        doc["kernels"] = [dict(e, sha256=gate.flip(e["sha256"]))
                          if e["path"] == kernel else e for e in doc["kernels"]]
        problems = self.verdict(doc)
        self.assertTrue(any("stale" in p and kernel in p for p in problems), problems)

    def test_stale_kernel_error_states_the_remedy(self):
        """The stale error is the contract: name the file and the fix, so a
        red gate tells the author exactly what to do (issue #3220: the
        fleet red was survived by regenerating receipts; a mute was not
        needed and must never be)."""
        kernel = min(self.kernels)
        doc = copy.deepcopy(self.doc)
        doc["kernels"] = [dict(e, sha256=gate.flip(e["sha256"]))
                          if e["path"] == kernel else e for e in doc["kernels"]]
        problems = self.verdict(doc)
        self.assertTrue(any(kernel in p
                            and "changed after the receipt" in p
                            and "re-run lake build and regenerate it" in p
                            for p in problems), problems)

    def test_stale_proof_module_digest_fails(self):
        proof = min(self.proofs)
        doc = copy.deepcopy(self.doc)
        doc["proofs"] = [dict(e, sha256=gate.flip(e["sha256"]))
                         if e["path"] == proof else e for e in doc["proofs"]]
        problems = self.verdict(doc)
        self.assertTrue(any("stale" in p and proof in p for p in problems), problems)

    def test_missing_kernel_coverage_fails(self):
        kernel = min(self.kernels)
        doc = copy.deepcopy(self.doc)
        doc["kernels"] = [e for e in doc["kernels"] if e["path"] != kernel]
        problems = self.verdict(doc)
        self.assertTrue(any("missing" in p and kernel in p for p in problems), problems)

    def test_unregistered_kernel_in_receipt_fails(self):
        doc = copy.deepcopy(self.doc)
        doc["kernels"] = list(doc["kernels"]) + [
            {"path": "overlay/mlx/backend/omarchy/not_registered.cpp", "sha256": "0" * 64}]
        problems = self.verdict(doc)
        self.assertTrue(any("not a registered kernel" in p for p in problems), problems)

    def test_bad_schema_fails_at_load(self):
        problems = []
        doc = copy.deepcopy(self.doc)
        doc["schema"] = "omarchy/lean-proof-receipt/v0"
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / gate.RECEIPT_NAME
            target.write_text(json.dumps(doc), encoding="utf-8")
            self.assertIsNone(gate.load_receipt(target, problems))
        self.assertTrue(any("schema" in p for p in problems), problems)

    def test_malformed_hex_digest_fails(self):
        doc = copy.deepcopy(self.doc)
        doc["kernels"][0]["sha256"] = "not-a-digest"
        problems = self.verdict(doc)
        self.assertTrue(any("64-hex" in p for p in problems), problems)

    def test_toolchain_drift_fails(self):
        doc = copy.deepcopy(self.doc)
        doc["toolchain"] = "leanprover/lean4:v4.0.0"
        problems = self.verdict(doc)
        self.assertTrue(any("stale" in p and "toolchain" in p for p in problems), problems)

    def test_another_coreglass_pin_fails(self):
        doc = copy.deepcopy(self.doc)
        doc["coreglass_ref"] = gate.flip(gate.COREGLASS_REF)
        problems = self.verdict(doc)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("stale: the receipt names coreglass", problems[0])


class GateIntegrationTest(unittest.TestCase):
    """The same invocations CI runs."""

    def run_gate(self, *args):
        return subprocess.run([sys.executable, str(GATE), *args], check=False,
                              capture_output=True, text=True, cwd=ROOT)

    def test_check_passes_on_the_committed_receipt(self):
        result = self.run_gate("check")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("fresh Lean 4 proof receipt", result.stdout)

    def test_check_runs_without_the_script_directory_on_the_path(self):
        result = subprocess.run([sys.executable, "-P", str(GATE), "check"], check=False,
                                capture_output=True, text=True, cwd=ROOT)
        self.assertNotIn("ModuleNotFoundError", result.stderr)
        self.assertIn("coreglass-kernel-proof-receipts:", result.stdout)

    def test_gate_is_not_quarantined(self):
        """A stale receipt fails the same way every run, so it is not a flake.
        tests/quarantine.txt would turn that failure into an xfail."""
        muted = [line.strip() for line in
                 (ROOT / "tests" / "quarantine.txt").read_text(encoding="utf-8").splitlines()
                 if line.strip().startswith(f"tests/{Path(__file__).name}")]
        self.assertEqual(muted, [], "regenerate the receipt instead of muting its gate")

    def test_exactly_one_live_receipt(self):
        self.assertIsNotNone(receipt_path(),
                             "zero receipts fail as missing, several as ambiguous")

    def test_negative_control_catches_every_planted_case(self):
        result = self.run_gate("negative-control")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("planted cases all rejected", result.stdout)

    def test_negative_control_plants_two_live_receipts(self):
        """The duplicate-live class that blocked every PR with issue #3263
        is judged by check(live=...), not by verdict(), so CI must plant
        and reject it; the unit check above alone could rot past CI."""
        result = self.run_gate("negative-control")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("caught two live receipts at once", result.stdout)

    def test_no_receipt_fails_as_missing(self):
        self.assertTrue(any("missing" in p for p in
                            gate.check(live=[]) or []),
                        "an empty receipt index must fail as missing")

    def test_two_receipts_fail_as_ambiguous(self):
        problems = gate.check(live=[Path("receipts/a/lean-proof-receipt.json"),
                                    Path("receipts/b/lean-proof-receipt.json")])
        self.assertTrue(any("ambiguous" in p for p in problems), problems)

    def test_ambiguous_finding_names_every_live_receipt(self):
        """The ambiguity verdict must name each live receipt and the remedy,
        so a collision triage is mechanical (issue #3263: the failing run
        had to say which of f16c8-rebase and q4-sg32 to drop)."""
        paths = [Path("receipts/a/lean-proof-receipt.json"),
                 Path("receipts/b/lean-proof-receipt.json")]
        problems = gate.check(live=paths)
        self.assertEqual(len(problems), 1, problems)
        self.assertTrue(all(str(p) in problems[0] for p in paths), problems)
        self.assertIn("refresh deletes the receipt it supersedes", problems[0])


class MuteAuditTest(unittest.TestCase):
    """The gate must stay unmuted: no quarantine entry, no skip mark, no
    conftest special case. A stale receipt fails the same way every run,
    so every mute vector here hides a real staleness red (issue #3220)."""

    def test_audit_is_clean_on_this_tree(self):
        self.assertEqual(gate.mute_audit(), [])

    def test_audit_requires_the_quarantine_list(self):
        problems = gate.mute_audit(quarantine=Path("tests/no-such-quarantine.txt"))
        self.assertTrue(any("quarantine.txt: missing" in p for p in problems), problems)

    def test_audit_rejects_a_planted_quarantine_entry(self):
        import tempfile
        nodeid = "tests/test_coreglass_kernel_proof_receipts.py::VerdictTest::" \
                 "test_committed_receipt_is_fresh"
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tmp:
            tmp.write("# sweep\n"
                      "tests/test_other.py::test_a\n"
                      f"{nodeid}\n")
            planted = Path(tmp.name)
        try:
            problems = gate.mute_audit(quarantine=planted)
        finally:
            planted.unlink()
        self.assertTrue(any("muted" in p and "quarantined" in p and nodeid in p
                            for p in problems), problems)

    def test_audit_rejects_a_planted_skip_mark(self):
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tmp:
            tmp.write("import unittest\n\n\n"
                      "class T(unittest.TestCase):\n"
                      "    @unittest.skip(\"quarantined\")\n"
                      "    def test_muted(self):\n"
                      "        pass\n")
            planted = Path(tmp.name)
        try:
            problems = gate.mute_audit(module=planted)
        finally:
            planted.unlink()
        self.assertTrue(any("muted" in p and "skip/xfail marks" in p
                            for p in problems), problems)

    def test_audit_rejects_conftest_special_casing(self):
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tmp:
            tmp.write("import pytest\n\n"
                      "if item.nodeid.startswith('tests/"
                      "test_coreglass_kernel_proof_receipts.py'):\n"
                      "    item.add_marker(pytest.mark.skip)\n")
            planted = Path(tmp.name)
        try:
            problems = gate.mute_audit(conftest=planted)
        finally:
            planted.unlink()
        self.assertTrue(any("muted" in p and "conftest" in p for p in problems), problems)

    def test_mute_audit_runs_in_ci(self):
        result = subprocess.run([sys.executable, str(GATE), "mute-audit"],
                                check=False, capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("mute audit clean", result.stdout)


if __name__ == "__main__":
    unittest.main()
