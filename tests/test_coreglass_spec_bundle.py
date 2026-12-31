# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Offline coverage for the Coreglass spec pack receipt gate
(scripts/ci/coreglass_spec_bundle.py): the committed receipts cannot rot
past the suite, and every planted missing and stale case fails. Each suite
runs for the numerics, spill and occupancy, and ANE hardware packs."""

import copy
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ci"))
import coreglass_spec_bundle as gate  # noqa: E402

GATE = ROOT / "scripts" / "ci" / "coreglass_spec_bundle.py"
WORKFLOW = ROOT / gate.WORKFLOW
COREGLASS = ROOT / ".work/coreglass"

# The invariants that make this pack the numerics and rounding spec.
NUMERICS = {"NUM-BIT-DETERMINISM", "NUM-ULP-ACCURACY", "NUM-ULP-BATCH", "NUM-KL-TOP-K"}
ROUNDING = {"RND-F16-NEAREST-EVEN", "RND-F32-NEAREST-EVEN",
            "RND-BF16-LOW-BITS-CLEAR", "RND-ANE-ACCUMULATOR"}
# The invariants that make this pack the spill and occupancy ceilings.
SPILL = {"GPU-SPILL-APPLE", "GPU-SPILL-NVIDIA", "GPU-SPILL-AMD", "GPU-SMEM-BUDGET"}
OCCUPANCY = {"GPU-OCC-NVIDIA", "GPU-OCC-AMD", "GPU-OCC-APPLE"}


class WorkflowPinTests(unittest.TestCase):
    def test_the_gate_constant_is_the_workflow_pin(self):
        # The gate pins the same commit both jobs check out; a bump must
        # touch all three, or the pin drift goes red here.
        self.assertEqual(gate.workflow_refs(WORKFLOW.read_text(encoding="utf-8")),
                         [gate.COREGLASS_REF] * 2)

    def test_the_parser_reads_the_checkout_step(self):
        text = gate.workflow_with() + "      - uses: actions/checkout@v4\n"
        self.assertEqual(gate.workflow_refs(text), [gate.COREGLASS_REF])

    def test_a_workflow_without_coreglass_has_no_ref(self):
        self.assertEqual(gate.workflow_refs("      - uses: actions/checkout@v4\n"), [])
        self.assertEqual(gate.workflow_refs("repository: ml-explore/mlx\n  ref: abc\n"), [])

    def test_a_branch_ref_is_reported_so_the_gate_can_flag_it(self):
        text = gate.workflow_with("main")
        self.assertEqual(gate.workflow_refs(text), ["main"])

    def test_one_moved_checkout_of_two_is_flagged(self):
        text = gate.workflow_with() + gate.workflow_with("e" * 40)
        self.assertEqual(gate.workflow_refs(text), [gate.COREGLASS_REF, "e" * 40])
        with tempfile_dir() as tmp:
            problems = Fixture(gate.GPU_REGISTERS, tmp).problems(workflow=text)
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("e" * 40, problems[0])


class CommittedReceiptTests(unittest.TestCase):
    """The committed receipts this gate was wired around: never rot."""

    PACK = gate.NUMERICS
    INVARIANTS = NUMERICS | ROUNDING

    def setUp(self):
        self.receipt_dir = ROOT / self.PACK.receipt_dir
        self.bundle = self.receipt_dir / self.PACK.bundle_name
        self.receipt = self.receipt_dir / gate.RECEIPT_NAME

    def test_the_committed_copy_is_that_valid_v1_pack(self):
        doc = json.loads(self.bundle.read_bytes().decode("utf-8"))
        self.assertEqual(gate.pack_problems(self.PACK, doc), [])
        self.assertEqual(doc["schema"], gate.PACK_SCHEMA)
        self.assertEqual(doc["pack"], self.PACK.name)

    def test_the_committed_copy_carries_every_invariant(self):
        ids = {inv["id"] for inv in json.loads(self.bundle.read_bytes())["invariants"]}
        self.assertEqual(ids, self.INVARIANTS, ids)

    def test_the_receipt_matches_the_copy(self):
        raw = self.bundle.read_bytes()
        doc, problems = gate.receipt_problems(self.PACK, self.receipt)
        self.assertEqual(problems, [])
        self.assertEqual(doc["coreglass_ref"], gate.COREGLASS_REF)
        self.assertEqual(doc["spec_sha256"], gate.sha256_bytes(raw))
        self.assertEqual(doc["invariants"], len(json.loads(raw)["invariants"]))

    def test_the_committed_files_are_tracked(self):
        for path in (self.bundle, self.receipt, self.receipt_dir / "README.md"):
            with self.subTest(path=path):
                listed = subprocess.check_output(["git", "ls-files", "--", str(path)], cwd=ROOT)
                self.assertTrue(listed, f"{path} is not tracked")

    def test_the_real_checkout_passes_the_gate(self):
        if not COREGLASS.is_dir():
            self.skipTest("requires the Coreglass gate checkout")
        problems = gate.check(self.PACK, COREGLASS / "specs", self.receipt_dir,
                              WORKFLOW.read_text())
        self.assertEqual(problems, [])

    def test_the_committed_copy_matches_the_pinned_coreglass_blob(self):
        if not COREGLASS.is_dir():
            self.skipTest("requires the Coreglass gate checkout")
        pinned = subprocess.run(
            ["git", "-C", str(COREGLASS), "show",
             f"{gate.COREGLASS_REF}:{self.PACK.spec_path}"],
            check=True, capture_output=True)
        self.assertEqual(pinned.stdout, self.bundle.read_bytes())


class SpillOccupancyCommittedReceiptTests(CommittedReceiptTests):
    PACK = gate.GPU_REGISTERS
    INVARIANTS = SPILL | OCCUPANCY


class AneHardwareCommittedReceiptTests(CommittedReceiptTests):
    PACK = gate.ANE_HARDWARE

    def test_the_committed_copy_carries_every_invariant(self):
        # One row per chip and address: hold the families, not 40 ids.
        ids = {inv["id"] for inv in json.loads(self.bundle.read_bytes())["invariants"]}
        for family in ("ANE-ADT-ANE-", "ANE-ADT-ENGINE-", "ANE-DATAONLY-ENGINE-",
                       "ANE-DT-ENGINE-", "ANE-DT-REG-"):
            with self.subTest(family=family):
                self.assertTrue([i for i in ids if i.startswith(family)], ids)


class DiffLineTests(unittest.TestCase):
    def test_added_removed_and_changed_invariants_are_named(self):
        ours = gate.demo_pack(gate.NUMERICS)
        theirs = copy.deepcopy(ours)
        theirs["invariants"][0]["max_ulp"] = 1
        theirs["invariants"][1]["mode"] = "toward-zero"
        theirs["invariants"].append({"id": "NUM-DEMO-EXTRA", "kind": "ulp"})
        del theirs["invariants"][1]["vectors"]
        lines = gate.diff_lines(ours, theirs)
        self.assertIn("added NUM-DEMO-EXTRA", lines)
        self.assertIn("changed NUM-DEMO-BIT (max_ulp)", lines)
        changed = next(line for line in lines if line.startswith("changed RND-DEMO-NEAREST"))
        self.assertIn("mode", changed)
        self.assertIn("vectors", changed)

    def test_an_identical_pack_has_no_diff(self):
        self.assertEqual(gate.diff_lines(gate.demo_pack(gate.NUMERICS),
                                         gate.demo_pack(gate.NUMERICS)), [])


class GateVerdictTests(unittest.TestCase):
    """Planted missing and stale cases against a synthetic tree."""

    PACK = gate.NUMERICS

    def setUp(self):
        tmp = tempfile_dir()
        self.addCleanup(tmp.cleanup)
        self.fixture = Fixture(self.PACK, tmp.name)

    def joined(self, problems):
        return "\n".join(problems)

    def test_a_clean_fixture_is_green(self):
        self.assertEqual(self.fixture.problems(), [])

    def test_a_deleted_upstream_pack_fails_as_missing(self):
        (self.fixture.specs / self.PACK.file_name).unlink()
        problems = self.fixture.problems()
        self.assertIn("missing", self.joined(problems))
        self.assertIn(self.PACK.file_name, self.joined(problems))

    def test_an_edited_upstream_pack_fails_as_stale_and_names_the_invariant(self):
        doc = copy.deepcopy(self.fixture.doc)
        gate.loosen(self.PACK, doc)
        self.fixture.write_pack(doc)
        problems = self.fixture.problems()
        self.assertIn("stale", self.joined(problems))
        self.assertIn(f"changed {doc['invariants'][0]['id']}", self.joined(problems))

    def test_an_unreadable_upstream_pack_fails_as_stale(self):
        (self.fixture.specs / self.PACK.file_name).write_bytes(b"{ not json")
        self.assertIn("stale", self.joined(self.fixture.problems()))

    def test_a_moved_workflow_pin_fails_as_stale(self):
        problems = self.fixture.problems(workflow=gate.workflow_with("e" * 40))
        self.assertIn("stale", self.joined(problems))
        self.assertIn("e" * 40, self.joined(problems))

    def test_a_deleted_receipt_fails_as_missing(self):
        (self.fixture.receipt / gate.RECEIPT_NAME).unlink()
        self.assertIn("missing", self.joined(self.fixture.problems()))

    def test_a_receipt_without_a_hash_or_a_pin_fails_as_missing(self):
        for field in ("spec_sha256", "coreglass_ref"):
            for absent in ("deleted", None, ""):
                with self.subTest(field=field, absent=absent):
                    doc = gate.receipt_for(self.PACK, self.fixture.pack_bytes, 2)
                    if absent == "deleted":
                        del doc[field]
                    else:
                        doc[field] = absent
                    self.fixture.write_receipt(doc)
                    problems = self.fixture.problems()
                    self.assertEqual(len(problems), 1, problems)
                    self.assertTrue(problems[0].startswith("missing:"), problems)
                    self.assertIn(f"has no {field}", problems[0])

    def test_a_tampered_receipt_digest_fails_as_stale(self):
        doc = self.fixture.live_receipt()
        doc["spec_sha256"] = "0" * 64
        self.fixture.write_receipt(doc)
        problems = self.fixture.problems()
        self.assertIn("stale", self.joined(problems))
        self.assertIn("spec_sha256", self.joined(problems))

    def test_a_wrong_invariant_count_fails_as_stale(self):
        doc = self.fixture.live_receipt()
        doc["invariants"] = 99
        self.fixture.write_receipt(doc)
        problems = self.fixture.problems()
        self.assertIn("stale", self.joined(problems))
        self.assertIn("invariants", self.joined(problems))

    def test_a_receipt_pinned_to_another_commit_fails_as_stale(self):
        doc = self.fixture.live_receipt()
        doc["coreglass_ref"] = "d" * 40
        self.fixture.write_receipt(doc)
        problems = self.fixture.problems()
        self.assertIn("stale", self.joined(problems))

    def test_a_deleted_pack_copy_fails_as_missing(self):
        (self.fixture.receipt / self.PACK.bundle_name).unlink()
        problems = self.fixture.problems()
        self.assertIn("missing", self.joined(problems))
        self.assertIn(self.PACK.bundle_name, self.joined(problems))

    def test_a_malformed_receipt_fails_as_stale(self):
        (self.fixture.receipt / gate.RECEIPT_NAME).write_text("{ nope")
        problems = self.fixture.problems()
        self.assertIn("stale", self.joined(problems))
        self.assertIn("not valid JSON", self.joined(problems))

    def test_a_pack_that_is_not_v1_fails_even_when_the_receipt_agrees(self):
        bad = {"schema": "coreglass/spec-pack/v0", "pack": self.PACK.name,
               "invariants": [{"id": "NUM-DUP"}, {"id": "NUM-DUP"}]}
        self.fixture.write_pack(bad)
        self.fixture.write_bundle()
        self.fixture.write_receipt(gate.receipt_for(self.PACK, self.fixture.pack_bytes, 2))
        problems = self.fixture.problems()
        self.assertEqual([p for p in problems if p.startswith(("missing", "stale"))], [],
                         problems)
        self.assertTrue(any("pack:" in p for p in problems), problems)

    def test_a_missing_coreglass_checkout_names_the_path(self):
        problems = self.fixture.problems(specs=self.fixture.root / "absent")
        self.assertIn("missing", self.joined(problems))
        self.assertIn("absent", self.joined(problems))


class SpillOccupancyGateVerdictTests(GateVerdictTests):
    PACK = gate.GPU_REGISTERS

    def test_the_other_pack_and_its_receipt_do_not_stand_in(self):
        other = gate.demo_pack(gate.NUMERICS)
        self.fixture.write_pack(other)
        self.fixture.write_bundle()
        self.fixture.write_receipt(gate.receipt_for(
            gate.NUMERICS, self.fixture.pack_bytes, len(other["invariants"])))
        text = self.joined(self.fixture.problems())
        self.assertIn("schema must be", text)
        self.assertIn("pack must be gpu-registers", text)


class AneHardwareGateVerdictTests(GateVerdictTests):
    PACK = gate.ANE_HARDWARE


class CliTests(unittest.TestCase):
    """The same invocations CI runs."""

    PACK = gate.NUMERICS

    def run_gate(self, cmd=None, *args):
        args = [] if cmd is None else [cmd, "--pack", self.PACK.name, *args]
        return subprocess.run([sys.executable, str(GATE), *args], check=False,
                              capture_output=True, text=True, cwd=ROOT)

    def fixture(self):
        tmp = tempfile_dir()
        self.addCleanup(tmp.cleanup)
        fixture = Fixture(self.PACK, tmp.name)
        workflow = tmp.name + "/workflow.yml"
        Path(workflow).write_text(fixture.workflow_text, encoding="utf-8")
        return fixture, workflow

    def test_check_passes_and_fails_with_the_right_exit_codes(self):
        fixture, workflow = self.fixture()
        ok = self.run_gate("check", "--specs", str(fixture.specs),
                           "--receipt", str(fixture.receipt), "--workflow", workflow)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn("is fresh at", ok.stdout)
        (fixture.specs / self.PACK.file_name).unlink()
        bad = self.run_gate("check", "--specs", str(fixture.specs),
                            "--receipt", str(fixture.receipt), "--workflow", workflow)
        self.assertEqual(bad.returncode, 1, bad.stdout)
        self.assertIn("coreglass-spec-bundle: missing:", bad.stderr)

    def test_a_missing_workflow_file_fails(self):
        fixture, _ = self.fixture()
        bad = self.run_gate("check", "--specs", str(fixture.specs),
                            "--receipt", str(fixture.receipt),
                            "--workflow", str(fixture.root / "absent.yml"))
        self.assertEqual(bad.returncode, 1)
        self.assertIn("cannot read the workflow", bad.stderr)

    def test_usage_error_exits_two(self):
        self.assertEqual(self.run_gate("nonsense").returncode, 2)
        self.assertEqual(self.run_gate().returncode, 2)

    def test_negative_control_rejects_every_planted_case(self):
        result = self.run_gate("negative-control")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("planted cases all rejected", result.stdout)

    def test_emit_refreshes_a_receipt_directory(self):
        fixture, _ = self.fixture()
        with tempfile_dir() as out:
            result = self.run_gate("emit", "--specs", str(fixture.specs), "--out", out)
            self.assertEqual(result.returncode, 0, result.stderr)
            copied = Path(out) / self.PACK.bundle_name
            self.assertEqual(copied.read_bytes(), fixture.pack_bytes)
            doc, problems = gate.receipt_problems(self.PACK, Path(out) / gate.RECEIPT_NAME)
            self.assertEqual(problems, [])
            self.assertEqual(doc["spec_sha256"], gate.sha256_bytes(fixture.pack_bytes))
            self.assertEqual(doc["invariants"], 2)
            # What emit wrote is what check accepts.
            problems = gate.check(self.PACK, fixture.specs, Path(out),
                                  fixture.workflow_text)
            self.assertEqual(problems, [])

    def test_emit_refuses_a_broken_pack(self):
        fixture, _ = self.fixture()
        (fixture.specs / self.PACK.file_name).write_bytes(b"{ nope")
        with tempfile_dir() as out:
            result = self.run_gate("emit", "--specs", str(fixture.specs), "--out", out)
            self.assertEqual(result.returncode, 1)
            self.assertIn("not valid JSON", result.stderr)
            self.assertEqual(list(Path(out).iterdir()), [])


class SpillOccupancyCliTests(CliTests):
    PACK = gate.GPU_REGISTERS

    def test_an_unknown_pack_is_a_usage_error(self):
        result = subprocess.run([sys.executable, str(GATE), "check", "--pack", "nope"],
                                check=False, capture_output=True, cwd=ROOT)
        self.assertEqual(result.returncode, 2)


class AneHardwareCliTests(CliTests):
    PACK = gate.ANE_HARDWARE


def tempfile_dir():
    import tempfile
    return tempfile.TemporaryDirectory()


Fixture = gate.Fixture


if __name__ == "__main__":
    unittest.main()
